//! Generation-tagged fault restoration metadata. Fault lookup and completion
//! allocate nothing and acquire no mutex. Compressed blocks are recycled.
#![forbid(unsafe_code)]

use crate::compress::{self, CompressError};
use crate::state::PAGE_SIZE;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

pub const KIND_ZERO: u8 = 0;
pub const KIND_LZ4: u8 = 1;
pub const MAX_COMPRESSED_LEN: usize = 49_152;
const BLOCK: usize = 4096;
const MAX_BLOCKS: usize = MAX_COMPRESSED_LEN / BLOCK;
const ADDR_MASK: u64 = (1 << 48) - 1;
const GENERATION: u64 = 1 << 51;
const STATE_MASK: u64 = 7 << 48;
const WRITING: u64 = 1 << 48;
const READY: u64 = 2 << 48;
const RESTORING: u64 = 3 << 48;

struct Slot {
    key: AtomicU64,
    kind: AtomicU8,
    protect: AtomicU32,
    len: AtomicU32,
    blocks: [AtomicU32; MAX_BLOCKS],
}
impl Slot {
    fn new() -> Self {
        Self {
            key: AtomicU64::new(0),
            kind: AtomicU8::new(0),
            protect: AtomicU32::new(0),
            len: AtomicU32::new(0),
            blocks: [const { AtomicU32::new(0) }; MAX_BLOCKS],
        }
    }
}

#[derive(Debug, Default)]
pub struct RestoreStats {
    pub reclaimed_zero_pages: AtomicU64,
    pub reclaimed_lz4_pages: AtomicU64,
    pub restored_pages: AtomicU64,
    pub bytes_saved: AtomicU64,
    pub slab_exhausted: AtomicU64,
    pub table_full: AtomicU64,
}
impl RestoreStats {
    pub fn snapshot(&self) -> (u64, u64, u64, u64) {
        (
            self.reclaimed_zero_pages.load(Ordering::Relaxed),
            self.reclaimed_lz4_pages.load(Ordering::Relaxed),
            self.restored_pages.load(Ordering::Relaxed),
            self.bytes_saved.load(Ordering::Relaxed),
        )
    }
}

/// Lazily populated blocks. OnceLock safely publishes stable storage without
/// raw pointers; only reserved blocks may be written. Zero-only runs allocate
/// the small directory, never the 64 MiB payload.
struct Slab {
    blocks: Box<[OnceLock<Box<[AtomicU8]>>]>,
    used: Box<[AtomicU64]>,
}
impl Slab {
    fn new(bytes: usize) -> Self {
        let n = bytes / BLOCK;
        Self {
            blocks: (0..n).map(|_| OnceLock::new()).collect(),
            used: (0..n.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        }
    }
    fn acquire(&self) -> Option<usize> {
        for (word_index, word) in self.used.iter().enumerate() {
            let mut old = word.load(Ordering::Relaxed);
            loop {
                let bit = (!old).trailing_zeros() as usize;
                let index = word_index * 64 + bit;
                if bit == 64 || index >= self.blocks.len() {
                    break;
                }
                match word.compare_exchange_weak(
                    old,
                    old | (1 << bit),
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return Some(index),
                    Err(actual) => old = actual,
                }
            }
        }
        None
    }
    fn release(&self, index: usize) {
        self.used[index / 64].fetch_and(!(1 << (index % 64)), Ordering::Release);
    }
}

pub struct RestoreTable {
    slots: Box<[Slot]>,
    mask: usize,
    slab: Slab,
    live: AtomicUsize,
    recently_restored: Box<[AtomicU64]>,
    pub stats: RestoreStats,
}

pub enum BeginRestore<'a> {
    NotFound,
    AlreadyRestored,
    WaitOtherThread,
    Acquired(RestoreClaim<'a>),
}

pub struct RestoreClaim<'a> {
    table: &'a RestoreTable,
    index: usize,
    key: u64,
    pub kind: u8,
    pub orig_protect: u32,
}
impl RestoreClaim<'_> {
    pub fn copy_compressed<'a>(&self, scratch: &'a mut [u8; MAX_COMPRESSED_LEN]) -> &'a [u8] {
        let slot = &self.table.slots[self.index];
        let len = slot.len.load(Ordering::Relaxed) as usize;
        for (i, dst) in scratch[..len].chunks_mut(BLOCK).enumerate() {
            let index = slot.blocks[i].load(Ordering::Relaxed) as usize;
            let block = self.table.slab.blocks[index]
                .get()
                .expect("published compressed block");
            for (out, byte) in dst.iter_mut().zip(block.iter()) {
                *out = byte.load(Ordering::Relaxed);
            }
        }
        &scratch[..len]
    }
    pub fn finish(self) {
        let addr = (self.key & ADDR_MASK) * PAGE_SIZE;
        self.table.recently_restored[RestoreTable::hash(addr) & 1023]
            .store(addr, Ordering::Release);
        self.table.release(self.index, self.key);
        self.table
            .stats
            .restored_pages
            .fetch_add(1, Ordering::Relaxed);
    }
}

/// Registered before making a live page read-only. A concurrent fault waits
/// through snapshot + decommit instead of restoring before decommit completes.
pub struct PreparedPage<'a> {
    table: &'a RestoreTable,
    index: usize,
    key: u64,
    published: bool,
}
impl PreparedPage<'_> {
    pub fn publish(mut self) {
        let slot = &self.table.slots[self.index];
        let kind = slot.kind.load(Ordering::Relaxed);
        let len = slot.len.load(Ordering::Relaxed) as u64;
        self.table
            .stats
            .bytes_saved
            .fetch_add(PAGE_SIZE - len, Ordering::Relaxed);
        if kind == KIND_ZERO {
            self.table
                .stats
                .reclaimed_zero_pages
                .fetch_add(1, Ordering::Relaxed);
        } else {
            self.table
                .stats
                .reclaimed_lz4_pages
                .fetch_add(1, Ordering::Relaxed);
        }
        slot.key
            .store((self.key & !STATE_MASK) | READY, Ordering::Release);
        self.published = true;
    }
}
impl Drop for PreparedPage<'_> {
    fn drop(&mut self) {
        if !self.published {
            self.table.release(self.index, self.key);
        }
    }
}

impl RestoreTable {
    pub fn with_capacity(slot_count: usize, slab_bytes: usize) -> Self {
        assert!(slot_count.is_power_of_two() && slot_count >= 16);
        Self {
            slots: (0..slot_count).map(|_| Slot::new()).collect(),
            mask: slot_count - 1,
            slab: Slab::new(slab_bytes),
            live: AtomicUsize::new(0),
            recently_restored: (0..1024).map(|_| AtomicU64::new(0)).collect(),
            stats: RestoreStats::default(),
        }
    }
    fn hash(addr: u64) -> usize {
        ((addr >> 16).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
    }
    pub fn slab_allocated_bytes(&self) -> u64 {
        self.slab
            .blocks
            .iter()
            .filter(|b| b.get().is_some())
            .count() as u64
            * BLOCK as u64
    }
    pub fn live_pages(&self) -> usize {
        self.live.load(Ordering::Acquire)
    }
    pub fn prepare_zero(&self, addr: u64, protect: u32) -> Option<PreparedPage<'_>> {
        if addr < PAGE_SIZE || !addr.is_multiple_of(PAGE_SIZE) {
            return None;
        }
        let page = addr / PAGE_SIZE;
        let start = Self::hash(addr);
        let mut free = None;
        for probe in 0..64.min(self.slots.len()) {
            let i = (start + probe) & self.mask;
            let key = self.slots[i].key.load(Ordering::Acquire);
            if key & ADDR_MASK == page {
                return None;
            }
            if key & ADDR_MASK == 0 && free.is_none() {
                free = Some((i, key));
            }
        }
        let Some((i, old)) = free else {
            self.stats.table_full.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let key = (old.wrapping_add(GENERATION) & !(ADDR_MASK | STATE_MASK)) | page | WRITING;
        let slot = &self.slots[i];
        if slot
            .key
            .compare_exchange(old, key, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return None;
        }
        slot.len.store(0, Ordering::Relaxed);
        slot.kind.store(KIND_ZERO, Ordering::Relaxed);
        slot.protect.store(protect, Ordering::Relaxed);
        self.live.fetch_add(1, Ordering::Release);
        let prepared = PreparedPage {
            table: self,
            index: i,
            key,
            published: false,
        };
        // An insertion racing our first pass must not create a second entry.
        for probe in 0..64.min(self.slots.len()) {
            let other = (start + probe) & self.mask;
            if other != i && self.slots[other].key.load(Ordering::Acquire) & ADDR_MASK == page {
                return None;
            }
        }
        Some(prepared)
    }
    /// For quiesced pages only. Live Windows reclamation uses prepare_zero.
    pub fn store_page(&self, addr: u64, bytes: &[u8], protect: u32) -> Result<bool, CompressError> {
        if bytes.len() != PAGE_SIZE as usize {
            return Err(CompressError::CorruptInput);
        }
        let Some(prepared) = self.prepare_zero(addr, protect) else {
            return Ok(false);
        };
        let slot = &self.slots[prepared.index];
        if !compress::is_all_zero(bytes) {
            let mut scratch = [0; MAX_COMPRESSED_LEN];
            let len = match compress::compress_into(bytes, &mut scratch) {
                Ok(n) => n,
                Err(CompressError::OutputTooSmall) => return Ok(false),
                Err(e) => return Err(e),
            };
            for (i, chunk) in scratch[..len].chunks(BLOCK).enumerate() {
                let Some(index) = self.slab.acquire() else {
                    self.stats.slab_exhausted.fetch_add(1, Ordering::Relaxed);
                    return Ok(false);
                };
                slot.blocks[i].store(index as u32, Ordering::Relaxed);
                // Track blocks immediately so cancellation returns partial allocations.
                slot.len
                    .store(((i + 1) * BLOCK).min(len) as u32, Ordering::Relaxed);
                let block = self.slab.blocks[index]
                    .get_or_init(|| (0..BLOCK).map(|_| AtomicU8::new(0)).collect());
                for (dst, &byte) in block.iter().zip(chunk) {
                    dst.store(byte, Ordering::Relaxed);
                }
            }
            slot.kind.store(KIND_LZ4, Ordering::Relaxed);
        }
        prepared.publish();
        Ok(true)
    }
    fn release(&self, i: usize, key: u64) {
        let slot = &self.slots[i];
        let len = slot.len.load(Ordering::Relaxed) as usize;
        for b in 0..len.div_ceil(BLOCK) {
            self.slab
                .release(slot.blocks[b].load(Ordering::Relaxed) as usize);
        }
        if key & STATE_MASK != WRITING {
            self.stats
                .bytes_saved
                .fetch_sub(PAGE_SIZE - len as u64, Ordering::Relaxed);
        }
        // The owning transition is exclusive until the generation-tagged key is cleared.
        slot.key
            .store(key & !(ADDR_MASK | STATE_MASK), Ordering::Release);
        self.live.fetch_sub(1, Ordering::Release);
    }
    pub fn probe_fault(&self, addr: u64) -> BeginRestore<'_> {
        if addr < PAGE_SIZE {
            return BeginRestore::NotFound;
        }
        if self.live_pages() != 0 {
            for probe in 0..64.min(self.slots.len()) {
                let i = (Self::hash(addr) + probe) & self.mask;
                let slot = &self.slots[i];
                let key = slot.key.load(Ordering::Acquire);
                if key & ADDR_MASK != addr / PAGE_SIZE {
                    continue;
                }
                if key & STATE_MASK != READY {
                    return BeginRestore::WaitOtherThread;
                }
                if slot
                    .key
                    .compare_exchange(
                        key,
                        (key & !STATE_MASK) | RESTORING,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_err()
                {
                    return BeginRestore::WaitOtherThread;
                }
                return BeginRestore::Acquired(RestoreClaim {
                    table: self,
                    index: i,
                    key,
                    kind: slot.kind.load(Ordering::Relaxed),
                    orig_protect: slot.protect.load(Ordering::Relaxed),
                });
            }
        }
        if self.recently_restored[Self::hash(addr) & 1023].load(Ordering::Acquire) == addr {
            BeginRestore::AlreadyRestored
        } else {
            BeginRestore::NotFound
        }
    }
    pub fn is_restoring(&self, addr: u64) -> bool {
        (0..64.min(self.slots.len())).any(|p| {
            let key = self.slots[(Self::hash(addr) + p) & self.mask]
                .key
                .load(Ordering::Acquire);
            key & ADDR_MASK == addr / PAGE_SIZE && matches!(key & STATE_MASK, WRITING | RESTORING)
        })
    }
    /// Caller excludes allocation/reclamation mutations until the OS free completes.
    pub fn forget_range(&self, base: u64, size: u64) {
        let end = base.saturating_add(size);
        if size == 0 {
            return;
        }
        let mut addr = base & !(PAGE_SIZE - 1);
        while addr < end {
            loop {
                match self.probe_fault(addr) {
                    BeginRestore::Acquired(claim) => {
                        self.release(claim.index, claim.key);
                        break;
                    }
                    BeginRestore::WaitOtherThread => std::hint::spin_loop(),
                    _ => break,
                }
            }
            let recent = &self.recently_restored[Self::hash(addr) & 1023];
            let _ = recent.compare_exchange(addr, 0, Ordering::AcqRel, Ordering::Relaxed);
            let Some(next) = addr.checked_add(PAGE_SIZE) else {
                break;
            };
            addr = next;
        }
    }
}

static TABLE: OnceLock<RestoreTable> = OnceLock::new();
pub fn existing_restore_table() -> Option<&'static RestoreTable> {
    TABLE.get()
}
pub fn global_restore_table() -> &'static RestoreTable {
    TABLE.get_or_init(|| RestoreTable::with_capacity(65_536, 64 << 20))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compression_blocks_recycle_and_forget_removes_stale_entries() {
        let t = RestoreTable::with_capacity(64, BLOCK);
        let data = [42; PAGE_SIZE as usize];
        let mut scratch = [0; MAX_COMPRESSED_LEN];
        for _ in 0..500 {
            assert!(t.store_page(0x10000, &data, 4).unwrap());
            let BeginRestore::Acquired(c) = t.probe_fault(0x10000) else {
                panic!("missing claim")
            };
            let mut out = [0; PAGE_SIZE as usize];
            compress::decompress_into(c.copy_compressed(&mut scratch), &mut out).unwrap();
            assert_eq!(out, data);
            c.finish();
        }
        assert_eq!(t.live_pages(), 0);
        t.forget_range(0x10000, PAGE_SIZE);
        assert!(matches!(t.probe_fault(0x10000), BeginRestore::NotFound));
    }
    #[test]
    fn preparation_waits_and_zero_pages_never_commit_slab() {
        let t = RestoreTable::with_capacity(64, 1 << 20);
        let prepared = t.prepare_zero(0x10000, 4).unwrap();
        assert!(matches!(
            t.probe_fault(0x10000),
            BeginRestore::WaitOtherThread
        ));
        assert!(t.is_restoring(0x10000));
        assert!(t.prepare_zero(0x10000, 4).is_none());
        prepared.publish();
        t.forget_range(0x10000, PAGE_SIZE);
        assert_eq!(t.live_pages(), 0);
        assert!(t.slab.blocks.iter().all(|b| b.get().is_none()));
    }
    #[test]
    fn deleted_collision_slot_cannot_hide_duplicate() {
        let t = RestoreTable::with_capacity(16, 0);
        let a = 0x10000;
        let b = (2..1000)
            .map(|p| p * PAGE_SIZE)
            .find(|&b| RestoreTable::hash(a) & 15 == RestoreTable::hash(b) & 15)
            .unwrap();
        t.prepare_zero(a, 4).unwrap().publish();
        t.prepare_zero(b, 4).unwrap().publish();
        t.forget_range(a, PAGE_SIZE);
        assert!(t.prepare_zero(b, 4).is_none());
        assert_eq!(t.live_pages(), 1);
    }
}

#[cfg(test)]
mod churn_tests {
    use super::*;
    #[test]
    fn concurrent_reclaim_restore_and_address_reuse() {
        let table = RestoreTable::with_capacity(1024, 0);
        std::thread::scope(|scope| {
            for thread in 1..=8u64 {
                let table = &table;
                scope.spawn(move || {
                    let addr = thread * PAGE_SIZE;
                    for _ in 0..1000 {
                        table.prepare_zero(addr, 4).unwrap().publish();
                        let BeginRestore::Acquired(claim) = table.probe_fault(addr) else {
                            panic!("missing claim");
                        };
                        assert!(matches!(
                            table.probe_fault(addr),
                            BeginRestore::WaitOtherThread
                        ));
                        claim.finish();
                        table.forget_range(addr, PAGE_SIZE);
                        assert!(matches!(table.probe_fault(addr), BeginRestore::NotFound));
                    }
                });
            }
        });
        assert_eq!(table.live_pages(), 0);
        assert_eq!(table.stats.bytes_saved.load(Ordering::Relaxed), 0);
    }
}
