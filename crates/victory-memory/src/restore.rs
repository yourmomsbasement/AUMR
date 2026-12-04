//! Lock-free fixed-size restore table and pre-reserved compressed slab for
//! Phase 5 VEH page restoration.
//!
//! Pure Rust (`#![forbid(unsafe_code)]`). Designed so the Win32 VEH handler in
//! `os.rs` performs **zero heap allocations** and **zero mutex acquisitions**.

#![forbid(unsafe_code)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::compress::{self, CompressError};
use crate::state::PAGE_SIZE;

const EMPTY_ADDR: u64 = 0;
const TOMBSTONE_ADDR: u64 = 1;

const STATE_EMPTY: u8 = 0;
const STATE_WRITING: u8 = 1;
const STATE_READY: u8 = 2;
const STATE_RESTORING: u8 = 3;

pub const KIND_ZERO: u8 = 0;
pub const KIND_LZ4: u8 = 1;

/// Maximum compressed size accepted for a 64 KiB page (75% = 48 KiB).
/// Pages that do not compress below this threshold are skipped.
pub const MAX_COMPRESSED_LEN: usize = 49_152;

/// One slot in the fixed-size open-addressed restore table.
pub struct RestoreSlot {
    page_addr: AtomicU64,
    state: AtomicU8,
    kind: AtomicU8,
    slab_block: AtomicU32,
    compressed_len: AtomicU32,
    orig_protect: AtomicU32,
}

impl RestoreSlot {
    fn empty() -> Self {
        Self {
            page_addr: AtomicU64::new(EMPTY_ADDR),
            state: AtomicU8::new(STATE_EMPTY),
            kind: AtomicU8::new(KIND_ZERO),
            slab_block: AtomicU32::new(0),
            compressed_len: AtomicU32::new(0),
            orig_protect: AtomicU32::new(0),
        }
    }
}

/// Lock-free reclamation and restoration counters.
#[derive(Debug, Default)]
pub struct RestoreStats {
    pub reclaimed_zero_pages: AtomicU64,
    pub reclaimed_lz4_pages: AtomicU64,
    pub restored_pages: AtomicU64,
    pub purged_pages: AtomicU64,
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

/// Outcome of a lock-free lookup in the VEH handler.
pub enum BeginRestore<'a> {
    /// Address is not tracked in the restore table; pass exception to next handler.
    NotFound,
    /// Another thread finished restoring this exact page after we faulted.
    AlreadyRestored,
    /// Another thread is actively restoring this exact page; spin until complete.
    WaitOtherThread,
    /// This thread owns the restore transition and must commit + populate the page.
    Acquired(RestoreClaim<'a>),
}

/// Exclusive claim on one slot during VEH restoration.
pub struct RestoreClaim<'a> {
    table: &'a RestoreTable,
    slot_idx: usize,
    pub kind: u8,
    pub orig_protect: u32,
    slab_block: u32,
    compressed_len: usize,
}

impl RestoreClaim<'_> {
    /// Copy the LZ4 compressed bytes out of the atomic slab into caller-provided
    /// scratch memory (called only on the cold `KIND_LZ4` restore path).
    pub fn copy_compressed_into<'b>(&self, dst: &'b mut [u8; MAX_COMPRESSED_LEN]) -> &'b [u8] {
        if self.kind != KIND_LZ4 || self.compressed_len == 0 || self.compressed_len > MAX_COMPRESSED_LEN {
            return &[];
        }
        let off = self.slab_block as usize * MAX_COMPRESSED_LEN;
        for i in 0..self.compressed_len {
            dst[i] = self.table.slab[off + i].load(Ordering::Relaxed);
        }
        &dst[..self.compressed_len]
    }

    /// Complete the restore transition, releasing the slab block (if LZ4) and any waiting threads.
    pub fn finish(self) {
        let slot = &self.table.slots[self.slot_idx];
        let page_addr = slot.page_addr.load(Ordering::Relaxed);
        let recent_idx = RestoreTable::hash_page(page_addr) & (RECENT_SLOTS - 1);
        self.table.recently_restored[recent_idx].store(page_addr, Ordering::Release);
        slot.page_addr.store(TOMBSTONE_ADDR, Ordering::Release);
        slot.state.store(STATE_EMPTY, Ordering::Release);
        if self.kind == KIND_LZ4 {
            self.table.free_slab_block(self.slab_block);
        }
        self.table.live_count.fetch_sub(1, Ordering::AcqRel);
        self.table.stats.restored_pages.fetch_add(1, Ordering::Relaxed);
    }
}

const RECENT_SLOTS: usize = 1024;

/// Pre-allocated lock-free restore table + fixed-block reusable compressed slab.
pub struct RestoreTable {
    slots: Box<[RestoreSlot]>,
    mask: usize,
    slab: Box<[AtomicU8]>,
    slab_blocks: usize,
    slab_bitmap: Box<[AtomicU64]>,
    live_count: AtomicUsize,
    recently_restored: Box<[AtomicU64]>,
    pub stats: RestoreStats,
}

impl RestoreTable {
    /// Allocate a fixed-size table (`slot_count` must be a power of two) and
    /// a pre-reserved compressed slab of `slab_bytes` partitioned into reusable
    /// `MAX_COMPRESSED_LEN` (48 KiB) blocks. Never reallocates.
    pub fn with_capacity(slot_count: usize, slab_bytes: usize) -> Self {
        assert!(slot_count.is_power_of_two() && slot_count >= 16);
        let slab_blocks = slab_bytes / MAX_COMPRESSED_LEN;
        let actual_slab_bytes = slab_blocks * MAX_COMPRESSED_LEN;
        let bitmap_words = slab_blocks.div_ceil(64);
        let slots: Vec<RestoreSlot> = (0..slot_count).map(|_| RestoreSlot::empty()).collect();
        let slab: Vec<AtomicU8> = (0..actual_slab_bytes).map(|_| AtomicU8::new(0)).collect();
        let slab_bitmap: Vec<AtomicU64> = (0..bitmap_words).map(|_| AtomicU64::new(0)).collect();
        let recently_restored: Vec<AtomicU64> = (0..RECENT_SLOTS).map(|_| AtomicU64::new(0)).collect();
        Self {
            slots: slots.into_boxed_slice(),
            mask: slot_count - 1,
            slab: slab.into_boxed_slice(),
            slab_blocks,
            slab_bitmap: slab_bitmap.into_boxed_slice(),
            live_count: AtomicUsize::new(0),
            recently_restored: recently_restored.into_boxed_slice(),
            stats: RestoreStats::default(),
        }
    }

    #[inline]
    fn hash_page(page_addr: u64) -> usize {
        let p = page_addr >> 16;
        (p.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
    }

    /// Returns true if at least one reclaimed page is currently tracked in the table.
    #[inline]
    pub fn has_live_pages(&self) -> bool {
        self.live_count.load(Ordering::Acquire) > 0
    }

    fn alloc_slab_block(&self) -> Option<u32> {
        for (wi, word) in self.slab_bitmap.iter().enumerate() {
            loop {
                let cur = word.load(Ordering::Acquire);
                if cur == u64::MAX {
                    break;
                }
                let bit = (!cur).trailing_zeros() as usize;
                let block = wi * 64 + bit;
                if block >= self.slab_blocks {
                    return None;
                }
                let mask = 1u64 << bit;
                if word
                    .compare_exchange_weak(cur, cur | mask, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return Some(block as u32);
                }
            }
        }
        None
    }

    fn free_slab_block(&self, block: u32) {
        let b = block as usize;
        if b < self.slab_blocks {
            let mask = 1u64 << (b % 64);
            self.slab_bitmap[b / 64].fetch_and(!mask, Ordering::Release);
        }
    }

    /// Store a cold 64 KiB page into the restore table (as zero-page or LZ4).
    /// Returns `Ok(true)` if stored, `Ok(false)` if incompressible or already tracked.
    pub fn store_page(
        &self,
        page_addr: u64,
        page_bytes: &[u8],
        orig_protect: u32,
    ) -> Result<bool, CompressError> {
        debug_assert_eq!(page_addr & (PAGE_SIZE - 1), 0);
        debug_assert_eq!(page_bytes.len(), PAGE_SIZE as usize);
        if page_addr < PAGE_SIZE {
            return Ok(false);
        }

        // Prepare payload before claiming a table slot so incompressible pages
        // never disturb slots or slab blocks.
        let mut scratch = [0u8; MAX_COMPRESSED_LEN];
        let (kind, comp_len) = if compress::is_all_zero(page_bytes) {
            (KIND_ZERO, 0usize)
        } else {
            match compress::compress_into(page_bytes, &mut scratch) {
                Ok(n) => (KIND_LZ4, n),
                Err(CompressError::OutputTooSmall) => return Ok(false),
                Err(e) => return Err(e),
            }
        };

        // Full probe-chain scan BEFORE claiming a tombstone/empty slot so we can
        // never insert a duplicate `page_addr` behind a tombstone.
        let start = Self::hash_page(page_addr) & self.mask;
        for _retry in 0..8 {
            let mut first_free: Option<usize> = None;
            for probe in 0..64 {
                let idx = (start + probe) & self.mask;
                let slot = &self.slots[idx];
                let cur = slot.page_addr.load(Ordering::Acquire);
                if cur == page_addr {
                    return Ok(false);
                }
                if cur == EMPTY_ADDR {
                    if first_free.is_none() {
                        first_free = Some(idx);
                    }
                    break;
                }
                if cur == TOMBSTONE_ADDR && first_free.is_none() {
                    first_free = Some(idx);
                }
            }
            let Some(idx) = first_free else {
                self.stats.table_full.fetch_add(1, Ordering::Relaxed);
                return Ok(false);
            };
            let slot = &self.slots[idx];
            if slot
                .state
                .compare_exchange(STATE_EMPTY, STATE_WRITING, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                continue;
            }
            // Re-verify the slot wasn't claimed for another address between load and CAS.
            let after_cur = slot.page_addr.load(Ordering::Acquire);
            if after_cur != EMPTY_ADDR && after_cur != TOMBSTONE_ADDR {
                slot.state.store(STATE_EMPTY, Ordering::Release);
                continue;
            }

            let slab_block = if kind == KIND_LZ4 {
                let Some(block) = self.alloc_slab_block() else {
                    slot.state.store(STATE_EMPTY, Ordering::Release);
                    self.stats.slab_exhausted.fetch_add(1, Ordering::Relaxed);
                    return Ok(false);
                };
                let off = block as usize * MAX_COMPRESSED_LEN;
                for (i, &b) in scratch[..comp_len].iter().enumerate() {
                    self.slab[off + i].store(b, Ordering::Relaxed);
                }
                block
            } else {
                0
            };

            // Clear any stale `recently_restored` marker for this address before publishing.
            let recent_idx = Self::hash_page(page_addr) & (RECENT_SLOTS - 1);
            let _ = self.recently_restored[recent_idx].compare_exchange(
                page_addr,
                0,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );

            slot.kind.store(kind, Ordering::Relaxed);
            slot.slab_block.store(slab_block, Ordering::Relaxed);
            slot.compressed_len.store(comp_len as u32, Ordering::Relaxed);
            slot.orig_protect.store(orig_protect, Ordering::Relaxed);
            slot.page_addr.store(page_addr, Ordering::Release);
            slot.state.store(STATE_READY, Ordering::Release);
            self.live_count.fetch_add(1, Ordering::AcqRel);
            if kind == KIND_ZERO {
                self.stats.reclaimed_zero_pages.fetch_add(1, Ordering::Relaxed);
            } else {
                self.stats.reclaimed_lz4_pages.fetch_add(1, Ordering::Relaxed);
            }
            self.stats
                .bytes_saved
                .fetch_add(PAGE_SIZE.saturating_sub(comp_len as u64), Ordering::Relaxed);
            return Ok(true);
        }

        self.stats.table_full.fetch_add(1, Ordering::Relaxed);
        Ok(false)
    }

    /// Lock-free lookup called directly from the Win32 VEH handler.
    /// Does NOT allocate or touch any 48 KiB scratch buffer on the lookup path.
    pub fn try_begin_restore(&self, page_addr: u64) -> BeginRestore<'_> {
        if page_addr < PAGE_SIZE {
            return BeginRestore::NotFound;
        }
        let start = Self::hash_page(page_addr) & self.mask;
        for probe in 0..64 {
            let idx = (start + probe) & self.mask;
            let slot = &self.slots[idx];
            let addr = slot.page_addr.load(Ordering::Acquire);
            if addr == EMPTY_ADDR {
                break;
            }
            if addr != page_addr {
                continue;
            }
            match slot.state.compare_exchange(
                STATE_READY,
                STATE_RESTORING,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let kind = slot.kind.load(Ordering::Relaxed);
                    let orig_protect = slot.orig_protect.load(Ordering::Relaxed);
                    let compressed_len = slot.compressed_len.load(Ordering::Relaxed) as usize;
                    let slab_block = slot.slab_block.load(Ordering::Relaxed);
                    return BeginRestore::Acquired(RestoreClaim {
                        table: self,
                        slot_idx: idx,
                        kind,
                        orig_protect,
                        slab_block,
                        compressed_len,
                    });
                }
                Err(STATE_RESTORING) => return BeginRestore::WaitOtherThread,
                Err(_) => break,
            }
        }
        let recent_idx = Self::hash_page(page_addr) & (RECENT_SLOTS - 1);
        if self.recently_restored[recent_idx].load(Ordering::Acquire) == page_addr {
            return BeginRestore::AlreadyRestored;
        }
        BeginRestore::NotFound
    }

    /// Purge all tracked reclaimed pages (and `recently_restored` entries) overlapping
    /// `[start, start + len)`. Must be called BEFORE `VirtualFree(MEM_RELEASE | MEM_DECOMMIT)`
    /// so recycled virtual addresses can never match a stale `RestoreSlot`.
    pub fn purge_range(&self, start: u64, len: u64) -> usize {
        if len == 0 {
            return 0;
        }
        let (z, l, _, _) = self.stats.snapshot();
        if z == 0 && l == 0 {
            return 0;
        }
        let aligned_start = start & !(PAGE_SIZE - 1);
        let aligned_end = start.saturating_add(len).div_ceil(PAGE_SIZE).saturating_mul(PAGE_SIZE);
        let mut purged = 0usize;
        let mut page_addr = aligned_start;
        while page_addr < aligned_end {
            let recent_idx = Self::hash_page(page_addr) & (RECENT_SLOTS - 1);
            let _ = self.recently_restored[recent_idx].compare_exchange(
                page_addr,
                0,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
            if self.has_live_pages() {
                let start_idx = Self::hash_page(page_addr) & self.mask;
                for probe in 0..64 {
                    let idx = (start_idx + probe) & self.mask;
                    let slot = &self.slots[idx];
                    let addr = slot.page_addr.load(Ordering::Acquire);
                    if addr == EMPTY_ADDR {
                        break;
                    }
                    if addr != page_addr {
                        continue;
                    }
                    loop {
                        match slot.state.compare_exchange(
                            STATE_READY,
                            STATE_WRITING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        ) {
                            Ok(_) => {
                                let kind = slot.kind.load(Ordering::Relaxed);
                                let slab_block = slot.slab_block.load(Ordering::Relaxed);
                                slot.page_addr.store(TOMBSTONE_ADDR, Ordering::Release);
                                slot.state.store(STATE_EMPTY, Ordering::Release);
                                if kind == KIND_LZ4 {
                                    self.free_slab_block(slab_block);
                                }
                                self.live_count.fetch_sub(1, Ordering::AcqRel);
                                self.stats.purged_pages.fetch_add(1, Ordering::Relaxed);
                                purged += 1;
                                break;
                            }
                            Err(STATE_RESTORING) | Err(STATE_WRITING) => {
                                std::hint::spin_loop();
                                if slot.page_addr.load(Ordering::Acquire) != page_addr {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                    break;
                }
            }
            page_addr = page_addr.saturating_add(PAGE_SIZE);
        }
        purged
    }

    /// Check whether `page_addr` is still actively being restored by another thread.
    pub fn is_restoring(&self, page_addr: u64) -> bool {
        let start = Self::hash_page(page_addr) & self.mask;
        for probe in 0..64 {
            let idx = (start + probe) & self.mask;
            let slot = &self.slots[idx];
            let addr = slot.page_addr.load(Ordering::Acquire);
            if addr == EMPTY_ADDR {
                return false;
            }
            if addr == page_addr {
                return slot.state.load(Ordering::Acquire) == STATE_RESTORING;
            }
        }
        false
    }
}

/// Global pre-allocated restore table (65,536 slots = up to 4 GiB reclaimed pages,
/// 64 MiB reusable compressed slab). Allocated lazily only when Phase 5 reclamation is enabled.
pub fn global_restore_table() -> &'static RestoreTable {
    static TABLE: OnceLock<RestoreTable> = OnceLock::new();
    TABLE.get_or_init(|| RestoreTable::with_capacity(65_536, 64 << 20))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_and_restore_zero_and_lz4_pages() {
        let table = RestoreTable::with_capacity(64, 1 << 20);
        let zero_page = [0u8; PAGE_SIZE as usize];
        let mut data_page = [0u8; PAGE_SIZE as usize];
        for (i, b) in data_page.iter_mut().enumerate() {
            *b = ((i / 32) ^ (i & 15)) as u8;
        }
        assert!(table.store_page(0x1000_0000, &zero_page, 0x04).unwrap());
        assert!(table.store_page(0x1001_0000, &data_page, 0x04).unwrap());
        assert!(table.has_live_pages());

        let mut scratch = [0u8; MAX_COMPRESSED_LEN];
        match table.try_begin_restore(0x1000_0000) {
            BeginRestore::Acquired(claim) => {
                assert_eq!(claim.kind, KIND_ZERO);
                assert_eq!(claim.orig_protect, 0x04);
                claim.finish();
            }
            _ => panic!("expected zero page claim"),
        }
        match table.try_begin_restore(0x1001_0000) {
            BeginRestore::Acquired(claim) => {
                assert_eq!(claim.kind, KIND_LZ4);
                let comp = claim.copy_compressed_into(&mut scratch);
                let mut out = [0u8; PAGE_SIZE as usize];
                let n = compress::decompress_into(comp, &mut out).unwrap();
                assert_eq!(n, PAGE_SIZE as usize);
                assert_eq!(out, data_page);
                claim.finish();
            }
            _ => panic!("expected lz4 page claim"),
        }
        assert!(!table.has_live_pages());
        // Second lookup on a just-restored page returns AlreadyRestored; unknown returns NotFound.
        assert!(matches!(
            table.try_begin_restore(0x1001_0000),
            BeginRestore::AlreadyRestored
        ));
        assert!(matches!(
            table.try_begin_restore(0x1002_0000),
            BeginRestore::NotFound
        ));
    }

    #[test]
    fn purge_range_clears_entries_and_recent_markers() {
        let table = RestoreTable::with_capacity(64, 1 << 20);
        let zero_page = [0u8; PAGE_SIZE as usize];
        assert!(table.store_page(0x2000_0000, &zero_page, 0x04).unwrap());
        assert!(table.store_page(0x2001_0000, &zero_page, 0x04).unwrap());
        assert_eq!(table.purge_range(0x2000_0000, 2 * PAGE_SIZE), 2);
        assert!(!table.has_live_pages());
        assert!(matches!(table.try_begin_restore(0x2000_0000), BeginRestore::NotFound));
        assert!(matches!(table.try_begin_restore(0x2001_0000), BeginRestore::NotFound));
    }

    #[test]
    fn tombstone_never_allows_duplicate_entry_and_slab_reuses_blocks() {
        // Only 2 slab blocks (96 KiB), prove repeated store+restore cycles never exhaust it.
        let table = RestoreTable::with_capacity(16, 2 * MAX_COMPRESSED_LEN);
        let mut data_page = [0u8; PAGE_SIZE as usize];
        for (i, b) in data_page.iter_mut().enumerate() {
            *b = ((i / 32) ^ (i & 15)) as u8;
        }
        let zero_page = [0u8; PAGE_SIZE as usize];

        // Force two addresses that collide on the same bucket when mask == 15.
        let a = 0x3000_0000u64;
        let b = (1u64..1024)
            .map(|k| 0x3000_0000u64 + k * PAGE_SIZE)
            .find(|&addr| (RestoreTable::hash_page(addr) & 15) == (RestoreTable::hash_page(a) & 15))
            .unwrap();
        assert!(table.store_page(a, &zero_page, 0x04).unwrap());
        assert!(table.store_page(b, &zero_page, 0x04).unwrap());
        // Purge `a` leaving a tombstone before `b`, then attempt to store `b` again -> must reject!
        assert_eq!(table.purge_range(a, PAGE_SIZE), 1);
        assert!(!table.store_page(b, &zero_page, 0x04).unwrap());
        assert_eq!(table.purge_range(b, PAGE_SIZE), 1);

        // Reuse the 2-block LZ4 slab 10 times without exhaustion.
        for round in 0..10u64 {
            let p1 = 0x4000_0000 + round * 2 * PAGE_SIZE;
            let p2 = p1 + PAGE_SIZE;
            assert!(table.store_page(p1, &data_page, 0x04).unwrap());
            assert!(table.store_page(p2, &data_page, 0x04).unwrap());
            for p in [p1, p2] {
                match table.try_begin_restore(p) {
                    BeginRestore::Acquired(c) => c.finish(),
                    _ => panic!("expected claim"),
                }
            }
        }
        assert_eq!(table.stats.slab_exhausted.load(Ordering::Relaxed), 0);
    }
}
