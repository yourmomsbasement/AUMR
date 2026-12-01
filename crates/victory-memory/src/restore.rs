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
    slab_offset: AtomicU32,
    compressed_len: AtomicU32,
    orig_protect: AtomicU32,
}

impl RestoreSlot {
    fn empty() -> Self {
        Self {
            page_addr: AtomicU64::new(EMPTY_ADDR),
            state: AtomicU8::new(STATE_EMPTY),
            kind: AtomicU8::new(KIND_ZERO),
            slab_offset: AtomicU32::new(0),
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
    pub compressed: &'a [u8],
}

impl RestoreClaim<'_> {
    /// Complete the restore transition, releasing any waiting threads.
    pub fn finish(self) {
        let slot = &self.table.slots[self.slot_idx];
        let page_addr = slot.page_addr.load(Ordering::Relaxed);
        let recent_idx = RestoreTable::hash_page(page_addr) & (RECENT_SLOTS - 1);
        self.table.recently_restored[recent_idx].store(page_addr, Ordering::Release);
        slot.page_addr.store(TOMBSTONE_ADDR, Ordering::Release);
        slot.state.store(STATE_EMPTY, Ordering::Release);
        self.table.stats.restored_pages.fetch_add(1, Ordering::Relaxed);
    }
}

const RECENT_SLOTS: usize = 1024;

/// Pre-allocated lock-free restore table + fixed-size compressed data slab.
pub struct RestoreTable {
    slots: Box<[RestoreSlot]>,
    mask: usize,
    slab: Box<[AtomicU8]>,
    slab_cursor: AtomicUsize,
    recently_restored: Box<[AtomicU64]>,
    pub stats: RestoreStats,
}

impl RestoreTable {
    /// Allocate a fixed-size table (`slot_count` must be a power of two) and
    /// a pre-reserved compressed slab of `slab_bytes`. Never reallocates.
    pub fn with_capacity(slot_count: usize, slab_bytes: usize) -> Self {
        assert!(slot_count.is_power_of_two() && slot_count >= 16);
        let slots: Vec<RestoreSlot> = (0..slot_count).map(|_| RestoreSlot::empty()).collect();
        let slab: Vec<AtomicU8> = (0..slab_bytes).map(|_| AtomicU8::new(0)).collect();
        let recently_restored: Vec<AtomicU64> = (0..RECENT_SLOTS).map(|_| AtomicU64::new(0)).collect();
        Self {
            slots: slots.into_boxed_slice(),
            mask: slot_count - 1,
            slab: slab.into_boxed_slice(),
            slab_cursor: AtomicUsize::new(0),
            recently_restored: recently_restored.into_boxed_slice(),
            stats: RestoreStats::default(),
        }
    }

    #[inline]
    fn hash_page(page_addr: u64) -> usize {
        let p = page_addr >> 16;
        (p.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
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

        let (kind, slab_off, comp_len) = if compress::is_all_zero(page_bytes) {
            (KIND_ZERO, 0u32, 0u32)
        } else {
            let mut scratch = [0u8; MAX_COMPRESSED_LEN];
            let clen = match compress::compress_into(page_bytes, &mut scratch) {
                Ok(n) => n,
                Err(CompressError::OutputTooSmall) => return Ok(false),
                Err(e) => return Err(e),
            };
            let off = self.slab_cursor.fetch_add(clen, Ordering::AcqRel);
            if off.saturating_add(clen) > self.slab.len() {
                self.stats.slab_exhausted.fetch_add(1, Ordering::Relaxed);
                return Ok(false);
            }
            for (i, &b) in scratch[..clen].iter().enumerate() {
                self.slab[off + i].store(b, Ordering::Relaxed);
            }
            (KIND_LZ4, off as u32, clen as u32)
        };

        // Insert into open-addressed table (max 64 probes to keep lookup O(1)).
        let start = Self::hash_page(page_addr) & self.mask;
        for probe in 0..64 {
            let idx = (start + probe) & self.mask;
            let slot = &self.slots[idx];
            let cur = slot.page_addr.load(Ordering::Acquire);
            if cur == page_addr {
                return Ok(false);
            }
            if cur == EMPTY_ADDR || cur == TOMBSTONE_ADDR {
                if slot
                    .state
                    .compare_exchange(STATE_EMPTY, STATE_WRITING, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    slot.kind.store(kind, Ordering::Relaxed);
                    slot.slab_offset.store(slab_off, Ordering::Relaxed);
                    slot.compressed_len.store(comp_len, Ordering::Relaxed);
                    slot.orig_protect.store(orig_protect, Ordering::Relaxed);
                    slot.page_addr.store(page_addr, Ordering::Release);
                    slot.state.store(STATE_READY, Ordering::Release);
                    if kind == KIND_ZERO {
                        self.stats.reclaimed_zero_pages.fetch_add(1, Ordering::Relaxed);
                    } else {
                        self.stats.reclaimed_lz4_pages.fetch_add(1, Ordering::Relaxed);
                    }
                    self.stats
                        .bytes_saved
                        .fetch_add(PAGE_SIZE.saturating_sub(u64::from(comp_len)), Ordering::Relaxed);
                    return Ok(true);
                }
            }
        }
        self.stats.table_full.fetch_add(1, Ordering::Relaxed);
        Ok(false)
    }

    /// Lock-free lookup called directly from the Win32 VEH handler.
    /// Copies compressed bytes into `veh_scratch` (stack buffer) so no reference
    /// to atomic slab memory escapes.
    pub fn try_begin_restore<'a>(
        &'a self,
        page_addr: u64,
        veh_scratch: &'a mut [u8; MAX_COMPRESSED_LEN],
    ) -> BeginRestore<'a> {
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
                    let clen = slot.compressed_len.load(Ordering::Relaxed) as usize;
                    let off = slot.slab_offset.load(Ordering::Relaxed) as usize;
                    let compressed = if kind == KIND_LZ4 && clen <= MAX_COMPRESSED_LEN {
                        for i in 0..clen {
                            veh_scratch[i] = self.slab[off + i].load(Ordering::Relaxed);
                        }
                        &veh_scratch[..clen]
                    } else {
                        &[]
                    };
                    return BeginRestore::Acquired(RestoreClaim {
                        table: self,
                        slot_idx: idx,
                        kind,
                        orig_protect,
                        compressed,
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
/// 64 MiB compressed slab). Allocated lazily only when Phase 5 reclamation is enabled.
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

        let mut scratch = [0u8; MAX_COMPRESSED_LEN];
        match table.try_begin_restore(0x1000_0000, &mut scratch) {
            BeginRestore::Acquired(claim) => {
                assert_eq!(claim.kind, KIND_ZERO);
                assert_eq!(claim.orig_protect, 0x04);
                claim.finish();
            }
            _ => panic!("expected zero page claim"),
        }
        match table.try_begin_restore(0x1001_0000, &mut scratch) {
            BeginRestore::Acquired(claim) => {
                assert_eq!(claim.kind, KIND_LZ4);
                let mut out = [0u8; PAGE_SIZE as usize];
                let n = compress::decompress_into(claim.compressed, &mut out).unwrap();
                assert_eq!(n, PAGE_SIZE as usize);
                assert_eq!(out, data_page);
                claim.finish();
            }
            _ => panic!("expected lz4 page claim"),
        }
        // Second lookup on a just-restored page returns AlreadyRestored; unknown returns NotFound.
        assert!(matches!(
            table.try_begin_restore(0x1001_0000, &mut scratch),
            BeginRestore::AlreadyRestored
        ));
        assert!(matches!(
            table.try_begin_restore(0x1002_0000, &mut scratch),
            BeginRestore::NotFound
        ));
    }
}
