//! Pure-Rust explicit 64 KiB page-ownership state model.
//!
//! No `unsafe` code. Models every 64 KiB page with an explicit [`PageState`],
//! monotonic generation counter, optional alias-group ID, and active lease count.
//! Enforces the core AUMR invariant: never discard the only valid copy of a page.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

/// Page granularity of the ownership model (64 KiB, matching Xbox/xmem virtual pages).
pub const PAGE_SIZE: u64 = 65_536;

/// Explicit ownership state of a 64 KiB page.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PageState {
    /// Reserved/committed zero page not yet written by CPU or GPU.
    #[default]
    DemandZero,
    /// CPU holds the latest authoritative bytes; GPU copy (if any) is stale.
    CpuAuthoritative,
    /// GPU holds the latest authoritative bytes; CPU copy is stale or absent.
    GpuAuthoritative,
    /// CPU and GPU hold identical bytes at the current generation.
    Synchronized,
    /// Immutable streamed asset backed by a known file/cache source.
    FileBacked,
    /// Cold mutable page compressed in the CPU compression store.
    Compressed,
    /// GPU work is in flight writing this page; will complete at `fence_value`.
    Pending(u64),
}

/// Per-64 KiB-page metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageEntry {
    pub state: PageState,
    /// Monotonic generation incremented on every authoritative content change.
    pub generation: u64,
    /// Optional alias group linking multiple virtual views to one physical page.
    pub alias_group: Option<u64>,
    /// Active readers/writers holding a lease; leased pages cannot be reclaimed.
    pub leases: u32,
    /// Last frame number on which the CPU wrote this page (for cooldown checks).
    pub last_cpu_write_frame: u64,
    /// Whether this page is backed by a Windows section view (cannot be individually decommitted).
    pub is_section_view: bool,
}

impl Default for PageEntry {
    fn default() -> Self {
        Self {
            state: PageState::DemandZero,
            generation: 0,
            alias_group: None,
            leases: 0,
            last_cpu_write_frame: 0,
            is_section_view: false,
        }
    }
}

/// Reason a reclamation request was rejected by the safety rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimRejection {
    /// Page is currently leased by an active operation.
    Leased,
    /// GPU work is in flight (`Pending`).
    PendingGpuWork,
    /// CPU holds the sole valid copy (`CpuAuthoritative`).
    SoleCpuCopy,
    /// GPU holds the sole valid copy (`GpuAuthoritative`) — deferred until Phase 5 restore.
    SoleGpuCopy,
    /// Page is a section view and cannot be decommitted page by page.
    SectionView,
    /// Page was written by the CPU within the cooldown window.
    WithinCooldown,
    /// Another view in the same alias group is still `CpuAuthoritative`, `Pending`, or leased.
    AliasConflict,
    /// Page is already `DemandZero` or `Compressed` (nothing to reclaim).
    NothingToReclaim,
}

/// Pure-Rust page-ownership table keyed by 64 KiB page index (`addr / PAGE_SIZE`).
#[derive(Debug, Default)]
pub struct PageTable {
    pages: BTreeMap<u64, PageEntry>,
    aliases: BTreeMap<u64, BTreeSet<u64>>,
}

impl PageTable {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn page_index(addr: u64) -> u64 {
        addr / PAGE_SIZE
    }

    /// Number of tracked 64 KiB pages.
    pub fn len(&self) -> usize {
        self.pages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// Look up a page by virtual byte address.
    pub fn get_addr(&self, addr: u64) -> Option<&PageEntry> {
        self.pages.get(&Self::page_index(addr))
    }

    /// Register a range `[base, base + size)` as `DemandZero`.
    pub fn register_range(&mut self, base: u64, size: u64, is_section_view: bool) {
        for idx in Self::range_pages(base, size) {
            let entry = self.pages.entry(idx).or_default();
            entry.is_section_view = is_section_view;
        }
    }

    /// Remove a range `[base, base + size)` when unmapped/freed.
    pub fn unregister_range(&mut self, base: u64, size: u64) {
        for idx in Self::range_pages(base, size) {
            if let Some(entry) = self.pages.remove(&idx)
                && let Some(group) = entry.alias_group
                && let Some(members) = self.aliases.get_mut(&group)
            {
                members.remove(&idx);
                if members.is_empty() {
                    self.aliases.remove(&group);
                }
            }
        }
    }

    /// Link a page at `addr` into `alias_group`, synchronizing its state and generation
    /// with existing members of that alias group.
    pub fn map_alias(&mut self, addr: u64, alias_group: u64, is_section_view: bool) {
        let idx = Self::page_index(addr);
        // Adopt the highest generation / authoritative state from any existing member.
        let inherited = self.aliases.get(&alias_group).and_then(|members| {
            members
                .iter()
                .filter_map(|m| self.pages.get(m))
                .max_by_key(|e| e.generation)
                .copied()
        });
        let entry = self.pages.entry(idx).or_default();
        if let Some(src) = inherited {
            entry.state = src.state;
            entry.generation = src.generation;
            entry.last_cpu_write_frame = src.last_cpu_write_frame;
        }
        entry.alias_group = Some(alias_group);
        entry.is_section_view = is_section_view;
        self.aliases.entry(alias_group).or_default().insert(idx);
    }

    /// Record a CPU write to `[base, base + size)` on `frame`.
    /// Propagates `CpuAuthoritative` and incremented generation to all alias views.
    pub fn on_cpu_write(&mut self, base: u64, size: u64, frame: u64) {
        let mut visited_groups = BTreeSet::new();
        for idx in Self::range_pages(base, size) {
            let (new_gen, group) = {
                let entry = self.pages.entry(idx).or_default();
                entry.generation = entry.generation.saturating_add(1);
                entry.state = PageState::CpuAuthoritative;
                entry.last_cpu_write_frame = frame;
                (entry.generation, entry.alias_group)
            };
            if let Some(g) = group
                && visited_groups.insert(g)
                && let Some(members) = self.aliases.get(&g).cloned()
            {
                for m in members {
                    if let Some(e) = self.pages.get_mut(&m) {
                        e.generation = new_gen;
                        e.state = PageState::CpuAuthoritative;
                        e.last_cpu_write_frame = frame;
                    }
                }
            }
        }
    }

    /// Record that CPU bytes were uploaded/refreshed to GPU for `[base, base + size)`.
    /// Only transitions `CpuAuthoritative` or `DemandZero` pages to `Synchronized`.
    pub fn on_gpu_upload(&mut self, base: u64, size: u64) {
        for idx in Self::range_pages(base, size) {
            let group = {
                let entry = self.pages.entry(idx).or_default();
                if matches!(entry.state, PageState::CpuAuthoritative | PageState::DemandZero) {
                    entry.state = PageState::Synchronized;
                }
                (entry.state, entry.alias_group)
            };
            if let (PageState::Synchronized, Some(g)) = group
                && let Some(members) = self.aliases.get(&g).cloned()
            {
                for m in members {
                    if let Some(e) = self.pages.get_mut(&m)
                        && matches!(e.state, PageState::CpuAuthoritative | PageState::DemandZero)
                    {
                        e.state = PageState::Synchronized;
                    }
                }
            }
        }
    }

    /// Record a submitted GPU write to `[base, base + size)` completing at `fence_value`.
    pub fn on_gpu_write_pending(&mut self, base: u64, size: u64, fence_value: u64) {
        for idx in Self::range_pages(base, size) {
            let (new_gen, group) = {
                let entry = self.pages.entry(idx).or_default();
                entry.generation = entry.generation.saturating_add(1);
                entry.state = PageState::Pending(fence_value);
                (entry.generation, entry.alias_group)
            };
            if let Some(g) = group
                && let Some(members) = self.aliases.get(&g).cloned()
            {
                for m in members {
                    if let Some(e) = self.pages.get_mut(&m) {
                        e.generation = new_gen;
                        e.state = PageState::Pending(fence_value);
                    }
                }
            }
        }
    }

    /// Complete all `Pending(f)` pages with `f <= completed_fence`, promoting them to
    /// `GpuAuthoritative` (or `Synchronized` if `landed_to_cpu` is true).
    pub fn on_fence_complete(&mut self, completed_fence: u64, landed_to_cpu: bool) {
        let next = if landed_to_cpu {
            PageState::Synchronized
        } else {
            PageState::GpuAuthoritative
        };
        for entry in self.pages.values_mut() {
            if let PageState::Pending(f) = entry.state
                && f <= completed_fence
            {
                entry.state = next;
            }
        }
    }

    /// Acquire a lease on `[base, base + size)`, preventing reclamation until released.
    pub fn acquire_lease(&mut self, base: u64, size: u64) {
        for idx in Self::range_pages(base, size) {
            let entry = self.pages.entry(idx).or_default();
            entry.leases = entry.leases.saturating_add(1);
        }
    }

    /// Release a lease on `[base, base + size)`.
    pub fn release_lease(&mut self, base: u64, size: u64) {
        for idx in Self::range_pages(base, size) {
            if let Some(entry) = self.pages.get_mut(&idx) {
                entry.leases = entry.leases.saturating_sub(1);
            }
        }
    }

    /// Check whether the CPU backing of `addr` may be safely reclaimed on `current_frame`
    /// with a `cooldown_frames` write-cooldown window.
    pub fn can_reclaim_cpu_backing(
        &self,
        addr: u64,
        current_frame: u64,
        cooldown_frames: u64,
    ) -> Result<(), ReclaimRejection> {
        let idx = Self::page_index(addr);
        let Some(entry) = self.pages.get(&idx) else {
            return Err(ReclaimRejection::NothingToReclaim);
        };
        if entry.leases > 0 {
            return Err(ReclaimRejection::Leased);
        }
        if entry.is_section_view {
            return Err(ReclaimRejection::SectionView);
        }
        if current_frame.saturating_sub(entry.last_cpu_write_frame) < cooldown_frames
            && entry.last_cpu_write_frame > 0
        {
            return Err(ReclaimRejection::WithinCooldown);
        }
        match entry.state {
            PageState::DemandZero | PageState::Compressed => return Err(ReclaimRejection::NothingToReclaim),
            PageState::CpuAuthoritative => return Err(ReclaimRejection::SoleCpuCopy),
            PageState::GpuAuthoritative => return Err(ReclaimRejection::SoleGpuCopy),
            PageState::Pending(_) => return Err(ReclaimRejection::PendingGpuWork),
            PageState::Synchronized | PageState::FileBacked => {}
        }
        if let Some(g) = entry.alias_group
            && let Some(members) = self.aliases.get(&g)
        {
            for m in members {
                if let Some(other) = self.pages.get(m)
                    && (other.leases > 0
                        || matches!(
                            other.state,
                            PageState::CpuAuthoritative | PageState::Pending(_)
                        ))
                {
                    return Err(ReclaimRejection::AliasConflict);
                }
            }
        }
        Ok(())
    }

    /// Verify the core alias consistency invariant: every member of every alias
    /// group has the exact same `(state, generation)`.
    pub fn verify_invariants(&self) -> Result<(), String> {
        for (&group, members) in &self.aliases {
            let mut expected: Option<(PageState, u64)> = None;
            for &idx in members {
                let Some(entry) = self.pages.get(&idx) else {
                    return Err(format!("alias group {group} references missing page {idx}"));
                };
                match expected {
                    None => expected = Some((entry.state, entry.generation)),
                    Some(exp) if exp != (entry.state, entry.generation) => {
                        return Err(format!(
                            "alias group {group} diverged at page {idx}: expected {exp:?}, got {:?}",
                            (entry.state, entry.generation)
                        ));
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn range_pages(base: u64, size: u64) -> impl Iterator<Item = u64> {
        let start = base / PAGE_SIZE;
        let end = if size == 0 {
            start
        } else {
            base.saturating_add(size - 1) / PAGE_SIZE + 1
        };
        start..end
    }

    /// Record a CPU write at 64 KiB page index `idx` with an explicit monotonic
    /// journal asking/generation stamp (for Phase 3 shadow-mode parity with `watch.rs`).
    pub fn on_cpu_write_page(&mut self, idx: u64, asking: u64, frame: u64) {
        let entry = self.pages.entry(idx).or_default();
        entry.generation = entry.generation.max(asking);
        entry.state = PageState::CpuAuthoritative;
        entry.last_cpu_write_frame = frame;
    }

    /// Whether any page in `[first_page, last_page)` has a write generation > `since`.
    pub fn any_written_since(&self, first_page: u64, last_page: u64, since: u64) -> bool {
        self.pages
            .range(first_page..last_page)
            .any(|(_, e)| e.generation > since)
    }
}

/// Phase 3 mode selected by `VICTORY_PAGE_STATE` (`0` = off [default], `shadow`, `1` = active).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PageStateMode {
    #[default]
    Off,
    Shadow,
    Active,
}

impl PageStateMode {
    pub fn from_env() -> Self {
        static MODE: OnceLock<PageStateMode> = OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_STATE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "1" | "on" | "active" => Self::Active,
            "shadow" | "check" => Self::Shadow,
            _ => Self::Off,
        })
    }

    #[inline]
    pub fn is_enabled(self) -> bool {
        self != Self::Off
    }
}

/// Lock-free counters for Phase 3 shadow-mode verification and active fast-path skips.
#[derive(Debug, Default)]
pub struct PageStateStats {
    pub events: AtomicU64,
    pub checks: AtomicU64,
    pub matches: AtomicU64,
    pub mismatches: AtomicU64,
    pub fast_skips: AtomicU64,
}

impl PageStateStats {
    pub fn snapshot(&self) -> (u64, u64, u64, u64, u64) {
        (
            self.events.load(Ordering::Relaxed),
            self.checks.load(Ordering::Relaxed),
            self.matches.load(Ordering::Relaxed),
            self.mismatches.load(Ordering::Relaxed),
            self.fast_skips.load(Ordering::Relaxed),
        )
    }
}

const SHARDS: usize = 64;

/// Thread-safe, 64-way sharded [`PageTable`] designed for concurrent recording
/// and submission threads in `victory-gpu`.
pub struct ShardedPageTable {
    shards: [RwLock<PageTable>; SHARDS],
    pub stats: PageStateStats,
}

impl ShardedPageTable {
    pub fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| RwLock::new(PageTable::new())),
            stats: PageStateStats::default(),
        }
    }

    #[inline]
    fn shard_of(page_idx: u64) -> usize {
        (page_idx as usize) & (SHARDS - 1)
    }

    pub fn register_range(&self, base: u64, size: u64, is_section_view: bool) {
        if size == 0 {
            return;
        }
        let start = base / PAGE_SIZE;
        let end = base.saturating_add(size - 1) / PAGE_SIZE + 1;
        // Group pages by shard so each shard lock is taken at most once.
        for s in 0..SHARDS {
            let first = Self::first_in_shard(start, s);
            if first >= end {
                continue;
            }
            let mut tbl = self.shards[s].write().unwrap_or_else(|e| e.into_inner());
            let mut idx = first;
            while idx < end {
                let entry = tbl.pages.entry(idx).or_default();
                entry.is_section_view = is_section_view;
                idx += SHARDS as u64;
            }
        }
        self.stats.events.fetch_add(1, Ordering::Relaxed);
    }

    pub fn unregister_range(&self, base: u64, size: u64) {
        if size == 0 {
            return;
        }
        let start = base / PAGE_SIZE;
        let end = base.saturating_add(size - 1) / PAGE_SIZE + 1;
        for s in 0..SHARDS {
            let first = Self::first_in_shard(start, s);
            if first >= end {
                continue;
            }
            let mut tbl = self.shards[s].write().unwrap_or_else(|e| e.into_inner());
            let mut idx = first;
            while idx < end {
                tbl.pages.remove(&idx);
                idx += SHARDS as u64;
            }
        }
        self.stats.events.fetch_add(1, Ordering::Relaxed);
    }

    pub fn on_cpu_write_page(&self, page_idx: u64, asking: u64, frame: u64) {
        let mut tbl = self.shards[Self::shard_of(page_idx)]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        tbl.on_cpu_write_page(page_idx, asking, frame);
        self.stats.events.fetch_add(1, Ordering::Relaxed);
    }

    pub fn on_gpu_upload(&self, base: u64, size: u64) {
        if size == 0 {
            return;
        }
        let start = base / PAGE_SIZE;
        let end = base.saturating_add(size - 1) / PAGE_SIZE + 1;
        for s in 0..SHARDS {
            let first = Self::first_in_shard(start, s);
            if first >= end {
                continue;
            }
            let mut tbl = self.shards[s].write().unwrap_or_else(|e| e.into_inner());
            let mut idx = first;
            while idx < end {
                let entry = tbl.pages.entry(idx).or_default();
                if matches!(entry.state, PageState::CpuAuthoritative | PageState::DemandZero) {
                    entry.state = PageState::Synchronized;
                }
                idx += SHARDS as u64;
            }
        }
        self.stats.events.fetch_add(1, Ordering::Relaxed);
    }

    /// Check whether any page in `[first_page, last_page)` was written after `since`.
    pub fn any_written_since(&self, first_page: u64, last_page: u64, since: u64) -> bool {
        if first_page >= last_page {
            return false;
        }
        let span = last_page - first_page;
        if span <= SHARDS as u64 {
            for idx in first_page..last_page {
                let tbl = self.shards[Self::shard_of(idx)]
                    .read()
                    .unwrap_or_else(|e| e.into_inner());
                if tbl.pages.get(&idx).is_some_and(|e| e.generation > since) {
                    return true;
                }
            }
            return false;
        }
        for s in 0..SHARDS {
            let tbl = self.shards[s].read().unwrap_or_else(|e| e.into_inner());
            if tbl.any_written_since(first_page, last_page, since) {
                return true;
            }
        }
        false
    }

    /// Shadow-mode cross-check: compare `ShardedPageTable`'s dirty decision against
    /// `watch.rs`'s `Journal` decision and record match/mismatch counts.
    pub fn shadow_check(&self, first_page: u64, last_page: u64, since: u64, journal_dirty: bool) {
        let model_dirty = self.any_written_since(first_page, last_page, since);
        self.stats.checks.fetch_add(1, Ordering::Relaxed);
        if model_dirty == journal_dirty {
            self.stats.matches.fetch_add(1, Ordering::Relaxed);
        } else {
            self.stats.mismatches.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    fn first_in_shard(start: u64, shard: usize) -> u64 {
        let rem = (start as usize) & (SHARDS - 1);
        let delta = (shard + SHARDS - rem) & (SHARDS - 1);
        start + delta as u64
    }
}

impl Default for ShardedPageTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Global sharded page-state table shared across `victory-gpu` (`watch.rs`, `shadow.rs`).
pub fn global_page_table() -> &'static ShardedPageTable {
    static TABLE: OnceLock<ShardedPageTable> = OnceLock::new();
    TABLE.get_or_init(ShardedPageTable::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_views_share_authoritative_generation_and_state() {
        let mut table = PageTable::new();
        let a = 0x1000_0000;
        let b = 0x2000_0000;
        table.map_alias(a, 7, true);
        table.map_alias(b, 7, true);

        table.on_cpu_write(a, 4096, 10);
        assert_eq!(table.get_addr(a).unwrap().state, PageState::CpuAuthoritative);
        assert_eq!(table.get_addr(b).unwrap().state, PageState::CpuAuthoritative);
        assert_eq!(table.get_addr(a).unwrap().generation, table.get_addr(b).unwrap().generation);

        table.on_gpu_upload(a, PAGE_SIZE);
        assert_eq!(table.get_addr(b).unwrap().state, PageState::Synchronized);

        table.on_gpu_write_pending(b, 128, 42);
        assert_eq!(table.get_addr(a).unwrap().state, PageState::Pending(42));
        table.on_fence_complete(42, false);
        assert_eq!(table.get_addr(a).unwrap().state, PageState::GpuAuthoritative);
        assert_eq!(table.get_addr(b).unwrap().state, PageState::GpuAuthoritative);
        table.verify_invariants().unwrap();
    }

    #[test]
    fn unsafe_reclamation_is_always_rejected() {
        let mut table = PageTable::new();
        let addr = 0x4000_0000;
        table.register_range(addr, PAGE_SIZE, false);
        // DemandZero -> nothing to reclaim.
        assert_eq!(
            table.can_reclaim_cpu_backing(addr, 100, 10),
            Err(ReclaimRejection::NothingToReclaim)
        );
        // Sole CPU copy -> rejected.
        table.on_cpu_write(addr, 64, 1);
        assert_eq!(
            table.can_reclaim_cpu_backing(addr, 100, 10),
            Err(ReclaimRejection::SoleCpuCopy)
        );
        // Synchronized, but within cooldown -> rejected.
        table.on_gpu_upload(addr, PAGE_SIZE);
        assert_eq!(
            table.can_reclaim_cpu_backing(addr, 5, 10),
            Err(ReclaimRejection::WithinCooldown)
        );
        // Synchronized, past cooldown -> allowed.
        assert_eq!(table.can_reclaim_cpu_backing(addr, 100, 10), Ok(()));
        // Leased -> rejected.
        table.acquire_lease(addr, PAGE_SIZE);
        assert_eq!(
            table.can_reclaim_cpu_backing(addr, 100, 10),
            Err(ReclaimRejection::Leased)
        );
        table.release_lease(addr, PAGE_SIZE);
        // Pending GPU work -> rejected.
        table.on_gpu_write_pending(addr, PAGE_SIZE, 99);
        assert_eq!(
            table.can_reclaim_cpu_backing(addr, 100, 10),
            Err(ReclaimRejection::PendingGpuWork)
        );
        // Sole GPU copy -> rejected (deferred).
        table.on_fence_complete(99, false);
        assert_eq!(
            table.can_reclaim_cpu_backing(addr, 100, 10),
            Err(ReclaimRejection::SoleGpuCopy)
        );
    }

    #[test]
    fn randomized_operations_preserve_invariants() {
        let mut table = PageTable::new();
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let next = |s: &mut u64| -> u64 {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            *s
        };
        let bases = [0x1000_0000u64, 0x2000_0000, 0x3000_0000, 0x4000_0000];
        table.map_alias(bases[0], 1, false);
        table.map_alias(bases[1], 1, false);
        table.register_range(bases[2], PAGE_SIZE * 2, false);
        table.register_range(bases[3], PAGE_SIZE, true);

        let mut fence = 1u64;
        for step in 1..=500u64 {
            let op = next(&mut rng) % 6;
            let base = bases[(next(&mut rng) as usize) % bases.len()];
            match op {
                0 => table.on_cpu_write(base, 4096, step),
                1 => table.on_gpu_upload(base, PAGE_SIZE),
                2 => {
                    fence += 1;
                    table.on_gpu_write_pending(base, PAGE_SIZE, fence);
                }
                3 => table.on_fence_complete(fence, next(&mut rng) & 1 == 0),
                4 => table.acquire_lease(base, PAGE_SIZE),
                _ => table.release_lease(base, PAGE_SIZE),
            }
            table.verify_invariants().unwrap();
            // Section view must never be individually reclaimable.
            assert!(table.can_reclaim_cpu_backing(bases[3], step + 1000, 0).is_err());
        }
    }

    #[test]
    fn sharded_page_table_shadow_check_matches_multithreaded_writes() {
        let table = std::sync::Arc::new(ShardedPageTable::new());
        table.register_range(0x1000_0000, PAGE_SIZE * 128, false);
        let handles: Vec<_> = (0..4)
            .map(|t| {
                let tbl = table.clone();
                std::thread::spawn(move || {
                    for i in 0..32u64 {
                        let page = (0x1000_0000 / PAGE_SIZE) + t * 32 + i;
                        tbl.on_cpu_write_page(page, 100 + i, 1);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let first = 0x1000_0000 / PAGE_SIZE;
        table.shadow_check(first, first + 128, 50, true);
        table.shadow_check(first, first + 128, 200, false);
        let (_, checks, matches, mismatches, _) = table.stats.snapshot();
        assert_eq!((checks, matches, mismatches), (2, 2, 0));
    }
}
