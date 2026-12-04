//! Pure-Rust explicit 64 KiB page-ownership state model.
//!
//! No `unsafe` code. Models every 64 KiB page with an explicit [`PageState`],
//! monotonic generation counter, optional alias-group ID, and active lease count.
//! Enforces the core AUMR invariant: never discard the only valid copy of a page.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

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
                if matches!(
                    entry.state,
                    PageState::CpuAuthoritative | PageState::DemandZero
                ) {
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
            PageState::DemandZero | PageState::Compressed => {
                return Err(ReclaimRejection::NothingToReclaim);
            }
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
        *MODE.get_or_init(|| {
            match std::env::var("VICTORY_PAGE_STATE")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "1" | "on" | "active" => Self::Active,
                "shadow" | "check" => Self::Shadow,
                _ => Self::Off,
            }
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

const CHUNK_PAGES: usize = 4096;
const CHUNKS: usize = 4096;
const PRESENT: u64 = 1 << 63;
const SECTION: u64 = 1 << 8;
const GPU: u64 = 2;
const SYNCED: u64 = 3;

#[derive(Default)]
struct AtomicPage {
    flags: AtomicU64,
    generation: AtomicU64,
    last_write_ms: AtomicU64,
    leases: std::sync::atomic::AtomicU32,
    backing: std::sync::atomic::AtomicU32,
}
struct PageChunk {
    pages: Box<[AtomicPage]>,
    group_max: [AtomicU64; 64],
}
impl PageChunk {
    fn new() -> Self {
        Self {
            pages: (0..CHUNK_PAGES).map(|_| AtomicPage::default()).collect(),
            group_max: [const { AtomicU64::new(0) }; 64],
        }
    }
}

/// Two-level sparse directory for the console's 40-bit address space. OnceLock
/// publishes stable chunks safely, so no raw pointers escape the OS boundary.
/// Addresses above the console range are conservatively treated as dirty and
/// ineligible for reclamation (never masked into another page's metadata).
pub struct FlatPageTable {
    chunks: Box<[OnceLock<Box<PageChunk>>]>,
    backings: Box<[OnceLock<Box<PageChunk>>]>,
    backing_ids: std::sync::Mutex<BTreeMap<crate::dmc::BackingKey, u32>>,
    started: std::time::Instant,
    pub stats: PageStateStats,
}
/// Compatibility name for existing users of the old directory.
pub type ShardedPageTable = FlatPageTable;

impl FlatPageTable {
    pub fn new() -> Self {
        Self {
            chunks: (0..CHUNKS).map(|_| OnceLock::new()).collect(),
            backings: (0..CHUNKS).map(|_| OnceLock::new()).collect(),
            backing_ids: std::sync::Mutex::new(BTreeMap::new()),
            started: std::time::Instant::now(),
            stats: PageStateStats::default(),
        }
    }
    fn page(&self, index: u64, create: bool) -> Option<&AtomicPage> {
        let entry = self.chunks.get((index / CHUNK_PAGES as u64) as usize)?;
        let chunk = if create {
            entry.get_or_init(|| Box::new(PageChunk::new()))
        } else {
            entry.get()?
        };
        Some(&chunk.pages[index as usize % CHUNK_PAGES])
    }
    fn physical<'a>(&'a self, page: &'a AtomicPage) -> &'a AtomicPage {
        let id = page.backing.load(Ordering::Acquire);
        if id == 0 {
            return page;
        }
        let index = (id - 1) as usize;
        &self.backings[index / CHUNK_PAGES]
            .get()
            .expect("published backing slot")
            .pages[index % CHUNK_PAGES]
    }
    fn range(base: u64, size: u64) -> std::ops::Range<u64> {
        if size == 0 {
            return 0..0;
        }
        base / PAGE_SIZE..base.saturating_add(size - 1) / PAGE_SIZE + 1
    }
    pub fn register_range(&self, base: u64, size: u64, section: bool) {
        for index in Self::range(base, size) {
            if let Some(page) = self.page(index, true) {
                page.flags.fetch_or(
                    PRESENT | if section { SECTION } else { 0 },
                    Ordering::Release,
                );
            }
        }
        self.stats.events.fetch_add(1, Ordering::Relaxed);
    }
    pub fn unregister_range(&self, base: u64, size: u64) {
        for index in Self::range(base, size) {
            if let Some(page) = self.page(index, false) {
                page.flags.store(0, Ordering::Release);
                page.backing.store(0, Ordering::Release);
                page.generation.store(0, Ordering::Release);
                page.last_write_ms.store(0, Ordering::Relaxed);
            }
        }
    }
    pub fn map_alias(&self, base: u64, size: u64, backing_id: u64, offset: u64) {
        let mut ids = self.backing_ids.lock().unwrap_or_else(|e| e.into_inner());
        for (i, index) in Self::range(base, size).enumerate() {
            let key = crate::dmc::BackingKey {
                backing_id,
                offset: offset + i as u64 * PAGE_SIZE,
            };
            let next = ids.len() as u32 + 1;
            if next as usize > CHUNKS * CHUNK_PAGES {
                return;
            }
            let id = *ids.entry(key).or_insert(next);
            let slot = (id - 1) as usize;
            self.backings[slot / CHUNK_PAGES].get_or_init(|| Box::new(PageChunk::new()));
            if let Some(page) = self.page(index, true) {
                page.backing.store(id, Ordering::Release);
                page.flags.store(PRESENT | SECTION, Ordering::Release);
            }
        }
    }
    pub fn on_cpu_write_page(&self, index: u64, asking: u64, _frame: u64) {
        if let Some(virtual_page) = self.page(index, false) {
            let page = self.physical(virtual_page);
            page.generation.fetch_max(asking, Ordering::Release);
            page.last_write_ms
                .store(self.started.elapsed().as_millis() as u64, Ordering::Relaxed);
            page.flags
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |f| {
                    Some((f & !0xff) | PRESENT | 1)
                })
                .ok();
            if let Some(chunk) = self.chunks[index as usize / CHUNK_PAGES].get() {
                chunk.group_max[(index as usize % CHUNK_PAGES) / 64]
                    .fetch_max(asking, Ordering::Release);
            }
        }
        self.stats.events.fetch_add(1, Ordering::Relaxed);
    }
    pub fn on_gpu_upload(&self, base: u64, size: u64) {
        for index in Self::range(base, size) {
            if let Some(page) = self.page(index, false) {
                let page = self.physical(page);
                page.flags
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |f| {
                        (f & 0xff <= 1).then_some((f & !0xff) | SYNCED)
                    })
                    .ok();
            }
        }
    }
    pub fn on_gpu_authoritative(&self, base: u64, size: u64) {
        for index in Self::range(base, size) {
            if let Some(page) = self.page(index, false) {
                self.physical(page)
                    .flags
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |f| {
                        Some((f & !0xff) | GPU)
                    })
                    .ok();
            }
        }
    }
    pub fn acquire_lease(&self, base: u64, size: u64) {
        for index in Self::range(base, size) {
            if let Some(page) = self.page(index, false) {
                self.physical(page).leases.fetch_add(1, Ordering::AcqRel);
            }
        }
    }
    pub fn release_lease(&self, base: u64, size: u64) {
        for index in Self::range(base, size) {
            if let Some(page) = self.page(index, false) {
                self.physical(page)
                    .leases
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
                    .ok();
            }
        }
    }
    pub fn on_restored(&self, addr: u64) {
        if let Some(page) = self.page(addr / PAGE_SIZE, false) {
            page.last_write_ms
                .store(self.started.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
    }
    pub fn reclaim_eligible(&self, addr: u64, cooldown: std::time::Duration) -> bool {
        let Some(page) = self.page(addr / PAGE_SIZE, false) else {
            return false;
        };
        let flags = page.flags.load(Ordering::Acquire);
        let elapsed = self.started.elapsed().as_millis() as u64;
        flags & PRESENT != 0
            && flags & SECTION == 0
            && flags & 0xff != GPU
            && page.leases.load(Ordering::Acquire) == 0
            && elapsed.saturating_sub(page.last_write_ms.load(Ordering::Relaxed)) as u128
                >= cooldown.as_millis()
    }
    pub fn any_written_since(&self, first: u64, last: u64, since: u64) -> bool {
        (first..last).any(|index| {
            let Some(virtual_page) = self.page(index, false) else {
                return true;
            };
            if virtual_page.flags.load(Ordering::Acquire) & PRESENT == 0 {
                return true;
            }
            let page = self.physical(virtual_page);
            page.flags.load(Ordering::Acquire) & 0xff == GPU
                || page.generation.load(Ordering::Acquire) > since
        })
    }
    pub fn shadow_check(&self, first: u64, last: u64, since: u64, journal_dirty: bool) {
        let model_dirty = self.any_written_since(first, last, since);
        self.stats.checks.fetch_add(1, Ordering::Relaxed);
        if model_dirty == journal_dirty {
            self.stats.matches.fetch_add(1, Ordering::Relaxed);
        } else {
            self.stats.mismatches.fetch_add(1, Ordering::Relaxed);
        }
    }
}
impl Default for FlatPageTable {
    fn default() -> Self {
        Self::new()
    }
}
pub fn global_page_table() -> &'static FlatPageTable {
    static TABLE: OnceLock<FlatPageTable> = OnceLock::new();
    TABLE.get_or_init(FlatPageTable::new)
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
        assert_eq!(
            table.get_addr(a).unwrap().state,
            PageState::CpuAuthoritative
        );
        assert_eq!(
            table.get_addr(b).unwrap().state,
            PageState::CpuAuthoritative
        );
        assert_eq!(
            table.get_addr(a).unwrap().generation,
            table.get_addr(b).unwrap().generation
        );

        table.on_gpu_upload(a, PAGE_SIZE);
        assert_eq!(table.get_addr(b).unwrap().state, PageState::Synchronized);

        table.on_gpu_write_pending(b, 128, 42);
        assert_eq!(table.get_addr(a).unwrap().state, PageState::Pending(42));
        table.on_fence_complete(42, false);
        assert_eq!(
            table.get_addr(a).unwrap().state,
            PageState::GpuAuthoritative
        );
        assert_eq!(
            table.get_addr(b).unwrap().state,
            PageState::GpuAuthoritative
        );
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
            assert!(
                table
                    .can_reclaim_cpu_backing(bases[3], step + 1000, 0)
                    .is_err()
            );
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

#[cfg(test)]
mod flat_regression_tests {
    use super::*;
    #[test]
    fn physical_alias_generation_lease_and_reuse() {
        let t = FlatPageTable::new();
        t.map_alias(0x10000, PAGE_SIZE, 7, 0);
        t.map_alias(0x20000, PAGE_SIZE, 7, 0);
        t.on_cpu_write_page(1, 20, 0);
        assert!(t.any_written_since(2, 3, 19));
        assert!(!t.any_written_since(2, 3, 20));
        t.on_gpu_authoritative(0x20000, PAGE_SIZE);
        assert!(t.any_written_since(1, 2, 20));
        t.unregister_range(0x10000, PAGE_SIZE);
        t.register_range(0x10000, PAGE_SIZE, false);
        assert!(!t.any_written_since(1, 2, 20));
        t.acquire_lease(0x10000, PAGE_SIZE);
        assert!(!t.reclaim_eligible(0x10000, std::time::Duration::ZERO));
        t.release_lease(0x10000, PAGE_SIZE);
        assert!(t.reclaim_eligible(0x10000, std::time::Duration::ZERO));
        assert!(t.any_written_since(1 << 24, (1 << 24) + 1, 0));
    }
}
