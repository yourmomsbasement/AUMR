//! Phase 1 Memory Ledger: accounts for every title and layer allocation,
//! keeping **reserved**, **committed**, and **resident** bytes strictly separate.
//!
//! Pure Rust (`#![forbid(unsafe_code)]`). Supports low-overhead live queries for
//! the F3 MEM panel, timeline snapshots, and JSON trace export/import for
//! `victory memreport <trace.json>`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};
use std::time::Instant;

/// High-level owner of an allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Owner {
    #[serde(rename = "title")]
    Title,
    #[serde(rename = "layer")]
    Layer,
}

impl Owner {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Title => "title",
            Self::Layer => "layer",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "title" => Some(Self::Title),
            "layer" => Some(Self::Layer),
            _ => None,
        }
    }
}

/// Named allocation category tracked by the ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Category {
    #[serde(rename = "title_valloc")]
    TitleVirtualAlloc,
    #[serde(rename = "title_heap")]
    TitleHeap,
    #[serde(rename = "title_section")]
    TitlePhysicalSection,
    #[serde(rename = "title_view")]
    TitlePhysicalView,
    #[serde(rename = "cmd_allocators")]
    CommandListAllocators,
    #[serde(rename = "upload_heaps")]
    UploadHeaps,
    #[serde(rename = "shadow_copies")]
    ShadowCopies,
    #[serde(rename = "gpu_arenas")]
    GpuArenas,
    #[serde(rename = "descriptor_heaps")]
    DescriptorHeaps,
    #[serde(rename = "texture_staging")]
    TextureStaging,
    #[serde(rename = "texture_cache")]
    TextureCache,
    #[serde(rename = "pipeline_cache")]
    PipelineCache,
    #[serde(rename = "spare_scratch")]
    SpareScratch,
    #[serde(rename = "other")]
    Other,
}

impl Category {
    pub const ALL: [Category; 14] = [
        Self::TitleVirtualAlloc,
        Self::TitleHeap,
        Self::TitlePhysicalSection,
        Self::TitlePhysicalView,
        Self::CommandListAllocators,
        Self::UploadHeaps,
        Self::ShadowCopies,
        Self::GpuArenas,
        Self::DescriptorHeaps,
        Self::TextureStaging,
        Self::TextureCache,
        Self::PipelineCache,
        Self::SpareScratch,
        Self::Other,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::TitleVirtualAlloc => "title_valloc",
            Self::TitleHeap => "title_heap",
            Self::TitlePhysicalSection => "title_section",
            Self::TitlePhysicalView => "title_view",
            Self::CommandListAllocators => "cmd_allocators",
            Self::UploadHeaps => "upload_heaps",
            Self::ShadowCopies => "shadow_copies",
            Self::GpuArenas => "gpu_arenas",
            Self::DescriptorHeaps => "descriptor_heaps",
            Self::TextureStaging => "texture_staging",
            Self::TextureCache => "texture_cache",
            Self::PipelineCache => "pipeline_cache",
            Self::SpareScratch => "spare_scratch",
            Self::Other => "other",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::TitleVirtualAlloc => "TITLE VALLOC",
            Self::TitleHeap => "TITLE HEAP",
            Self::TitlePhysicalSection => "TITLE SECT",
            Self::TitlePhysicalView => "TITLE VIEWS",
            Self::CommandListAllocators => "CMD ALLOC",
            Self::UploadHeaps => "UPLOADS",
            Self::ShadowCopies => "SHADOWS",
            Self::GpuArenas => "GPU ARENAS",
            Self::DescriptorHeaps => "DESCRIPTORS",
            Self::TextureStaging => "TEX STAGING",
            Self::TextureCache => "TEX CACHE",
            Self::PipelineCache => "PIPELINES",
            Self::SpareScratch => "SCRATCH",
            Self::Other => "OTHER",
        }
    }

    pub fn owner(self) -> Owner {
        match self {
            Self::TitleVirtualAlloc
            | Self::TitleHeap
            | Self::TitlePhysicalSection
            | Self::TitlePhysicalView => Owner::Title,
            _ => Owner::Layer,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.as_str() == s)
    }
}

/// One live (or recently freed) allocation tracked in the ledger.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocationRecord {
    pub base: u64,
    pub category: Category,
    pub owner: Owner,
    #[serde(default)]
    pub gpu_optimal: bool,
    pub reserved: u64,
    pub committed: u64,
    pub resident: u64,
    pub peak_committed: u64,
    /// Caller site (`module+0xRVA` or hex address).
    pub caller: String,
    /// Optional alias group ID (e.g. physical section ID for mapped views).
    pub alias_group: Option<u64>,
    /// Elapsed milliseconds since ledger creation when allocated.
    pub created_ms: u64,
    /// Elapsed milliseconds when freed, if no longer live.
    pub freed_ms: Option<u64>,
}

/// Aggregate bytes for a single [`Category`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CategorySummary {
    pub category: Option<Category>,
    pub count: u64,
    pub reserved: u64,
    pub committed: u64,
    pub resident: u64,
}

/// Point-in-time snapshot of the ledger plus OS process counters.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct LedgerSnapshot {
    pub elapsed_ms: u64,
    pub frame: u64,
    #[serde(rename = "private_bytes", alias = "process_private_bytes")]
    pub process_private_bytes: u64,
    #[serde(rename = "working_set_bytes", alias = "process_working_set_bytes")]
    pub process_working_set_bytes: u64,
    #[serde(
        rename = "peak_working_set_bytes",
        alias = "process_peak_working_set_bytes"
    )]
    pub process_peak_working_set_bytes: u64,
    pub vram_used_bytes: u64,
    pub vram_budget_bytes: u64,
    pub categories: BTreeMap<Category, CategorySummary>,
    pub unattributed_private_bytes: u64,
    pub accounted_pct: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RestoreSummary {
    pub reclaimed_zero_pages: u64,
    pub reclaimed_lz4_pages: u64,
    pub restored_pages: u64,
    pub live_bytes_saved: u64,
    pub live_pages: u64,
    pub slab_allocated_bytes: u64,
    pub slab_exhausted: u64,
    pub table_full: u64,
}
impl RestoreSummary {
    fn capture() -> Self {
        let Some(t) = crate::restore::existing_restore_table() else {
            return Self::default();
        };
        let (zero, lz4, restored, saved) = t.stats.snapshot();
        Self {
            reclaimed_zero_pages: zero,
            reclaimed_lz4_pages: lz4,
            restored_pages: restored,
            live_bytes_saved: saved,
            live_pages: t.live_pages() as u64,
            slab_allocated_bytes: t.slab_allocated_bytes(),
            slab_exhausted: t.stats.slab_exhausted.load(Ordering::Relaxed),
            table_full: t.stats.table_full.load(Ordering::Relaxed),
        }
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PageStateSummary {
    pub events: u64,
    pub checks: u64,
    pub matches: u64,
    pub mismatches: u64,
    pub fast_skips: u64,
}
impl PageStateSummary {
    fn capture() -> Self {
        let (events, checks, matches, mismatches, fast_skips) =
            crate::global_page_table().stats.snapshot();
        Self {
            events,
            checks,
            matches,
            mismatches,
            fast_skips,
        }
    }
}

/// Complete trace exported to JSON and consumed by `victory memreport`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryTrace {
    #[serde(default = "trace_version")]
    pub version: u32,
    pub relay: Vec<crate::dmc::ReasonSnapshot>,
    pub relay_overflow: crate::dmc::BackingAudit,
    pub top_backings: Vec<(crate::dmc::BackingKey, crate::dmc::BackingAudit)>,
    pub restore: RestoreSummary,
    pub page_state: PageStateSummary,
    pub snapshots: Vec<LedgerSnapshot>,
    pub top_allocations: Vec<AllocationRecord>,
    pub alias_groups: BTreeMap<u64, Vec<u64>>,
}

fn trace_version() -> u32 {
    1
}

struct LedgerInner {
    started: Instant,
    live: BTreeMap<u64, AllocationRecord>,
    /// Layer-level aggregate gauges fed directly from `victory-gpu` live counters
    /// (for subsystems whose individual OS allocations are pooled/driver-owned).
    committed_pages: BTreeMap<u64, Vec<u64>>,
    /// Historical snapshots for timeline reporting.
    snapshots: Vec<LedgerSnapshot>,
    /// Peak-committed archive of freed large allocations (>= 1 MiB) for post-mortem reports.
    freed_notable: Vec<AllocationRecord>,
}

impl LedgerInner {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            live: BTreeMap::new(),
            committed_pages: BTreeMap::new(),
            snapshots: Vec::new(),
            freed_notable: Vec::new(),
        }
    }

    fn elapsed_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }
}

/// Thread-safe memory ledger tracking title + layer allocations.
#[derive(Default)]
#[repr(align(64))]
struct Counters {
    count: AtomicU64,
    reserved: AtomicU64,
    committed: AtomicU64,
    resident: AtomicU64,
}
impl Counters {
    fn add(&self, r: &AllocationRecord) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.reserved.fetch_add(r.reserved, Ordering::Relaxed);
        self.committed.fetch_add(r.committed, Ordering::Relaxed);
        self.resident.fetch_add(r.resident, Ordering::Relaxed);
    }
    fn remove(&self, r: &AllocationRecord) {
        self.count.fetch_sub(1, Ordering::Relaxed);
        self.reserved.fetch_sub(r.reserved, Ordering::Relaxed);
        self.committed.fetch_sub(r.committed, Ordering::Relaxed);
        self.resident.fetch_sub(r.resident, Ordering::Relaxed);
    }
    fn snapshot(&self, category: Category) -> CategorySummary {
        CategorySummary {
            category: Some(category),
            count: self.count.load(Ordering::Relaxed),
            reserved: self.reserved.load(Ordering::Relaxed),
            committed: self.committed.load(Ordering::Relaxed),
            resident: self.resident.load(Ordering::Relaxed),
        }
    }
}

pub struct Ledger {
    inner: RwLock<LedgerInner>,
    totals: [Counters; 14],
    gauges: [Counters; 14],
    gpu_optimal_committed: AtomicU64,
}

impl Ledger {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(LedgerInner::new()),
            totals: std::array::from_fn(|_| Counters::default()),
            gauges: std::array::from_fn(|_| Counters::default()),
            gpu_optimal_committed: AtomicU64::new(0),
        }
    }

    /// Record a new reservation/allocation at `base`.
    pub fn record_alloc(
        &self,
        base: u64,
        category: Category,
        reserved: u64,
        committed: u64,
        caller: impl Into<String>,
        alias_group: Option<u64>,
    ) {
        if base == 0 {
            return;
        }
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let now = inner.elapsed_ms();
        let reserved = if category == Category::TitleVirtualAlloc {
            reserved.saturating_add(4095) & !4095
        } else {
            reserved
        };
        let committed = if category == Category::TitleVirtualAlloc {
            committed.saturating_add(4095) & !4095
        } else {
            committed
        }
        .min(reserved);
        let rec = AllocationRecord {
            base,
            category,
            owner: category.owner(),
            gpu_optimal: false,
            reserved,
            committed,
            resident: 0,
            peak_committed: committed,
            caller: caller.into(),
            alias_group,
            created_ms: now,
            freed_ms: None,
        };
        if let Some(old) = inner.live.remove(&base) {
            self.totals[old.category as usize].remove(&old);
            if old.gpu_optimal {
                self.gpu_optimal_committed
                    .fetch_sub(old.committed, Ordering::Relaxed);
            }
        }
        inner.committed_pages.remove(&base);
        if category == Category::TitleVirtualAlloc {
            let pages = reserved.div_ceil(4096) as usize;
            let mut bits = vec![0u64; pages.div_ceil(64)];
            for i in 0..committed.min(reserved).div_ceil(4096) as usize {
                bits[i / 64] |= 1 << (i % 64);
            }
            inner.committed_pages.insert(base, bits);
        }
        self.totals[category as usize].add(&rec);
        inner.live.insert(base, rec);
    }

    pub fn reservation_len(&self, base: u64) -> Option<u64> {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .live
            .get(&base)
            .map(|r| r.reserved)
    }

    /// Exact idempotent accounting of Windows 4 KiB commit pages, including
    /// commits starting inside a larger reservation.
    pub fn commit_subrange(&self, addr: u64, len: u64) {
        self.set_commit(addr, len, true);
    }
    pub fn decommit_subrange(&self, addr: u64, len: u64) {
        self.set_commit(addr, len, false);
    }
    fn set_commit(&self, addr: u64, len: u64, committed: bool) {
        if len == 0 {
            return;
        }
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let Some((&base, r)) = inner.live.range(..=addr).next_back() else {
            return;
        };
        let end = addr
            .saturating_add(len)
            .min(base.saturating_add(r.reserved));
        if addr >= end || r.category != Category::TitleVirtualAlloc {
            return;
        }
        let category = r.category;
        let Some(bits) = inner.committed_pages.get_mut(&base) else {
            return;
        };
        let mut delta = 0;
        for page in (addr - base) / 4096..(end - base).div_ceil(4096) {
            let word = &mut bits[page as usize / 64];
            let mask = 1 << (page % 64);
            if (*word & mask != 0) != committed {
                if committed {
                    *word |= mask;
                } else {
                    *word &= !mask;
                }
                delta += 4096;
            }
        }
        let r = inner
            .live
            .get_mut(&base)
            .expect("reservation held under write lock");
        let counter = &self.totals[category as usize];
        if committed {
            r.committed += delta;
            counter.committed.fetch_add(delta, Ordering::Relaxed);
            if r.gpu_optimal {
                self.gpu_optimal_committed
                    .fetch_add(delta, Ordering::Relaxed);
            }
            r.peak_committed = r.peak_committed.max(r.committed);
        } else {
            r.committed = r.committed.saturating_sub(delta);
            counter.committed.fetch_sub(delta, Ordering::Relaxed);
            if r.gpu_optimal {
                self.gpu_optimal_committed
                    .fetch_sub(delta, Ordering::Relaxed);
            }
            let resident_lost = r.resident.saturating_sub(r.committed);
            r.resident -= resident_lost;
            counter.resident.fetch_sub(resident_lost, Ordering::Relaxed);
        }
    }

    /// Already-deduplicated physical section commit deltas. Virtual allocations
    /// must use commit_subrange/decommit_subrange instead.
    pub fn update_commit(&self, base: u64, delta_committed: i64) {
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = inner.live.get_mut(&base) {
            let before = r.committed;
            r.committed = r
                .committed
                .saturating_add_signed(delta_committed)
                .min(r.reserved);
            r.peak_committed = r.peak_committed.max(r.committed);
            let counter = &self.totals[r.category as usize].committed;
            if r.committed >= before {
                counter.fetch_add(r.committed - before, Ordering::Relaxed);
            } else {
                counter.fetch_sub(before - r.committed, Ordering::Relaxed);
            }
            if r.gpu_optimal {
                if r.committed >= before {
                    self.gpu_optimal_committed
                        .fetch_add(r.committed - before, Ordering::Relaxed);
                } else {
                    self.gpu_optimal_committed
                        .fetch_sub(before - r.committed, Ordering::Relaxed);
                }
            }
        }
    }

    /// Small heap allocations are counted without the reservation lock or a
    /// per-allocation map: the allocator already carries their size in a header.
    pub fn heap_alloc(&self, bytes: u64) {
        let c = &self.totals[Category::TitleHeap as usize];
        c.count.fetch_add(1, Ordering::Relaxed);
        c.reserved.fetch_add(bytes, Ordering::Relaxed);
        c.committed.fetch_add(bytes, Ordering::Relaxed);
    }
    pub fn heap_free(&self, bytes: u64) {
        let c = &self.totals[Category::TitleHeap as usize];
        c.count.fetch_sub(1, Ordering::Relaxed);
        c.reserved.fetch_sub(bytes, Ordering::Relaxed);
        c.committed.fetch_sub(bytes, Ordering::Relaxed);
    }
    pub fn title_committed(&self) -> u64 {
        [
            Category::TitleVirtualAlloc,
            Category::TitleHeap,
            Category::TitlePhysicalSection,
        ]
        .into_iter()
        .map(|c| self.totals[c as usize].committed.load(Ordering::Relaxed))
        .sum()
    }

    /// Bandwidth class is assigned once when a reservation or physical section
    /// is created; later subrange commit changes retain that allocation class.
    pub fn set_gpu_optimal(&self, base: u64, optimal: bool) {
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = inner.live.get_mut(&base)
            && matches!(
                r.category,
                Category::TitleVirtualAlloc | Category::TitlePhysicalSection
            )
            && r.gpu_optimal != optimal
        {
            r.gpu_optimal = optimal;
            if optimal {
                self.gpu_optimal_committed
                    .fetch_add(r.committed, Ordering::Relaxed);
            } else {
                self.gpu_optimal_committed
                    .fetch_sub(r.committed, Ordering::Relaxed);
            }
        }
    }
    pub fn title_gpu_optimal_committed(&self) -> u64 {
        self.gpu_optimal_committed.load(Ordering::Relaxed)
    }

    /// Update the sampled resident bytes for an allocation (from `QueryWorkingSetEx`).
    pub fn update_resident(&self, base: u64, resident: u64) {
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = inner.live.get_mut(&base) {
            let c = &self.totals[rec.category as usize].resident;
            if resident >= rec.resident {
                c.fetch_add(resident - rec.resident, Ordering::Relaxed);
            } else {
                c.fetch_sub(rec.resident - resident, Ordering::Relaxed);
            }
            rec.resident = resident;
        }
    }

    /// Record that an allocation at `base` was released/unmapped.
    pub fn record_free(&self, base: u64) {
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let now = inner.elapsed_ms();
        inner.committed_pages.remove(&base);
        if let Some(mut rec) = inner.live.remove(&base) {
            self.totals[rec.category as usize].remove(&rec);
            if rec.gpu_optimal {
                self.gpu_optimal_committed
                    .fetch_sub(rec.committed, Ordering::Relaxed);
            }
            rec.freed_ms = Some(now);
            if rec.peak_committed >= (1 << 20) && inner.freed_notable.len() < 4096 {
                inner.freed_notable.push(rec);
            }
        }
    }

    /// Set a layer-level aggregate gauge (for driver-owned pools such as command-list
    /// allocators, upload heaps, shadow copies, texture staging, and scratch).
    pub fn set_layer_gauge(
        &self,
        category: Category,
        reserved: u64,
        committed: u64,
        resident: u64,
    ) {
        let c = &self.gauges[category as usize];
        c.count.store(
            u64::from(reserved != 0 || committed != 0),
            Ordering::Relaxed,
        );
        c.reserved.store(reserved, Ordering::Relaxed);
        c.committed.store(committed, Ordering::Relaxed);
        c.resident.store(resident, Ordering::Relaxed);
    }

    /// Return all live `(base, reserved)` pairs suitable for background `QueryWorkingSetEx` probing.
    pub fn live_ranges_for_residency(&self) -> Vec<(u64, u64)> {
        let inner = self.inner.read().unwrap_or_else(|e| e.into_inner());
        inner
            .live
            .values()
            .filter(|r| r.committed > 0)
            .map(|r| (r.base, r.reserved.max(r.committed)))
            .collect()
    }

    /// Return live private `TitleVirtualAlloc` `(base, reserved)` ranges eligible for
    /// Phase 5 cold-page zero reclamation (excludes section views and heaps).
    pub fn private_valloc_ranges(&self) -> Vec<(u64, u64)> {
        let inner = self.inner.read().unwrap_or_else(|e| e.into_inner());
        inner
            .live
            .values()
            .filter(|r| r.category == Category::TitleVirtualAlloc && r.committed > 0)
            .map(|r| (r.base, r.reserved.max(r.committed)))
            .collect()
    }

    /// Capture a snapshot combining live allocations, layer gauges, and OS process counters.
    #[allow(clippy::too_many_arguments)]
    pub fn snapshot(
        &self,
        frame: u64,
        process_private_bytes: u64,
        process_working_set_bytes: u64,
        process_peak_working_set_bytes: u64,
        vram_used_bytes: u64,
        vram_budget_bytes: u64,
        record_in_timeline: bool,
    ) -> LedgerSnapshot {
        let mut inner = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let mut categories: BTreeMap<Category, CategorySummary> = BTreeMap::new();

        for category in Category::ALL {
            let mut row = self.totals[category as usize].snapshot(category);
            let gauge = self.gauges[category as usize].snapshot(category);
            row.reserved += gauge.reserved;
            row.committed += gauge.committed;
            row.resident += gauge.resident;
            if row.count != 0 || row.reserved != 0 || row.committed != 0 {
                categories.insert(category, row);
            }
        }

        // Physical views alias physical sections; avoid double-counting views in total private commit.
        let attributed_commit: u64 = categories
            .iter()
            .filter(|(cat, _)| **cat != Category::TitlePhysicalView)
            .map(|(_, s)| s.committed)
            .sum();

        let unattributed_private_bytes = process_private_bytes.saturating_sub(attributed_commit);
        let accounted_pct = if process_private_bytes > 0 {
            ((attributed_commit.min(process_private_bytes)) as f64 / process_private_bytes as f64)
                * 100.0
        } else {
            100.0
        };

        let snap = LedgerSnapshot {
            elapsed_ms: inner.elapsed_ms(),
            frame,
            process_private_bytes,
            process_working_set_bytes,
            process_peak_working_set_bytes,
            vram_used_bytes,
            vram_budget_bytes,
            categories,
            unattributed_private_bytes,
            accounted_pct,
        };

        if record_in_timeline && inner.snapshots.len() < 7200 {
            inner.snapshots.push(snap.clone());
        }
        snap
    }

    /// Return the top `limit` categories sorted by committed bytes descending (for F3 MEM panel).
    pub fn top_categories(&self, limit: usize) -> Vec<(Category, CategorySummary)> {
        let snap = self.snapshot(0, 0, 0, 0, 0, 0, false);
        let mut items: Vec<_> = snap.categories.into_iter().collect();
        items.sort_by_key(|a| std::cmp::Reverse(a.1.committed));
        items.truncate(limit);
        items
    }

    /// Build a [`MemoryTrace`] containing the recorded timeline, top allocations, and alias groups.
    pub fn export_trace(&self, top_n: usize) -> MemoryTrace {
        let inner = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let mut allocs: Vec<AllocationRecord> = inner
            .live
            .values()
            .cloned()
            .chain(inner.freed_notable.iter().cloned())
            .collect();
        allocs.sort_by_key(|a| std::cmp::Reverse(a.peak_committed));
        allocs.truncate(top_n);

        let mut alias_groups: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        for (&base, &(_, section, _)) in &crate::topology::global().views().views {
            alias_groups
                .entry(section as u64)
                .or_default()
                .push(base as u64);
        }
        // Keep only groups with >= 2 views (true aliases).
        alias_groups.retain(|_, v| v.len() >= 2);

        MemoryTrace {
            version: 2,
            relay: crate::dmc::global_relay_audit().snapshot_ranked(),
            relay_overflow: crate::dmc::global_relay_audit().overflow(),
            top_backings: crate::dmc::global_relay_audit().top_backings(top_n),
            restore: RestoreSummary::capture(),
            page_state: PageStateSummary::capture(),
            snapshots: inner.snapshots.clone(),
            top_allocations: allocs,
            alias_groups,
        }
    }

    /// Write the current trace as JSON to `path` (used when `VICTORY_MEMORY_TRACE` is set).
    pub fn write_trace_json(&self, path: &Path, top_n: usize) -> std::io::Result<()> {
        let trace = self.export_trace(top_n);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = std::fs::File::create(path)?;
        file.write_all(trace.to_json().as_bytes())
    }
}

impl Default for Ledger {
    fn default() -> Self {
        Self::new()
    }
}

/// Global memory ledger singleton shared by `victory-hle` and `victory-gpu`.
pub fn global() -> &'static Ledger {
    static LEDGER: OnceLock<Ledger> = OnceLock::new();
    LEDGER.get_or_init(Ledger::new)
}

impl MemoryTrace {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("memory trace has serializable fields")
    }
    pub fn from_json(input: &str) -> Result<Self, String> {
        let mut trace: Self = serde_json::from_str(input).map_err(|e| e.to_string())?;
        if !matches!(trace.version, 1..=2) {
            return Err(format!("unsupported trace version {}", trace.version));
        }
        for snapshot in &mut trace.snapshots {
            for (&category, row) in &mut snapshot.categories {
                row.category = Some(category);
            }
        }
        Ok(trace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_tracks_reserved_committed_resident_and_roundtrips_json() {
        let ledger = Ledger::new();
        ledger.record_alloc(
            0x1000_0000,
            Category::TitleVirtualAlloc,
            64 << 20,
            4 << 20,
            "game+0x1234",
            None,
        );
        ledger.commit_subrange(0x1040_0000, 8 << 20);
        ledger.update_resident(0x1000_0000, 6 << 20);
        ledger.record_alloc(
            0x2000_0000,
            Category::TitlePhysicalView,
            16 << 20,
            16 << 20,
            "game+0x5678",
            Some(42),
        );
        ledger.record_alloc(
            0x3000_0000,
            Category::TitlePhysicalView,
            16 << 20,
            16 << 20,
            "game+0x5678",
            Some(42),
        );
        ledger.set_layer_gauge(
            Category::CommandListAllocators,
            512 << 20,
            512 << 20,
            256 << 20,
        );

        let snap = ledger.snapshot(120, 600 << 20, 300 << 20, 320 << 20, 4 << 30, 8 << 30, true);
        let tv = snap.categories[&Category::TitleVirtualAlloc];
        assert_eq!(tv.reserved, 64 << 20);
        assert_eq!(tv.committed, 12 << 20);
        assert_eq!(tv.resident, 6 << 20);
        assert!(snap.accounted_pct > 85.0);

        let topology = crate::topology::global();
        for base in [0x2000_0000, 0x3000_0000] {
            topology.map(
                base,
                crate::topology::ViewMapping {
                    len: 16 << 20,
                    backing_id: 42,
                    offset: 0,
                    is_soft: false,
                },
            );
        }
        let trace = ledger.export_trace(16);
        for base in [0x2000_0000, 0x3000_0000] {
            topology.unmap(base, 16 << 20);
        }
        assert_eq!(trace.alias_groups.get(&42).map(Vec::len), Some(2));
        let json = trace.to_json();
        let parsed = MemoryTrace::from_json(&json).expect("parse trace json");
        assert_eq!(parsed.snapshots.len(), 1);
        assert_eq!(parsed.top_allocations.len(), 3);
        assert_eq!(parsed.alias_groups.get(&42).map(Vec::len), Some(2));
        assert_eq!(
            parsed.snapshots[0].categories[&Category::CommandListAllocators].committed,
            512 << 20
        );
    }
}

#[cfg(test)]
mod regression_tests {
    use super::*;
    #[test]
    fn interior_commit_is_idempotent_and_classified() {
        let l = Ledger::new();
        l.record_alloc(
            0x10000,
            Category::TitleVirtualAlloc,
            0x40000,
            0,
            "virtual",
            None,
        );
        l.set_gpu_optimal(0x10000, true);
        l.commit_subrange(0x21001, 8190);
        l.commit_subrange(0x21000, 8192);
        assert_eq!(l.title_committed(), 8192);
        assert_eq!(l.title_gpu_optimal_committed(), 8192);
        l.decommit_subrange(0x22000, 4096);
        l.decommit_subrange(0x22000, 4096);
        assert_eq!(l.title_committed(), 4096);
        l.record_alloc(0x10000, Category::TitleVirtualAlloc, 1, 1, "reused", None);
        assert_eq!(l.title_gpu_optimal_committed(), 0);
        assert_eq!(l.title_committed(), 4096);
        l.decommit_subrange(0x10000, 1);
        assert_eq!(l.title_committed(), 0);
        l.record_free(0x10000);
    }
    #[test]
    fn concurrent_recommit_and_heap_churn_have_exact_totals() {
        let l = std::sync::Arc::new(Ledger::new());
        l.record_alloc(0x10000, Category::TitleVirtualAlloc, 65536, 0, "test", None);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let l = &l;
                scope.spawn(move || {
                    for _ in 0..1000 {
                        l.commit_subrange(0x11000, 4096);
                        l.heap_alloc(37);
                        l.heap_free(37);
                    }
                });
            }
        });
        assert_eq!(l.title_committed(), 4096);
    }
    #[test]
    fn v1_minified_trace_and_escaped_caller_roundtrip() {
        let raw = r#"{"version":1,"snapshots":[{"private_bytes":8192,"categories":{"title_valloc":{"count":1,"committed":4096}}}],"top_allocations":[{"base":65536,"category":"title_valloc","owner":"title","reserved":65536,"committed":4096,"resident":0,"peak_committed":4096,"caller":"name \\ \"雪\"\nend","alias_group":null,"created_ms":0,"freed_ms":null}],"alias_groups":{"7":[65536,131072]}}"#;
        let t = MemoryTrace::from_json(raw).unwrap();
        assert_eq!(t.snapshots[0].process_private_bytes, 8192);
        assert_eq!(t.alias_groups[&7].len(), 2);
        assert_eq!(
            MemoryTrace::from_json(&t.to_json())
                .unwrap()
                .top_allocations,
            t.top_allocations
        );
        assert!(MemoryTrace::from_json("{\"version\":99}").is_err());
        assert!(MemoryTrace::from_json("{bad}").is_err());
    }
}
