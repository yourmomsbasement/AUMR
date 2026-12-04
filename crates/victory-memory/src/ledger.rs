//! Phase 1 Memory Ledger: accounts for every title and layer allocation,
//! keeping **reserved**, **committed**, and **resident** bytes strictly separate.
//!
//! Pure Rust (`#![forbid(unsafe_code)]`). Supports low-overhead live queries for
//! the F3 MEM panel, timeline snapshots, and JSON trace export/import for
//! `victory memreport <trace.json>`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// High-level owner of an allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Owner {
    Title,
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Category {
    TitleVirtualAlloc,
    TitleHeap,
    TitlePhysicalSection,
    TitlePhysicalView,
    CommandListAllocators,
    UploadHeaps,
    ShadowCopies,
    GpuArenas,
    DescriptorHeaps,
    TextureStaging,
    TextureCache,
    PipelineCache,
    SpareScratch,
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocationRecord {
    pub base: u64,
    pub category: Category,
    pub owner: Owner,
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CategorySummary {
    pub category: Option<Category>,
    pub count: u64,
    pub reserved: u64,
    pub committed: u64,
    pub resident: u64,
}

/// Point-in-time snapshot of the ledger plus OS process counters.
#[derive(Clone, Debug, Default)]
pub struct LedgerSnapshot {
    pub elapsed_ms: u64,
    pub frame: u64,
    pub process_private_bytes: u64,
    pub process_working_set_bytes: u64,
    pub process_peak_working_set_bytes: u64,
    pub vram_used_bytes: u64,
    pub vram_budget_bytes: u64,
    pub categories: BTreeMap<Category, CategorySummary>,
    pub unattributed_private_bytes: u64,
    pub accounted_pct: f64,
}

/// Complete trace exported to JSON and consumed by `victory memreport`.
#[derive(Clone, Debug, Default)]
pub struct MemoryTrace {
    pub snapshots: Vec<LedgerSnapshot>,
    pub top_allocations: Vec<AllocationRecord>,
    pub alias_groups: BTreeMap<u64, Vec<u64>>,
}

struct LedgerInner {
    started: Instant,
    live: BTreeMap<u64, AllocationRecord>,
    /// Disjoint committed `[start, end)` intervals per reservation base, so
    /// sub-range `MEM_COMMIT`/`MEM_DECOMMIT` and idempotent re-commits stay exact.
    committed_ranges: BTreeMap<u64, BTreeMap<u64, u64>>,
    /// Layer-level aggregate gauges fed directly from `victory-gpu` live counters
    /// (for subsystems whose individual OS allocations are pooled/driver-owned).
    gauges: BTreeMap<Category, (u64, u64, u64)>, // (reserved, committed, resident)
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
            committed_ranges: BTreeMap::new(),
            gauges: BTreeMap::new(),
            snapshots: Vec::new(),
            freed_notable: Vec::new(),
        }
    }

    fn elapsed_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    /// Find the reservation base whose `[base, base + reserved)` contains `addr`.
    fn find_containing_base(&self, addr: u64) -> Option<u64> {
        let (&base, rec) = self.live.range(..=addr).next_back()?;
        let span = rec.reserved.max(rec.committed);
        if addr < base.saturating_add(span) {
            Some(base)
        } else {
            None
        }
    }
}

/// Insert `[start, end)` into a map of disjoint sorted `[s, e)` intervals,
/// coalescing overlaps/adjacencies, and return the total covered bytes.
fn insert_interval(ranges: &mut BTreeMap<u64, u64>, mut start: u64, mut end: u64) -> u64 {
    if start >= end {
        return ranges.iter().map(|(&s, &e)| e.saturating_sub(s)).sum();
    }
    let mut to_remove: Vec<u64> = Vec::new();
    // Check an immediately preceding or overlapping interval.
    if let Some((&ps, &pe)) = ranges.range(..=start).next_back()
        && pe >= start
    {
        start = start.min(ps);
        end = end.max(pe);
        to_remove.push(ps);
    }
    // Check all subsequent overlapping or adjacent intervals.
    for (&ns, &ne) in ranges.range(start..=end) {
        end = end.max(ne);
        to_remove.push(ns);
    }
    for k in to_remove {
        ranges.remove(&k);
    }
    ranges.insert(start, end);
    ranges.iter().map(|(&s, &e)| e.saturating_sub(s)).sum()
}

/// Subtract `[start, end)` from a map of disjoint sorted `[s, e)` intervals
/// and return the remaining total covered bytes.
fn remove_interval(ranges: &mut BTreeMap<u64, u64>, start: u64, end: u64) -> u64 {
    if start >= end || ranges.is_empty() {
        return ranges.iter().map(|(&s, &e)| e.saturating_sub(s)).sum();
    }
    let mut to_remove: Vec<u64> = Vec::new();
    let mut to_insert: Vec<(u64, u64)> = Vec::new();
    if let Some((&ps, &pe)) = ranges.range(..=start).next_back()
        && pe > start
    {
        to_remove.push(ps);
        if ps < start {
            to_insert.push((ps, start));
        }
        if pe > end {
            to_insert.push((end, pe));
        }
    }
    for (&ns, &ne) in ranges.range(start..end) {
        to_remove.push(ns);
        if ne > end {
            to_insert.push((end, ne));
        }
    }
    for k in to_remove {
        ranges.remove(&k);
    }
    for (s, e) in to_insert {
        ranges.insert(s, e);
    }
    ranges.iter().map(|(&s, &e)| e.saturating_sub(s)).sum()
}

/// Thread-safe memory ledger tracking title + layer allocations.
pub struct Ledger {
    inner: Mutex<LedgerInner>,
}

impl Ledger {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(LedgerInner::new()),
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
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let now = inner.elapsed_ms();
        let rec = AllocationRecord {
            base,
            category,
            owner: category.owner(),
            reserved,
            committed,
            resident: 0,
            peak_committed: committed,
            caller: caller.into(),
            alias_group,
            created_ms: now,
            freed_ms: None,
        };
        inner.live.insert(base, rec);
        if committed > 0 {
            let mut ranges = BTreeMap::new();
            let span = committed.min(reserved.max(committed));
            ranges.insert(base, base.saturating_add(span));
            inner.committed_ranges.insert(base, ranges);
        } else {
            inner.committed_ranges.remove(&base);
        }
    }

    /// Record a `MEM_COMMIT` of `[addr, addr + len)` inside an existing reservation
    /// (including sub-ranges where `addr != reservation_base`). Idempotent on re-commits.
    pub fn record_commit_range(&self, addr: u64, len: u64) {
        if addr == 0 || len == 0 {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(base) = inner.find_containing_base(addr) else {
            return;
        };
        let limit_end = {
            let rec = &inner.live[&base];
            base.saturating_add(rec.reserved.max(rec.committed))
        };
        let start = addr.max(base);
        let end = addr.saturating_add(len).min(limit_end);
        if start >= end {
            return;
        }
        let total = {
            let ranges = inner.committed_ranges.entry(base).or_default();
            insert_interval(ranges, start, end)
        };
        if let Some(rec) = inner.live.get_mut(&base) {
            rec.committed = total.min(rec.reserved.max(total));
            rec.peak_committed = rec.peak_committed.max(rec.committed);
        }
    }

    /// Record a `MEM_DECOMMIT` of `[addr, addr + len)` inside an existing reservation
    /// (including sub-ranges where `addr != reservation_base`, or `len == 0` for the whole reservation).
    pub fn record_decommit_range(&self, addr: u64, len: u64) {
        if addr == 0 {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(base) = inner.find_containing_base(addr) else {
            return;
        };
        let limit_end = {
            let rec = &inner.live[&base];
            base.saturating_add(rec.reserved.max(rec.committed))
        };
        let start = addr.max(base);
        let end = if len == 0 {
            limit_end
        } else {
            addr.saturating_add(len).min(limit_end)
        };
        if start >= end {
            return;
        }
        let total = if let Some(ranges) = inner.committed_ranges.get_mut(&base) {
            remove_interval(ranges, start, end)
        } else if let Some(rec) = inner.live.get(&base) {
            rec.committed.saturating_sub(end - start)
        } else {
            0
        };
        if let Some(rec) = inner.live.get_mut(&base) {
            rec.committed = total;
            rec.resident = rec.resident.min(rec.committed);
        }
    }

    /// Update committed bytes for an existing reservation (e.g. physical section
    /// page-bitmap commits). Handles both exact reservation bases and sub-addresses.
    pub fn update_commit(&self, addr: u64, delta_committed: i64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(base) = inner.find_containing_base(addr) else {
            return;
        };
        if let Some(rec) = inner.live.get_mut(&base) {
            if delta_committed >= 0 {
                let next = rec.committed.saturating_add(delta_committed as u64);
                rec.committed = if rec.reserved > 0 { next.min(rec.reserved) } else { next };
                rec.peak_committed = rec.peak_committed.max(rec.committed);
            } else {
                rec.committed = rec.committed.saturating_sub(delta_committed.unsigned_abs());
                rec.resident = rec.resident.min(rec.committed);
            }
        }
    }

    /// Return the reserved span (in bytes) of a live allocation containing `addr`.
    pub fn reservation_size(&self, addr: u64) -> Option<u64> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let base = inner.find_containing_base(addr)?;
        let rec = inner.live.get(&base)?;
        Some(rec.reserved.max(rec.committed))
    }

    /// Return total committed bytes owned by the **title** (excluding host layer
    /// allocations and excluding `TitlePhysicalView` aliases of `TitlePhysicalSection`).
    pub fn title_committed_bytes(&self) -> u64 {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .live
            .values()
            .filter(|r| r.owner == Owner::Title && r.category != Category::TitlePhysicalView)
            .map(|r| r.committed)
            .sum()
    }

    /// Update the sampled resident bytes for an allocation (from `QueryWorkingSetEx`).
    pub fn update_resident(&self, base: u64, resident: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = inner.live.get_mut(&base) {
            rec.resident = resident;
        }
    }

    /// Record that an allocation at `base` was released/unmapped.
    pub fn record_free(&self, base: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let now = inner.elapsed_ms();
        inner.committed_ranges.remove(&base);
        if let Some(mut rec) = inner.live.remove(&base) {
            rec.freed_ms = Some(now);
            if rec.peak_committed >= (1 << 20) && inner.freed_notable.len() < 4096 {
                inner.freed_notable.push(rec);
            }
        }
    }

    /// Set a layer-level aggregate gauge (for driver-owned pools such as command-list
    /// allocators, upload heaps, shadow copies, texture staging, and scratch).
    pub fn set_layer_gauge(&self, category: Category, reserved: u64, committed: u64, resident: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.gauges.insert(category, (reserved, committed, resident));
    }

    /// Return all live `(base, reserved)` pairs suitable for background `QueryWorkingSetEx` probing.
    pub fn live_ranges_for_residency(&self) -> Vec<(u64, u64)> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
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
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .live
            .values()
            .filter(|r| r.category == Category::TitleVirtualAlloc && r.committed > 0)
            .map(|r| (r.base, r.reserved.max(r.committed)))
            .collect()
    }

    /// Capture a snapshot combining live allocations, layer gauges, and OS process counters.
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
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut categories: BTreeMap<Category, CategorySummary> = BTreeMap::new();

        for rec in inner.live.values() {
            let entry = categories.entry(rec.category).or_insert(CategorySummary {
                category: Some(rec.category),
                ..Default::default()
            });
            entry.count += 1;
            entry.reserved = entry.reserved.saturating_add(rec.reserved);
            entry.committed = entry.committed.saturating_add(rec.committed);
            entry.resident = entry.resident.saturating_add(rec.resident);
        }

        for (&cat, &(resv, comm, res)) in &inner.gauges {
            let entry = categories.entry(cat).or_insert(CategorySummary {
                category: Some(cat),
                ..Default::default()
            });
            entry.reserved = entry.reserved.saturating_add(resv);
            entry.committed = entry.committed.saturating_add(comm);
            entry.resident = entry.resident.saturating_add(res);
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
        items.sort_by(|a, b| b.1.committed.cmp(&a.1.committed));
        items.truncate(limit);
        items
    }

    /// Build a [`MemoryTrace`] containing the recorded timeline, top allocations, and alias groups.
    pub fn export_trace(&self, top_n: usize) -> MemoryTrace {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut allocs: Vec<AllocationRecord> = inner
            .live
            .values()
            .cloned()
            .chain(inner.freed_notable.iter().cloned())
            .collect();
        allocs.sort_by(|a, b| b.peak_committed.cmp(&a.peak_committed));
        allocs.truncate(top_n);

        let mut alias_groups: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        for rec in inner.live.values() {
            if let Some(group) = rec.alias_group {
                alias_groups.entry(group).or_default().push(rec.base);
            }
        }
        // Keep only groups with >= 2 views (true aliases).
        alias_groups.retain(|_, v| v.len() >= 2);

        MemoryTrace {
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

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

impl MemoryTrace {
    /// Serialize the trace to dependency-free, valid JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(4096);
        out.push_str("{\n  \"version\": 1,\n  \"snapshots\": [\n");
        for (i, s) in self.snapshots.iter().enumerate() {
            if i > 0 {
                out.push_str(",\n");
            }
            out.push_str(&format!(
                "    {{\"elapsed_ms\":{},\"frame\":{},\"private_bytes\":{},\"working_set_bytes\":{},\"peak_working_set_bytes\":{},\"vram_used_bytes\":{},\"vram_budget_bytes\":{},\"unattributed_private_bytes\":{},\"accounted_pct\":{:.2},\"categories\":{{",
                s.elapsed_ms,
                s.frame,
                s.process_private_bytes,
                s.process_working_set_bytes,
                s.process_peak_working_set_bytes,
                s.vram_used_bytes,
                s.vram_budget_bytes,
                s.unattributed_private_bytes,
                s.accounted_pct
            ));
            for (ci, (cat, cs)) in s.categories.iter().enumerate() {
                if ci > 0 {
                    out.push(',');
                }
                out.push_str(&format!(
                    "\"{}\":{{\"count\":{},\"reserved\":{},\"committed\":{},\"resident\":{}}}",
                    cat.as_str(),
                    cs.count,
                    cs.reserved,
                    cs.committed,
                    cs.resident
                ));
            }
            out.push_str("}}");
        }
        out.push_str("\n  ],\n  \"top_allocations\": [\n");
        for (i, a) in self.top_allocations.iter().enumerate() {
            if i > 0 {
                out.push_str(",\n");
            }
            let alias = a
                .alias_group
                .map_or_else(|| "null".to_owned(), |g| g.to_string());
            let freed = a
                .freed_ms
                .map_or_else(|| "null".to_owned(), |t| t.to_string());
            out.push_str(&format!(
                "    {{\"base\":{},\"category\":\"{}\",\"owner\":\"{}\",\"reserved\":{},\"committed\":{},\"resident\":{},\"peak_committed\":{},\"caller\":\"{}\",\"alias_group\":{},\"created_ms\":{},\"freed_ms\":{}}}",
                a.base,
                a.category.as_str(),
                a.owner.as_str(),
                a.reserved,
                a.committed,
                a.resident,
                a.peak_committed,
                json_escape(&a.caller),
                alias,
                a.created_ms,
                freed
            ));
        }
        out.push_str("\n  ],\n  \"alias_groups\": {\n");
        for (i, (group, bases)) in self.alias_groups.iter().enumerate() {
            if i > 0 {
                out.push_str(",\n");
            }
            let list: Vec<String> = bases.iter().map(|b| b.to_string()).collect();
            out.push_str(&format!("    \"{}\": [{}]", group, list.join(",")));
        }
        out.push_str("\n  }\n}\n");
        out
    }

    /// Parse a JSON trace previously written by [`MemoryTrace::to_json`].
    pub fn from_json(input: &str) -> Result<Self, String> {
        let mut trace = MemoryTrace::default();
        let mut section = "";
        for raw in input.lines() {
            let line = raw.trim().trim_end_matches(',');
            if line.starts_with("\"snapshots\"") {
                section = "snapshots";
                continue;
            } else if line.starts_with("\"top_allocations\"") {
                section = "top_allocations";
                continue;
            } else if line.starts_with("\"alias_groups\"") {
                section = "alias_groups";
                continue;
            }
            match section {
                "snapshots" if line.starts_with('{') => {
                    let mut snap = LedgerSnapshot {
                        elapsed_ms: extract_u64(line, "\"elapsed_ms\":").unwrap_or(0),
                        frame: extract_u64(line, "\"frame\":").unwrap_or(0),
                        process_private_bytes: extract_u64(line, "\"private_bytes\":").unwrap_or(0),
                        process_working_set_bytes: extract_u64(line, "\"working_set_bytes\":")
                            .unwrap_or(0),
                        process_peak_working_set_bytes: extract_u64(
                            line,
                            "\"peak_working_set_bytes\":",
                        )
                        .unwrap_or(0),
                        vram_used_bytes: extract_u64(line, "\"vram_used_bytes\":").unwrap_or(0),
                        vram_budget_bytes: extract_u64(line, "\"vram_budget_bytes\":").unwrap_or(0),
                        unattributed_private_bytes: extract_u64(
                            line,
                            "\"unattributed_private_bytes\":",
                        )
                        .unwrap_or(0),
                        accounted_pct: extract_f64(line, "\"accounted_pct\":").unwrap_or(0.0),
                        categories: BTreeMap::new(),
                    };
                    if let Some(cat_idx) = line.find("\"categories\":{") {
                        let rest = &line[cat_idx + "\"categories\":{".len()..];
                        for cat in Category::ALL {
                            let pat = format!("\"{}\":{{", cat.as_str());
                            if let Some(pos) = rest.find(&pat) {
                                let sub = &rest[pos + pat.len()..];
                                let end = sub.find('}').unwrap_or(sub.len());
                                let block = &sub[..end];
                                snap.categories.insert(
                                    cat,
                                    CategorySummary {
                                        category: Some(cat),
                                        count: extract_u64(block, "\"count\":").unwrap_or(0),
                                        reserved: extract_u64(block, "\"reserved\":").unwrap_or(0),
                                        committed: extract_u64(block, "\"committed\":")
                                            .unwrap_or(0),
                                        resident: extract_u64(block, "\"resident\":").unwrap_or(0),
                                    },
                                );
                            }
                        }
                    }
                    trace.snapshots.push(snap);
                }
                "top_allocations" if line.starts_with('{') => {
                    let cat = extract_str(line, "\"category\":")
                        .and_then(Category::parse)
                        .unwrap_or(Category::Other);
                    let owner = extract_str(line, "\"owner\":")
                        .and_then(Owner::parse)
                        .unwrap_or_else(|| cat.owner());
                    trace.top_allocations.push(AllocationRecord {
                        base: extract_u64(line, "\"base\":").unwrap_or(0),
                        category: cat,
                        owner,
                        reserved: extract_u64(line, "\"reserved\":").unwrap_or(0),
                        committed: extract_u64(line, "\"committed\":").unwrap_or(0),
                        resident: extract_u64(line, "\"resident\":").unwrap_or(0),
                        peak_committed: extract_u64(line, "\"peak_committed\":").unwrap_or(0),
                        caller: extract_str(line, "\"caller\":")
                            .unwrap_or("unknown")
                            .to_owned(),
                        alias_group: extract_u64(line, "\"alias_group\":"),
                        created_ms: extract_u64(line, "\"created_ms\":").unwrap_or(0),
                        freed_ms: extract_u64(line, "\"freed_ms\":"),
                    });
                }
                "alias_groups" if line.starts_with('"') => {
                    if let Some((k, v)) = line.split_once(':')
                        && let Ok(group) = k.trim().trim_matches('"').parse::<u64>()
                    {
                        let inner = v.trim().trim_start_matches('[').trim_end_matches(']');
                        let bases: Vec<u64> = inner
                            .split(',')
                            .filter_map(|n| n.trim().parse::<u64>().ok())
                            .collect();
                        if !bases.is_empty() {
                            trace.alias_groups.insert(group, bases);
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(trace)
    }
}

fn extract_u64(line: &str, key: &str) -> Option<u64> {
    let pos = line.find(key)?;
    let rest = line[pos + key.len()..].trim_start();
    if rest.starts_with("null") {
        return None;
    }
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn extract_f64(line: &str, key: &str) -> Option<f64> {
    let pos = line.find(key)?;
    let rest = line[pos + key.len()..].trim_start();
    let num: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
        .collect();
    num.parse().ok()
}

fn extract_str<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let pos = line.find(key)?;
    let rest = line[pos + key.len()..].trim_start().strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(&rest[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_tracks_reserved_committed_resident_and_roundtrips_json() {
        let ledger = Ledger::new();
        ledger.record_alloc(0x1000_0000, Category::TitleVirtualAlloc, 64 << 20, 4 << 20, "game+0x1234", None);
        ledger.update_commit(0x1000_0000, 8 << 20);
        ledger.update_resident(0x1000_0000, 6 << 20);
        ledger.record_alloc(0x2000_0000, Category::TitlePhysicalView, 16 << 20, 16 << 20, "game+0x5678", Some(42));
        ledger.record_alloc(0x3000_0000, Category::TitlePhysicalView, 16 << 20, 16 << 20, "game+0x5678", Some(42));
        ledger.set_layer_gauge(Category::CommandListAllocators, 512 << 20, 512 << 20, 256 << 20);

        let snap = ledger.snapshot(120, 600 << 20, 300 << 20, 320 << 20, 4 << 30, 8 << 30, true);
        let tv = snap.categories[&Category::TitleVirtualAlloc];
        assert_eq!(tv.reserved, 64 << 20);
        assert_eq!(tv.committed, 12 << 20);
        assert_eq!(tv.resident, 6 << 20);
        assert!(snap.accounted_pct > 85.0);

        let trace = ledger.export_trace(16);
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

    #[test]
    fn subrange_commit_decommit_is_idempotent_and_title_used_excludes_layer() {
        let ledger = Ledger::new();
        let base = 0x4000_0000u64;
        let mib = 1u64 << 20;
        ledger.record_alloc(base, Category::TitleVirtualAlloc, 64 * mib, 0, "title", None);
        // Sub-range commits + overlapping re-commit must not double-count.
        ledger.record_commit_range(base + 4 * mib, 8 * mib);
        ledger.record_commit_range(base + 8 * mib, 8 * mib);
        ledger.record_commit_range(base + 4 * mib, 8 * mib); // re-commit no-op
        assert_eq!(ledger.title_committed_bytes(), 12 * mib);

        // Sub-range decommit punches a hole cleanly.
        ledger.record_decommit_range(base + 6 * mib, 4 * mib);
        assert_eq!(ledger.title_committed_bytes(), 8 * mib);

        // Layer gauges and aliased physical views must not inflate title_committed_bytes.
        ledger.set_layer_gauge(Category::ShadowCopies, 512 * mib, 512 * mib, 512 * mib);
        ledger.record_alloc(0x8000_0000, Category::TitlePhysicalSection, 32 * mib, 16 * mib, "sec", None);
        ledger.record_alloc(0x9000_0000, Category::TitlePhysicalView, 16 * mib, 16 * mib, "view", Some(1));
        assert_eq!(ledger.title_committed_bytes(), 24 * mib);
        assert_eq!(ledger.reservation_size(base + 4 * mib), Some(64 * mib));
    }
}
