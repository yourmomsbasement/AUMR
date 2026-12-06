//! D3D12 Tiled Resources (`CreateReservedResource` + `UpdateTileMappings`)
//! backing for the console's 64 KiB physical page pool (`VICTORY_TILED_POOL=1`).
//!
//! Xbox Series titles alias multiple virtual views over a shared 64 KiB physical
//! page pool via `XMemMapPhysicalPages` / `XMemMapPhysicalPagesScatter`. D3D12
//! Reserved Buffer Resources natively use the exact same 64 KiB tile size:
//! - Each physical page `(section, page_index)` maps lazily to one 64 KiB tile
//!   `(heap_idx, tile_idx)` inside a pool of 64 MiB `ID3D12Heap`s.
//! - Multiple virtual tile slots (within the same or different `ReservedBuffer`s)
//!   can map to the same `(heap_idx, tile_idx)`, giving hardware-native VRAM
//!   aliasing with zero CPU shadow copies or `SoftViews` invalidation.
//! - `XMemMapPhysicalPages` / unmap notifications queue lightweight tile updates
//!   that are coalesced into batched `ID3D12CommandQueue::UpdateTileMappings`
//!   calls on the GPU timeline before execution.

#![cfg(windows)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

/// 64 KiB D3D12 tile size, matching Xbox Series physical pages 1:1.
pub(crate) const TILE_BYTES: u64 = 64 << 10;
/// 64 MiB per backing `ID3D12Heap` (1,024 tiles).
const HEAP_TILES: u32 = 1024;
const HEAP_BYTES: u64 = HEAP_TILES as u64 * TILE_BYTES;

/// Whether the D3D12 Tiled Resource physical page pool is enabled
/// (`VICTORY_TILED_POOL=1`; OFF by default while staged).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TILED_POOL").is_some_and(|v| v == "1"))
}

static HAS_BUFFERS: AtomicBool = AtomicBool::new(false);
static HAS_PENDING: AtomicBool = AtomicBool::new(false);

/// Telemetry counters:
/// `[0]` reserved buffers alive, `[1]` physical tiles allocated,
/// `[2]` batched `UpdateTileMappings` calls, `[3]` tiles mapped,
/// `[4]` tiles unmapped, `[5]` total `UpdateTileMappings` microseconds,
/// `[6]` alias-deduplicated tile uploads skipped, `[7]` unmapped NULL tile uploads skipped.
#[allow(dead_code)]
pub(crate) static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Fast lock-free check used on the submission hot path.
pub(crate) fn has_pending() -> bool {
    HAS_PENDING.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PhysPage {
    section: usize,
    page: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TileLoc {
    heap_idx: usize,
    tile_idx: u32,
}

struct HeapChunk {
    heap: ID3D12Heap,
    /// Free tile indices in this 64 MiB heap (LIFO for cache warmth).
    free: Vec<u32>,
}

struct ReservedBuffer {
    va_base: u64,
    num_tiles: u32,
    resource: ID3D12Resource,
    /// Current logical mapping for each virtual tile (`va_tile -> PhysPage`).
    /// Absent tiles are unmapped (`NULL`, Tier 2 hardware zeros).
    mapped: HashMap<u32, PhysPage>,
    /// Pending updates for this buffer: `va_tile -> Some(PhysPage)` (map) or `None` (unmap/NULL).
    pending: BTreeMap<u32, Option<PhysPage>>,
}

/// Manages 64 MiB backing `ID3D12Heap`s, lazy `(section, page) -> TileLoc`
/// allocation, reserved buffer virtual ranges, and batched `UpdateTileMappings`.
pub(crate) struct TiledPool {
    heaps: Vec<HeapChunk>,
    phys_to_tile: HashMap<PhysPage, TileLoc>,
    section_pages: HashMap<usize, Vec<u64>>,
    /// Exact uploaded intervals within each physical tile for the asking epoch.
    phys_last_upload: HashMap<PhysPage, (u64, Vec<(u32, u32)>)>,
    /// Keyed by `va_base` (64 KiB aligned).
    buffers: BTreeMap<u64, ReservedBuffer>,
    /// Freed physical tiles waiting for in-flight submissions (`<= target`) to retire
    /// before being handed out to a new physical page.
    quarantine: VecDeque<(u64, TileLoc)>,
    /// Cumulative `UpdateTileMappings` calls issued by this pool instance.
    update_calls: u64,
}

// SAFETY: All D3D12 COM interfaces (`ID3D12Heap`, `ID3D12Resource`) are free-threaded
// and `TiledPool` is externally synchronized via `Mutex`.
unsafe impl Send for TiledPool {}

impl TiledPool {
    pub(crate) fn new() -> Self {
        Self {
            heaps: Vec::new(),
            phys_to_tile: HashMap::new(),
            section_pages: HashMap::new(),
            phys_last_upload: HashMap::new(),
            buffers: BTreeMap::new(),
            quarantine: VecDeque::new(),
            update_calls: 0,
        }
    }

    /// Checks that the device supports at least Tiled Resources Tier 2 (required
    /// for guaranteed NULL-tile zero reads and dropped writes).
    pub(crate) fn supported(device: &ID3D12Device) -> bool {
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: valid options struct and size.
        let ok = unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS,
                    (&raw mut opts).cast(),
                    std::mem::size_of_val(&opts) as u32,
                )
                .is_ok()
        };
        ok && opts.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_2.0
    }

    /// Creates a `CreateReservedResource` buffer covering `[va_base, va_base + len)`
    /// (rounded up to 64 KiB tiles) and registers it for automatic tile updates.
    #[allow(dead_code)]
    pub(crate) fn create_reserved_buffer(
        &mut self,
        device: &ID3D12Device,
        va_base: u64,
        len: u64,
    ) -> windows::core::Result<ID3D12Resource> {
        let aligned_len = len.max(TILE_BYTES).next_multiple_of(TILE_BYTES);
        let num_tiles = (aligned_len / TILE_BYTES) as u32;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: aligned_len,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: valid reserved buffer description; COMMON state allows implicit promotion.
        unsafe {
            device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res)?;
        }
        let resource = res.ok_or_else(windows::core::Error::empty)?;
        self.buffers.insert(
            va_base,
            ReservedBuffer {
                va_base,
                num_tiles,
                resource: resource.clone(),
                mapped: HashMap::new(),
                pending: BTreeMap::new(),
            },
        );
        STATS[0].store(self.buffers.len() as u64, Ordering::Relaxed);
        Ok(resource)
    }

    /// Unregisters a reserved buffer when the virtual range is freed.
    #[allow(dead_code)]
    pub(crate) fn remove_reserved_buffer(&mut self, va_base: u64) {
        self.buffers.remove(&va_base);
        STATS[0].store(self.buffers.len() as u64, Ordering::Relaxed);
    }

    /// Records a physical page mapping `[at, at + len) -> (section, offset..)`
    /// across all overlapping registered `ReservedBuffer`s.
    pub(crate) fn note_view(&mut self, at: u64, len: u64, section: usize, offset: u64) -> bool {
        if self.buffers.is_empty() || len == 0 {
            return false;
        }
        let end = at.saturating_add(len);
        let mut any = false;
        for (_, buf) in self.buffers.range_mut(..end) {
            let buf_end = buf.va_base.saturating_add(u64::from(buf.num_tiles) * TILE_BYTES);
            if buf_end <= at {
                continue;
            }
            let lo = at.max(buf.va_base);
            let hi = end.min(buf_end);
            let first_tile = ((lo - buf.va_base) / TILE_BYTES) as u32;
            let last_tile = ((hi - buf.va_base).div_ceil(TILE_BYTES)) as u32;
            for t in first_tile..last_tile.min(buf.num_tiles) {
                let va_addr = buf.va_base + u64::from(t) * TILE_BYTES;
                let phys_off = offset.saturating_add(va_addr.saturating_sub(at));
                let phys = PhysPage {
                    section,
                    page: phys_off / TILE_BYTES,
                };
                buf.mapped.insert(t, phys);
                buf.pending.insert(t, Some(phys));
                self.phys_last_upload.remove(&phys);
                any = true;
            }
        }
        any
    }

    /// Records a virtual unmap `[at, at + len)` (`D3D12_TILE_RANGE_FLAG_NULL`)
    /// across all overlapping registered `ReservedBuffer`s.
    pub(crate) fn note_unmap(&mut self, at: u64, len: u64) -> bool {
        if self.buffers.is_empty() || len == 0 {
            return false;
        }
        let end = at.saturating_add(len);
        let mut any = false;
        for (_, buf) in self.buffers.range_mut(..end) {
            let buf_end = buf.va_base.saturating_add(u64::from(buf.num_tiles) * TILE_BYTES);
            if buf_end <= at {
                continue;
            }
            let lo = at.max(buf.va_base);
            let hi = end.min(buf_end);
            let first_tile = ((lo - buf.va_base) / TILE_BYTES) as u32;
            let last_tile = ((hi - buf.va_base).div_ceil(TILE_BYTES)) as u32;
            for t in first_tile..last_tile.min(buf.num_tiles) {
                if let Some(old) = buf.mapped.remove(&t) {
                    self.phys_last_upload.remove(&old);
                }
                buf.pending.insert(t, None);
                any = true;
            }
        }
        any
    }

    /// Moves any quarantined tiles whose target submission has retired back
    /// onto their backing heap's free list.
    fn reclaim_quarantined(&mut self) {
        if self.quarantine.is_empty() {
            return;
        }
        let (_, finished) = crate::host::submissions();
        while self
            .quarantine
            .front()
            .is_some_and(|&(target, _)| target <= finished)
        {
            if let Some((_, loc)) = self.quarantine.pop_front() {
                if let Some(chunk) = self.heaps.get_mut(loc.heap_idx) {
                    chunk.free.push(loc.tile_idx);
                }
            }
        }
    }

    /// Reclaims all 64 KiB physical VRAM tiles owned by `section`.
    /// Tiles are quarantined until every submission currently in flight or queued
    /// has retired on the GPU so they cannot be reassigned underneath live work.
    pub(crate) fn section_gone(&mut self, section: usize) {
        let Some(pages) = self.section_pages.remove(&section) else {
            return;
        };
        let (started, finished) = crate::host::submissions();
        let target = started
            .saturating_add(crate::queue::queued())
            .max(self.quarantine.back().map_or(0, |&(t, _)| t));
        let immediate = target <= finished;
        for page in pages {
            let phys = PhysPage { section, page };
            self.phys_last_upload.remove(&phys);
            if let Some(loc) = self.phys_to_tile.remove(&phys) {
                if immediate {
                    if let Some(chunk) = self.heaps.get_mut(loc.heap_idx) {
                        chunk.free.push(loc.tile_idx);
                    }
                } else {
                    self.quarantine.push_back((target, loc));
                }
            }
        }
        STATS[1].store(self.phys_to_tile.len() as u64, Ordering::Relaxed);
    }

    fn alloc_or_get_tile(&mut self, device: &ID3D12Device, phys: PhysPage) -> Option<TileLoc> {
        if let Some(&loc) = self.phys_to_tile.get(&phys) {
            return Some(loc);
        }
        self.reclaim_quarantined();
        let loc = if let Some((heap_idx, chunk)) = self
            .heaps
            .iter_mut()
            .enumerate()
            .find(|(_, c)| !c.free.is_empty())
        {
            let tile_idx = chunk.free.pop()?;
            TileLoc { heap_idx, tile_idx }
        } else {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: HEAP_BYTES,
                Properties: D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                Alignment: TILE_BYTES,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            };
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: valid 64 MiB default buffer heap descriptor.
            unsafe {
                device.CreateHeap(&desc, &mut heap).ok()?;
            }
            let heap = heap?;
            // Push in reverse so `pop()` allocates tiles 0, 1, 2, ... sequentially
            // for maximum contiguous run coalescing in `UpdateTileMappings`.
            let mut free: Vec<u32> = (0..HEAP_TILES).rev().collect();
            let tile_idx = free.pop()?;
            let heap_idx = self.heaps.len();
            self.heaps.push(HeapChunk { heap, free });
            TileLoc { heap_idx, tile_idx }
        };
        self.phys_to_tile.insert(phys, loc);
        self.section_pages.entry(phys.section).or_default().push(phys.page);
        STATS[1].store(self.phys_to_tile.len() as u64, Ordering::Relaxed);
        Some(loc)
    }

    /// Phase 2 physical-tile upload deduplication:
    /// Filters `[from, to)` byte offsets within the `ReservedBuffer` at `va_base`:
    /// - Skips unmapped (`NULL`) 64 KiB tiles (Tier 2 hardware drops writes to NULL tiles).
    /// - When `ask_epoch != 0`, skips any sub-tile range `[sub_lo, sub_hi)` whose
    ///   underlying `PhysPage` was already claimed for upload at the same `ask_epoch`
    ///   by another VA alias with a containing `[prev_lo, prev_hi)`.
    /// Coalesces surviving sub-runs into `out`.
    pub(crate) fn claim_tile_uploads(
        &mut self,
        va_base: u64,
        from: usize,
        to: usize,
        ask_epoch: u64,
        out: &mut Vec<(usize, usize)>,
    ) {
        let Some(buf) = self.buffers.get(&va_base) else {
            out.push((from, to));
            return;
        };
        let tile_sz = TILE_BYTES as usize;
        let first_tile = from / tile_sz;
        let last_tile = to.div_ceil(tile_sz);
        for t in first_tile..last_tile {
            let t_start = t * tile_sz;
            let t_end = t_start + tile_sz;
            let seg_from = from.max(t_start);
            let seg_to = to.min(t_end);
            if seg_from >= seg_to {
                continue;
            }
            let Some(&phys) = buf.mapped.get(&(t as u32)) else {
                STATS[7].fetch_add(1, Ordering::Relaxed);
                continue;
            };
            let sub_lo = (seg_from - t_start) as u32;
            let sub_hi = (seg_to - t_start) as u32;
            if ask_epoch != 0 {
                let entry = self.phys_last_upload.entry(phys).or_default();
                if !crate::upload_claims::claim(entry, ask_epoch, sub_lo, sub_hi) {
                    STATS[6].fetch_add(1, Ordering::Relaxed);
                    continue;
                }
            }
            crate::upload_claims::insert_run(out, seg_from, seg_to);
        }
    }

    /// Flushes all pending tile mappings/unmaps onto `queue` using coalesced
    /// batched `ID3D12CommandQueue::UpdateTileMappings` calls.
    /// Returns `true` if any `UpdateTileMappings` call was issued.
    pub(crate) fn flush_on(&mut self, device: &ID3D12Device, queue: &ID3D12CommandQueue) -> bool {
        let before = self.update_calls;
        let va_keys: Vec<u64> = self
            .buffers
            .iter()
            .filter(|(_, b)| !b.pending.is_empty())
            .map(|(&k, _)| k)
            .collect();
        for va_key in va_keys {
            let (resource, pending) = {
                let Some(buf) = self.buffers.get_mut(&va_key) else {
                    continue;
                };
                (buf.resource.clone(), std::mem::take(&mut buf.pending))
            };
            // Partition pending updates by target heap (`Some(heap_idx)`) vs NULL unmaps (`None`),
            // preserving sorted `va_tile` order within each batch.
            let mut null_tiles: Vec<u32> = Vec::new();
            let mut by_heap: BTreeMap<usize, Vec<(u32, u32)>> = BTreeMap::new();
            for (va_tile, target) in pending {
                match target {
                    None => null_tiles.push(va_tile),
                    Some(phys) => {
                        if let Some(loc) = self.alloc_or_get_tile(device, phys) {
                            by_heap.entry(loc.heap_idx).or_default().push((va_tile, loc.tile_idx));
                        }
                    }
                }
            }
            // 1. Batched NULL unmaps (coalesced contiguous VA runs).
            if !null_tiles.is_empty() {
                let mut coords = Vec::new();
                let mut sizes = Vec::new();
                let mut flags = Vec::new();
                let mut counts = Vec::new();
                let mut i = 0;
                while i < null_tiles.len() {
                    let start = null_tiles[i];
                    let mut len = 1u32;
                    while i + (len as usize) < null_tiles.len()
                        && null_tiles[i + (len as usize)] == start + len
                    {
                        len += 1;
                    }
                    coords.push(D3D12_TILED_RESOURCE_COORDINATE {
                        X: start,
                        Y: 0,
                        Z: 0,
                        Subresource: 0,
                    });
                    sizes.push(D3D12_TILE_REGION_SIZE {
                        NumTiles: len,
                        ..Default::default()
                    });
                    flags.push(D3D12_TILE_RANGE_FLAG_NULL);
                    counts.push(len);
                    i += len as usize;
                }
                let began = std::time::Instant::now();
                // SAFETY: live reserved resource; parallel arrays of equal length `coords.len()`.
                unsafe {
                    queue.UpdateTileMappings(
                        &resource,
                        coords.len() as u32,
                        Some(coords.as_ptr()),
                        Some(sizes.as_ptr()),
                        None,
                        flags.len() as u32,
                        Some(flags.as_ptr()),
                        None,
                        Some(counts.as_ptr()),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                }
                self.update_calls += 1;
                STATS[2].fetch_add(1, Ordering::Relaxed);
                STATS[4].fetch_add(null_tiles.len() as u64, Ordering::Relaxed);
                STATS[5].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // 2. Batched heap mappings (one UpdateTileMappings per backing heap,
            // coalescing runs that are contiguous in BOTH virtual and physical tile indices).
            for (heap_idx, pairs) in by_heap {
                let heap = &self.heaps[heap_idx].heap;
                let mut coords = Vec::new();
                let mut sizes = Vec::new();
                let mut flags = Vec::new();
                let mut heap_starts = Vec::new();
                let mut counts = Vec::new();
                let mut i = 0;
                while i < pairs.len() {
                    let (va_start, tile_start) = pairs[i];
                    let mut len = 1u32;
                    while i + (len as usize) < pairs.len()
                        && pairs[i + (len as usize)] == (va_start + len, tile_start + len)
                    {
                        len += 1;
                    }
                    coords.push(D3D12_TILED_RESOURCE_COORDINATE {
                        X: va_start,
                        Y: 0,
                        Z: 0,
                        Subresource: 0,
                    });
                    sizes.push(D3D12_TILE_REGION_SIZE {
                        NumTiles: len,
                        ..Default::default()
                    });
                    flags.push(D3D12_TILE_RANGE_FLAG_NONE);
                    heap_starts.push(tile_start);
                    counts.push(len);
                    i += len as usize;
                }
                let began = std::time::Instant::now();
                // SAFETY: live reserved resource & backing heap; parallel arrays of length `coords.len()`.
                unsafe {
                    queue.UpdateTileMappings(
                        &resource,
                        coords.len() as u32,
                        Some(coords.as_ptr()),
                        Some(sizes.as_ptr()),
                        heap,
                        flags.len() as u32,
                        Some(flags.as_ptr()),
                        Some(heap_starts.as_ptr()),
                        Some(counts.as_ptr()),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                }
                self.update_calls += 1;
                STATS[2].fetch_add(1, Ordering::Relaxed);
                STATS[3].fetch_add(pairs.len() as u64, Ordering::Relaxed);
                STATS[5].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
        self.update_calls > before
    }
}

fn global() -> &'static Mutex<TiledPool> {
    static POOL: OnceLock<Mutex<TiledPool>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(TiledPool::new()))
}

/// Called from `inplace::title_memory_view` when `XMemMapPhysicalPages` maps pages.
pub(crate) fn on_view(at: usize, len: usize, section: usize, offset: u64) {
    if !enabled() || !HAS_BUFFERS.load(Ordering::Relaxed) {
        return;
    }
    let mut pool = global().lock().unwrap_or_else(|e| e.into_inner());
    if pool.note_view(at as u64, len as u64, section, offset) {
        HAS_PENDING.store(true, Ordering::Release);
    }
}

/// Called from `inplace::views_gone` when `XMemMapPhysicalPages(..., null)` unmaps pages.
pub(crate) fn on_unmap(at: usize, len: usize) {
    if !enabled() || !HAS_BUFFERS.load(Ordering::Relaxed) {
        return;
    }
    let mut pool = global().lock().unwrap_or_else(|e| e.into_inner());
    if pool.note_unmap(at as u64, len as u64) {
        HAS_PENDING.store(true, Ordering::Release);
    }
}

/// Called from `inplace::title_memory_section_gone` when a physical section is freed.
pub(crate) fn on_section_gone(section: usize) {
    if !enabled() || !HAS_BUFFERS.load(Ordering::Relaxed) {
        return;
    }
    let mut pool = global().lock().unwrap_or_else(|e| e.into_inner());
    pool.section_gone(section);
}

/// Flushes any pending `UpdateTileMappings` onto `queue` before command-list execution.
pub(crate) fn flush_global_on(device: &ID3D12Device, queue: &ID3D12CommandQueue) {
    if !HAS_PENDING.swap(false, Ordering::AcqRel) {
        return;
    }
    let mut pool = global().lock().unwrap_or_else(|e| e.into_inner());
    let flushed = pool.flush_on(device, queue);
    drop(pool);
    if flushed {
        crate::host::two_queues::tiles_mapped();
    }
    let calls = STATS[2].load(Ordering::Relaxed);
    if calls == 1 || calls.is_multiple_of(250) {
        tracing::info!(
            reserved = STATS[0].load(Ordering::Relaxed),
            phys_tiles = STATS[1].load(Ordering::Relaxed),
            calls,
            mapped = STATS[3].load(Ordering::Relaxed),
            unmapped = STATS[4].load(Ordering::Relaxed),
            us = STATS[5].load(Ordering::Relaxed),
            deduped_aliases = STATS[6].load(Ordering::Relaxed),
            skipped_null = STATS[7].load(Ordering::Relaxed),
            "tiled_pool: UpdateTileMappings summary"
        );
    }
}

/// Filters `runs` (byte offsets within the `ReservedBuffer` at `va_base`) through
/// Phase 2 physical-tile alias deduplication and NULL-tile skipping.
pub(crate) fn filter_card_uploads(
    va_base: u64,
    runs: impl Iterator<Item = (usize, usize)>,
    ask_epoch: u64,
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut pool = global().lock().unwrap_or_else(|e| e.into_inner());
    for (from, to) in runs {
        if from < to {
            pool.claim_tile_uploads(va_base, from, to, ask_epoch, &mut out);
        }
    }
    out
}

/// Creates and registers a global `ReservedBuffer` for `[va_base, va_base + len)`,
/// seeding `initial_views` `(at, len, section, offset)` into its pending tile queue.
pub(crate) fn create_global_reserved_with_views(
    device: &ID3D12Device,
    va_base: u64,
    len: u64,
    initial_views: &[(usize, usize, usize, u64)],
) -> Option<ID3D12Resource> {
    if !enabled() || !TiledPool::supported(device) {
        return None;
    }
    let mut pool = global().lock().unwrap_or_else(|e| e.into_inner());
    let res = pool.create_reserved_buffer(device, va_base, len).ok()?;
    let mut seeded = false;
    for &(at, vlen, section, offset) in initial_views {
        if pool.note_view(at as u64, vlen as u64, section, offset) {
            seeded = true;
        }
    }
    HAS_BUFFERS.store(true, Ordering::Release);
    if seeded {
        HAS_PENDING.store(true, Ordering::Release);
    }
    let count = STATS[0].load(Ordering::Relaxed);
    if count <= 8 || count.is_multiple_of(32) {
        tracing::info!(
            va = format_args!("{va_base:#x}"),
            len_kb = len >> 10,
            initial_views = initial_views.len(),
            total_reserved = count,
            "tiled_pool: created D3D12 ReservedBuffer for physical-page shadow"
        );
    }
    Some(res)
}

/// Unregisters a global `ReservedBuffer` when its `Shadow` is dropped.
pub(crate) fn remove_global_reserved(va_base: u64) {
    if !HAS_BUFFERS.load(Ordering::Relaxed) {
        return;
    }
    let mut pool = global().lock().unwrap_or_else(|e| e.into_inner());
    pool.remove_reserved_buffer(va_base);
    if pool.buffers.is_empty() {
        HAS_BUFFERS.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    struct Rig {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        fence_val: u64,
        event: windows::Win32::Foundation::HANDLE,
    }

    impl Rig {
        fn new() -> Option<Self> {
            unsafe {
                let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                let adapter = factory.EnumAdapters1(0).ok()?;
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                let device = device?;
                if !TiledPool::supported(&device) {
                    return None;
                }
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .ok()?;
                let allocator: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
                list.Close().ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                Some(Self {
                    device,
                    queue,
                    allocator,
                    list,
                    fence,
                    fence_val: 0,
                    event,
                })
            }
        }

        fn make_buf(&self, heap_type: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            unsafe {
                self.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res)
                    .expect("committed buffer");
            }
            res.unwrap()
        }

        fn run(&mut self, f: impl FnOnce(&ID3D12GraphicsCommandList)) {
            unsafe {
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
                f(&self.list);
                self.list.Close().unwrap();
                let cmd: ID3D12CommandList = self.list.cast().unwrap();
                self.queue.ExecuteCommandLists(&[Some(cmd)]);
                self.fence_val += 1;
                self.queue.Signal(&self.fence, self.fence_val).unwrap();
                self.fence.SetEventOnCompletion(self.fence_val, self.event).unwrap();
                WaitForSingleObject(self.event, INFINITE);
            }
        }
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }

    #[test]
    fn tiled_pool_two_va_aliases_share_physical_tile_in_vram() {
        let Some(mut rig) = Rig::new() else {
            return;
        };
        let mut pool = TiledPool::new();
        let va_base = 0x10_0000_0000u64;
        let reserved = pool
            .create_reserved_buffer(&rig.device, va_base, 4 * TILE_BYTES)
            .expect("reserved buffer");

        // Map VA tile 0 AND VA tile 2 to the EXACT SAME physical page (section=1, page=7).
        assert!(pool.note_view(va_base, TILE_BYTES, 1, 7 * TILE_BYTES));
        assert!(pool.note_view(va_base + 2 * TILE_BYTES, TILE_BYTES, 1, 7 * TILE_BYTES));
        pool.flush_on(&rig.device, &rig.queue);
        assert_eq!(pool.phys_to_tile.len(), 1, "two VA aliases must share 1 physical VRAM tile");

        // Upload a unique 64 KiB pattern to VA tile 0 and read back from VA tile 2.
        let pattern: Vec<u8> = (0..TILE_BYTES as usize).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let up = rig.make_buf(D3D12_HEAP_TYPE_UPLOAD, TILE_BYTES, D3D12_RESOURCE_STATE_GENERIC_READ);
        let rb = rig.make_buf(D3D12_HEAP_TYPE_READBACK, TILE_BYTES, D3D12_RESOURCE_STATE_COPY_DEST);
        unsafe {
            let mut ptr = std::ptr::null_mut();
            up.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), ptr.cast::<u8>(), pattern.len());
            up.Unmap(0, None);
        }

        rig.run(|list| unsafe {
            list.CopyBufferRegion(&reserved, 0, &up, 0, TILE_BYTES);
            let barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(reserved.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            };
            list.ResourceBarrier(&[barrier]);
            // Read from VA tile 2 — must see VA tile 0's bytes natively in VRAM!
            list.CopyBufferRegion(&rb, 0, &reserved, 2 * TILE_BYTES, TILE_BYTES);
        });

        let mut out = vec![0u8; TILE_BYTES as usize];
        unsafe {
            let mut ptr = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), out.len());
            rb.Unmap(0, None);
        }
        assert_eq!(out, pattern, "VA tile 2 did not alias VA tile 0's physical VRAM tile");

        // Unmap VA tile 0 (NULL tile) and verify Tier 2 hardware reads all zeros.
        assert!(pool.note_unmap(va_base, TILE_BYTES));
        pool.flush_on(&rig.device, &rig.queue);
        rig.run(|list| unsafe {
            list.CopyBufferRegion(&rb, 0, &reserved, 0, TILE_BYTES);
        });
        unsafe {
            let mut ptr = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), out.len());
            rb.Unmap(0, None);
        }
        assert!(out.iter().all(|&b| b == 0), "NULL-unmapped tile did not read all zeros");

        // Reclaim section 1 and confirm all tiles return to the free list.
        pool.section_gone(1);
        assert_eq!(pool.phys_to_tile.len(), 0);
        assert_eq!(pool.heaps[0].free.len(), HEAP_TILES as usize);
    }

    #[test]
    fn tiled_pool_coalesces_contiguous_runs_and_reclaims_section_tiles() {
        let Some(rig) = Rig::new() else {
            return;
        };
        let mut pool = TiledPool::new();
        let va_base = 0x20_0000_0000u64;
        let _reserved = pool
            .create_reserved_buffer(&rig.device, va_base, 16 * TILE_BYTES)
            .expect("reserved buffer");

        // Map 16 contiguous pages -> should coalesce into 1 single UpdateTileMappings call.
        assert!(pool.note_view(va_base, 16 * TILE_BYTES, 42, 0));
        pool.flush_on(&rig.device, &rig.queue);
        assert_eq!(pool.update_calls, 1);
        assert_eq!(pool.phys_to_tile.len(), 16);

        // Unmap all 16 contiguous pages -> 1 single NULL UpdateTileMappings call.
        assert!(pool.note_unmap(va_base, 16 * TILE_BYTES));
        pool.flush_on(&rig.device, &rig.queue);
        assert_eq!(pool.update_calls, 2);

        // Section gone -> all 16 tiles reclaimed.
        pool.section_gone(42);
        assert_eq!(pool.phys_to_tile.len(), 0);
        assert_eq!(pool.heaps[0].free.len(), HEAP_TILES as usize);
    }

    #[test]
    fn tiled_pool_deduplicates_alias_uploads_and_skips_null_tiles() {
        let Some(rig) = Rig::new() else {
            return;
        };
        let mut pool = TiledPool::new();
        let va_a = 0x30_0000_0000u64;
        let va_b = 0x40_0000_0000u64;
        let _res_a = pool.create_reserved_buffer(&rig.device, va_a, 2 * TILE_BYTES).unwrap();
        let _res_b = pool.create_reserved_buffer(&rig.device, va_b, 2 * TILE_BYTES).unwrap();

        // Map tile 0 of both va_a and va_b to the same physical page (section=9, page=3).
        // Leave tile 1 of both unmapped (NULL).
        assert!(pool.note_view(va_a, TILE_BYTES, 9, 3 * TILE_BYTES));
        assert!(pool.note_view(va_b, TILE_BYTES, 9, 3 * TILE_BYTES));

        let t = TILE_BYTES as usize;
        // Epoch 100: upload full 2-tile range on va_a -> tile 0 passes, tile 1 (NULL) skipped.
        let mut out_a = Vec::new();
        pool.claim_tile_uploads(va_a, 0, 2 * t, 100, &mut out_a);
        assert_eq!(out_a, vec![(0, t)]);

        // Same epoch 100: upload full 2-tile range on alias va_b -> tile 0 deduplicated, tile 1 NULL!
        let mut out_b = Vec::new();
        pool.claim_tile_uploads(va_b, 0, 2 * t, 100, &mut out_b);
        assert!(out_b.is_empty(), "alias upload at same epoch should be deduplicated");

        // Next epoch 101: partial sub-tile uploads on different offsets MUST both pass.
        let mut out_p1 = Vec::new();
        pool.claim_tile_uploads(va_a, 0, 4096, 101, &mut out_p1);
        assert_eq!(out_p1, vec![(0, 4096)]);
        let mut out_p2 = Vec::new();
        pool.claim_tile_uploads(va_b, 8192, 12288, 101, &mut out_p2);
        assert_eq!(out_p2, vec![(8192, 12288)]);
        // Overlapping sub-tile already covered at epoch 101 -> deduplicated!
        let mut out_p3 = Vec::new();
        pool.claim_tile_uploads(va_b, 0, 4096, 101, &mut out_p3);
        assert!(out_p3.is_empty());
    }
}
