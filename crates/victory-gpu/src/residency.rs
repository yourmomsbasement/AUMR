//! Host-memory admission for speculative texture work and reusable upload storage.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        RETRY_UPLOAD_AT.fetch_max(crate::host::coarse_ms().saturating_add(500), Ordering::Relaxed);
    }
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

fn sample_commit(now: u64) -> u64 {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some((_, commit)) = victory_memory::os::effective_memory_headroom()
    {
        AVAILABLE_COMMIT.store(commit, Ordering::Relaxed);
    }
    AVAILABLE_COMMIT.load(Ordering::Relaxed)
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh 64 MiB upload block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_upload_reserve(sample_commit(now), bake)
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_growth_reserve(sample_commit(now), bake)
}

pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| {
        let sys_limited = memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB);
        let job_limited = victory_memory::os::query_job_commit_limit().is_some_and(|cap| cap <= 32 * GIB);
        sys_limited || job_limited
    })
}

fn encode_policy(p: victory_memory::MemoryPolicy) -> u8 {
    match p {
        victory_memory::MemoryPolicy::Performance => 1,
        victory_memory::MemoryPolicy::Balanced => 2,
        victory_memory::MemoryPolicy::LowMemory => 3,
        victory_memory::MemoryPolicy::ExtremeLowMemory => 4,
        victory_memory::MemoryPolicy::Compatibility => 5,
    }
}

fn decode_policy(raw: u8) -> victory_memory::MemoryPolicy {
    match raw {
        1 => victory_memory::MemoryPolicy::Performance,
        3 => victory_memory::MemoryPolicy::LowMemory,
        4 => victory_memory::MemoryPolicy::ExtremeLowMemory,
        5 => victory_memory::MemoryPolicy::Compatibility,
        _ => victory_memory::MemoryPolicy::Balanced,
    }
}

static POLICY_RAW: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Phase 5/6 policy (`VICTORY_MEM_POLICY`), updatable live from the F1 menu.
pub(crate) fn policy() -> victory_memory::MemoryPolicy {
    let raw = POLICY_RAW.load(Ordering::Relaxed);
    if raw != 0 {
        return decode_policy(raw);
    }
    let init = victory_memory::MemoryPolicy::from_env();
    let enc = encode_policy(init);
    let _ = POLICY_RAW.compare_exchange(0, enc, Ordering::Relaxed, Ordering::Relaxed);
    decode_policy(POLICY_RAW.load(Ordering::Relaxed))
}

/// Updates the active memory policy live (called from the F1 settings menu).
pub(crate) fn set_policy_str(value: &str) {
    let pol = victory_memory::MemoryPolicy::parse(value);
    POLICY_RAW.store(encode_policy(pol), Ordering::Relaxed);
    tracing::info!(policy = pol.as_str(), "memory policy updated live");
}

/// Phase 5/6 reclamation switch (`VICTORY_RECLAIM=1`, default on under `low-memory`
/// / `extreme-low-memory`; forced off under `performance` / `compatibility`).
pub(crate) fn reclaim_on() -> bool {
    let pol = policy();
    if !pol.allows_reclamation() {
        return false;
    }
    static ENV_OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    match *ENV_OVERRIDE.get_or_init(|| std::env::var_os("VICTORY_RECLAIM").map(|v| v != "0")) {
        Some(flag) => flag,
        None => matches!(
            pol,
            victory_memory::MemoryPolicy::LowMemory | victory_memory::MemoryPolicy::ExtremeLowMemory
        ),
    }
}

static PRESSURE_LEVEL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub(crate) fn pressure_level() -> victory_memory::PressureLevel {
    match PRESSURE_LEVEL.load(Ordering::Relaxed) {
        1 => victory_memory::PressureLevel::Elevated,
        2 => victory_memory::PressureLevel::High,
        3 => victory_memory::PressureLevel::Critical,
        _ => victory_memory::PressureLevel::Normal,
    }
}

fn next_pressure(was: bool, physical: u64, commit: u64) -> bool {
    if was {
        physical < 5 * GIB || commit < 6 * GIB
    } else {
        physical <= 3 * GIB || commit <= 4 * GIB
    }
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh() {
    update_memory_ledger();
    let Some((physical, commit)) = victory_memory::os::effective_memory_headroom() else {
        return;
    };
    let vram = crate::host::host()
        .and_then(|h| h.video_memory())
        .map(|[budget, used, ..]| (used, budget));
    {
        static TRACKER: OnceLock<std::sync::Mutex<victory_memory::PressureTracker>> = OnceLock::new();
        let mut t = TRACKER
            .get_or_init(|| std::sync::Mutex::new(victory_memory::PressureTracker::new(policy())))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        t.set_policy(policy());
        let lvl = t.update(physical, commit, vram, std::time::Instant::now());
        let code = match lvl {
            victory_memory::PressureLevel::Normal => 0,
            victory_memory::PressureLevel::Elevated => 1,
            victory_memory::PressureLevel::High => 2,
            victory_memory::PressureLevel::Critical => 3,
        };
        PRESSURE_LEVEL.store(code, Ordering::Relaxed);
    }
    HEADROOM.store(physical.min(commit), Ordering::Relaxed);
    let was = pressured();
    let pressure = next_pressure(was, physical, commit);
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(physical_free_mib = physical >> 20, available_commit_mib = commit >> 20, "host memory pressure cleared");
        }
    }
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

/// True when OS commit headroom is critically low (< 1.5 GiB) or an allocation
/// just failed with `E_OUTOFMEMORY`, requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 1536 * MIB
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(bytes: u64, pressure: bool, critical: bool, limited: bool, staging: u64) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

fn update_memory_ledger() {
    use victory_memory::Category;

    static TRACE_PATH: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let trace_path = TRACE_PATH
        .get_or_init(|| std::env::var_os("VICTORY_MEMORY_TRACE").map(std::path::PathBuf::from));
    let record_timeline = cfg!(feature = "diagnostics") || trace_path.is_some();

    if record_timeline {
        static SAMPLER_STARTED: OnceLock<()> = OnceLock::new();
        SAMPLER_STARTED.get_or_init(|| {
            let _ = std::thread::Builder::new()
                .name("victory-mem-residency".into())
                .spawn(|| {
                    loop {
                        std::thread::sleep(std::time::Duration::from_secs(5));
                        let ranges = victory_memory::ledger().live_ranges_for_residency();
                        for (base, size) in ranges {
                            let res = victory_memory::os::sample_residency_bytes(
                                base as usize,
                                size as usize,
                                65_536,
                            );
                            victory_memory::ledger().update_resident(base, res);
                        }
                    }
                });
        });
    }

    let ledger = victory_memory::ledger();
    let cmd_alloc = crate::host::LISTS[2].load(Ordering::Relaxed);
    let scratch_total = crate::host::ALIVE[2].load(Ordering::Relaxed);
    let spare_scratch = crate::host::ALIVE[4].load(Ordering::Relaxed);
    let other_uploads = crate::host::ALIVE[7].load(Ordering::Relaxed);
    let active_uploads = scratch_total.saturating_sub(spare_scratch).saturating_add(other_uploads);
    #[cfg(feature = "diagnostics")]
    let win_bytes = crate::shadow::memory()[1];
    #[cfg(not(feature = "diagnostics"))]
    let win_bytes = 0u64;
    let shadows = crate::shadow::live_span_bytes().max(win_bytes);
    #[cfg(feature = "diagnostics")]
    let [tex_pool_mib, staging_pool_mib] = crate::pool::memory();
    #[cfg(not(feature = "diagnostics"))]
    let [tex_pool_mib, staging_pool_mib] = [0u64; 2];
    let tex_staging = crate::texture::live_staging_bytes().max(staging_pool_mib << 20);
    let tex_cache = crate::resource::KINDS[1].load(Ordering::Relaxed).max(tex_pool_mib << 20);

    ledger.set_layer_gauge(Category::CommandListAllocators, cmd_alloc, cmd_alloc, 0);
    ledger.set_layer_gauge(Category::UploadHeaps, active_uploads, active_uploads, 0);
    ledger.set_layer_gauge(Category::SpareScratch, spare_scratch, spare_scratch, 0);
    ledger.set_layer_gauge(Category::ShadowCopies, shadows, shadows, 0);
    ledger.set_layer_gauge(Category::TextureStaging, tex_staging, tex_staging, 0);
    ledger.set_layer_gauge(Category::TextureCache, tex_cache, tex_cache, 0);

    if record_timeline {
        let pm = victory_memory::os::query_process_memory().unwrap_or_default();
        let [vram_budget, vram_used, _, _] = crate::host::host()
            .and_then(|h| h.video_memory())
            .unwrap_or_default();
        let _snap = ledger.snapshot(
            crate::frame::current(),
            pm.private_bytes,
            pm.working_set_bytes,
            pm.peak_working_set_bytes,
            vram_used,
            vram_budget,
            true,
        );
    }

    static TICKS: AtomicU64 = AtomicU64::new(0);
    let tick = TICKS.fetch_add(1, Ordering::Relaxed);
    if tick.is_multiple_of(10) {
        let mode = victory_memory::PageStateMode::from_env();
        if mode.is_enabled() {
            let (events, checks, matches, mismatches, fast_skips) =
                victory_memory::global_page_table().stats.snapshot();
            tracing::info!(
                ?mode,
                events,
                checks,
                matches,
                mismatches,
                fast_skips,
                "page-state model telemetry"
            );
        }
    }
    if tick.is_multiple_of(10) && crate::shadow::gpu_patch_merge_on() {
        let ranges = crate::shadow::GPU_PATCH_MERGE_STATS[0].load(Ordering::Relaxed);
        let bytes = crate::shadow::GPU_PATCH_MERGE_STATS[1].load(Ordering::Relaxed);
        tracing::info!(
            kept_ranges = ranges,
            kept_mib = bytes >> 20,
            "Phase 4 DMC GPU patch-merge telemetry"
        );
    }
    if tick.is_multiple_of(10) && crate::shadow::lazy_readback_on() {
        let ranges = crate::shadow::LAZY_READBACK_STATS[0].load(Ordering::Relaxed);
        let bytes = crate::shadow::LAZY_READBACK_STATS[1].load(Ordering::Relaxed);
        tracing::info!(
            skipped_ranges = ranges,
            skipped_mib = bytes >> 20,
            "Phase 4 lazy readback telemetry"
        );
    }
    if tick.is_multiple_of(10) {
        let rows = victory_memory::dmc::global_relay_audit().snapshot_ranked();
        if !rows.is_empty() {
            for r in rows.iter().take(4) {
                tracing::info!(
                    reason = r.reason.as_str(),
                    calls = r.calls,
                    mib = format_args!("{:.1}", r.bytes as f64 / (1024.0 * 1024.0)),
                    cpu_ms = format_args!("{:.1}", r.cpu_ns as f64 / 1_000_000.0),
                    d3d12_copies = r.d3d12_copies,
                    wc_reads = r.wc_reads,
                    wc_mib = format_args!("{:.1}", r.wc_read_bytes as f64 / (1024.0 * 1024.0)),
                    "Phase 1B host relay attribution"
                );
            }
            for (k, a) in victory_memory::dmc::global_relay_audit().top_backings(3) {
                tracing::info!(
                    backing_id = k.backing_id,
                    offset = format_args!("{:#x}", k.offset),
                    calls = a.calls,
                    mib = format_args!("{:.1}", a.bytes as f64 / (1024.0 * 1024.0)),
                    cpu_ms = format_args!("{:.1}", a.cpu_ns as f64 / 1_000_000.0),
                    wc_tagged = a.wc_tagged,
                    "Phase 1B top relay backing"
                );
            }
        }
    }
    if tick.is_multiple_of(10) && reclaim_on() {
        let (zero_p, lz4_p, restored_p, saved_bytes) =
            victory_memory::global_restore_table().stats.snapshot();
        if zero_p > 0 || lz4_p > 0 || restored_p > 0 {
            tracing::info!(
                reclaimed_zero_pages = zero_p,
                reclaimed_lz4_pages = lz4_p,
                restored_pages = restored_p,
                saved_mib = saved_bytes >> 20,
                pressure = pressure_level().as_str(),
                "Phase 5 page reclamation telemetry"
            );
        }
    }
    let extreme = policy() == victory_memory::MemoryPolicy::ExtremeLowMemory;
    if reclaim_on()
        && crate::frame::current() >= 60
        && (extreme || pressure_level() >= victory_memory::PressureLevel::Elevated)
    {
        let budget = match pressure_level() {
            victory_memory::PressureLevel::Critical => 16_384, // up to 1024 MiB / tick
            victory_memory::PressureLevel::High => 8_192,      // up to 512 MiB / tick
            victory_memory::PressureLevel::Elevated => if extreme { 8_192 } else { 2_048 },
            victory_memory::PressureLevel::Normal => 4_096,    // proactive 256 MiB / tick in extreme-low-memory
        };
        // Bound work, not just successful reclamations. Otherwise a tick that
        // frees nothing scans every reservation on the submission thread.
        const MAX_SCAN_PAGES: usize = 256;
        static CURSOR: std::sync::Mutex<victory_memory::scan::ScanCursor> =
            std::sync::Mutex::new(victory_memory::scan::ScanCursor::new());
        let ranges = victory_memory::ledger().private_valloc_ranges();
        let windows = CURSOR.lock().unwrap_or_else(|e| e.into_inner())
            .windows(&ranges, MAX_SCAN_PAGES);
        let mut remaining = budget;
        for (base, size) in windows {
            if remaining == 0 {
                break;
            }
            // SAFETY: `private_valloc_ranges` returns only `TitleVirtualAlloc` reservations,
            // and `reclaim_cold_zero_pages_in_range` verifies `MEM_PRIVATE | MEM_COMMIT | PAGE_READWRITE`.
            let done = unsafe {
                victory_memory::os::reclaim_cold_zero_pages_in_range(
                    base as usize,
                    size as usize,
                    remaining,
                )
            };
            remaining = remaining.saturating_sub(done);
        }
    }
    if tick.is_multiple_of(10)
        && let Some(path) = trace_path
        && let Err(error) = ledger.write_trace_json(path, 128)
    {
        tracing::warn!(%error, path = %path.display(), "failed to write memory ledger trace");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        assert!(next_pressure(false, 12 * GIB, 4 * GIB));
        assert!(next_pressure(false, 3 * GIB, 16 * GIB));
        assert!(next_pressure(true, 4 * GIB, 7 * GIB));
        assert!(next_pressure(true, 6 * GIB, 5 * GIB));
        assert!(!next_pressure(true, 5 * GIB, 6 * GIB));
        assert!(!next_pressure(false, 4 * GIB, 5 * GIB));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB - 1), 512 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }
}
