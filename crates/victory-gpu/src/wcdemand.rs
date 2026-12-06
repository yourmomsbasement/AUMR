//! Demand-committed write-combined heap (`VICTORY_WC_DEMAND`, default on when
//! build hooks are installed; `=0` keeps eager commit).
//!
//! The title normally commits its entire write-combined heap up front at boot
//! (~2.2 GiB on Series X). With the allocator's alloc/free entries detoured,
//! `XMemVirtualAlloc` reserves the heap without `MEM_COMMIT` (enlarged to
//! 3.75 GiB virtual so higher render resolutions never OOM), commits pages as
//! allocations are handed out ([`allocated`]), and decommits whole unshared
//! pages on free ([`freeing`]). A vectored exception handler commits any stray
//! access outside a live allocation so reads after free never crash.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_DECOMMIT, VirtualAlloc, VirtualFree};

const PAGE: usize = 4096;

/// `(kind, flags, protect)` tuple of the title's write-combined heap reservation.
const WC_HEAP: (u32, u64, u32) = (0x2000_3000, 0x283, 0x2404);

/// Title allocator object address, 0 until [`arm`].
static ALLOCATOR: AtomicUsize = AtomicUsize::new(0);
/// Reserved range `[base, end)` and host page protection, 0 until [`reserved`].
static RANGE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static PROTECT: AtomicUsize = AtomicUsize::new(0);
/// Live allocations keyed by address -> length.
static LIVE: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());
/// `[committed_now, committed_peak, veh_faults, commit_failures, commits, decommits]`.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

#[inline]
pub fn enabled() -> bool {
    crate::toggled!("VICTORY_WC_DEMAND")
}

/// Arms demand-commit for the write-combined heap allocator at `allocator`.
/// Must be called before title code runs.
pub fn arm(allocator: usize) {
    if enabled() {
        ALLOCATOR.store(allocator, Relaxed);
    }
}

/// Returns `true` if an `XMemVirtualAlloc` call matches the write-combined heap
/// and should be reserved without `MEM_COMMIT`.
pub fn on_demand(kind: u32, flags: u64, protect: u32) -> bool {
    ALLOCATOR.load(Relaxed) != 0 && (kind, flags, protect) == WC_HEAP
}

/// Records the reserved write-combined heap `[base, base + len)` and installs
/// the VEH safety net for accesses outside live allocations.
pub fn reserved(base: usize, len: usize, protect: u32) {
    PROTECT.store(protect as usize, Relaxed);
    RANGE[1].store(base + len, Relaxed);
    RANGE[0].store(base, Relaxed);
    install_veh();
    tracing::info!(
        base = format_args!("{base:#x}"),
        mb = len >> 20,
        "wcdemand: write-combined heap reserved on demand (0 MB committed up front)"
    );
}

#[inline]
fn in_range(at: usize) -> bool {
    let base = RANGE[0].load(Relaxed);
    base != 0 && base <= at && at < RANGE[1].load(Relaxed)
}

fn live() -> std::sync::MutexGuard<'static, BTreeMap<usize, usize>> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Commits pages for `[at, at + len)` handed out by `allocator`.
pub fn allocated(allocator: usize, at: usize, len: usize) {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return;
    }
    let len = len.max(1);
    let (from, to) = (at & !(PAGE - 1), (at + len).next_multiple_of(PAGE));
    let mut live = live();
    live.insert(at, len);
    // SAFETY: pages inside the reserved heap; committing already-committed pages is a no-op.
    let done = unsafe { VirtualAlloc(from as *const _, to - from, MEM_COMMIT, PROTECT.load(Relaxed) as u32) };
    COUNTS[4].fetch_add(1, Relaxed);
    if done.is_null() {
        let error = std::io::Error::last_os_error();
        COUNTS[3].fetch_add(1, Relaxed);
        tracing::error!(
            at = format_args!("{at:#x}"),
            len,
            %error,
            "wcdemand: failed to commit write-combined heap allocation"
        );
        return;
    }
    let now = COUNTS[0].fetch_add((to - from) as u64, Relaxed) + (to - from) as u64;
    COUNTS[1].fetch_max(now, Relaxed);
}

/// Decommits whole 4 KiB pages of `at` not shared with any neighbouring live allocation.
pub fn freeing(allocator: usize, at: usize) {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return;
    }
    let mut live = live();
    let Some(len) = live.remove(&at) else {
        return;
    };
    let below = live.range(..at).next_back().map_or(0, |(&a, &n)| a + n);
    let above = live.range(at..).next().map_or(usize::MAX, |(&a, _)| a);
    let from = (at & !(PAGE - 1)).max(below.next_multiple_of(PAGE));
    let to = (at + len).next_multiple_of(PAGE).min(above & !(PAGE - 1));
    let span = ((at + len).next_multiple_of(PAGE) - (at & !(PAGE - 1))) as u64;
    COUNTS[0].fetch_sub(span, Relaxed);
    if from < to {
        crate::watch::title_memory_freed(from, to - from);
        // SAFETY: whole pages inside the reserved heap not reached by any live allocation;
        // the title allocator has not reclaimed `at` yet so no concurrent allocation can reuse them.
        unsafe { VirtualFree(from as *mut _, to - from, MEM_DECOMMIT) };
        COUNTS[5].fetch_add(1, Relaxed);
    }
}

/// Periodic diagnostic summary of demand-committed write-combined heap usage.
pub(crate) fn log_stats_if_due() {
    if RANGE[0].load(Relaxed) == 0 {
        return;
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let now = std::time::Instant::now();
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = *last
            && now.duration_since(prev) < std::time::Duration::from_secs(10)
        {
            return;
        }
        *last = Some(now);
    }
    let committed_mb = COUNTS[0].load(Relaxed) as f64 / (1024.0 * 1024.0);
    let peak_mb = COUNTS[1].load(Relaxed) as f64 / (1024.0 * 1024.0);
    let veh = COUNTS[2].load(Relaxed);
    let fails = COUNTS[3].load(Relaxed);
    let commits = COUNTS[4].swap(0, Relaxed);
    let decommits = COUNTS[5].swap(0, Relaxed);
    tracing::info!(
        "wcdemand: committed={committed_mb:.1} MB (peak {peak_mb:.1} MB), \
         commits={commits}, decommits={decommits}, veh_faults={veh}, fails={fails}"
    );
}

fn install_veh() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn outside(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: system-provided exception pointers during VEH dispatch.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let (what, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
        if what > 1 || !in_range(at) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let page = at & !(PAGE - 1);
        // SAFETY: page inside the reserved write-combined heap.
        if unsafe { VirtualAlloc(page as *const _, PAGE, MEM_COMMIT, PROTECT.load(Relaxed) as u32) }.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if COUNTS[2].fetch_add(1, Relaxed) < 8 {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                code = format_args!("{:#x}", r.ExceptionAddress as usize),
                write = what == 1,
                "wcdemand: committed stray access outside live write-combined allocation"
            );
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: registers a VEH that only commits pages within our reserved range.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(outside));
    });
}
