//! Windows-only OS memory queries and working-set residency sampling.
//!
//! This is the only module in `victory-memory` that contains `unsafe` code.
//! See `docs/memory-unsafe.md` for the invariants.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::JobObjects::{
    JOB_OBJECT_LIMIT_JOB_MEMORY, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
    QueryInformationJobObject,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_DECOMMIT, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    VirtualProtect,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetProcessMemoryInfo, K32QueryWorkingSetEx, PROCESS_MEMORY_COUNTERS_EX,
};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Snapshot of process memory counters from `K32GetProcessMemoryInfo`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessMemory {
    /// Committed private bytes (`PrivateUsage`).
    pub private_bytes: u64,
    /// Current working set (resident physical RAM).
    pub working_set_bytes: u64,
    /// Peak working set seen in this process.
    pub peak_working_set_bytes: u64,
    /// Pagefile commit charge (`PagefileUsage`).
    pub commit_charge_bytes: u64,
}

/// Snapshot of system-wide memory counters from `GlobalMemoryStatusEx`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemMemory {
    pub total_phys: u64,
    pub avail_phys: u64,
    pub total_commit: u64,
    pub avail_commit: u64,
}

/// Query the current process's private bytes, commit charge, and working set.
pub fn query_process_memory() -> Option<ProcessMemory> {
    // SAFETY: `PROCESS_MEMORY_COUNTERS_EX` is a plain Win32 POD struct; zeroing
    // and setting `cb` to its exact byte size satisfies `K32GetProcessMemoryInfo`.
    let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    // SAFETY: `GetCurrentProcess()` returns a valid pseudo-handle and `c` is valid for `c.cb` bytes.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) };
    (ok != 0).then_some(ProcessMemory {
        private_bytes: c.PrivateUsage as u64,
        working_set_bytes: c.WorkingSetSize as u64,
        peak_working_set_bytes: c.PeakWorkingSetSize as u64,
        commit_charge_bytes: c.PagefileUsage as u64,
    })
}

/// Query system-wide physical RAM and commit limits.
pub fn query_system_memory() -> Option<SystemMemory> {
    // SAFETY: `MEMORYSTATUSEX` is a plain Win32 POD struct; zeroing and setting
    // `dwLength` to its exact byte size satisfies `GlobalMemoryStatusEx`.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: `status` is valid for `status.dwLength` bytes.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0).then_some(SystemMemory {
        total_phys: status.ullTotalPhys,
        avail_phys: status.ullAvailPhys,
        total_commit: status.ullTotalPageFile,
        avail_commit: status.ullAvailPageFile,
    })
}

/// Query the active Windows Job Object commit limit for the current process, if any.
/// Returns `Some(limit_bytes)` when `JOB_OBJECT_LIMIT_JOB_MEMORY` or
/// `JOB_OBJECT_LIMIT_PROCESS_MEMORY` is enforced on the process's job.
pub fn query_job_commit_limit() -> Option<u64> {
    // SAFETY: `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` is a plain Win32 POD struct.
    let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: passing `null_mut()` as `hJob` queries the job associated with the
    // current process (if any); `info` is valid for `size_of_val(&info)` bytes.
    let ok = unsafe {
        QueryInformationJobObject(
            std::ptr::null_mut(),
            JobObjectExtendedLimitInformation,
            (&raw mut info).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return None;
    }
    let flags = info.BasicLimitInformation.LimitFlags;
    let mut cap: Option<u64> = None;
    if flags & JOB_OBJECT_LIMIT_JOB_MEMORY != 0 && info.JobMemoryLimit > 0 {
        cap = Some(info.JobMemoryLimit as u64);
    }
    if flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY != 0 && info.ProcessMemoryLimit > 0 {
        let p = info.ProcessMemoryLimit as u64;
        cap = Some(cap.map_or(p, |c| c.min(p)));
    }
    cap
}

/// Effective `(avail_phys, avail_commit)` bytes for this process, clamped by any
/// active Windows Job Object commit limit so pressure policies trigger BEFORE
/// hitting `ERROR_COMMITMENT_LIMIT` / `E_OUTOFMEMORY`.
pub fn effective_memory_headroom() -> Option<(u64, u64)> {
    let sys = query_system_memory()?;
    let mut avail_commit = sys.avail_commit;
    let mut avail_phys = sys.avail_phys;
    if let Some(job_cap) = query_job_commit_limit()
        && let Some(pm) = query_process_memory()
    {
        let job_rem = job_cap.saturating_sub(pm.private_bytes);
        avail_commit = avail_commit.min(job_rem);
        avail_phys = avail_phys.min(job_rem);
    }
    Some((avail_phys, avail_commit))
}

/// Estimate resident bytes in `[base, base + size)` by probing one 4 KiB page
/// every `stride` bytes (minimum 4096, default 65536) via `K32QueryWorkingSetEx`.
///
/// Batched in chunks of 512 entries so stack/heap overhead stays tiny and lock
/// hold times stay short.
pub fn sample_residency_bytes(base: usize, size: usize, stride: usize) -> u64 {
    if base == 0 || size == 0 {
        return 0;
    }
    let stride = stride.max(4096);
    const BATCH: usize = 512;
    // Each PSAPI_WORKING_SET_EX_INFORMATION entry is 2 `usize` words on x64:
    // [VirtualAddress, VirtualAttributes]. Bit 0 of VirtualAttributes is `Valid`.
    let mut entries = [[0usize; 2]; BATCH];
    let mut weights = [0u64; BATCH];
    let mut count = 0usize;
    let mut resident = 0u64;

    let flush = |entries: &mut [[usize; 2]; BATCH], weights: &[u64; BATCH], count: usize, resident: &mut u64| {
        if count == 0 {
            return;
        }
        let byte_len = (count * size_of::<[usize; 2]>()) as u32;
        // SAFETY: `entries[..count]` is a contiguous array of `PSAPI_WORKING_SET_EX_INFORMATION`
        // pairs with byte length `byte_len`, queried against `GetCurrentProcess()`.
        let ok = unsafe {
            K32QueryWorkingSetEx(GetCurrentProcess(), entries.as_mut_ptr().cast(), byte_len)
        };
        if ok != 0 {
            for i in 0..count {
                if entries[i][1] & 1 != 0 {
                    *resident = resident.saturating_add(weights[i]);
                }
            }
        }
    };

    let mut offset = 0usize;
    while offset < size {
        let weight = (size - offset).min(stride) as u64;
        entries[count] = [base.wrapping_add(offset), 0];
        weights[count] = weight;
        count += 1;
        if count == BATCH {
            flush(&mut entries, &weights, count, &mut resident);
            count = 0;
        }
        offset = offset.saturating_add(stride);
    }
    flush(&mut entries, &weights, count, &mut resident);
    resident
}

thread_local! {
    /// Per-thread recursion guard inside the Phase 5 VEH restore handler.
    /// A second fault while restoring aborts immediately with a diagnostic (never loops).
    static IN_RESTORE: Cell<bool> = const { Cell::new(false) };
}

static VEH_INSTALLED: AtomicBool = AtomicBool::new(false);
static EXTERNAL_VEH: AtomicBool = AtomicBool::new(false);
static HAS_RECLAIMED: AtomicBool = AtomicBool::new(false);

/// Inform `victory-memory` that the runtime's primary VEH handler (`watch::install`)
/// will dispatch Phase 5 restore faults directly via [`try_handle_restore_fault`]
/// in deterministic order, avoiding dual uncoordinated `AddVectoredExceptionHandler(1)`
/// registrations.
pub fn set_external_veh_dispatch() {
    EXTERNAL_VEH.store(true, Ordering::Release);
    VEH_INSTALLED.store(true, Ordering::Release);
}

/// Purge any Phase 5 reclaimed entries overlapping `[base, base + len)` before
/// `VirtualFree(MEM_RELEASE | MEM_DECOMMIT)` releases or recycles the address range.
#[inline]
pub fn purge_reclaimed_range(base: usize, len: usize) {
    if len == 0 || !HAS_RECLAIMED.load(Ordering::Acquire) {
        return;
    }
    crate::restore::global_restore_table().purge_range(base as u64, len as u64);
}

/// Install the Phase 5 lock-free VEH restore handler (idempotent).
/// If [`set_external_veh_dispatch`] was called by the GPU watch VEH, this only
/// ensures the restore table is pre-allocated without registering a second VEH.
pub fn install_restore_veh() {
    static INIT: OnceLock<()> = OnceLock::new();
    INIT.get_or_init(|| {
        // Ensure the global restore table + slab are pre-allocated BEFORE the
        // VEH handler can ever fire (no heap allocation in the handler!).
        let _ = crate::restore::global_restore_table();
        if !EXTERNAL_VEH.load(Ordering::Acquire) {
            // SAFETY: `restore_veh_handler` has the exact Win32 `PVECTORED_EXCEPTION_HANDLER`
            // signature, uses zero heap allocation, zero mutexes, and aborts on re-entry.
            unsafe {
                AddVectoredExceptionHandler(1, Some(restore_veh_handler));
            }
        }
        VEH_INSTALLED.store(true, Ordering::Release);
    });
}

/// Cold non-inlined path for LZ4 page restoration so the hot VEH handler frame
/// never allocates or zeroes 48 KiB + 64 KiB buffers on non-LZ4 faults.
/// Decompresses into a stack buffer BEFORE committing the target VA to minimize
/// visibility of uncommitted/partial bytes and guarantee decompression succeeds
/// before the page becomes accessible.
#[inline(never)]
unsafe fn restore_lz4_page(page_addr: u64, claim: &crate::restore::RestoreClaim<'_>) {
    let page_size = crate::state::PAGE_SIZE as usize;
    let mut comp_scratch = [0u8; crate::restore::MAX_COMPRESSED_LEN];
    let comp = claim.copy_compressed_into(&mut comp_scratch);
    let mut plain = [0u8; 65_536];
    if crate::compress::decompress_into(comp, &mut plain).is_err() {
        std::process::abort();
    }
    // SAFETY: `page_addr` is a 64 KiB-aligned private virtual page previously
    // decommitted by `reclaim_private_page`.
    let committed = unsafe {
        VirtualAlloc(page_addr as *mut _, page_size, MEM_COMMIT, PAGE_READWRITE)
    };
    if committed.is_null() {
        std::process::abort();
    }
    // SAFETY: `committed` is a freshly committed, writable 64 KiB page; `plain` is 64 KiB.
    unsafe {
        std::ptr::copy_nonoverlapping(plain.as_ptr(), page_addr as *mut u8, page_size);
    }
    if claim.orig_protect != 0 && claim.orig_protect != PAGE_READWRITE {
        let mut old = 0u32;
        // SAFETY: restoring the page's original Win32 protection.
        unsafe {
            VirtualProtect(page_addr as *mut _, page_size, claim.orig_protect, &mut old);
        }
    }
}

/// Commit and populate a claimed Phase 5 reclaimed page.
/// For `KIND_ZERO`, commits directly with the target protection in a single atomic
/// kernel call (100% tear-free across concurrent threads).
#[inline]
unsafe fn restore_claimed_page(page_addr: u64, claim: crate::restore::RestoreClaim<'_>) {
    let page_size = crate::state::PAGE_SIZE as usize;
    if claim.kind == crate::restore::KIND_LZ4 {
        // SAFETY: caller owns exclusive `RestoreClaim` for `page_addr`.
        unsafe { restore_lz4_page(page_addr, &claim) };
    } else {
        let target_protect = if claim.orig_protect != 0 {
            claim.orig_protect
        } else {
            PAGE_READWRITE
        };
        // SAFETY: `page_addr` is a 64 KiB-aligned private virtual page previously
        // decommitted by `reclaim_private_page`; committing with `target_protect`
        // atomically restores zero-filled PTEs in one syscall.
        let committed = unsafe {
            VirtualAlloc(page_addr as *mut _, page_size, MEM_COMMIT, target_protect)
        };
        if committed.is_null() {
            std::process::abort();
        }
    }
    claim.finish();
}

/// Lock-free, tiny-stack-frame check and restore for a faulting address.
/// Returns `true` if the fault was resolved (caller should return
/// `EXCEPTION_CONTINUE_EXECUTION`), or `false` if the address is not a Phase 5
/// reclaimed page.
pub fn try_handle_restore_fault(fault_addr: u64, access: usize) -> bool {
    if !HAS_RECLAIMED.load(Ordering::Acquire) {
        return false;
    }
    let page_addr = fault_addr & !(crate::state::PAGE_SIZE - 1);
    let table = crate::restore::global_restore_table();
    match table.try_begin_restore(page_addr) {
        crate::restore::BeginRestore::NotFound => false,
        crate::restore::BeginRestore::AlreadyRestored => restored_accessible(fault_addr, access),
        crate::restore::BeginRestore::WaitOtherThread => {
            while table.is_restoring(page_addr) {
                std::hint::spin_loop();
            }
            restored_accessible(fault_addr, access)
        }
        crate::restore::BeginRestore::Acquired(claim) => {
            let reentered = IN_RESTORE.with(|f| f.replace(true));
            if reentered {
                // Forbidden recursion inside restore handler: abort immediately.
                std::process::abort();
            }
            // SAFETY: exclusive claim on `page_addr`.
            unsafe { restore_claimed_page(page_addr, claim) };
            IN_RESTORE.with(|f| f.set(false));
            restored_accessible(fault_addr, access)
        }
    }
}

/// Query the faulting 4 KiB subpage, not the start of its 64 KiB restore page:
/// protection changes can affect only the middle of a restored allocation.
fn restored_accessible(fault_addr: u64, access: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: zero-initialized Win32 output record with its exact size.
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: VirtualQuery inspects the address without accessing its contents.
    let ok = unsafe { VirtualQuery(fault_addr as *const _, &mut mbi, size_of_val(&mbi)) };
    ok != 0 && mbi.State == MEM_COMMIT && crate::fault::protection_allows(mbi.Protect, access)
}

unsafe extern "system" fn restore_veh_handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    if info.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: Win32 guarantees `info` and `ExceptionRecord` are valid for the handler's duration.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if try_handle_restore_fault(record.ExceptionInformation[1] as u64, record.ExceptionInformation[0]) {
        EXCEPTION_CONTINUE_EXECUTION
    } else {
        EXCEPTION_CONTINUE_SEARCH
    }
}

/// Ensures any 64 KiB page in `[base, base + len)` that was decommitted by Phase 5
/// cold-page reclamation is re-committed before a Windows kernel call (e.g. `ReadFile`
/// in DirectStorage) writes into it, since kernel-mode I/O returns `ERROR_NOACCESS`
/// (998) instead of dispatching a user-mode VEH fault.
pub fn ensure_committed_if_reclaimed(base: usize, len: usize) {
    if len == 0 || !HAS_RECLAIMED.load(Ordering::Acquire) {
        return;
    }
    let table = crate::restore::global_restore_table();
    if !table.has_live_pages() {
        return;
    }
    let page_size = crate::state::PAGE_SIZE as usize;
    let start = base & !(page_size - 1);
    let end = base.saturating_add(len).div_ceil(page_size).saturating_mul(page_size);
    let mut page_addr = start;
    while page_addr < end {
        match table.try_begin_restore(page_addr as u64) {
            crate::restore::BeginRestore::NotFound
            | crate::restore::BeginRestore::AlreadyRestored => {}
            crate::restore::BeginRestore::WaitOtherThread => {
                while table.is_restoring(page_addr as u64) {
                    std::hint::spin_loop();
                }
            }
            crate::restore::BeginRestore::Acquired(claim) => {
                // SAFETY: exclusive claim on `page_addr`.
                unsafe { restore_claimed_page(page_addr as u64, claim) };
            }
        }
        page_addr = page_addr.saturating_add(page_size);
    }
}

/// Controls which cold private pages [`reclaim_private_page`] may decommit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimMode {
    /// Only decommit all-zero 64 KiB pages. `VirtualAlloc(MEM_COMMIT)` restores
    /// zero-filled PTEs atomically in the kernel, so this mode is 100% race-free
    /// even when multiple title threads concurrently touch the same page.
    ZeroOnly,
    /// Decommit both all-zero and LZ4-compressible 64 KiB pages. Only safe when
    /// no other thread can concurrently read the page while VEH decompresses it
    /// (e.g. single-threaded or quiesced regions).
    ZeroAndLz4,
}

/// Safely compress (or detect all-zero) and decommit a single private 64 KiB page
/// at `page_addr` (`VirtualFree(MEM_DECOMMIT)`), registering it in the lock-free
/// VEH restore table so any subsequent CPU access restores it byte-for-byte.
///
/// Caller MUST ensure `page_addr` is a 64 KiB-aligned **private** (non-section)
/// committed virtual page that is not leased, not pending GPU work, and not written
/// within the cooldown window.
///
/// # Safety
/// `page_addr` must point to a valid, committed 64 KiB private virtual memory page
/// belonging to this process.
pub unsafe fn reclaim_private_page(page_addr: usize, orig_protect: u32, mode: ReclaimMode) -> bool {
    // Covers snapshot, protection changes and decommit. KernelWrite holds the
    // shared side before restoration and until the I/O operation finishes.
    let Some(_exclusive) = crate::activity::try_reclaim() else { return false; };
    if !VEH_INSTALLED.load(Ordering::Acquire) {
        install_restore_veh();
    }
    let page_size = crate::state::PAGE_SIZE as usize;
    if page_addr == 0 || (page_addr & (page_size - 1)) != 0 {
        return false;
    }
    let mut old = 0u32;
    // SAFETY: mark read-only while snapshotting so concurrent writes cannot tear.
    if unsafe { VirtualProtect(page_addr as *mut _, page_size, PAGE_READONLY, &mut old) } == 0 {
        return false;
    }
    // SAFETY: caller guarantees `[page_addr, page_addr + 64 KiB)` is committed & readable.
    let slice = unsafe { std::slice::from_raw_parts(page_addr as *const u8, page_size) };
    if mode == ReclaimMode::ZeroOnly && !crate::compress::is_all_zero(slice) {
        // SAFETY: restoring `old` protection on the same page.
        unsafe { VirtualProtect(page_addr as *mut _, page_size, old, &mut old) };
        return false;
    }
    let stored = crate::restore::global_restore_table()
        .store_page(page_addr as u64, slice, orig_protect)
        .unwrap_or(false);
    if !stored {
        // Restore original protection when incompressible or table/slab full.
        // SAFETY: restoring `old` protection on the same page.
        unsafe { VirtualProtect(page_addr as *mut _, page_size, old, &mut old) };
        return false;
    }
    HAS_RECLAIMED.store(true, Ordering::Release);
    // SAFETY: page is safely stored in the lock-free restore table; decommitting
    // releases its commit charge immediately and faults into `restore_veh_handler`.
    let freed = unsafe { VirtualFree(page_addr as *mut _, page_size, MEM_DECOMMIT) };
    if freed == 0 {
        crate::restore::global_restore_table().purge_range(page_addr as u64, page_size as u64);
        unsafe { VirtualProtect(page_addr as *mut _, page_size, old, &mut old) };
        return false;
    }
    true
}

/// Scan `[base, base + size)` for committed, private `PAGE_READWRITE` 64 KiB pages
/// that are currently non-resident (cold) and all-zero, and decommit up to `budget_pages`
/// of them using [`ReclaimMode::ZeroOnly`].
///
/// Returns the number of 64 KiB pages reclaimed in this pass.
///
/// # Safety
/// `[base, base + size)` must be a title private `VirtualAlloc` reservation tracked
/// by `xmem`. `VirtualQuery` validates `MEM_PRIVATE | MEM_COMMIT | PAGE_READWRITE`
/// on every sub-region before touching any page.
pub unsafe fn reclaim_cold_zero_pages_in_range(
    base: usize,
    size: usize,
    budget_pages: usize,
) -> usize {
    use windows_sys::Win32::System::Memory::{MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if base == 0 || size == 0 || budget_pages == 0 {
        return 0;
    }
    let ps = crate::state::PAGE_SIZE as usize;
    let end = base.saturating_add(size);
    let mut at = (base + ps - 1) & !(ps - 1);
    let mut reclaimed = 0usize;

    while at + ps <= end && reclaimed < budget_pages {
        // SAFETY: plain VirtualQuery on this process's virtual address space.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(at as *const _, &mut mbi, size_of_val(&mbi)) } == 0 {
            break;
        }
        let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize).min(end);
        if mbi.State == MEM_COMMIT && mbi.Type == MEM_PRIVATE && mbi.Protect == PAGE_READWRITE {
            let mut p = at;
            while p + ps <= region_end && reclaimed < budget_pages {
                // Only inspect pages that are not currently resident in working set
                // (probing 1 page via K32QueryWorkingSetEx avoids faulting cold pages in
                // unless we actually intend to check/reclaim them).
                if sample_residency_bytes(p, ps, ps) == 0 {
                    // SAFETY: verified `MEM_PRIVATE | MEM_COMMIT | PAGE_READWRITE` above.
                    if unsafe { reclaim_private_page(p, PAGE_READWRITE, ReclaimMode::ZeroOnly) } {
                        reclaimed += 1;
                    }
                }
                p += ps;
            }
        }
        let next = (region_end + ps - 1) & !(ps - 1);
        if next <= at {
            break;
        }
        at = next;
    }
    reclaimed
}

#[cfg(test)]
mod tests {
    // Reclamation is opportunistic: parallel I/O or another reclaim may own
    // the exclusion. Tests expecting a reclaim retry that transient refusal.
    unsafe fn reclaim_when_idle(at: usize, protection: u32, mode: super::ReclaimMode) -> bool {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            // SAFETY: forwards the test caller's exclusive allocation ownership.
            if unsafe { super::reclaim_private_page(at, protection, mode) } { return true; }
            if std::time::Instant::now() >= until { return false; }
            std::thread::yield_now();
        }
    }

    use super::*;

    #[test]
    fn process_and_system_queries_succeed() {
        let pm = query_process_memory().expect("process memory query");
        assert!(pm.working_set_bytes > 0);
        let sm = query_system_memory().expect("system memory query");
        assert!(sm.total_phys > 0);
    }

    #[test]
    fn sample_residency_detects_touched_heap_buffer() {
        let buf = vec![0xA5u8; 256 * 1024];
        let res = sample_residency_bytes(buf.as_ptr() as usize, buf.len(), 65536);
        assert!(res >= 65536, "expected touched buffer to be resident, got {res}");
    }

    #[test]
    fn veh_decommit_and_restore_roundtrip_byte_exact() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};
        let ps = crate::state::PAGE_SIZE as usize;
        let total = ps * 4;
        // SAFETY: reserving and committing 4 private 64 KiB pages for this test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), total, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!base.is_null());
        let ptr = base as *mut u8;

        // Page 0: all zeros; Pages 1..3: distinct compressible patterns.
        let mut expected = vec![0u8; total];
        for p in 1..4 {
            for i in 0..ps {
                let v = ((i / 16).wrapping_add(p * 37) ^ (i & 7)) as u8;
                expected[p * ps + i] = v;
                // SAFETY: within committed test allocation.
                unsafe { *ptr.add(p * ps + i) = v };
            }
        }

        for p in 0..4 {
            // SAFETY: valid private 64 KiB page.
            assert!(unsafe {
                reclaim_when_idle(ptr as usize + p * ps, PAGE_READWRITE, ReclaimMode::ZeroAndLz4)
            });
        }

        // Read all 4 pages directly -> triggers real Win32 VEH restore!
        // SAFETY: VEH restores each page on fault before returning execution.
        let actual = unsafe { std::slice::from_raw_parts(ptr, total) };
        assert_eq!(actual, expected.as_slice());

        // Verify pages are writable again after restore.
        // SAFETY: restored with PAGE_READWRITE.
        unsafe {
            *ptr.add(ps) = 0xFE;
            assert_eq!(*ptr.add(ps), 0xFE);
            VirtualFree(base, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn veh_concurrent_8_threads_faulting_same_reclaimed_zero_pages() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};
        let ps = crate::state::PAGE_SIZE as usize;
        let pages = 64usize;
        let total = ps * pages;
        // SAFETY: reserving and committing 64 private 64 KiB pages for this test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), total, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!base.is_null());
        let base_addr = base as usize;

        for p in 0..pages {
            // SAFETY: valid private 64 KiB zero page.
            assert!(unsafe {
                reclaim_when_idle(base_addr + p * ps, PAGE_READWRITE, ReclaimMode::ZeroOnly)
            });
        }

        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let b = barrier.clone();
                std::thread::spawn(move || {
                    b.wait();
                    for p in 0..pages {
                        for i in (0..ps).step_by(257) {
                            // SAFETY: VEH commits zero-filled PTE atomically across threads.
                            let got = unsafe { *((base_addr + p * ps + i) as *const u8) };
                            assert_eq!(got, 0, "mismatch at page {p} offset {i}");
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }

        // SAFETY: freeing test allocation after all threads joined.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
mod protection_regressions {
    use super::*;
    #[test]
    fn restored_subpage_protection_is_respected() {
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, MEM_RELEASE, PAGE_NOACCESS};
        // SAFETY: private test reservation retained until the end of the test.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!p.is_null());
        let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            // SAFETY: exclusive ownership of a committed 64 KiB private page.
            // Reclamation may temporarily be excluded by parallel I/O tests.
            if unsafe { reclaim_private_page(p as usize, PAGE_READWRITE, ReclaimMode::ZeroOnly) } { break; }
            assert!(std::time::Instant::now() < until, "reclamation remained busy");
            std::thread::yield_now();
        }
        assert!(try_handle_restore_fault(p as u64, 0));
        let middle = p as usize + 4096;
        let mut old = 0;
        // SAFETY: changes only the second OS page of our live allocation.
        assert_ne!(unsafe { VirtualProtect(middle as *const _, 4096, PAGE_READONLY, &mut old) }, 0);
        assert!(try_handle_restore_fault(middle as u64, 0));
        for _ in 0..10 { assert!(!try_handle_restore_fault(middle as u64, 1)); }
        assert!(!try_handle_restore_fault(p as u64, 8));
        // SAFETY: same live subpage as above.
        assert_ne!(unsafe { VirtualProtect(middle as *const _, 4096, PAGE_NOACCESS, &mut old) }, 0);
        assert!(!try_handle_restore_fault(middle as u64, 0));
        purge_reclaimed_range(p as usize, 65536);
        // SAFETY: test owns the reservation and no users remain.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    }
}
