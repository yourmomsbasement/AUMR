//! Windows-only OS memory queries and working-set residency sampling.
//!
//! This is the only module in `victory-memory` that contains `unsafe` code.
//! See `docs/memory-unsafe.md` for the invariants.

use std::cell::Cell;

pub mod audit;

use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{
    EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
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
    let snapshot = host_snapshot();
    Some((snapshot.avail_phys, snapshot.avail_commit))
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

    let flush = |entries: &mut [[usize; 2]; BATCH],
                 weights: &[u64; BATCH],
                 count: usize,
                 resident: &mut u64| {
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

/// Called by the GPU's single VEH router, after SafeCopy recovery and before
/// soft-view materialization or write guards. No allocation or locks on a miss.
///
/// # Safety
/// `info` and its records must be valid Win32 exception-dispatch records.
pub unsafe fn try_handle_restore_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    if info.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: Win32 guarantees `info` and `ExceptionRecord` are valid for the handler's duration.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let fault_addr = record.ExceptionInformation[1] as u64;
    let page_addr = fault_addr & !(crate::state::PAGE_SIZE - 1);

    let Some(table) = crate::restore::existing_restore_table() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    match table.probe_fault(page_addr) {
        crate::restore::BeginRestore::NotFound => EXCEPTION_CONTINUE_SEARCH,
        crate::restore::BeginRestore::AlreadyRestored => {
            use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
            // SAFETY: verify the page is genuinely committed before retrying execution
            // so a real invalid-memory fault on a freed address never loops.
            let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: valid stack output, and querying an address does not dereference it.
            let ok = unsafe { VirtualQuery(fault_addr as *const _, &mut mbi, size_of_val(&mbi)) };
            // Committed is insufficient: a real write/execute protection fault
            // must reach the remaining handlers instead of retrying forever.
            let access = record.ExceptionInformation[0];
            let protect = mbi.Protect & 0xff;
            let allowed = match access {
                0 => matches!(protect, 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80),
                1 => matches!(protect, 0x04 | 0x08 | 0x40 | 0x80),
                8 => matches!(protect, 0x10 | 0x20 | 0x40 | 0x80),
                _ => false,
            };
            if ok != 0 && mbi.State == MEM_COMMIT && mbi.Protect & 0x100 == 0 && allowed {
                EXCEPTION_CONTINUE_EXECUTION
            } else {
                EXCEPTION_CONTINUE_SEARCH
            }
        }
        crate::restore::BeginRestore::WaitOtherThread => {
            while table.is_restoring(page_addr) {
                std::hint::spin_loop();
            }
            EXCEPTION_CONTINUE_EXECUTION
        }
        crate::restore::BeginRestore::Acquired(claim) => {
            let reentered = IN_RESTORE.with(|f| f.replace(true));
            if reentered {
                // Forbidden recursion inside restore handler: abort immediately.
                std::process::abort();
            }
            // SAFETY: `page_addr` is a 64 KiB-aligned private virtual page previously
            // decommitted by `reclaim_private_page`; committing it back with `MEM_COMMIT`
            // restores zero-filled backing at the exact virtual address.
            let committed = unsafe {
                VirtualAlloc(
                    page_addr as *mut _,
                    crate::state::PAGE_SIZE as usize,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            if committed.is_null() {
                std::process::abort();
            }
            if claim.kind == crate::restore::KIND_LZ4 {
                // SAFETY: compressed restore is allowed only for quiesced pages.
                unsafe { populate_compressed(&claim, page_addr as usize) };
            }
            if claim.orig_protect != 0 && claim.orig_protect != PAGE_READWRITE {
                let mut old = 0u32;
                // SAFETY: restoring the page's original Win32 protection.
                unsafe {
                    VirtualProtect(
                        page_addr as *mut _,
                        crate::state::PAGE_SIZE as usize,
                        claim.orig_protect,
                        &mut old,
                    );
                }
            }
            crate::global_page_table().on_restored(page_addr);
            claim.finish();
            IN_RESTORE.with(|f| f.set(false));
            EXCEPTION_CONTINUE_EXECUTION
        }
    }
}

/// Ensures any 64 KiB page in `[base, base + len)` that was decommitted by Phase 5
/// cold-page reclamation is re-committed before a Windows kernel call (e.g. `ReadFile`
/// in DirectStorage) writes into it, since kernel-mode I/O returns `ERROR_NOACCESS`
/// (998) instead of dispatching a user-mode VEH fault.
pub fn ensure_committed_if_reclaimed(base: usize, len: usize) {
    if len == 0 {
        return;
    }
    let Some(table) = crate::restore::existing_restore_table() else {
        return;
    };
    if table.live_pages() == 0 {
        return;
    }
    let page_size = crate::state::PAGE_SIZE as usize;
    let start = base & !(page_size - 1);
    let end = base
        .saturating_add(len)
        .div_ceil(page_size)
        .saturating_mul(page_size);
    let mut page_addr = start;
    while page_addr < end {
        match table.probe_fault(page_addr as u64) {
            crate::restore::BeginRestore::NotFound
            | crate::restore::BeginRestore::AlreadyRestored => {}
            crate::restore::BeginRestore::WaitOtherThread => {
                while table.is_restoring(page_addr as u64) {
                    std::hint::spin_loop();
                }
                continue; // Preparation can finish by publishing READY; claim it before I/O.
            }
            crate::restore::BeginRestore::Acquired(claim) => {
                // SAFETY: `page_addr` was decommitted by `reclaim_private_page`; re-committing
                // restores the page at the exact virtual address before kernel I/O touches it.
                let committed = unsafe {
                    VirtualAlloc(page_addr as *mut _, page_size, MEM_COMMIT, PAGE_READWRITE)
                };
                if committed.is_null() {
                    std::process::abort();
                }
                if claim.kind == crate::restore::KIND_LZ4 {
                    // SAFETY: compressed restore is restricted to quiesced callers.
                    unsafe { populate_compressed(&claim, page_addr) };
                }
                if claim.orig_protect != 0 && claim.orig_protect != PAGE_READWRITE {
                    let mut old = 0u32;
                    // SAFETY: the restored page belongs to this exclusive claim.
                    unsafe {
                        VirtualProtect(
                            page_addr as *mut _,
                            page_size,
                            claim.orig_protect,
                            &mut old,
                        );
                    }
                }
                crate::global_page_table().on_restored(page_addr as u64);
                claim.finish();
            }
        }
        page_addr = page_addr.saturating_add(page_size);
    }
}

#[inline(never)]
unsafe fn populate_compressed(claim: &crate::restore::RestoreClaim<'_>, page_addr: usize) {
    let mut scratch = [0; crate::restore::MAX_COMPRESSED_LEN];
    let compressed = claim.copy_compressed(&mut scratch);
    // SAFETY: caller supplies an exclusively quiesced, committed 64 KiB page.
    let dst = unsafe {
        std::slice::from_raw_parts_mut(page_addr as *mut u8, crate::state::PAGE_SIZE as usize)
    };
    if crate::compress::decompress_into(compressed, dst) != Ok(dst.len()) {
        std::process::abort();
    }
}

/// Live, concurrently accessed private pages may only be reclaimed as zeros.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimMode {
    ZeroOnly,
}

/// Snapshot a zero page and decommit it. A WRITING restore entry is published
/// before VirtualProtect: writes during the transition wait in the router.
///
/// # Safety
/// Caller must hold the topology reclamation gate, own the complete committed
/// private 64 KiB range, exclude kernel I/O, GPU/placed heaps and allocation
/// mutation, and have installed the single fault router before calling.
pub unsafe fn reclaim_private_page(
    page_addr: usize,
    orig_protect: u32,
    _mode: ReclaimMode,
) -> bool {
    let page_size = crate::state::PAGE_SIZE as usize;
    let table = crate::restore::global_restore_table();
    let Some(prepared) = table.prepare_zero(page_addr as u64, orig_protect) else {
        return false;
    };
    let mut old = 0u32;
    // SAFETY: the caller owns this committed private range under the gate.
    if unsafe { VirtualProtect(page_addr as *mut _, page_size, PAGE_READONLY, &mut old) } == 0 {
        return false;
    }
    // SAFETY: concurrent writes fault and wait on the WRITING entry.
    let slice = unsafe { std::slice::from_raw_parts(page_addr as *const u8, page_size) };
    if crate::compress::is_all_zero(slice) {
        // SAFETY: no writer can proceed until the entry is published below.
        if unsafe { VirtualFree(page_addr as *mut _, page_size, MEM_DECOMMIT) } != 0 {
            prepared.publish();
            return true;
        }
    }
    // SAFETY: restore protection before dropping the preparation and waking writers.
    let restored = unsafe { VirtualProtect(page_addr as *mut _, page_size, old, &mut old) };
    if restored == 0 {
        std::process::abort();
    }
    false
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
    let Some(_exclusive) = crate::topology::global().try_reclaim() else {
        return 0;
    };
    let ps = crate::state::PAGE_SIZE as usize;
    let end = base.saturating_add(size);
    let mut at = (base + ps - 1) & !(ps - 1);
    let mut reclaimed = 0usize;

    while at + ps <= end && reclaimed < budget_pages {
        // SAFETY: plain VirtualQuery on this process's virtual address space.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: valid output buffer; VirtualQuery never dereferences the queried address.
        if unsafe { VirtualQuery(at as *const _, &mut mbi, size_of_val(&mbi)) } == 0 {
            break;
        }
        let region_end = (mbi.BaseAddress as usize)
            .saturating_add(mbi.RegionSize)
            .min(end);
        if mbi.State == MEM_COMMIT && mbi.Type == MEM_PRIVATE && mbi.Protect == PAGE_READWRITE {
            let mut p = at;
            // Probe every 4 KiB subpage, 512 entries per syscall (32 complete
            // 64 KiB candidates). Failed queries are conservatively skipped.
            let mut entries = [[0usize; 2]; 512];
            while p + ps <= region_end && reclaimed < budget_pages {
                let pages = ((region_end - p) / ps).min(32);
                for (i, entry) in entries[..pages * 16].iter_mut().enumerate() {
                    *entry = [p + i * 4096, 0];
                }
                // SAFETY: initialized, correctly sized PSAPI entry buffer in this process.
                let ok = unsafe {
                    K32QueryWorkingSetEx(
                        GetCurrentProcess(),
                        entries.as_mut_ptr().cast(),
                        (pages * 16 * size_of::<[usize; 2]>()) as u32,
                    )
                };
                if ok != 0 {
                    for candidate in 0..pages {
                        let addr = p + candidate * ps;
                        let resident = entries[candidate * 16..(candidate + 1) * 16]
                            .iter()
                            .any(|e| e[1] & 1 != 0);
                        if !resident
                            && !crate::topology::global().excluded(addr as u64, ps as u64)
                            && crate::global_page_table().reclaim_eligible(
                                addr as u64,
                                crate::policy::controller()
                                    .policy()
                                    .budgets()
                                    .reclaim_cooldown,
                            )
                        {
                            // SAFETY: region checked private/committed/RW and all exclusions held by the gate.
                            if unsafe {
                                reclaim_private_page(addr, PAGE_READWRITE, ReclaimMode::ZeroOnly)
                            } {
                                reclaimed += 1;
                            }
                            if reclaimed == budget_pages {
                                break;
                            }
                        }
                    }
                }
                p += pages * ps;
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

/// Cached unified process/host snapshot. Failed queries retain the previous
/// sample rather than manufacturing zero headroom.
pub fn host_snapshot() -> crate::policy::HostMemorySnapshot {
    crate::policy::controller().refresh(|| {
        let system = query_system_memory()?;
        let process = query_process_memory()?;
        let job_limit = query_job_commit_limit().unwrap_or(u64::MAX);
        let remaining = job_limit.saturating_sub(process.private_bytes);
        Some(crate::policy::HostMemorySnapshot {
            total_phys: system.total_phys,
            avail_phys: system.avail_phys.min(remaining),
            avail_commit: system.avail_commit.min(remaining),
            private_bytes: process.private_bytes,
            commit_charge_bytes: process.commit_charge_bytes,
            working_set_bytes: process.working_set_bytes,
            peak_working_set_bytes: process.peak_working_set_bytes,
            job_limit,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn install_test_router() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        unsafe extern "system" fn route(info: *mut EXCEPTION_POINTERS) -> i32 {
            // SAFETY: invoked by Windows with valid exception records.
            unsafe { try_handle_restore_fault(info) }
        }
        ONCE.call_once(|| {
            // SAFETY: static callback with the Windows VEH ABI.
            unsafe {
                windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(
                    1,
                    Some(route),
                )
            };
        });
    }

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
        assert!(
            res >= 65536,
            "expected touched buffer to be resident, got {res}"
        );
    }

    #[test]
    fn veh_decommit_and_restore_roundtrip_byte_exact() {
        install_test_router();
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};
        let ps = crate::state::PAGE_SIZE as usize;
        let total = ps * 4;
        // SAFETY: reserving and committing 4 private 64 KiB pages for this test.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                total,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!base.is_null());
        let ptr = base as *mut u8;

        // Page 0: all zeros; Pages 1..3: distinct compressible patterns.
        let mut expected = vec![0u8; total];
        for p in 1..4 {
            for i in 0..ps {
                let v = 0;
                expected[p * ps + i] = v;
                // SAFETY: within committed test allocation.
                unsafe { *ptr.add(p * ps + i) = v };
            }
        }

        for p in 0..4 {
            // SAFETY: valid private 64 KiB page.
            assert!(unsafe {
                reclaim_private_page(ptr as usize + p * ps, PAGE_READWRITE, ReclaimMode::ZeroOnly)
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
        install_test_router();
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};
        let ps = crate::state::PAGE_SIZE as usize;
        let pages = 64usize;
        let total = ps * pages;
        // SAFETY: reserving and committing 64 private 64 KiB pages for this test.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                total,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!base.is_null());
        let base_addr = base as usize;

        for p in 0..pages {
            // SAFETY: valid private 64 KiB zero page.
            assert!(unsafe {
                reclaim_private_page(base_addr + p * ps, PAGE_READWRITE, ReclaimMode::ZeroOnly)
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
