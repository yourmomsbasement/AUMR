//! Windows-only OS memory queries and working-set residency sampling.
//!
//! This is the only module in `victory-memory` that contains `unsafe` code.
//! See `docs/memory-unsafe.md` for the invariants.

use windows_sys::Win32::System::JobObjects::{
    JOB_OBJECT_LIMIT_JOB_MEMORY, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
    QueryInformationJobObject,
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

#[cfg(test)]
mod tests {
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
}
