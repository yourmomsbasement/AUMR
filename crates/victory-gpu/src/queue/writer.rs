//! Who writes the values the submit lane stands at (`VICTORY_CATCH_WRITER=1`;
//! off by default): a hardware data breakpoint on up to four such addresses
//! ([`arm`], the first waits for memory our own writes did not meet that kept
//! the lane idle 3 ms or more), on every thread of the process at that
//! moment. Each write traps after the instruction that made it; the handler
//! counts the instruction's address, the thread and the value written, and
//! the line ([`log`]) names them by module and offset.
//!
//! Threads made after an address is armed are not watched, and a write the
//! process makes on the title's behalf (a store a fault handler of ours
//! carries out, `crate::titlewrite`) is counted at our instruction, not the
//! title's.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

use windows_sys::Win32::Foundation::{CloseHandle, EXCEPTION_SINGLE_STEP, INVALID_HANDLE_VALUE, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, CONTEXT, CONTEXT_DEBUG_REGISTERS_AMD64, EXCEPTION_CONTINUE_EXECUTION,
    EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS, GetThreadContext, SetThreadContext,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT,
    THREAD_SET_CONTEXT, THREAD_SUSPEND_RESUME,
};

pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CATCH_WRITER").is_some_and(|v| v == "1"))
}

/// The addresses armed, one per debug register (0: free).
static ARMED: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
/// Threads armed, the last time.
static THREADS: AtomicU32 = AtomicU32::new(0);

/// Writes caught: the instruction after each (0: free), the register, the
/// last thread, the last value, how many since the last line.
struct Hit {
    rip: AtomicUsize,
    register: AtomicUsize,
    thread: AtomicU32,
    value: AtomicU64,
    count: AtomicU64,
}

const HITS: usize = 32;
static HIT: [Hit; HITS] = [const {
    Hit {
        rip: AtomicUsize::new(0),
        register: AtomicUsize::new(0),
        thread: AtomicU32::new(0),
        value: AtomicU64::new(0),
        count: AtomicU64::new(0),
    }
}; HITS];

/// `GetThreadContext` wants a 16-byte aligned context.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// Watches `address` (8 bytes, aligned) for writes, if a register is free
/// and it is not watched yet.
pub(super) fn arm(address: usize) {
    if !on() || address == 0 || address % 8 != 0 || ARMED.iter().any(|a| a.load(Relaxed) == address) {
        return;
    }
    let Some(free) = ARMED.iter().position(|a| a.compare_exchange(0, address, Relaxed, Relaxed).is_ok()) else {
        return;
    };
    install();
    let addresses: [usize; 4] = std::array::from_fn(|i| ARMED[i].load(Relaxed));
    // (On a thread of its own: it sets the registers of every other thread,
    // the one that asked among them.)
    let _ = std::thread::Builder::new().name("victory-catch-writer".into()).spawn(move || {
        let n = set_everywhere(&addresses);
        THREADS.store(n, Relaxed);
        tracing::info!(address = format_args!("{address:#x}"), register = free, threads = n, "VICTORY_CATCH_WRITER: armed");
    });
}

/// Sets the debug registers of every thread of the process but this one to
/// watch `addresses` for writes of 8 bytes; how many were set.
fn set_everywhere(addresses: &[usize; 4]) -> u32 {
    // SAFETY: plain queries and a snapshot of this process's threads.
    let (me, process, snapshot) =
        unsafe { (GetCurrentThreadId(), GetCurrentProcessId(), CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)) };
    if snapshot == INVALID_HANDLE_VALUE {
        return 0;
    }
    let mut ids = Vec::new();
    // SAFETY: zeroed is valid for the plain-data entry; its size is set.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: the snapshot and an entry of the size given.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process && entry.th32ThreadID != me {
            ids.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: the snapshot's handle.
    unsafe { CloseHandle(snapshot) };
    // Dr7: local enable of each armed register, written (01), 8 bytes (10).
    let mut dr7 = 0u64;
    for (i, &a) in addresses.iter().enumerate() {
        if a != 0 {
            dr7 |= 1 << (2 * i);
            dr7 |= 0b1001 << (16 + 4 * i);
        }
    }
    let mut set = 0;
    for id in ids {
        // SAFETY: a thread of our own process; closed below.
        let thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT, 0, id) };
        if thread.is_null() {
            continue;
        }
        // SAFETY: an open thread, suspended while its context is changed;
        // a zeroed context with the flags that say which part is asked.
        unsafe {
            if SuspendThread(thread) != u32::MAX {
                let mut context: Aligned = std::mem::zeroed();
                context.0.ContextFlags = CONTEXT_DEBUG_REGISTERS_AMD64;
                if GetThreadContext(thread, &mut context.0) != 0 {
                    context.0.Dr0 = addresses[0] as u64;
                    context.0.Dr1 = addresses[1] as u64;
                    context.0.Dr2 = addresses[2] as u64;
                    context.0.Dr3 = addresses[3] as u64;
                    context.0.Dr7 = dr7;
                    if SetThreadContext(thread, &context.0) != 0 {
                        set += 1;
                    }
                }
                ResumeThread(thread);
            }
            CloseHandle(thread);
        }
    }
    set
}

fn install() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler touches only the counters here.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_trap));
    });
}

unsafe extern "system" fn on_trap(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes the exception being dispatched.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    if record.ExceptionCode != EXCEPTION_SINGLE_STEP as NTSTATUS || context.Dr6 & 0xf == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let register = (context.Dr6 & 0xf).trailing_zeros() as usize;
    context.Dr6 = 0;
    let rip = record.ExceptionAddress as usize;
    let address = ARMED[register].load(Relaxed);
    // SAFETY: an armed address, 8 bytes the thread just wrote.
    let value = if address != 0 { unsafe { (address as *const u64).read_volatile() } } else { 0 };
    // SAFETY: a plain query.
    let thread = unsafe { GetCurrentThreadId() };
    for hit in &HIT {
        let was = hit.rip.load(Relaxed);
        if was == rip || (was == 0 && hit.rip.compare_exchange(0, rip, Relaxed, Relaxed).is_ok()) {
            hit.register.store(register, Relaxed);
            hit.thread.store(thread, Relaxed);
            hit.value.store(value, Relaxed);
            hit.count.fetch_add(1, Relaxed);
            break;
        }
    }
    EXCEPTION_CONTINUE_EXECUTION
}

/// The module `address` lies in, and where in it.
fn module(address: usize) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
        GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    let mut path = [0u16; 260];
    // SAFETY: an address, no name; plain queries.
    unsafe {
        let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        if GetModuleHandleExW(flags, address as *const u16, &mut module) == 0 {
            return format!("{address:#x}");
        }
        let len = GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) as usize;
        let path = String::from_utf16_lossy(&path[..len]);
        let file = path.rsplit('\\').next().unwrap_or("?").to_string();
        format!("{file}+{:#x}", address - module as usize)
    }
}

/// For the lane's line.
pub(super) fn log(frames: f64) {
    if !on() || ARMED.iter().all(|a| a.load(Relaxed) == 0) {
        return;
    }
    let armed: Vec<String> = ARMED.iter().map(|a| format!("{:#x}", a.load(Relaxed))).collect();
    let mut lines = Vec::new();
    for hit in &HIT {
        let rip = hit.rip.load(Relaxed);
        let n = hit.count.swap(0, Relaxed);
        if rip == 0 || n == 0 {
            continue;
        }
        lines.push(format!(
            "{} wrote register {}'s address {:.2} times a frame (last by thread {}, value {:#x})",
            module(rip),
            hit.register.load(Relaxed),
            n as f64 / frames,
            hit.thread.load(Relaxed),
            hit.value.load(Relaxed)
        ));
    }
    tracing::info!(
        "VICTORY_CATCH_WRITER: watching {} on {} threads; {}",
        armed.join(", "),
        THREADS.load(Relaxed),
        if lines.is_empty() { "no writes caught since the last line".into() } else { lines.join("; ") }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thread that writes a watched value is caught at its instruction,
    /// with the value it wrote; once the registers are cleared, not again.
    #[test]
    fn a_write_on_another_thread_is_caught() {
        static VALUE: AtomicU64 = AtomicU64::new(0);
        let address = &VALUE as *const AtomicU64 as usize;
        let (go, wait) = std::sync::mpsc::channel::<u64>();
        let (done, finished) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            while let Ok(v) = wait.recv() {
                // SAFETY: a static of ours.
                unsafe { (address as *mut u64).write_volatile(v) };
                done.send(()).unwrap();
            }
        });
        install();
        let count = || HIT.iter().filter(|h| h.value.load(Relaxed) == 0x5eed).map(|h| h.count.load(Relaxed)).sum::<u64>();
        let before = count();
        assert!(set_everywhere(&[0, 0, 0, address]) > 0);
        ARMED[3].store(address, Relaxed);
        go.send(0x5eed).unwrap();
        finished.recv().unwrap();
        assert_eq!(count(), before + 1, "the write was caught");
        set_everywhere(&[0; 4]);
        ARMED[3].store(0, Relaxed);
        go.send(0x5eed).unwrap();
        finished.recv().unwrap();
        assert_eq!(count(), before + 1, "not after the registers were cleared");
        drop(go);
        worker.join().unwrap();
    }
}
