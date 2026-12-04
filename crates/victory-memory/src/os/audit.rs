//! OS boundary for persistent strict DMC diagnostic guards.
use crate::audit::{self, Range};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualProtect, VirtualQuery,
};

pub const EXIT_CODE: u32 = 0xe0444d43;

/// No allocation, logging locks, restoration, or retry on the faulting thread.
/// The exception's access code is 0=read, 1=write, 8=execute. Runtime rejection
/// codes are 16=protection/mapping change, 17=kernel write, 18=arming failure.
pub fn stop(address: usize, instruction: usize, operation: usize) -> ! {
    use std::fmt::Write;
    struct Message {
        bytes: [u8; 256],
        len: usize,
    }
    impl std::fmt::Write for Message {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            let end = self.len + s.len();
            if end >= self.bytes.len() {
                return Err(std::fmt::Error);
            }
            self.bytes[self.len..end].copy_from_slice(s.as_bytes());
            self.len = end;
            Ok(())
        }
    }
    let mut msg = Message {
        bytes: [0; 256],
        len: 0,
    };
    let kind = match operation {
        0 => "read",
        1 => "write",
        8 => "execute",
        16 => "mapping/protection",
        17 => "kernel-write",
        _ => "arming",
    };
    let _ = writeln!(
        msg,
        "DMC STRICT AUDIT: access={operation} ({kind}) address={address:#x} instruction={instruction:#x}; GPU-only CPU access or unsupported guard mutation; stopping"
    );
    // SAFETY: fixed stack buffer is NUL terminated and remains live for both
    // synchronous diagnostic writes. Invalid stderr handles simply fail.
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::OutputDebugStringA(msg.bytes.as_ptr());
        let mut written = 0;
        windows_sys::Win32::Storage::FileSystem::WriteFile(
            windows_sys::Win32::System::Console::GetStdHandle(
                windows_sys::Win32::System::Console::STD_ERROR_HANDLE,
            ),
            msg.bytes.as_ptr(),
            msg.len as u32,
            &mut written,
            std::ptr::null_mut(),
        );
        windows_sys::Win32::System::Threading::TerminateProcess(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            EXIT_CODE,
        );
    }
    std::process::abort()
}

pub fn reject_access(at: usize, len: usize, operation: usize) {
    if audit::find(at, len).is_some() {
        stop(at, 0, operation);
    }
}
/// Remapping can introduce new aliases; this diagnostic intentionally stops
/// instead of permitting an unguarded alias or guessing a readback lifetime.
pub fn reject_mapping() {
    if audit::active() {
        stop(0, 0, 16);
    }
}

/// Caller excludes mapping, kernel I/O, reclamation and watch protection changes.
/// Reserved soft views stay inaccessible and are registered before their first
/// access, so the audit handler wins over lazy materialization.
pub fn arm(range: Range) {
    if !audit::global().insert(range) {
        stop(range.start, 0, 18);
    }
    let mut at = range.start;
    while at < range.end {
        // SAFETY: zero is a valid initial state for this OS output record.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: this queries an address without dereferencing it.
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
            stop(at, 0, 18);
        }
        let end = (info.BaseAddress as usize)
            .saturating_add(info.RegionSize)
            .min(range.end);
        if end <= at {
            stop(at, 0, 18);
        }
        if info.State == MEM_COMMIT {
            let mut old = 0;
            // SAFETY: the caller holds the mapping/protection exclusions; this
            // committed interval is within the queried allocation, and the
            // guard registry has already been published to the fault router.
            if unsafe { VirtualProtect(at as *const _, end - at, PAGE_NOACCESS, &mut old) } == 0 {
                stop(at, 0, 18);
            }
        } else if info.State != MEM_RESERVE {
            stop(at, 0, 18);
        }
        at = end;
    }
}

/// Must run before safe-copy fallback, restore, lazy views, and write guards.
/// # Safety
/// `info` must be the valid live exception/context records supplied by Windows.
pub unsafe fn fault(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) {
    // SAFETY: caller supplies the live Windows exception record.
    let r = unsafe { &*(*info).ExceptionRecord };
    if r.ExceptionCode == windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION
        && r.NumberParameters >= 2
        && audit::find(r.ExceptionInformation[1], 1).is_some()
    {
        stop(
            r.ExceptionInformation[1],
            r.ExceptionAddress as usize,
            r.ExceptionInformation[0],
        );
    }
}
