//! Phase 7.0 (P1) targeted guest memory-maintenance hooks.
//!
//! Currently implements the guarded `CLFLUSHOPT` range-flush hook (`VICTORY_HOOK_CLFLUSH=1`,
//! default off): replaces a verified 30-byte cache-line flush loop (`fn(addr: *const u8, len: usize)`)
//! with a host range-publish callback + Release fence, avoiding up to 1M per-line `CLFLUSHOPT`
//! instructions and feeding exact CPU-published ranges into Directional Memory Coherency (DMC).
//!
//! Per `docs/asset-policy.md`, only per-build offsets and short byte-pattern signatures are stored.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Off-switch: `VICTORY_HOOK_CLFLUSH=1` enables the `CLFLUSHOPT` range hook (default off).
pub fn clflush_hook_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HOOK_CLFLUSH").is_some_and(|v| v == "1"))
}

static CLFLUSH_CALLS: AtomicU64 = AtomicU64::new(0);
static CLFLUSH_BYTES: AtomicU64 = AtomicU64::new(0);
static PUBLISH_CB: OnceLock<fn(usize, usize)> = OnceLock::new();

/// Telemetry snapshot: `(calls, bytes_published)`.
pub fn clflush_hook_stats() -> (u64, u64) {
    (
        CLFLUSH_CALLS.load(Ordering::Relaxed),
        CLFLUSH_BYTES.load(Ordering::Relaxed),
    )
}

/// Replacement for a verified `fn(addr: *const u8, len: usize)` `CLFLUSHOPT` range loop.
/// Preserves x86 store ordering (`Release` fence) and notifies DMC of the published range.
extern "system" fn hooked_clflush_range(addr: usize, len: usize) {
    if len == 0 {
        return;
    }
    std::sync::atomic::fence(Ordering::Release);
    CLFLUSH_CALLS.fetch_add(1, Ordering::Relaxed);
    CLFLUSH_BYTES.fetch_add(len as u64, Ordering::Relaxed);
    if let Some(cb) = PUBLISH_CB.get() {
        cb(addr, len);
    }
}

/// Known `CLFLUSHOPT` range-flush leaf signature (14+ bytes, pure range loop, no stack frame).
const CLFLUSH_RVA: usize = 0x4e4_b670;
const CLFLUSH_PROLOGUE: [u8; 16] = [
    0x48, 0x8d, 0x44, 0x0a, 0xff, // lea rax, [rdx+rcx-1]
    0x48, 0x83, 0xe1, 0xc0, // and rcx, -0x40
    0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00, // 7-byte nop
];

/// Installs an absolute 14-byte x64 indirect jump (`FF 25 00 00 00 00 <u64>`) at `target`
/// if and only if the bytes at `target` match `expected_prologue` exactly.
///
/// # Safety
/// `target` must point to at least `expected_prologue.len().max(14)` mapped code bytes
/// inside an image that is not currently executing `target`.
pub unsafe fn install_detour_checked(
    target: usize,
    expected_prologue: &[u8],
    replacement: usize,
) -> bool {
    if expected_prologue.len() < 14 {
        return false;
    }
    // SAFETY: caller guarantees `target` is mapped for at least `expected_prologue.len()` bytes.
    let current = unsafe { std::slice::from_raw_parts(target as *const u8, expected_prologue.len()) };
    if current != expected_prologue {
        return false;
    }
    let mut patch = [0u8; 14];
    patch[0] = 0xFF;
    patch[1] = 0x25;
    // RIP-relative disp32 = 0 -> reads u64 immediately following the 6-byte instruction.
    patch[6..14].copy_from_slice(&(replacement as u64).to_le_bytes());

    let mut old = 0u32;
    // SAFETY: making the 14-byte target writable, writing the detour, flushing icache, restoring protection.
    unsafe {
        if VirtualProtect(target as *const _, patch.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(patch.as_ptr(), target as *mut u8, patch.len());
        FlushInstructionCache(GetCurrentProcess(), target as *const _, patch.len());
        let mut _ignored = 0u32;
        VirtualProtect(target as *const _, patch.len(), old, &mut _ignored);
    }
    true
}

/// Attempts to install the guarded Phase 7.0 `CLFLUSHOPT` range-publish hook on `base`
/// if `VICTORY_HOOK_CLFLUSH=1` and the exact RVA + prologue signature matches.
///
/// # Safety
/// `base` must be the mapped base address of the main title image before execution begins,
/// with image size `image_size`.
pub unsafe fn try_install_clflush_hook(
    base: usize,
    image_size: usize,
    publish_cb: fn(usize, usize),
) -> bool {
    if !clflush_hook_enabled() {
        return false;
    }
    if CLFLUSH_RVA + CLFLUSH_PROLOGUE.len() > image_size {
        return false;
    }
    let _ = PUBLISH_CB.set(publish_cb);
    let target = base + CLFLUSH_RVA;
    // SAFETY: `CLFLUSH_RVA + 16 <= image_size`, image is mapped and not yet executing.
    let ok = unsafe {
        install_detour_checked(
            target,
            &CLFLUSH_PROLOGUE,
            hooked_clflush_range as *const () as usize,
        )
    };
    if ok {
        tracing::info!(
            rva = format_args!("{:#x}", CLFLUSH_RVA),
            target = format_args!("{:#x}", target),
            "Phase 7.0 CLFLUSHOPT range-publish hook installed (VICTORY_HOOK_CLFLUSH=1)"
        );
    } else {
        tracing::warn!(
            rva = format_args!("{:#x}", CLFLUSH_RVA),
            "Phase 7.0 CLFLUSHOPT hook refused: prologue signature mismatch"
        );
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree};

    #[test]
    fn detour_refuses_mismatch_and_redirects_matching_prologue() {
        // Allocate an executable page with our exact 16-byte prologue + `ret`.
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE)
        };
        assert!(!page.is_null());
        let addr = page as usize;

        // Wrong signature must be refused without modifying code.
        let mut wrong = CLFLUSH_PROLOGUE;
        wrong[0] ^= 0xFF;
        unsafe {
            std::ptr::copy_nonoverlapping(wrong.as_ptr(), page.cast::<u8>(), wrong.len());
            assert!(!install_detour_checked(
                addr,
                &CLFLUSH_PROLOGUE,
                hooked_clflush_range as *const () as usize
            ));
        }

        // Exact signature installs cleanly and invokes `hooked_clflush_range`.
        let before = clflush_hook_stats();
        unsafe {
            std::ptr::copy_nonoverlapping(CLFLUSH_PROLOGUE.as_ptr(), page.cast::<u8>(), CLFLUSH_PROLOGUE.len());
            assert!(install_detour_checked(
                addr,
                &CLFLUSH_PROLOGUE,
                hooked_clflush_range as *const () as usize
            ));
            let f: extern "system" fn(usize, usize) = std::mem::transmute(addr);
            f(0x1234_0000, 4096);
            VirtualFree(page, 0, MEM_RELEASE);
        }
        let after = clflush_hook_stats();
        assert_eq!(after.0, before.0 + 1);
        assert_eq!(after.1, before.1 + 4096);
    }
}
