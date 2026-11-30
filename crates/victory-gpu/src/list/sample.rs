//! Where the threads that translate lists are while they translate
//! (`VICTORY_LIST_SAMPLE=1`; off by default): every 2 ms a thread of ours
//! stops each of them that is inside a translation, unwinds its stack into
//! memory of its own (nothing is allocated while the other thread is
//! stopped), and lets it go on. The line counts the stacks by the first frame
//! of ours that is not a lock or the standard library's, and by whether the
//! thread was waiting (its innermost frame a system call) or running.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_FULL_AMD64, GetThreadContext, RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION,
    THREAD_SUSPEND_RESUME,
};

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_SAMPLE").is_some_and(|v| v == "1"))
}

/// The threads that translate (their ids) and whether each is inside a
/// translation now.
const MOST: usize = 32;
static THREADS: [AtomicU32; MOST] = [const { AtomicU32::new(0) }; MOST];
static INSIDE: [AtomicBool; MOST] = [const { AtomicBool::new(false) }; MOST];

/// This thread translates lists; its place for [`inside`].
pub(super) fn register() -> Option<usize> {
    if !on() {
        return None;
    }
    // SAFETY: a plain query.
    let me = unsafe { GetCurrentThreadId() };
    let at = THREADS.iter().position(|t| t.compare_exchange(0, me, Relaxed, Relaxed).is_ok())?;
    start();
    Some(at)
}

/// The thread at `at` is inside a translation (or not).
pub(super) fn inside(at: Option<usize>, now: bool) {
    if let Some(at) = at {
        INSIDE[at].store(now, Relaxed);
    }
}

const FRAMES: usize = 32;

/// Stacks seen since the last line, innermost first, and how often.
static SEEN: Mutex<Vec<([usize; FRAMES], u64)>> = Mutex::new(Vec::new());

fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-list-sample".into()).spawn(|| {
            let mut handles: [HANDLE; MOST] = [std::ptr::null_mut(); MOST];
            let mut local: Vec<([usize; FRAMES], u64)> = Vec::new();
            let mut last_flush = std::time::Instant::now();
            loop {
                std::thread::sleep(std::time::Duration::from_millis(2));
                for i in 0..MOST {
                    let id = THREADS[i].load(Relaxed);
                    if id == 0 || !INSIDE[i].load(Relaxed) {
                        continue;
                    }
                    if handles[i].is_null() {
                        // SAFETY: a thread of our own process, kept open.
                        handles[i] =
                            unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, id) };
                        if handles[i].is_null() {
                            continue;
                        }
                    }
                    if let Some(frames) = stack_of(handles[i], i) {
                        match local.iter_mut().find(|s| s.0 == frames) {
                            Some(s) => s.1 += 1,
                            None => local.push((frames, 1)),
                        }
                    }
                }
                if last_flush.elapsed() > std::time::Duration::from_millis(250) {
                    last_flush = std::time::Instant::now();
                    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                    for (frames, n) in local.drain(..) {
                        match seen.iter_mut().find(|s| s.0 == frames) {
                            Some(s) => s.1 += n,
                            None => seen.push((frames, n)),
                        }
                    }
                }
            }
            #[allow(unreachable_code)]
            for h in handles.into_iter().filter(|h| !h.is_null()) {
                // SAFETY: opened above.
                unsafe { CloseHandle(h) };
            }
        });
    });
}

/// `GetThreadContext` wants a 16-byte aligned context.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// The stack of the thread `thread` (place `at`), if it is inside a
/// translation when stopped.
fn stack_of(thread: HANDLE, at: usize) -> Option<[usize; FRAMES]> {
    let mut frames = [0usize; FRAMES];
    // SAFETY: an open thread of ours, stopped while its context is read and
    // its stack walked (memory of its own, alive while it is stopped); no
    // allocation meanwhile.
    unsafe {
        if SuspendThread(thread) == u32::MAX {
            return None;
        }
        let mut ok = INSIDE[at].load(Relaxed);
        let mut context: Aligned = std::mem::zeroed();
        context.0.ContextFlags = CONTEXT_FULL_AMD64;
        if ok && GetThreadContext(thread, &mut context.0) == 0 {
            ok = false;
        }
        if ok {
            let c = &mut context.0;
            for slot in frames.iter_mut() {
                if c.Rip == 0 {
                    break;
                }
                *slot = c.Rip as usize;
                let mut base = 0u64;
                let entry = RtlLookupFunctionEntry(c.Rip, &mut base, std::ptr::null_mut());
                if entry.is_null() {
                    // A leaf: its return address is at the stack's top.
                    c.Rip = (c.Rsp as *const u64).read();
                    c.Rsp += 8;
                } else {
                    let mut data = std::ptr::null_mut();
                    let mut frame = 0u64;
                    RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, c.Rip, entry, c, &mut data, &mut frame, std::ptr::null_mut());
                }
            }
        }
        ResumeThread(thread);
        ok.then_some(frames)
    }
}

/// The system's symbol library, for our functions' names.
struct Symbols {
    from_address: unsafe extern "system" fn(*mut std::ffi::c_void, u64, *mut u64, *mut u8) -> i32,
    process: *mut std::ffi::c_void,
}

// SAFETY: used from one thread at a time (under `NAMES`).
unsafe impl Send for Symbols {}

impl Symbols {
    fn load() -> Option<Symbols> {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        type Initialize = unsafe extern "system" fn(*mut std::ffi::c_void, *const u16, i32) -> i32;
        type Options = unsafe extern "system" fn(u32) -> u32;
        // SAFETY: the system's own library and functions, by their names and
        // signatures.
        unsafe {
            let module = LoadLibraryExA(c"dbghelp.dll".as_ptr().cast(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
            if module.is_null() {
                return None;
            }
            let options: Options = std::mem::transmute(GetProcAddress(module, c"SymSetOptions".as_ptr().cast())?);
            let initialize: Initialize = std::mem::transmute(GetProcAddress(module, c"SymInitializeW".as_ptr().cast())?);
            let from_address = std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                unsafe extern "system" fn(*mut std::ffi::c_void, u64, *mut u64, *mut u8) -> i32,
            >(GetProcAddress(module, c"SymFromAddr".as_ptr().cast())?);
            let process = GetCurrentProcess();
            options(0x2 | 0x4 | 0x200);
            let beside = std::env::current_exe().ok().and_then(|p| Some(p.parent()?.to_path_buf())).unwrap_or_default();
            let beside: Vec<u16> = std::os::windows::ffi::OsStrExt::encode_wide(beside.as_os_str()).chain([0]).collect();
            initialize(process, beside.as_ptr(), 1);
            Some(Symbols { from_address, process })
        }
    }

    fn name(&self, address: usize) -> Option<String> {
        const NAME: usize = 84;
        const ROOM: usize = 512;
        let mut info = [0u64; (NAME + ROOM) / 8 + 1];
        let at = info.as_mut_ptr().cast::<u8>();
        let mut off = 0u64;
        // SAFETY: a buffer of the structure's size and the name's.
        unsafe {
            at.cast::<u32>().write(88);
            at.add(80).cast::<u32>().write(ROOM as u32);
            if (self.from_address)(self.process, address as u64 - 1, &mut off, at) == 0 {
                return None;
            }
            Some(std::ffi::CStr::from_ptr(at.add(NAME).cast()).to_string_lossy().into_owned())
        }
    }
}

/// The module `address` lies in, and where in it.
fn module_of(address: usize) -> (String, usize) {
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
            return ("?".into(), address);
        }
        let len = GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) as usize;
        let path = String::from_utf16_lossy(&path[..len]);
        (path.rsplit('\\').next().unwrap_or("?").to_lowercase(), address - module as usize)
    }
}

static NAMES: Mutex<Option<(Option<Symbols>, std::collections::HashMap<usize, String>)>> = Mutex::new(None);

/// A name for `address`: ours by function, others by module and offset.
fn name(address: usize) -> String {
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let (symbols, known) = names.get_or_insert_with(|| (Symbols::load(), std::collections::HashMap::new()));
    if let Some(n) = known.get(&address) {
        return n.clone();
    }
    let (module, at) = module_of(address);
    let n = match (module.as_str(), symbols.as_ref()) {
        ("victory.exe", Some(s)) => s.name(address).unwrap_or_else(|| format!("victory+{at:#x}")),
        _ => format!("{module}+{at:#x}"),
    };
    known.insert(address, n.clone());
    n
}

/// Frames that only say how a thread waits or locks, not why.
fn plumbing(name: &str) -> bool {
    let n = name.trim_start_matches('<');
    ["std::", "core::", "alloc::", "parking_lot", "hashbrown::", "windows::", "windows_sys::"].iter().any(|p| n.starts_with(p))
        || !name.contains("::") && !name.starts_with("victory")
}

/// For the frame-rate line: the places the threads were, most first.
pub(super) fn log(frames: f64) {
    if !on() {
        return;
    }
    let seen = std::mem::take(&mut *SEEN.lock().unwrap_or_else(|e| e.into_inner()));
    let total: u64 = seen.iter().map(|s| s.1).sum();
    if total == 0 {
        return;
    }
    // By the first frame of ours that says why, and whether it waited.
    let mut by: std::collections::HashMap<(String, bool), u64> = std::collections::HashMap::new();
    for (stack, n) in &seen {
        let top = name(stack[0]);
        let waiting = top.starts_with("ntdll.dll+") || top.starts_with("win32u.dll+");
        let why = stack
            .iter()
            .take_while(|&&f| f != 0)
            .map(|&f| name(f))
            .find(|n| !plumbing(n))
            .unwrap_or(top);
        *by.entry((why, waiting)).or_default() += n;
    }
    let mut rows: Vec<_> = by.into_iter().collect();
    rows.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
    let waited: u64 = rows.iter().filter(|r| r.0.1).map(|r| r.1).sum();
    let text: Vec<String> = rows
        .iter()
        .take(12)
        .map(|((why, waiting), n)| format!("{:.1}% {} in {why}", 100.0 * *n as f64 / total as f64, if *waiting { "waiting" } else { "running" }))
        .collect();
    tracing::info!(
        "the threads that translate lists, inside a translation, sampled every 2 ms (VICTORY_LIST_SAMPLE): {total} samples \
         ({:.1} a frame), {:.0}% waiting; {}",
        total as f64 / frames,
        100.0 * waited as f64 / total as f64,
        text.join("; ")
    );
}
