//! Shared per-thread D3D12 command allocators, leased by command lists for the
//! lifetime of their recording and GPU flight.
//!
//! In D3D12, a command allocator may back any number of command lists, provided
//! only one list is actively recording into it at a time, and the allocator is
//! not reset until every command list recorded from it has finished executing
//! on the GPU. Keeping two dedicated command allocators per `HostList` (main +
//! prelude) across 1,000+ live lists holds ~2.5–3.6 GB of driver command-buffer
//! pages in private RAM.
//!
//! Instead, each thread borrows one allocator per frame (`crate::queue::presented`)
//! and shares it across all command lists that thread opens in that frame via a
//! [`Lease`]. Closing a list clears the `recording` flag so the next list on the
//! same thread reuses the same allocator immediately. Once the frame advances
//! and every `Lease` referencing an allocator drops (after its GPU flight lands),
//! the allocator is reset and returned to [`FREE`].
//!
//! Toggleable via `VICTORY_SHARED_ALLOCATORS` (default on; `=0` reverts to
//! per-list owned allocators).

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

/// Direct command list allocator kind.
pub(crate) const DIRECT: usize = 0;
/// Copy command list allocator kind.
#[allow(dead_code)]
pub(crate) const COPY: usize = 1;

const KINDS: [D3D12_COMMAND_LIST_TYPE; 2] = [
    D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_LIST_TYPE_COPY,
];

/// Whether per-thread shared command allocators are active (`VICTORY_SHARED_ALLOCATORS`, default on).
#[inline]
pub(crate) fn enabled() -> bool {
    crate::toggled!("VICTORY_SHARED_ALLOCATORS")
}

struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    state: Mutex<State>,
}

// SAFETY: D3D12 command allocators are free-threaded; every recording open and
// Reset() is serialized through `state` so no two lists record on the same
// allocator concurrently and Reset() only runs once all leases have dropped.
unsafe impl Send for Pooled {}
unsafe impl Sync for Pooled {}

#[derive(Default)]
struct State {
    /// Active leases (lists recorded since last Reset whose GPU work may still be in flight).
    leases: u32,
    /// True while one list is actively open/recording on this allocator.
    recording: bool,
    /// True while held in a thread's `TAKEN` slot for the current frame.
    taken: bool,
    /// Last frame counted in `USED`.
    frame: u64,
}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// Held by a command list from the moment it opens until its GPU flight has
/// finished (or the list is dropped).
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    recording: AtomicBool,
}

impl Lease {
    /// Whether the command list is still open/recording on this allocator.
    #[inline]
    pub(crate) fn is_recording(&self) -> bool {
        self.recording.load(Relaxed)
    }

    /// Marks the command list closed so another list on the same thread may
    /// immediately open on the same allocator.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            lock(&self.pooled).recording = false;
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.pooled);
        if *self.recording.get_mut() {
            state.recording = false;
        }
        state.leases -= 1;
        if state.leases == 0 && !state.taken {
            drop(state);
            free(self.pooled.clone());
        }
    }
}

fn lock(pooled: &Pooled) -> std::sync::MutexGuard<'_, State> {
    pooled.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Reset allocators ready for reuse, indexed by `kind`.
static FREE: Mutex<[Vec<Arc<Pooled>>; 2]> = Mutex::new([Vec::new(), Vec::new()]);

fn free(pooled: Arc<Pooled>) {
    // SAFETY: all leases on `pooled` have dropped, so no list is recording on
    // it and no submitted list referencing it is still executing on the GPU.
    if let Err(e) = unsafe { pooled.allocator.Reset() } {
        crate::host::fail(format_args!("a shared command allocator did not reset ({e})"));
    }
    COUNTS[RESET].fetch_add(1, Relaxed);
    let kind = pooled.kind;
    FREE.lock().unwrap_or_else(|e| e.into_inner())[kind].push(pooled);
}

struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; 2],
}

impl Taken {
    fn let_go(&mut self) {
        for pooled in self.by_kind.iter_mut().flat_map(std::mem::take) {
            let mut state = lock(&pooled);
            state.taken = false;
            if state.leases == 0 {
                drop(state);
                free(pooled);
            }
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.let_go();
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const {
        RefCell::new(Taken {
            frame: 0,
            by_kind: [Vec::new(), Vec::new()],
        })
    };
}

fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = TAKEN
        .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
            let mut taken = taken.borrow_mut();
            if taken.frame != frame {
                taken.let_go();
                taken.frame = frame;
            }
            let found = taken.by_kind[kind].iter().find(|p| claim(p, frame)).cloned();
            match found {
                Some(p) => Ok(p),
                None => {
                    let p = take(kind, true)?;
                    claim(&p, frame);
                    taken.by_kind[kind].push(p.clone());
                    Ok(p)
                }
            }
        })
        .unwrap_or_else(|_| {
            // Thread is tearing down: allocate a single-use allocator for this list.
            let p = take(kind, false)?;
            claim(&p, frame);
            Ok(p)
        })?;
    let lease = Lease {
        pooled,
        recording: AtomicBool::new(true),
    };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

fn claim(pooled: &Pooled, frame: u64) -> bool {
    let mut state = lock(pooled);
    if state.recording {
        return false;
    }
    state.recording = true;
    state.leases += 1;
    if state.frame != frame {
        state.frame = frame;
        COUNTS[USED].fetch_add(1, Relaxed);
    }
    true
}

fn take(kind: usize, taken: bool) -> windows::core::Result<Arc<Pooled>> {
    let kept = FREE.lock().unwrap_or_else(|e| e.into_inner())[kind].pop();
    let pooled = match kept {
        Some(p) => p,
        None => {
            let Some(host) = crate::host::host() else {
                return Err(windows::core::Error::empty());
            };
            // SAFETY: plain D3D12 object creation on a live device.
            let allocator: ID3D12CommandAllocator =
                unsafe { host.device.CreateCommandAllocator(KINDS[kind]) }?;
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            Arc::new(Pooled {
                allocator,
                kind,
                state: Mutex::default(),
            })
        }
    };
    lock(&pooled).taken = taken;
    Ok(pooled)
}

/// Resets a closed `list` onto one of this thread's shared allocators of `kind`.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: `list` is closed and the claimed allocator has no other list recording on it.
    open_with(kind, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// Creates a new open command list of `kind` backed by one of this thread's shared allocators.
pub(crate) fn create(
    kind: usize,
    device: &ID3D12Device,
) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain D3D12 command list creation on an allocator no other list is recording on.
    open_with(kind, |allocator| unsafe {
        device.CreateCommandList(0, KINDS[kind], allocator, None)
    })
}

/// Creates a new closed command list of `kind` with no allocator attached (`open` opens it later).
pub(crate) fn closed_list(
    kind: usize,
    device: &ID3D12Device,
) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    if let Ok(dev4) = device.cast::<ID3D12Device4>() {
        // SAFETY: plain D3D12 closed command list creation.
        if let Ok(list) =
            unsafe { dev4.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
        {
            return Ok(list);
        }
    }
    let (lease, list) = create(kind, device)?;
    // SAFETY: freshly created open command list.
    unsafe { list.Close()? };
    lease.closed();
    drop(lease);
    Ok(list)
}

/// Drops excess idle allocators from [`FREE`] so peak spikes do not retain
/// unnecessary driver command-buffer pages indefinitely.
pub(crate) fn trim_free() {
    if !enabled() {
        return;
    }
    let avail = crate::host::available_physical_ram();
    let keep = if crate::residency::critical_commit() || avail.is_some_and(|b| b < 2 << 30) {
        16usize
    } else {
        32usize
    };
    let mut dropped: Vec<Arc<Pooled>> = Vec::new();
    {
        let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
        for bucket in &mut *free {
            if bucket.len() > keep {
                dropped.extend(bucket.drain(..bucket.len() - keep));
            }
        }
    }
    drop(dropped);
}

/// Number of shared command allocators currently alive across all threads and pools.
#[allow(dead_code)]
pub(crate) fn alive() -> u64 {
    COUNTS[ALIVE].load(Relaxed)
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const ALIVE: usize = 3;
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_allocators_reuse_across_lists_on_same_thread() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let (lease1, list1) = create(DIRECT, &host.device).expect("create list1");
        let ptr1 = Arc::as_ptr(&lease1.pooled);
        // While list1 is open, a second list on the same thread must take a second allocator.
        let (lease2, list2) = create(DIRECT, &host.device).expect("create list2");
        let ptr2 = Arc::as_ptr(&lease2.pooled);
        assert_ne!(ptr1, ptr2);
        // Closing list1 frees its allocator for a third list in the same frame.
        unsafe { list1.Close() }.expect("close list1");
        lease1.closed();
        let (lease3, list3) = create(DIRECT, &host.device).expect("create list3");
        assert_eq!(Arc::as_ptr(&lease3.pooled), ptr1);
        unsafe {
            list2.Close().expect("close list2");
            list3.Close().expect("close list3");
        }
        lease2.closed();
        lease3.closed();
        drop((lease1, lease2, lease3, list1, list2, list3));
    }
}
