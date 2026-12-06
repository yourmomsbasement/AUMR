//! Event-driven texture upload, hold, and linger subsystem (`VICTORY_TEXEVENTS`).
//!
//! Drives texture staging and descriptor-slot flips directly from title events
//! instead of polling memory pages:
//! - Placed texture SRVs (`0x230` `create_placed_srv`): pre-staged off the title
//!   thread on a dedicated worker (reusing `gpu_detile_2d` on ReBAR GPUs),
//!   uploaded ahead of submitted command lists in `Host::texevents_send`, and
//!   flipped into the host descriptor heap only AFTER the `CopyTextureRegion`
//!   and barrier are queued on the GPU — keeping the previous texture visible
//!   in the slot meanwhile (`holds_slot`).
//! - Unmapped placed texture memory (`inplace::views_gone`): lingers affected
//!   descriptor slots until in-flight GPU submissions finish before clearing.
//! - CPU-locked texture objects (`tex_unlock` detour + `Resource::Unmap`):
//!   immediately re-stages and uploads modified texture objects ahead of the
//!   next submission.
//! - Decoded video frame planes (`video_planes` detour): translates window-A
//!   plane addresses to window-B and uploads each plane ahead of the next
//!   submission.
//!
//! Toggleable via `VICTORY_TEXEVENTS` (default on; `=0` disables).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, RwLock};

use crate::object::This;
use crate::texture::PreludeUpload;

/// Lock mode `1` is read-only; modes `2..=5` (write, rw, discard, no-overwrite)
/// may modify the texture's backing memory.
const READ_LOCK: u8 = 1;

thread_local! {
    /// Mode of the active `tex_unlock(lock)` call on this thread (`0` = outside).
    static UNLOCKING: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Whether the event-driven texture pipeline is active (`VICTORY_TEXEVENTS=1`;
/// opt-in while the full mip-handle replacement is not yet ported, because
/// running it alongside the existing texture queue duplicates uploads).
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXEVENTS").is_some_and(|v| v == "1"))
}

/// Called around the `tex_unlock(lock)` detour with `Some(mode)` on entry and
/// `None` on exit so `Resource::Unmap` knows whether the lock may have written.
pub fn unlocking(mode: Option<u8>) {
    UNLOCKING.set(mode.unwrap_or(0));
}

struct PlacedJob {
    handle: u64,
    address: u64,
    resource: [u32; 14],
    first: u32,
    generation: u64,
}

#[derive(Default)]
struct State {
    /// Active placed-texture slots: `handle -> (address, gen)`.
    active: HashMap<u64, (u64, u64), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Reverse index for O(k) unmap lookup: `address -> Vec<handle>`.
    by_address: std::collections::BTreeMap<u64, Vec<u64>>,
    /// Slots whose backing memory was unmapped; kept alive until `finished >= stamp`.
    linger: VecDeque<(u64, u64, u64)>, // (handle, gen, stamp)
    /// Pre-staged placed-texture uploads ready for `Host::texevents_send`.
    ready_placed: Vec<(u64, u64, PreludeUpload)>,
    /// Placed slots that need an immediate mirror without a new copy.
    ready_mirrors: Vec<(u64, u64)>,
    /// Title texture objects queued by `tex_unlock` / `video_written`.
    pending_objects: Vec<(usize, bool)>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static HELD: RwLock<Option<HashSet<u64, std::hash::BuildHasherDefault<crate::host::AddressHash>>>> =
    RwLock::new(None);
static HAS_HELD: AtomicBool = AtomicBool::new(false);
static HAS_READY: AtomicBool = AtomicBool::new(false);
static NEXT_GEN: AtomicU64 = AtomicU64::new(1);

static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const STAT_PLACED: usize = 0;
const STAT_UPLOADED: usize = 1;
const STAT_UNLOCK_UPLOADS: usize = 2;
const STAT_VIDEO_UPLOADS: usize = 3;
const STAT_LINGER_CLEARED: usize = 4;

fn with_state<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let st = guard.get_or_insert_with(State::default);
    f(st)
}

fn hold_slot(handle: u64) {
    let mut held = HELD.write().unwrap_or_else(|e| e.into_inner());
    held.get_or_insert_with(Default::default).insert(handle);
    HAS_HELD.store(true, Ordering::Release);
}

fn unhold_slots(handles: &[u64]) {
    if handles.is_empty() || !HAS_HELD.load(Ordering::Acquire) {
        return;
    }
    let mut held = HELD.write().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = held.as_mut() {
        for &h in handles {
            set.remove(&h);
        }
        if set.is_empty() {
            HAS_HELD.store(false, Ordering::Release);
        }
    }
}

/// Returns `true` if `handle` currently has a pending event-driven upload or
/// linger hold, so descriptor sync keeps showing its previous texture instead
/// of blanking it to NULL.
#[inline]
pub(crate) fn holds_slot(handle: u64) -> bool {
    if !HAS_HELD.load(Ordering::Acquire) {
        return false;
    }
    HELD.read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&handle))
}

struct WorkerQueue {
    jobs: Mutex<VecDeque<PlacedJob>>,
    cv: Condvar,
}

fn worker() -> &'static WorkerQueue {
    static WORKER: OnceLock<WorkerQueue> = OnceLock::new();
    WORKER.get_or_init(|| {
        let q = WorkerQueue {
            jobs: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
        };
        // Spawn after OnceLock init via a static Once below.
        q
    })
}

fn ensure_worker_started() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory-texevents".into())
            .spawn(|| {
                let q = worker();
                loop {
                    let job = {
                        let mut jobs = q.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        while jobs.is_empty() {
                            jobs = q.cv.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                        jobs.pop_front().unwrap()
                    };
                    process_placed_job(job);
                }
            });
    });
}

fn process_placed_job(job: PlacedJob) {
    // Skip superseded writes to the same descriptor slot.
    let still_current = with_state(|st| {
        st.active
            .get(&job.handle)
            .is_some_and(|&(_, g)| g == job.generation)
    });
    if !still_current {
        return;
    }
    // Only stage if the texture's first page is currently mapped.
    if job.address == 0 || !crate::texture::committed(job.address as *const u8, 1) {
        with_state(|st| {
            st.ready_mirrors.push((job.handle, job.generation));
        });
        HAS_READY.store(true, Ordering::Release);
        return;
    }
    let Some(tex) = crate::resource::texture_at(job.address, &job.resource) else {
        with_state(|st| {
            st.ready_mirrors.push((job.handle, job.generation));
        });
        HAS_READY.store(true, Ordering::Release);
        return;
    };
    crate::resource::want_level(tex, job.first);
    let upload = crate::texture::prepare_event_upload(tex, job.first, false);
    with_state(|st| {
        if st.active.get(&job.handle).is_some_and(|&(_, g)| g == job.generation) {
            if let Some(u) = upload {
                st.ready_placed.push((job.handle, job.generation, u));
            } else {
                st.ready_mirrors.push((job.handle, job.generation));
            }
            HAS_READY.store(true, Ordering::Release);
        }
    });
}

/// Called from `descriptor::create_placed_srv` (`0x230`) when the title writes
/// a placed texture SRV into `handle`.
pub(crate) fn on_placed_srv(handle: u64, resource: &[u32; 14], desc: &[u32; 16]) {
    if !enabled() || handle == 0 || resource[0] == 1 {
        return;
    }
    let address = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
    if address == 0 {
        return;
    }
    // Skip textures backed by a title-created resource object or host-written target.
    if crate::resource::texture_at_made(address, resource)
        .is_some_and(|r| crate::texture::host_wrote(r as usize))
    {
        return;
    }
    let first = crate::resource::first_mip(desc);
    let generation = NEXT_GEN.fetch_add(1, Ordering::Relaxed);
    hold_slot(handle);
    with_state(|st| {
        if let Some((old_addr, _)) = st.active.insert(handle, (address, generation))
            && old_addr != address
            && let Some(list) = st.by_address.get_mut(&old_addr)
        {
            list.retain(|&h| h != handle);
            if list.is_empty() {
                st.by_address.remove(&old_addr);
            }
        }
        let list = st.by_address.entry(address).or_default();
        if !list.contains(&handle) {
            list.push(handle);
        }
    });
    STATS[STAT_PLACED].fetch_add(1, Ordering::Relaxed);
    ensure_worker_started();
    let q = worker();
    {
        let mut jobs = q.jobs.lock().unwrap_or_else(|e| e.into_inner());
        jobs.push_back(PlacedJob {
            handle,
            address,
            resource: *resource,
            first,
            generation,
        });
    }
    q.cv.notify_one();
}

/// Called from `inplace::views_gone` when title physical pages in `[at, at + len)`
/// are unmapped. Lingers affected placed-texture slots until in-flight GPU work
/// retires before clearing them.
pub(crate) fn on_unmapped(at: usize, len: usize) {
    if !enabled() || len == 0 {
        return;
    }
    let lo = at as u64;
    let hi = lo.saturating_add(len as u64);
    let (started, _) = crate::host::submissions();
    let stamp = started.max(1);
    let mut lingered = Vec::new();
    with_state(|st| {
        if st.by_address.is_empty() {
            return;
        }
        let keys: Vec<u64> = st.by_address.range(lo..hi).map(|(&k, _)| k).collect();
        for addr in keys {
            if let Some(handles) = st.by_address.remove(&addr) {
                for handle in handles {
                    if let Some(&(cur_addr, generation)) = st.active.get(&handle)
                        && cur_addr == addr
                    {
                        st.linger.push_back((handle, generation, stamp));
                        lingered.push(handle);
                    }
                }
            }
        }
    });
    if !lingered.is_empty() {
        for &h in &lingered {
            hold_slot(h);
        }
        HAS_READY.store(true, Ordering::Release);
    }
}

/// Called from `resource::unmap` when a title texture object is unmapped.
/// If this thread is inside a writable `tex_unlock`, queues an immediate upload.
pub(crate) fn object_unmapped(resource: This) {
    if !enabled() || resource.is_null() {
        return;
    }
    let mode = UNLOCKING.get();
    if mode == 0 || mode == READ_LOCK {
        return;
    }
    with_state(|st| {
        st.pending_objects.push((resource as usize, true));
    });
    HAS_READY.store(true, Ordering::Release);
    STATS[STAT_UNLOCK_UPLOADS].fetch_add(1, Ordering::Relaxed);
}

/// Called from the `video_planes` detour when the video decoder finishes
/// writing a decoded frame's planes. Translates window-A plane addresses to
/// window-B via `(window_a, window_size, window_b)` and queues immediate
/// uploads for all matching texture objects.
pub fn video_written(
    window_a: usize,
    window_size: usize,
    window_b: usize,
    planes: &[(u32, usize)],
) {
    if !enabled() || planes.is_empty() {
        return;
    }
    let mut queued = 0u64;
    for &(_plane, at) in planes {
        if at == 0 {
            continue;
        }
        let bound = if window_a != 0
            && window_b != 0
            && at >= window_a
            && at < window_a.saturating_add(window_size)
        {
            window_b.wrapping_add(at - window_a)
        } else {
            at
        };
        let mut found = crate::resource::textures_at_address(bound as u64);
        if found.is_empty() && bound != at {
            found = crate::resource::textures_at_address(at as u64);
        }
        if !found.is_empty() {
            with_state(|st| {
                for r in found {
                    st.pending_objects.push((r as usize, true));
                    queued += 1;
                }
            });
        }
    }
    if queued > 0 {
        HAS_READY.store(true, Ordering::Release);
        STATS[STAT_VIDEO_UPLOADS].fetch_add(queued, Ordering::Relaxed);
    }
}

/// Batch drained by `Host::texevents_send` ahead of a submission's command lists.
pub(crate) struct Drained {
    pub(crate) uploads: Vec<PreludeUpload>,
    pub(crate) mirrors: Vec<u64>,
    pub(crate) unhold: Vec<u64>,
    pub(crate) lingered_done: Vec<u64>,
}

/// Drains ready event-driven texture uploads, slot flips, and retired lingers
/// for `Host::texevents_send`.
pub(crate) fn take_ready() -> Option<Drained> {
    if !enabled() || !HAS_READY.load(Ordering::Acquire) {
        return None;
    }
    let (_, finished) = crate::host::submissions();
    let (placed, mirrors_raw, pending_objects, lingered_done) = with_state(|st| {
        let placed = std::mem::take(&mut st.ready_placed);
        let mirrors_raw = std::mem::take(&mut st.ready_mirrors);
        let pending_objects = std::mem::take(&mut st.pending_objects);
        let mut lingered_done = Vec::new();
        while let Some(&(handle, generation, stamp)) = st.linger.front() {
            if finished < stamp {
                break;
            }
            st.linger.pop_front();
            if st.active.get(&handle).is_some_and(|&(_, g)| g == generation) {
                st.active.remove(&handle);
                lingered_done.push(handle);
            }
        }
        if st.linger.is_empty()
            && st.ready_placed.is_empty()
            && st.ready_mirrors.is_empty()
            && st.pending_objects.is_empty()
        {
            HAS_READY.store(false, Ordering::Release);
        }
        (placed, mirrors_raw, pending_objects, lingered_done)
    });

    let mut uploads = Vec::with_capacity(placed.len() + pending_objects.len());
    let mut mirrors = Vec::with_capacity(placed.len() + mirrors_raw.len());
    let mut unhold = Vec::with_capacity(placed.len() + mirrors_raw.len() + lingered_done.len());

    for (handle, _gen, u) in placed {
        uploads.push(u);
        mirrors.push(handle);
        unhold.push(handle);
    }
    for (handle, _gen) in mirrors_raw {
        mirrors.push(handle);
        unhold.push(handle);
    }
    for &handle in &lingered_done {
        unhold.push(handle);
    }
    if !lingered_done.is_empty() {
        STATS[STAT_LINGER_CLEARED].fetch_add(lingered_done.len() as u64, Ordering::Relaxed);
    }

    // Stage pending object uploads (`tex_unlock` / `video_planes`) synchronously
    // on the submitting thread so they land strictly ahead of this submission.
    let mut seen_obj = HashSet::new();
    for (res_addr, force) in pending_objects {
        if !seen_obj.insert(res_addr) {
            continue;
        }
        if let Some(u) = crate::texture::prepare_event_upload(res_addr as This, 0, force) {
            uploads.push(u);
        }
    }

    if !uploads.is_empty() {
        let added = uploads.len() as u64;
        let prev = STATS[STAT_UPLOADED].fetch_add(added, Ordering::Relaxed);
        let total = prev + added;
        if prev == 0 || prev / 2000 < total / 2000 {
            tracing::info!(
                placed = STATS[STAT_PLACED].load(Ordering::Relaxed),
                uploaded = total,
                unlocks = STATS[STAT_UNLOCK_UPLOADS].load(Ordering::Relaxed),
                video = STATS[STAT_VIDEO_UPLOADS].load(Ordering::Relaxed),
                lingered = STATS[STAT_LINGER_CLEARED].load(Ordering::Relaxed),
                "texevents: event-driven texture upload summary"
            );
        }
    }

    if uploads.is_empty() && mirrors.is_empty() && unhold.is_empty() && lingered_done.is_empty() {
        return None;
    }
    Some(Drained {
        uploads,
        mirrors,
        unhold,
        lingered_done,
    })
}

/// Releases slot holds after `Host::texevents_send` has queued the uploads and
/// mirrored the descriptors.
pub(crate) fn finish_unhold(handles: &[u64]) {
    unhold_slots(handles);
}
