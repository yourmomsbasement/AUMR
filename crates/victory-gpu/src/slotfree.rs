//! Deferred return of freed title view-pool descriptor slots (`desc_view_pool_free`).
//!
//! The title's view pool uses a lock-free LIFO free list with no frame delay or
//! GPU fence: a slot freed while frames in flight still sample it by bindless
//! index is immediately handed out to the next texture view, overwriting the
//! descriptor underneath live GPU work (causing textures to flash black).
//!
//! When the `desc_view_pool_free` detour is installed (`placed`), [`defer`]
//! zeroes the title's 32-byte record, marks the slot held so host descriptor
//! sync keeps showing the previous texture, and holds the slot back from the
//! title's pool until [`FRAMES`] frames have passed and every submission
//! started by then has retired on the GPU. [`send`] (called on `defer` and
//! once per `Host::submit`) then releases the hold, mirrors the null record to
//! the host heap, and invokes the original `desc_view_pool_free`.
//!
//! Toggleable via `VICTORY_SLOTFREE` (default on when the hook is installed;
//! `=0` bypasses the holdback).

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};

/// Frames that must pass after a free before its GPU retirement stamp is taken.
const FRAMES: u64 = 3;

/// Safety cap on held slots so the title's pool can never starve.
const LIMIT: usize = 65_536;

struct Waiting {
    slot: u64,
    frame: u64,
    stamp: u64,
}

static QUEUE: Mutex<VecDeque<Waiting>> = Mutex::new(VecDeque::new());
static HELD: RwLock<Option<HashSet<u64, std::hash::BuildHasherDefault<crate::host::AddressHash>>>> =
    RwLock::new(None);
static HAS_HELD: AtomicBool = AtomicBool::new(false);

/// Address of the original `desc_view_pool_free(slot)` trampoline (0 if not installed).
static PUSH: AtomicUsize = AtomicUsize::new(0);

static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static EARLY_SAID: AtomicU64 = AtomicU64::new(0);

#[inline]
fn enabled() -> bool {
    crate::toggled!("VICTORY_SLOTFREE")
}

/// Records the original `desc_view_pool_free` trampoline address once detoured.
pub fn placed(push: usize) {
    PUSH.store(push, Ordering::Release);
}

/// Returns `true` if `handle` is currently held back from the title's pool
/// while in-flight GPU work may still sample it.
#[inline]
pub(crate) fn holds(handle: u64) -> bool {
    if !HAS_HELD.load(Ordering::Acquire) {
        return false;
    }
    HELD.read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&handle))
}

/// Called from the `desc_view_pool_free(slot)` detour.
pub fn defer(slot: u64) {
    let push = PUSH.load(Ordering::Acquire);
    if push == 0 {
        return;
    }
    if !enabled() || slot == 0 {
        // SAFETY: original `desc_view_pool_free(slot)` trampoline.
        let orig: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(push) };
        orig(slot);
        return;
    }
    // Clear the first word of the 32-byte title record so title code sees no view
    // while the slot waits here; host descriptor sync skips held slots so in-flight
    // GPU frames keep sampling the previous texture cleanly.
    // SAFETY: title just freed `slot` and no thread writes it until returned to the pool.
    unsafe { (slot as *mut u32).write_unaligned(0) };

    {
        let mut held = HELD.write().unwrap_or_else(|e| e.into_inner());
        held.get_or_insert_with(Default::default).insert(slot);
        HAS_HELD.store(true, Ordering::Release);
    }
    let frame = crate::queue::presented();
    {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(Waiting { slot, frame, stamp: 0 });
    }
    STATS[0].fetch_add(1, Ordering::Relaxed);
    send();
}

/// Returns any held slots whose frame and GPU retirement wait has completed.
pub(crate) fn send() {
    let push = PUSH.load(Ordering::Acquire);
    if push == 0 || !HAS_HELD.load(Ordering::Acquire) {
        return;
    }
    let frame = crate::queue::presented();
    let (started, finished) = crate::host::submissions();
    let mut ready = Vec::new();
    let mut early = 0u64;
    {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() {
            return;
        }
        for w in q.iter_mut() {
            if w.stamp != 0 {
                continue;
            }
            if frame < w.frame.saturating_add(FRAMES) {
                break;
            }
            w.stamp = started.max(1);
        }
        while let Some(w) = q.front() {
            let over = q.len() > LIMIT;
            if !over && (w.stamp == 0 || finished < w.stamp) {
                break;
            }
            if over && (w.stamp == 0 || finished < w.stamp) {
                early += 1;
            }
            ready.push(w.slot);
            q.pop_front();
        }
    }
    if early > 0 {
        STATS[2].fetch_add(early, Ordering::Relaxed);
        if EARLY_SAID.swap(1, Ordering::Relaxed) == 0 {
            tracing::warn!(
                "slotfree: exceeded {LIMIT} held slots; releasing oldest early"
            );
        }
    }
    if ready.is_empty() {
        return;
    }
    {
        let mut held = HELD.write().unwrap_or_else(|e| e.into_inner());
        if let Some(set) = held.as_mut() {
            for &slot in &ready {
                set.remove(&slot);
            }
            if set.is_empty() {
                HAS_HELD.store(false, Ordering::Release);
            }
        }
    }
    STATS[1].fetch_add(ready.len() as u64, Ordering::Relaxed);
    // SAFETY: original `desc_view_pool_free(slot)` trampoline, safe on any thread.
    let orig: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(push) };
    for slot in ready {
        // Mirror the zeroed record to NULL on the host heap before returning
        // the slot to the title's pool so any immediate reallocation sees a clean state.
        crate::descriptor::slot_returning(slot);
        orig(slot);
    }
}
