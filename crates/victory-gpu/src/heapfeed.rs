//! Event-fed graphics heap (`VICTORY_HEAP_FEED`, default on when all title
//! heap-event hooks are installed; `=0` falls back to write-watch mirroring).
//!
//! The title's graphics memory heap (transient pool, frame heaps, material
//! constants, record pools) is backed by a single `DEFAULT`-heap GPU buffer
//! (`Shadow::fed_copy`). After its initial whole-range upload ([`fill`]), the
//! title-side detours (`apps/victory/src/heap_events.rs`) call [`written`] with
//! each finalized byte range. Bytes are copied into pooled upload arenas
//! (`crate::staging`) on the announcing thread and flushed via
//! `CopyBufferRegion` ahead of the next GPU submission (`Host::heapfeed_send`).
//! No `GetWriteWatch`, no per-buffer refreshes, and no GPU-to-CPU copy-backs
//! run on the fed graphics heap.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::shadow::Shadow;
use crate::staging::{Made, Piece, Staging, Want};

/// Source category of a graphics-heap write announcement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    WriteBack = 0,
    Flip = 1,
    TransientRelease = 2,
    TransientKick = 3,
    TransientRetired = 4,
    Material = 5,
    RecordPool = 6,
    InstanceLists = 7,
    Layer = 8,
}

const EVENTS: usize = 9;

/// `XMemVirtualAlloc` flags identifying the title's graphics heap reservations.
pub const GRAPHICS_HEAP_FLAGS: u64 = 0x27;

/// Reserved `[base, end)` ranges of the title's graphics heap.
static HEAP_RANGES: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());
static ANY_HEAP_RANGE: AtomicBool = AtomicBool::new(false);

/// Records a graphics-heap reservation (`flags == 0x27`) from `XMemVirtualAlloc`.
pub fn graphics_heap_reserved(base: usize, len: usize) {
    if base == 0 || len == 0 {
        return;
    }
    let Some(end) = base.checked_add(len) else {
        return;
    };
    let mut ranges = HEAP_RANGES.write().unwrap_or_else(|e| e.into_inner());
    ranges.push((base, end));
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges.drain(..) {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    *ranges = merged;
    let first = !ANY_HEAP_RANGE.swap(true, Ordering::Release);
    if first {
        tracing::info!(
            base = format_args!("{base:#x}"),
            mb = len >> 20,
            "heapfeed: recorded graphics-heap reservation (flags=0x27)"
        );
    }
}

/// Returns `true` if `[at, end)` lies completely inside recorded graphics-heap reservations.
pub(crate) fn in_graphics_heap(at: usize, end: usize) -> bool {
    if !ANY_HEAP_RANGE.load(Ordering::Acquire) || at >= end {
        return false;
    }
    let ranges = HEAP_RANGES.read().unwrap_or_else(|e| e.into_inner());
    ranges.iter().any(|&(a, b)| a <= at && end <= b)
}

static HOOKED: AtomicBool = AtomicBool::new(false);
static NOT_FED: AtomicBool = AtomicBool::new(false);

#[inline]
pub fn enabled() -> bool {
    crate::toggled!("VICTORY_HEAP_FEED")
}

/// Called once all 17 title heap-event detours are installed.
pub fn hooked() {
    if enabled() {
        HOOKED.store(true, Ordering::Release);
    }
}

/// Whether the graphics heap is fed (or ready to be fed once created).
#[inline]
pub fn on() -> bool {
    HOOKED.load(Ordering::Acquire) && !NOT_FED.load(Ordering::Acquire)
}

pub(crate) fn feeding(_start: u64, _len: u64) -> bool {
    if !on() {
        return false;
    }
    true
}

pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if !NOT_FED.swap(true, Ordering::AcqRel) {
        tracing::warn!(
            "heapfeed: graphics heap {start:#x}+{len:#x} not fed, falling back to mirrored copies: {why}"
        );
    }
}

#[inline]
pub(crate) fn made() -> bool {
    RANGE[1].load(Ordering::Acquire) != 0
}

pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "heapfeed: title buffer {start:#x}+{len:#x} lies outside fed graphics heap; using mirrored copy"
        );
    });
}

/// Queued `CopyBufferRegion` into the fed graphics-heap card buffer.
pub(crate) struct Queued {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) arena: Option<usize>,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

struct Heap {
    start: usize,
    end: usize,
    shadow: Arc<Shadow>,
}

struct Feed {
    heap: Option<Heap>,
    queued: Vec<Queued>,
    staging: Staging,
    cards_own: Vec<(usize, usize)>,
}

static FEED: Mutex<Feed> = Mutex::new(Feed {
    heap: None,
    queued: Vec::new(),
    staging: Staging::new("fed graphics heap upload arena", uploads_made),
    cards_own: Vec::new(),
});

static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();
static QUEUED: AtomicBool = AtomicBool::new(false);
static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

static COUNTS: [AtomicU64; 2 * EVENTS + 6] = [const { AtomicU64::new(0) }; 2 * EVENTS + 6];
const REFUSED: usize = 2 * EVENTS;
const DROPPED: usize = 2 * EVENTS + 2;
const FAULTED: usize = 2 * EVENTS + 4;
const HELD_US: usize = 2 * EVENTS + 5;

static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
}

#[inline]
fn count(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Ordering::Relaxed);
}

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    FEED.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

pub fn flipped() {}

fn take(src: usize, dst: *mut u8, len: usize) {
    // SAFETY: `dst` is valid, writable, unaliased upload memory of `len` bytes.
    if crate::safecopy::on() && unsafe { crate::safecopy::copy(dst, src as *const u8, len) } {
        return;
    }
    count(FAULTED, 1);
    // SAFETY: `dst` is mapped upload memory of `len` bytes, owned under `FEED` lock.
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    if !crate::host::read_into(src as *const u8, into) {
        into.fill(0);
    }
}

impl Feed {
    fn queue(&mut self, start: usize, from: usize, to: usize, made: &mut Option<Made>) -> Result<(), Want> {
        let len = (to - from) as u64;
        let Piece {
            buffer,
            offset,
            data,
            arena,
        } = self.staging.cut_from(len, made)?;
        take(from, data, to - from);
        self.queued.push(Queued {
            buffer,
            offset,
            arena,
            at: (from - start) as u64,
            len,
        });
        QUEUED.store(true, Ordering::Release);
        Ok(())
    }
}

fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!("heapfeed: no upload memory available; a graphics-heap update was dropped")
    });
}

/// Registers `shadow` as the single fed graphics-heap card buffer and queues
/// its initial whole-range upload.
pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let mut made: Option<Made> = None;
    loop {
        let mut feed = feed();
        if feed.heap.is_some() {
            drop(feed);
            drop(made);
            return false;
        }
        if let Err(want) = feed.queue(start, start, end, &mut made) {
            drop(feed);
            drop(made.take());
            match want.make() {
                Some(m) => {
                    made = Some(m);
                    continue;
                }
                None => {
                    no_upload_memory();
                    return false;
                }
            }
        }
        feed.heap = Some(Heap {
            start,
            end,
            shadow: shadow.clone(),
        });
        let _ = FED.set(shadow.clone());
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(made);
        tracing::info!(
            "heapfeed: graphics heap {start:#x}+{len:#x} ({:.1} MB) active on card (zero write-watch, zero refresh)",
            len as f64 / (1024.0 * 1024.0)
        );
        return true;
    }
}

#[inline]
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = RANGE[1].load(Ordering::Acquire);
    end != 0 && at >= RANGE[0].load(Ordering::Acquire) && at.saturating_add(len) <= end
}

/// Lock-free lookup of the fed graphics heap copy if it covers `[at, at + len)`.
#[inline]
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    copy_holding(start, len).cloned()
}

fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = from;
    for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// Announces finalized title writes `[address, address + len)` into the fed graphics heap.
pub fn written(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    let (start, stop) = (
        RANGE[0].load(Ordering::Acquire) as usize,
        RANGE[1].load(Ordering::Acquire) as usize,
    );
    if stop != 0 && (address >= stop || end <= start) {
        return;
    }
    let mut at = address;
    let mut made: Option<Made> = None;
    let mut refused_any = false;
    loop {
        let mut feed = feed();
        let held = std::time::Instant::now();
        let Some(heap) = &feed.heap else {
            drop(feed);
            drop(made);
            count(DROPPED, 1);
            count(DROPPED + 1, len as u64);
            return;
        };
        let (start, from, to) = (heap.start, at.max(heap.start), end.min(heap.end));
        let mut wanted: Option<(Want, usize)> = None;
        if from < to {
            let pieces = outside(from, to, &feed.cards_own);
            let mut kept = 0;
            for (a, b) in pieces {
                match feed.queue(start, a, b, &mut made) {
                    Ok(()) => {
                        kept += b - a;
                        count(2 * event as usize, 1);
                        count(2 * event as usize + 1, (b - a) as u64);
                    }
                    Err(want) => {
                        wanted = Some((want, a));
                        break;
                    }
                }
            }
            let passed = wanted.as_ref().map_or(to, |w| w.1) - from;
            if kept < passed {
                if !refused_any {
                    count(REFUSED, 1);
                    refused_any = true;
                }
                count(REFUSED + 1, (passed - kept) as u64);
            }
        }
        drop(feed);
        count(HELD_US, held.elapsed().as_micros() as u64);
        drop(made.take());
        let Some((want, a)) = wanted else { return };
        match want.make() {
            Some(m) => made = Some(m),
            None => {
                no_upload_memory();
                return;
            }
        }
        at = a;
    }
}

/// Forwards layer-initiated writes into title memory if they intersect the fed graphics heap.
#[inline]
pub(crate) fn layer_wrote(at: usize, len: usize) {
    let end = RANGE[1].load(Ordering::Acquire) as usize;
    if end != 0 && at < end && at.saturating_add(len) > RANGE[0].load(Ordering::Acquire) as usize {
        written(at, len, Event::Layer);
    }
}

/// Updates the GPU-only ranges (frame heaps written exclusively by shaders) that
/// CPU announcements must never overwrite.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    feed().cards_own = joined;
}

#[inline]
pub(crate) fn queued() -> bool {
    QUEUED.load(Ordering::Acquire)
}

/// Takes all currently queued `CopyBufferRegion` ops and marks their staging
/// arenas taken by `submission`.
pub(crate) fn take_queued(submission: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    let mut feed = feed();
    QUEUED.store(false, Ordering::Release);
    let queued = std::mem::take(&mut feed.queued);
    if queued.is_empty() {
        return None;
    }
    for q in &queued {
        feed.staging.taken(q.arena, submission);
    }
    let heap = feed.heap.as_ref()?;
    Some((queued, heap.shadow.buffer.clone()))
}

/// Periodic 5-second diagnostic summary of fed graphics-heap traffic.
pub(crate) fn log_stats_if_due() {
    if !made() {
        return;
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let now = std::time::Instant::now();
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = *last
            && now.duration_since(prev) < std::time::Duration::from_secs(5)
        {
            return;
        }
        *last = Some(now);
    }
    let mut copies = 0u64;
    let mut bytes = 0u64;
    for i in 0..EVENTS {
        copies += COUNTS[2 * i].swap(0, Ordering::Relaxed);
        bytes += COUNTS[2 * i + 1].swap(0, Ordering::Relaxed);
    }
    let refused_bytes = COUNTS[REFUSED + 1].swap(0, Ordering::Relaxed);
    let faulted = COUNTS[FAULTED].swap(0, Ordering::Relaxed);
    let held_ms = COUNTS[HELD_US].swap(0, Ordering::Relaxed) as f64 / 1000.0;
    let arenas = MADE[0].load(Ordering::Relaxed);
    tracing::info!(
        "heapfeed (5s): copies={copies}, uploaded={:.1} MB, refused={:.1} MB, \
         lock_held={held_ms:.1} ms, faulted={faulted}, arenas={arenas}",
        bytes as f64 / (1024.0 * 1024.0),
        refused_bytes as f64 / (1024.0 * 1024.0)
    );
}
