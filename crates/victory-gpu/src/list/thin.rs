//! List calls that only write down their arguments (`VICTORY_THIN=1`); what
//! they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title makes 45,000 to 60,000 list calls a frame. Each was
//! translated inside the call, 3.5 us of it, 160 to 190 ms of processor time a
//! frame on the title's five recording threads; its own code between the calls
//! is a tenth of that. Nothing else of the title's frame could go on
//! meanwhile: recording took 55 of 65 ms, and behind it the card stood idle
//! for half the frame (timeline waits-3). On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a list
//! of ours ([`Recording::back`]) that the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), several
//! lists at a time. A submission goes into the line of submissions
//! (`crate::queue::behind`) as it was made, by the recordings' names; the
//! thread that serves the line goes on with it when they are translated.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the card of the console looks at when the list runs (descriptor heaps,
//! constants, upload memory, indirect arguments): it must stay as it is until
//! the list has run, and no fence behind the list is set before. What D3D12
//! reads at the call is copied at the call: the arrays and structures passed,
//! and the render target and depth views, whose slots may be written again
//! right after. Objects named (pipelines, resources) must live until the list
//! has run; a recording the title resets or releases without submitting it is
//! not run any further.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads.
const CHUNK: usize = 1024;

/// Whether list calls are only written down (`VICTORY_THIN=1`; needs the line
/// of submissions, which it turns on).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted() && crate::host::host().is_some() && crate::queue::line_on() && {
            start();
            true
        }
    })
}

/// Whether it is asked for.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN").is_some_and(|v| v == "1"))
}

/// What a title list keeps: the recording being written and the words of it
/// not handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    closed: bool,
    submitted: bool,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Lets go of the recording there is: one never submitted is not run any
    /// further.
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        self.words.clear();
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        let _caller = crate::host::title_cpu::enter(false, false);
        self.leave();
        self.recording = Some(Arc::new(Recording::new(kind)));
        self.closed = false;
        self.submitted = false;
        self.put(RESET, &[pipeline as u64]);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        let _caller = crate::host::title_cpu::enter(false, true);
        if self.closed || self.recording.is_none() {
            return;
        }
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        let _caller = crate::host::title_cpu::enter(false, true);
        if self.closed || self.recording.is_none() {
            return;
        }
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: the words just made hold the bytes; plain data.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len())
            };
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | len << 16;
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = held(&WORDS).pop().unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
        let words = std::mem::replace(&mut self.words, fresh);
        CHUNKS.fetch_add(1, Relaxed);
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if schedule {
            held(&READY).push_back(recording.clone());
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        let _caller = crate::host::title_cpu::enter(false, false);
        if self.closed {
            return;
        }
        self.put(CLOSE, &[]);
        self.closed = true;
        self.hand_over();
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
/// Recordings with words to translate.
static READY: Mutex<VecDeque<Arc<Recording>>> = Mutex::new(VecDeque::new());
static WORK: Condvar = Condvar::new();
/// Lists of ours nobody uses, closed.
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Since the last line of the log: streams handed over; calls translated and
/// the microseconds that took (all threads), recordings translated, and
/// recordings let go of in the middle.
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One recording of a title list: what was written of it and not translated
/// yet, and the list of ours it goes to.
pub(crate) struct Recording {
    kind: u32,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
    /// For [`SIZES`]: microseconds spent translating it, its calls, when its
    /// first piece began to be translated and when it was submitted.
    spent: AtomicU64,
    /// Of `spent`, the microseconds its threads ran (the rest they waited
    /// or were not given a processor).
    cpu: AtomicU64,
    calls: AtomicU64,
    begun: Mutex<Option<std::time::Instant>>,
    submitted_at: Mutex<Option<std::time::Instant>>,
}

/// Since the last line, the recordings translated to their end: microseconds
/// spent on them, their calls, microseconds from their first piece's start
/// to their end, and from their submission to their end (0: not submitted
/// first), by kind.
static SIZES: Mutex<Vec<(u64, u64, u64, u64, u32, u64)>> = Mutex::new(Vec::new());

/// Whether the resources descriptor slots let go of while a piece of a list
/// is translated are retired together ([`Recording::run`];
/// `VICTORY_RETIRE_PER_PIECE=0`: each at once, as before).
fn retire_per_piece() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RETIRE_PER_PIECE").is_none_or(|v| v != "0"))
}

thread_local! {
    /// This thread's place among those sampled (`super::sample`).
    static SAMPLE_PLACE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// This thread's processor time so far, microseconds: its cycles
/// (`QueryThreadCycleTime`, exact, unlike the clock-tick times of
/// `GetThreadTimes`) at the rate measured once on a spinning thread.
fn thread_cpu_us() -> u64 {
    thread_cpu_ns() / 1000
}

/// [`thread_cpu_us`] in nanoseconds.
fn thread_cpu_ns() -> u64 {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryThreadCycleTime(thread: windows_sys::Win32::Foundation::HANDLE, cycles: *mut u64) -> i32;
    }
    let cycles = || {
        let mut c = 0u64;
        // SAFETY: this thread's pseudo handle and a place for the count.
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
        c
    };
    static PER_US: OnceLock<f64> = OnceLock::new();
    let per_us = *PER_US.get_or_init(|| {
        let (t, c) = (std::time::Instant::now(), cycles());
        while t.elapsed() < std::time::Duration::from_millis(20) {
            std::hint::spin_loop();
        }
        ((cycles() - c) as f64 / t.elapsed().as_micros().max(1) as f64).max(1.0)
    });
    (cycles() as f64 * 1000.0 / per_us) as u64
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// That list was closed by the stream.
    closed: bool,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            spent: AtomicU64::new(0),
            cpu: AtomicU64::new(0),
            calls: AtomicU64::new(0),
            begun: Mutex::new(None),
            submitted_at: Mutex::new(None),
        }
    }

    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Waits until it is translated.
    pub(crate) fn wait(&self) {
        let mut inner = held(&self.inner);
        while !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The list of ours it went to (null: it was never begun).
    pub(crate) fn back(&self) -> This {
        held(&self.inner).back as This
    }

    /// Translates what there is.
    fn run(&self) {
        loop {
            let (chunk, back) = {
                let mut inner = held(&self.inner);
                let Some(chunk) = inner.chunks.pop_front() else {
                    inner.scheduled = false;
                    return;
                };
                if inner.back == 0 {
                    inner.back = back_list(self.kind) as usize;
                }
                (chunk, inner.back as This)
            };
            let began = std::time::Instant::now();
            held(&self.begun).get_or_insert(began);
            let cpu_before = thread_cpu_us();
            let place = SAMPLE_PLACE.with(std::cell::Cell::get);
            super::sample::inside(place, true);
            // What the piece's slots let go of is retired together (at the
            // end of each descriptor table, the rest at the piece's end): one
            // lock of the retired line each time, not one for each slot, which
            // the translating threads stood at 8 to 12% of their time (runs
            // sample-fixed, upload-block 2026-11-29).
            let (calls, closed) = if retire_per_piece() {
                crate::descriptor::host::copy_batch::retiring_together(|| translate(back, &chunk, || self.abandoned.load(Acquire)))
            } else {
                translate(back, &chunk, || self.abandoned.load(Acquire))
            };
            super::sample::inside(place, false);
            self.cpu.fetch_add(thread_cpu_us().saturating_sub(cpu_before), Relaxed);
            STATS[0].fetch_add(calls, Relaxed);
            STATS[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            self.spent.fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            self.calls.fetch_add(calls, Relaxed);
            if closed {
                let now = std::time::Instant::now();
                let us = |t: Option<std::time::Instant>| t.map_or(0, |t| now.saturating_duration_since(t).as_micros() as u64);
                let entry = (
                    self.spent.load(Relaxed),
                    self.calls.load(Relaxed),
                    us(*held(&self.begun)),
                    us(*held(&self.submitted_at)),
                    self.kind,
                    self.cpu.load(Relaxed),
                );
                held(&SIZES).push(entry);
            }
            let mut inner = held(&self.inner);
            inner.kept.push(chunk);
            if closed {
                inner.closed = true;
                let kept = std::mem::take(&mut inner.kept);
                self.done.store(true, Release);
                self.moved.notify_all();
                drop(inner);
                give_back(kept);
                STATS[2].fetch_add(1, Relaxed);
                crate::queue::line_moved();
            }
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            if !inner.closed {
                // Left in the middle.
                STATS[3].fetch_add(1, Relaxed);
                super::close(inner.back as This);
            }
            held(&BACKS).push(inner.back);
        }
    }
}

fn give_back(streams: Vec<Vec<u64>>) {
    let mut words = held(&WORDS);
    for mut s in streams {
        if words.len() < 1024 && s.capacity() <= 16 * CHUNK {
            s.clear();
            words.push(s);
        }
    }
}

/// A list of ours, closed.
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    let list: This = Box::into_raw(super::boxed(kind, std::ptr::null(), false)).cast_const().cast();
    super::close(list);
    list
}

fn start() {
    let default = if std::thread::available_parallelism().is_ok_and(|n| n.get() >= 24) {
        8usize
    } else {
        6usize
    };
    let threads = std::env::var("VICTORY_THIN_THREADS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
        .clamp(1, 32);
    for i in 0..threads {
        let worker = move || {
            crate::cores::keep_many_on_fast_cores("victory-list");
            crate::queue::no_drain_here();
            SAMPLE_PLACE.with(|p| p.set(super::sample::register()));
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        match ready.pop_front() {
                            Some(r) => break r,
                            None => ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner()),
                        }
                    }
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run())).is_err() {
                    crate::host::fail(format_args!("a thread that translates lists panicked"));
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("victory-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    tracing::info!(threads, "list calls are written down and translated by threads of ours (VICTORY_THIN=1)");
}

/// The recordings of submitted lists, in order (one that was not begun is left
/// out).
pub(crate) fn submitted(lists: &[This]) -> Arc<[Arc<Recording>]> {
    lists
        .iter()
        .filter(|l| !l.is_null())
        .filter_map(|&l| {
            // SAFETY: the title passes its lists, which nobody records into now.
            let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
            front.close();
            front.submitted = true;
            if let Some(r) = &front.recording {
                held(&r.submitted_at).get_or_insert_with(std::time::Instant::now);
            }
            front.recording.clone()
        })
        .collect()
}

/// Whether the submit lane, when it cannot go on, has the lists the first
/// entry of each queue stands for translated first ([`hurry`]; off unless
/// `VICTORY_THIN_HURRY=1`). It changed nothing in run thin-hurry
/// (2026-11-29): of the lists the lane stood at, 80-97% were already being
/// translated when it looked, and the frame rate and the lane's idle time
/// stayed as they were.
pub(crate) fn hurry_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN_HURRY").is_some_and(|v| v == "1"))
}

/// Since the last line: of the recordings [`hurry`] was asked for that were
/// not translated yet, those it moved to the front of [`READY`], those already
/// there, those being translated or with nothing handed over yet.
static HURRIED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The submit lane stands until `recordings` are translated: those among
/// [`READY`] go to its front (in their order), ahead of lists submitted later
/// or not submitted yet. The title hands its lists over in pieces as it
/// records them, so lists it records for the next frames fill [`READY`]
/// while the first entry of the line, which the lane needs now, waits behind
/// them (runs stall-heads, 2026-11-29: the main queue's first entry stood at
/// its lists' translation at every long stall of the lane).
pub(crate) fn hurry(recordings: &[Arc<Recording>]) {
    if !hurry_on() {
        return;
    }
    let mut ready = held(&READY);
    let mut front = 0;
    for r in recordings.iter().filter(|r| !r.done()) {
        match ready.iter().position(|q| Arc::ptr_eq(q, r)) {
            Some(at) if at == front => {
                front += 1;
                HURRIED[1].fetch_add(1, Relaxed);
            }
            Some(at) => {
                if let Some(q) = ready.remove(at) {
                    ready.insert(front, q);
                }
                front += 1;
                HURRIED[0].fetch_add(1, Relaxed);
            }
            None => {
                HURRIED[2].fetch_add(1, Relaxed);
            }
        }
    }
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !wanted() || !on() {
        return;
    }
    {
        // The lists translated, by what they cost: how many, the largest,
        // and of the five largest their calls, time from the first piece and
        // from submission.
        let mut sizes = std::mem::take(&mut *held(&SIZES));
        sizes.sort_unstable_by_key(|s| std::cmp::Reverse(s.0));
        let total: u64 = sizes.iter().map(|s| s.0).sum();
        let ran: u64 = sizes.iter().map(|s| s.5).sum();
        let over = |ms: u64| sizes.iter().filter(|s| s.0 >= ms * 1000).count() as f64 / frames;
        let top: Vec<String> = sizes
            .iter()
            .take(5)
            .map(|&(us, calls, began, submitted, kind, cpu)| {
                format!(
                    "{:.1} ms, {:.1} of it running ({calls} calls, kind {kind}; {:.1} ms from its first piece, {:.1} from its submission)",
                    us as f64 / 1000.0,
                    cpu as f64 / 1000.0,
                    began as f64 / 1000.0,
                    submitted as f64 / 1000.0
                )
            })
            .collect();
        tracing::info!(
            "lists translated per frame: {:.1}, {:.1} ms in all, {:.1} of it running; {:.2} of 2 ms or more, {:.2} of 5 ms or more; the largest since \
             the last line: {}",
            sizes.len() as f64 / frames,
            total as f64 / 1000.0 / frames,
            ran as f64 / 1000.0 / frames,
            over(2),
            over(5),
            top.join("; ")
        );
    }
    {
        // The process's processor time since the last line, in processors.
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        static LAST: Mutex<Option<(std::time::Instant, u64)>> = Mutex::new(None);
        // SAFETY: zeroed is a valid FILETIME, and the call writes them.
        let mut t: [FILETIME; 4] = unsafe { std::mem::zeroed() };
        let [a, b, c, d] = &mut t;
        // SAFETY: this process's pseudo handle; pointers to the above.
        unsafe { GetProcessTimes(GetCurrentProcess(), a, b, c, d) };
        let of = |f: &FILETIME| u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime);
        let cpu = of(&t[2]) + of(&t[3]);
        let now = std::time::Instant::now();
        let mut last = held(&LAST);
        if let Some((then, was)) = *last {
            let wall = now.duration_since(then).as_nanos() as f64 / 100.0;
            let processors = std::thread::available_parallelism().map_or(0, |n| n.get());
            // Its committed memory and working set, and what the PC has free.
            use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
            use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
            // SAFETY: zeroed plain data with its size set; this process.
            let (private, working, free) = unsafe {
                let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
                c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
                GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb);
                let mut m: MEMORYSTATUSEX = std::mem::zeroed();
                m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
                GlobalMemoryStatusEx(&mut m);
                (c.PrivateUsage as u64, c.WorkingSetSize as u64, m.ullAvailPhys)
            };
            tracing::info!(
                "the process used {:.2} of the {processors} processors since the last line; {} MiB committed, {} MiB in                  memory, {} MiB of the PC's memory free",
                (cpu - was) as f64 / wall.max(1.0),
                private >> 20,
                working >> 20,
                free >> 20
            );
        }
        *last = Some((now, cpu));
    }
    let h: Vec<f64> = HURRIED.iter().map(|h| h.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "lists the submit lane stood at, per frame, counted at each of its looks (VICTORY_THIN_HURRY): {:.1} moved to the front of the line of lists to \
         translate, {:.1} already at its front, {:.1} being translated or with nothing handed over yet",
        h[0],
        h[1],
        h[2]
    );
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "list calls translated by threads of ours per frame (VICTORY_THIN): {:.0} in {:.1} ms (all threads), {:.1} lists, {:.1} pieces; left in the middle {:.2}",
        s[0],
        s[1] / 1000.0,
        s[2],
        CHUNKS.swap(0, Relaxed) as f64 / frames,
        s[3]
    );
    op_stats::line(frames);
    super::sample::log(frames);
    crate::host::scratch_line(frames);
    crate::draw::phase::line(frames);
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title calls,
/// and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[derive(Clone, Copy)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        /// The plain methods' names, by op.
        const PLAIN_NAMES: &[&str] = &[$(stringify!($name)),*];
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        /// Whether `op` was one of them; done on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    COMPUTE_TABLE compute_table = state::compute_table, (slot: u32, handle: u64);
    GRAPHICS_TABLE graphics_table = state::graphics_table, (slot: u32, handle: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u64);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64);
    SYNC sync = super::sync, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
/// Work of ours (`super::external`), boxed.
const EXTERNAL: u64 = after(17);

/// Writes down work of ours at this place of a title list's stream
/// ([`super::external`]); gives it back if the list is not written down.
pub(super) fn put_external(this: This, work: super::External) -> Result<(), super::External> {
    if !wanted() || !on() {
        return Err(work);
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return Err(work);
    }
    front.put(EXTERNAL, &[Box::into_raw(Box::new(work)) as u64]);
    Ok(())
}

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A view's record as it is now (zeros for no view), so that its slot may be
/// written again: the copy stands for the handle.
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a descriptor slot the title passes (they are larger).
        unsafe {
            std::ptr::copy_nonoverlapping(handle as *const u8, words.as_mut_ptr().cast(), size_of::<RtvRecord>())
        };
    }
    words
}
const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    front.put(UPLOAD, &[Box::into_raw(Box::new(block)) as u64]);
    place
}
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        front(this).put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    if count == 0 {
        return;
    }
    match super::decode_barrier_groups(count, groups) {
        super::EncodedGroups::Skip => super::note_enhanced_skipped(),
        super::EncodedGroups::Global => front(this).put(BARRIER_GROUPS, &[1]),
        super::EncodedGroups::Scoped(ops) => {
            front(this).put_with(
                BARRIER_GROUPS,
                &[2, ops.len() as u64],
                &[bytes_of(ops.as_ptr(), ops.len())],
            );
        }
    }
}
extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, count as usize)],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views of 128 bytes.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

/// Makes the calls of a stream on `list`: how many, and whether the last one
/// closed it. Once `left` says so only what must not be lost is done.
fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = left();
    let stats = op_stats::on();
    let timed_piece = stats && crate::draw::phase::pick_eighth();
    if timed_piece { op_stats::start_piece(); }
    let mut timed: Option<(u64, std::time::Instant, u64, u64)> = None;
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        calls += 1;
        let full_rate = stats && (matches!(op, COPY_TEXTURE | RESET | CLOSE) || op == Plain::DISPATCH_X as u64);
        if timed_piece || full_rate || timed.is_some() {
            let now = std::time::Instant::now();
            let cpu = thread_cpu_ns();
            if let Some((was, began, weight, cpu_began)) = timed.take() {
                op_stats::spent(was, (now - began).as_nanos() as u64, cpu.saturating_sub(cpu_began), weight);
            }
            if timed_piece || full_rate {
                timed = Some((op, now, if full_rate { 1 } else { 8 }, cpu));
            }
        }
        if timed_piece { op_stats::seen(list, op, w); }
        if calls % 64 == 0 {
            skip = left();
        }
        if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once.
            let block = *unsafe { Box::from_raw(w[0] as *mut Upload) };
            // SAFETY: a list of ours.
            let uploads = unsafe { &(*list.cast::<List>()).uploads };
            held(uploads).push(block);
            continue;
        }
        if op == EXTERNAL {
            // SAFETY: made by `put_external`, named once.
            let work = *unsafe { Box::from_raw(w[0] as *mut super::External) };
            // (A recording let go of drops it unrun.)
            if !skip {
                super::run_external(list, work);
            }
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        if stats && op == Plain::DISPATCH_X as u64 {
            crate::draw::phase::XBOX.set(true);
            let handled = run_plain(op, list, w);
            crate::draw::phase::XBOX.set(false);
            if handled { continue; }
        } else if run_plain(op, list, w) {
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            RESET => {
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
            }
            CLOSE => {
                super::close(list);
                closed = true;
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => match w.first().copied().unwrap_or(0) {
                1 => super::apply_encoded_groups(list, true, &[]),
                2 => {
                    let count = w.get(1).copied().unwrap_or(0) as usize;
                    let ptr: *const (u64, u64) = at(w, 2, count);
                    // SAFETY: `put_with` wrote `count` aligned `(u64, u64)` pairs right after the 2 header words.
                    let ops = if count == 0 || ptr.is_null() {
                        &[]
                    } else {
                        unsafe { std::slice::from_raw_parts(ptr, count) }
                    };
                    super::apply_encoded_groups(list, false, ops);
                }
                _ => {}
            },
            VIEWPORTS => state::viewports(list, n as u32, at(w, 1, n)),
            SCISSORS => state::scissors(list, n as u32, at(w, 1, n)),
            BLEND_FACTOR => state::blend_factor(list, at(w, 1, n)),
            HEAPS => state::heaps(list, n as u32, at(w, 1, n)),
            COMPUTE_CONSTANTS => {
                state::compute_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            GRAPHICS_CONSTANTS => {
                state::graphics_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            INDEX_BUFFER => state::index_buffer(list, at(w, 1, n)),
            VERTEX_BUFFERS => {
                let views = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
                state::vertex_buffers(list, w[0] as u32, (w[0] >> 32) as u32, views);
            }
            TARGETS => {
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(n) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(n) } else { 0 };
                state::targets(list, n as u32, handles.as_ptr(), 0, &depth);
            }
            CLEAR_RTV => {
                super::clear_rtv(
                    list,
                    w[1..].as_ptr() as u64,
                    at_or(w, 1 + RECORD),
                    n as u32,
                    at(w, 1 + RECORD + 2, n),
                );
            }
            CLEAR_DSV => {
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                if stats { crate::draw::phase::COPY.set(true); }
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
                if stats { crate::draw::phase::COPY.set(false); }
            }
            _ => {}
        }
    }
    if let Some((was, began, weight, cpu_began)) = timed {
        op_stats::spent(was, began.elapsed().as_nanos() as u64, thread_cpu_ns().saturating_sub(cpu_began), weight);
    }
    (calls, closed)
}

/// With `VICTORY_THIN_STATS=1`: per op of the stream, the calls, the time
/// translating them, and the calls that repeat the op's last call with the
/// same arguments (and slot, where it has one) in the same list: work that
/// could be left out, a state set to what it already was. (Approximate: a
/// list whose pieces go to several threads restarts its count on each, and
/// a repeat after a call that resets that state, such as another root
/// signature, is not one.)
mod op_stats {
    use super::*;
    use std::sync::atomic::AtomicU64;

    const OPS: usize = 64;
    static STATS: [[AtomicU64; 4]; OPS] = [const { [const { AtomicU64::new(0) }; 4] }; OPS];

    pub(super) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_THIN_STATS").is_some_and(|v| v == "1"))
    }

    /// A call of `op` took `ns` of wall time, `cpu` of it running.
    pub(super) fn spent(op: u64, ns: u64, cpu: u64, weight: u64) {
        let at = (op as usize).min(OPS - 1);
        STATS[at][0].fetch_add(weight, Relaxed);
        STATS[at][1].fetch_add(ns * weight, Relaxed);
        STATS[at][3].fetch_add(cpu.min(ns) * weight, Relaxed);
    }

    /// The key a call's state is kept under: its op, and its slot for the
    /// methods that set one of several.
    fn key(op: u64, w: &[u64]) -> u64 {
        let slotted = [
            Plain::COMPUTE_TABLE,
            Plain::GRAPHICS_TABLE,
            Plain::COMPUTE_CONSTANT,
            Plain::GRAPHICS_CONSTANT,
            Plain::COMPUTE_VIEW,
            Plain::GRAPHICS_VIEW,
        ]
        .iter()
        .any(|p| *p as u64 == op)
            || op == COMPUTE_CONSTANTS
            || op == GRAPHICS_CONSTANTS
            || op == VERTEX_BUFFERS;
        let slot = if slotted { w.first().map_or(0, |&v| v & 0xffff_ffff) } else { 0 };
        op | slot << 16
    }

    /// Whether repeating it can be left out at all: state, not work.
    fn state(op: u64) -> bool {
        [
            Plain::TOPOLOGY,
            Plain::STENCIL_REF,
            Plain::DEPTH_BOUNDS,
            Plain::COMPUTE_TABLE,
            Plain::GRAPHICS_TABLE,
            Plain::COMPUTE_CONSTANT,
            Plain::GRAPHICS_CONSTANT,
            Plain::COMPUTE_VIEW,
            Plain::GRAPHICS_VIEW,
            Plain::SET_PIPELINE,
        ]
        .iter()
        .any(|p| *p as u64 == op)
            || [VIEWPORTS, SCISSORS, BLEND_FACTOR, HEAPS, COMPUTE_CONSTANTS, GRAPHICS_CONSTANTS, INDEX_BUFFER, VERTEX_BUFFERS, TARGETS]
                .contains(&op)
    }

    thread_local! {
        static LAST: std::cell::RefCell<(usize, std::collections::HashMap<u64, u64>)> =
            std::cell::RefCell::new((0, std::collections::HashMap::new()));
    }

    pub(super) fn start_piece() {
        LAST.with(|l| l.borrow_mut().1.clear());
    }

    pub(super) fn seen(list: This, op: u64, w: &[u64]) {
        if !state(op) {
            if op == RESET {
                LAST.with(|l| l.borrow_mut().1.clear());
            }
            return;
        }
        let hash = w.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &v| (h ^ v).wrapping_mul(0x100_0000_01b3));
        let repeat = LAST.with(|l| {
            let mut l = l.borrow_mut();
            if l.0 != list as usize {
                l.0 = list as usize;
                l.1.clear();
            }
            l.1.insert(key(op, w), hash) == Some(hash)
        });
        if repeat {
            STATS[(op as usize).min(OPS - 1)][2].fetch_add(8, Relaxed);
        }
    }

    fn name(op: u64) -> &'static str {
        const AFTER: [&str; 18] = [
            "reset", "close", "upload", "barrier", "barrier groups", "viewports", "scissors", "blend factor", "heaps",
            "compute constants", "graphics constants", "index buffer", "vertex buffers", "targets", "clear rtv",
            "clear dsv", "copy texture", "external",
        ];
        let op = op as usize;
        PLAIN_NAMES.get(op).copied().or_else(|| AFTER.get(op.wrapping_sub(Plain::END as usize)).copied()).unwrap_or("?")
    }

    #[cfg(test)]
    #[test]
    fn ops_are_named_as_the_stream_numbers_them() {
        assert_eq!(name(Plain::DRAW as u64), "draw");
        assert_eq!(name(Plain::SET_PIPELINE as u64), "set_pipeline");
        assert_eq!(name(RESET), "reset");
        assert_eq!(name(COPY_TEXTURE), "copy texture");
        assert_eq!(name(EXTERNAL), "external");
        assert!(state(Plain::GRAPHICS_TABLE as u64) && !state(Plain::DRAW as u64));
        assert_ne!(key(Plain::GRAPHICS_TABLE as u64, &[1, 5]), key(Plain::GRAPHICS_TABLE as u64, &[2, 5]));
    }

    pub(super) fn line(frames: f64) {
        if !on() {
            return;
        }
        let mut rows: Vec<(usize, [u64; 4])> = STATS
            .iter()
            .enumerate()
            .map(|(i, s)| (i, [0, 1, 2, 3].map(|k| s[k].swap(0, Relaxed))))
            .filter(|(_, s)| s[0] > 0)
            .collect();
        rows.sort_by_key(|(_, s)| std::cmp::Reverse(s[1]));
        let calls: u64 = rows.iter().map(|r| r.1[0]).sum();
        let repeats: u64 = rows.iter().map(|r| r.1[2]).sum();
        let ns: u64 = rows.iter().map(|r| r.1[1]).sum();
        let text: Vec<String> = rows
            .iter()
            .map(|(op, s)| {
                format!(
                    "{} {:.0} calls {:.1} ms, {:.1} running ({:.0}% repeats)",
                    name(*op as u64),
                    s[0] as f64 / frames,
                    s[1] as f64 / 1e6 / frames,
                    s[3] as f64 / 1e6 / frames,
                    100.0 * s[2] as f64 / s[0].max(1) as f64
                )
            })
            .collect();
        tracing::info!(
            "list calls by op per frame (VICTORY_THIN_STATS=1): {:.0} calls, {:.1} ms, {:.0} of them repeats of the same state; {}",
            calls as f64 / frames,
            ns as f64 / 1e6 / frames,
            repeats as f64 / frames,
            text.join("; ")
        );
    }
}

/// The table of a list whose calls are written down: that of the others with
/// the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 50] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_view as *const ()),
    (44, graphics_view as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, list_reset_x as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Every method of the tables that records is written down too: what is
    /// left in both tables alike records nothing.
    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 28, 29, 33, 34, 73, 99, 124];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(
                METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot),
                "slot {slot} is written down and not there"
            );
        }
    }

    /// Arguments come out of a stream as they went in.
    #[test]
    fn a_stream_gives_back_what_was_written() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, Word::word(-7i32), 5]);
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        f.put_with(COMPUTE_CONSTANTS, &[4 | 2 << 32, 3], &[bytes_of([7u32, 8, 9].as_ptr(), 3)]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (Plain::DRAW_INDEXED as u64, 5));
        assert_eq!(<i32 as Word>::unword(s[4]), -7);
        let w = &s[6..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16, w[1]), (VIEWPORTS, 4, 1));
        // SAFETY: what was written just now.
        assert_eq!(unsafe { *at::<[f32; 6]>(&w[1..], 1, 1) }, viewport);
        let w = &w[5..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16), (COMPUTE_CONSTANTS, 4));
        // SAFETY: as above.
        assert_eq!(unsafe { *at::<[u32; 3]>(&w[1..], 2, 3) }, [7, 8, 9]);
        assert!(at::<u32>(&w[1..], 2, 0).is_null());
    }

    /// Work of ours written down in a stream is taken out of it once: run
    /// on the list the stream is translated on, or dropped unrun when the
    /// recording was let go of (or there is no host list).
    #[test]
    fn external_work_is_taken_out_once() {
        use std::sync::atomic::AtomicUsize;
        struct Counted(Arc<AtomicUsize>);
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_add(1, Relaxed);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        let ran = Arc::new(AtomicUsize::new(0));
        let make = || -> super::super::External {
            let guard = Counted(dropped.clone());
            let ran = ran.clone();
            Box::new(move |_| {
                let _kept = &guard;
                ran.fetch_add(1, Relaxed);
                true
            })
        };
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        f.put(Plain::TOPOLOGY as u64, &[4]);
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        let s = std::mem::take(&mut f.words);
        let (calls, closed) = translate(std::ptr::null(), &s, || true);
        assert_eq!((calls, closed), (3, false));
        assert_eq!((ran.load(Relaxed), dropped.load(Relaxed)), (0, 2));
        // Not let go of, but without a host list behind it: dropped unrun.
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        let s = std::mem::take(&mut f.words);
        assert_eq!(translate(std::ptr::null(), &s, || false), (1, false));
        assert_eq!((ran.load(Relaxed), dropped.load(Relaxed)), (0, 3));
        f.recording = None;
    }

    /// A view's record is the one at the call, also if its slot is written
    /// again right after.
    #[test]
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [0x5256_5476u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let kept = record(slot.as_ptr() as u64);
        slot[1] = 99;
        assert_eq!(slot[1], 99);
        assert_eq!(kept[1], 2);
        assert_eq!(record(0), [0; RECORD]);
    }
}
