//! Unified priority work-stealing multiplexer for synchronous fan-outs and
//! low-priority background housekeeping.
//!
//! Replaces multiple separate, uncoordinated worker pools (`victory-land-*`,
//! `victory-under-*`, `victory-wide-*`, `victory-sweep`) with a single shared
//! pool sized to the host CPU (`VICTORY_MUX_THREADS`, default 8 on 12+ logical
//! CPUs else 6).
//!
//! - **High-priority lane (`parallel_for`, `parallel_for_once`)**: lock-free
//!   `AtomicUsize` work claiming (zero per-item mutex contention), supports
//!   concurrent and nested callers without a global serialization lock, and
//!   uses a brief spin-before-park so back-to-back fan-outs in a submission
//!   wake in sub-microsecond latency.
//! - **Low-priority lane (`spawn_low`)**: runs background maintenance such as
//!   1 Hz `host::sweep()` only when the high-priority lane is empty, preventing
//!   background work from preempting submission-critical fan-outs or adding
//!   extra OS threads.
//!
//! Toggleable via `VICTORY_MUX` (default on; `=0` falls back to legacy pools).

use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Whether the unified multiplexer is active (`VICTORY_MUX`, default on).
#[inline]
pub(crate) fn enabled() -> bool {
    crate::toggled!("VICTORY_MUX")
}

/// Total concurrency target (workers + calling thread).
pub(crate) fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if let Some(v) = std::env::var("VICTORY_MUX_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            return v.clamp(1, 16);
        }
        if std::thread::available_parallelism().ok().is_some_and(|n| n.get() >= 12) {
            8
        } else {
            6
        }
    })
}

struct Batch {
    /// Erased `&'a (dyn Fn(usize) + Sync)`.
    /// Valid until `parallel_for` removes this batch from `high` and observes
    /// `active == 0`.
    func: *const (dyn Fn(usize) + Sync),
    count: usize,
    next: AtomicUsize,
    active: AtomicUsize,
    closed: AtomicBool,
    drained: AtomicBool,
    panicked: AtomicBool,
    done_mu: Mutex<()>,
    done_cv: Condvar,
}

// SAFETY: `func` is `Sync`, and `parallel_for` blocks until `active == 0`
// after removing the batch from the queue so `func` always outlives every call.
unsafe impl Send for Batch {}
unsafe impl Sync for Batch {}

impl Batch {
    #[inline]
    fn mark_drained(&self, mux: &Mux) {
        if !self.drained.swap(true, Ordering::AcqRel) {
            mux.pending.fetch_sub(1, Ordering::AcqRel);
        }
    }

    #[inline]
    fn claim(&self, mux: &Mux) -> Option<usize> {
        if self.closed.load(Ordering::Relaxed) {
            return None;
        }
        let i = self.next.fetch_add(1, Ordering::Relaxed);
        if i + 1 >= self.count {
            self.mark_drained(mux);
        }
        (i < self.count).then_some(i)
    }

    fn run_worker(&self, mux: &Mux) {
        let mut hit_panic = false;
        while let Some(i) = self.claim(mux) {
            // SAFETY: this worker is counted in `self.active`, so `parallel_for`
            // cannot return until we decrement `self.active` below.
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                (*self.func)(i);
            }));
            if res.is_err() {
                hit_panic = true;
                self.closed.store(true, Ordering::Release);
                break;
            }
        }
        if hit_panic {
            self.panicked.store(true, Ordering::Release);
        }
        if self.active.fetch_sub(1, Ordering::SeqCst) == 1 {
            let _g = self.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.done_cv.notify_all();
        }
    }
}

struct Queues {
    high: VecDeque<Arc<Batch>>,
    low: VecDeque<Box<dyn FnOnce() + Send>>,
}

struct Mux {
    queues: Mutex<Queues>,
    wake: Condvar,
    /// Approximate count of pending high + low tasks for lock-free spin checks.
    pending: AtomicUsize,
    workers: usize,
}

enum Task {
    High(Arc<Batch>),
    Low(Box<dyn FnOnce() + Send>),
}

impl Mux {
    fn new(total_threads: usize) -> &'static Mux {
        let workers = total_threads.saturating_sub(1);
        let mux: &'static Mux = Box::leak(Box::new(Mux {
            queues: Mutex::new(Queues {
                high: VecDeque::new(),
                low: VecDeque::new(),
            }),
            wake: Condvar::new(),
            pending: AtomicUsize::new(0),
            workers,
        }));
        for i in 0..workers {
            let _ = std::thread::Builder::new()
                .name(format!("victory-mux-{i}"))
                .spawn(move || {
                    crate::cores::keep_many_on_fast_cores("victory-mux");
                    mux.worker_loop();
                });
        }
        mux
    }

    fn take_task(&self, q: &mut Queues) -> Option<Task> {
        // High-priority synchronous fan-outs always preempt low-priority tasks.
        while let Some(front) = q.high.front() {
            if front.closed.load(Ordering::Acquire)
                || front.next.load(Ordering::Relaxed) >= front.count
            {
                q.high.pop_front();
                continue;
            }
            // Increment `active` while holding `queues` lock so `parallel_for`
            // cannot observe `active == 0` and return while this worker holds a ref.
            front.active.fetch_add(1, Ordering::AcqRel);
            return Some(Task::High(Arc::clone(front)));
        }
        if let Some(job) = q.low.pop_front() {
            self.pending.fetch_sub(1, Ordering::AcqRel);
            return Some(Task::Low(job));
        }
        None
    }

    fn worker_loop(&self) {
        let mut priority = crate::cores::Priority::new();
        loop {
            // Brief spin-before-park to avoid OS condvar latency between
            // back-to-back fan-outs within the same submission.
            for _ in 0..256 {
                if self.pending.load(Ordering::Acquire) > 0 {
                    break;
                }
                std::hint::spin_loop();
            }
            let task = {
                let mut q = self.queues.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(t) = self.take_task(&mut q) {
                        break t;
                    }
                    q = self.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                }
            };
            match task {
                Task::High(batch) => {
                    priority.keep();
                    let _span = crate::timeline::span("mux: high-priority job");
                    batch.run_worker(self);
                }
                Task::Low(job) => {
                    priority.set_below_normal();
                    let _span = crate::timeline::span("mux: low-priority job");
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                    priority.keep();
                }
            }
        }
    }
}

fn global() -> &'static Mux {
    static MUX: OnceLock<&'static Mux> = OnceLock::new();
    MUX.get_or_init(|| Mux::new(threads()))
}

/// Runs `f(0..count)` across the shared high-priority multiplexer pool and the
/// calling thread, returning once every index has completed.
pub(crate) fn parallel_for(count: usize, f: &(dyn Fn(usize) + Sync)) {
    if count == 0 {
        return;
    }
    let mux = global();
    if count < 2 || mux.workers == 0 {
        (0..count).for_each(f);
        return;
    }
    let _spread = crate::timeline::span("mux: parallel_for");
    // SAFETY: erased lifetime is strictly bounded by this function call; we
    // remove `batch` from `queues.high` and wait until `batch.active == 0`
    // before returning.
    let func = unsafe {
        std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(f)
    };
    let batch = Arc::new(Batch {
        func,
        count,
        next: AtomicUsize::new(0),
        active: AtomicUsize::new(0),
        closed: AtomicBool::new(false),
        drained: AtomicBool::new(false),
        panicked: AtomicBool::new(false),
        done_mu: Mutex::new(()),
        done_cv: Condvar::new(),
    });
    let wake_n = (count - 1).min(mux.workers);
    {
        let mut q = mux.queues.lock().unwrap_or_else(|e| e.into_inner());
        q.high.push_back(Arc::clone(&batch));
        mux.pending.fetch_add(1, Ordering::AcqRel);
    }
    if wake_n >= mux.workers {
        mux.wake.notify_all();
    } else {
        for _ in 0..wake_n {
            mux.wake.notify_one();
        }
    }
    // Calling thread participates directly via lock-free atomic claiming.
    let caller_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        while let Some(i) = batch.claim(mux) {
            f(i);
        }
    }));
    // Close and remove from queue so no new worker can enter `batch`.
    batch.closed.store(true, Ordering::Release);
    batch.mark_drained(mux);
    {
        let mut q = mux.queues.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = q.high.iter().position(|b| Arc::ptr_eq(b, &batch)) {
            q.high.remove(pos);
        }
    }
    // Spin briefly before parking on `done_cv` for straggler workers.
    for _ in 0..256 {
        if batch.active.load(Ordering::Acquire) == 0 {
            break;
        }
        std::hint::spin_loop();
    }
    if batch.active.load(Ordering::Acquire) > 0 {
        let mut g = batch.done_mu.lock().unwrap_or_else(|e| e.into_inner());
        while batch.active.load(Ordering::Acquire) > 0 {
            g = batch.done_cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
    if let Err(panic) = caller_res {
        std::panic::resume_unwind(panic);
    }
    assert!(!batch.panicked.load(Ordering::Acquire), "a multiplexer worker panicked");
}

/// Runs a `Vec` of `FnOnce() + Send` jobs in parallel across the high-priority
/// multiplexer with zero per-job heap wrapping or per-item mutexes.
pub(crate) fn parallel_for_once<F: FnOnce() + Send>(jobs: Vec<F>) {
    let count = jobs.len();
    if count < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    struct Slot<F>(UnsafeCell<Option<F>>);
    // SAFETY: each index `i` in `0..count` is claimed at most once by a single
    // thread via `Batch::claim`'s atomic `fetch_add(1)`.
    unsafe impl<F: Send> Sync for Slot<F> {}

    let slots: Vec<Slot<F>> = jobs.into_iter().map(|j| Slot(UnsafeCell::new(Some(j)))).collect();
    parallel_for(count, &|i| {
        // SAFETY: index `i` is uniquely owned by this thread.
        if let Some(job) = unsafe { (*slots[i].0.get()).take() } {
            job();
        }
    });
}

/// Enqueues a fire-and-forget low-priority background task (runs only when no
/// high-priority synchronous fan-out is pending).
pub(crate) fn spawn_low(job: impl FnOnce() + Send + 'static) {
    let mux = global();
    if mux.workers == 0 {
        job();
        return;
    }
    {
        let mut q = mux.queues.lock().unwrap_or_else(|e| e.into_inner());
        q.low.push_back(Box::new(job));
        mux.pending.fetch_add(1, Ordering::AcqRel);
    }
    mux.wake.notify_one();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn parallel_for_runs_every_item_once_including_concurrent_and_nested() {
        let hits: Vec<AtomicUsize> = (0..256).map(|_| AtomicUsize::new(0)).collect();
        parallel_for(hits.len(), &|i| {
            hits[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));

        // Nested parallel_for must not deadlock.
        let sum = AtomicU64::new(0);
        parallel_for(8, &|outer| {
            parallel_for(16, &|inner| {
                sum.fetch_add((outer * 16 + inner) as u64, Ordering::Relaxed);
            });
        });
        assert_eq!(sum.load(Ordering::Relaxed), (0..128u64).sum::<u64>());
    }

    #[test]
    fn parallel_for_once_runs_all_jobs() {
        let total = Arc::new(AtomicUsize::new(0));
        let jobs: Vec<_> = (1..=64usize)
            .map(|n| {
                let total = Arc::clone(&total);
                move || {
                    total.fetch_add(n, Ordering::Relaxed);
                }
            })
            .collect();
        parallel_for_once(jobs);
        assert_eq!(total.load(Ordering::Relaxed), (1..=64usize).sum::<usize>());
    }

    #[test]
    fn spawn_low_executes_background_work() {
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let done2 = Arc::clone(&done);
        spawn_low(move || {
            let mut g = done2.0.lock().unwrap();
            *g = true;
            done2.1.notify_all();
        });
        let mut g = done.0.lock().unwrap();
        while !*g {
            g = done.1.wait(g).unwrap();
        }
    }
}
