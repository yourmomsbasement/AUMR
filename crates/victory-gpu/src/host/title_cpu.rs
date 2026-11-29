//! Thread CPU time for the title's graphics callers. Kernel + user time is
//! measured over intervals of the same OS thread. Cycle samples inside our
//! recording callbacks estimate how much of that CPU belonged to the shim.
//! The residual includes title code and any uninstrumented API calls.
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::FILETIME;
use windows_sys::Win32::System::Threading::{GetCurrentThread, GetCurrentThreadId, GetThreadTimes};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryThreadCycleTime(
        thread: windows_sys::Win32::Foundation::HANDLE,
        cycles: *mut u64,
    ) -> i32;
}

#[derive(Default)]
struct Thread {
    seed: u32,
    render: bool,
    measured: bool,
    base: Option<(Instant, u64, u64)>,
    shim_cycles: u64,
}
thread_local! { static THREAD: RefCell<Thread> = RefCell::default(); }
static NS: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];

fn cycles() -> u64 {
    let mut n = 0;
    // SAFETY: current thread pseudo-handle and a writable counter.
    unsafe {
        QueryThreadCycleTime(GetCurrentThread(), &mut n);
    }
    n
}
fn cpu_ns() -> Option<u64> {
    let mut f = [FILETIME::default(); 4];
    let [a, b, k, u] = &mut f;
    // SAFETY: current thread and four distinct time values.
    if unsafe { GetThreadTimes(GetCurrentThread(), a, b, k, u) } == 0 {
        return None;
    }
    let time =
        |v: &FILETIME| ((u64::from(v.dwHighDateTime) << 32) | u64::from(v.dwLowDateTime)) * 100;
    Some(time(k) + time(u))
}

pub(crate) struct Call {
    start: u64,
    weight: u64,
}

pub(crate) fn enter(present: bool, frequent: bool) -> Option<Call> {
    if !crate::draw::phase::on() {
        return None;
    }
    THREAD.with_borrow_mut(|s| {
        s.render |= present;
        if s.measured {
            return None;
        }
        if s.seed == 0 {
            // SAFETY: returns the calling thread's ID.
            s.seed = unsafe { GetCurrentThreadId() } | 1;
        }
        s.seed ^= s.seed << 13;
        s.seed ^= s.seed >> 17;
        s.seed ^= s.seed << 5;
        if frequent && s.seed & 31 != 0 {
            return None;
        }
        let now = Instant::now();
        let start = cycles();
        if s.base
            .is_none_or(|(t, _, _)| now - t >= Duration::from_millis(250))
        {
            let cpu = cpu_ns()?;
            if let Some((_, c, t)) = s.base {
                let dt = cpu.saturating_sub(t);
                let elapsed = start.saturating_sub(c).max(1);
                let shim = u128::from(dt) * u128::from(s.shim_cycles) / u128::from(elapsed);
                let stats = &NS[usize::from(s.render)];
                stats[0].fetch_add(dt, Relaxed);
                stats[1].fetch_add(shim as u64, Relaxed);
            }
            s.base = Some((now, start, cpu));
            s.shim_cycles = 0;
        }
        s.measured = true;
        Some(Call {
            start,
            weight: if frequent { 32 } else { 1 },
        })
    })
}
impl Drop for Call {
    fn drop(&mut self) {
        let dt = cycles().saturating_sub(self.start);
        THREAD.with_borrow_mut(|s| {
            s.measured = false;
            s.shim_cycles += dt * self.weight;
        });
    }
}
pub(super) fn report(frames: f64) {
    if !crate::draw::phase::on() {
        return;
    }
    for (name, stats) in ["recording", "present"].into_iter().zip(&NS) {
        let total = stats[0].swap(0, Relaxed) as f64 / 1e6 / frames;
        let shim = stats[1].swap(0, Relaxed) as f64 / 1e6 / frames;
        tracing::info!(
            "title caller CPU per frame: {name}; total {total:.3} ms, measured graphics callbacks {shim:.3} ms, residual {:.3} ms",
            total - shim
        );
    }
}
