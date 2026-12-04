//! Memory pressure policies, budgets, hysteresis, and cooldowns.
//!
//! Calibrated down to the lowest supported machine target: 16 GiB RAM / 8 GiB VRAM.

#![forbid(unsafe_code)]

use std::time::{Duration, Instant};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// User-selectable memory policy (F1 menu or `VICTORY_MEM_POLICY`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MemoryPolicy {
    /// No reclamation or fault probing; maximum frame-time stability.
    Performance,
    /// Moderate reclamation and layer caps (default on 32 GiB+ hosts).
    #[default]
    Balanced,
    /// Aggressive layer caps + cold-page reclamation (target: 16-24 GiB hosts).
    LowMemory,
    /// Maximum reclamation + compression + tight upload/staging caps (16 GiB / 8 GiB VRAM).
    ExtremeLowMemory,
    /// All reclamation, pooling, and compression disabled (reference behaviour).
    Compatibility,
}

impl MemoryPolicy {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "performance" | "perf" => Self::Performance,
            "balanced" => Self::Balanced,
            "low-memory" | "low_memory" | "low" => Self::LowMemory,
            "extreme-low-memory" | "extreme_low_memory" | "extreme" => Self::ExtremeLowMemory,
            "compatibility" | "compat" | "off" => Self::Compatibility,
            _ => Self::Balanced,
        }
    }

    pub fn from_env() -> Self {
        Self::parse(&std::env::var("VICTORY_MEM_POLICY").unwrap_or_default())
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Performance => "performance",
            Self::Balanced => "balanced",
            Self::LowMemory => "low-memory",
            Self::ExtremeLowMemory => "extreme-low-memory",
            Self::Compatibility => "compatibility",
        }
    }

    /// Whether background cold-page fault probing is allowed under this policy.
    pub fn allows_probing(self) -> bool {
        matches!(
            self,
            Self::Balanced | Self::LowMemory | Self::ExtremeLowMemory
        )
    }

    /// Whether redundant CPU backing reclamation is allowed under this policy.
    pub fn allows_reclamation(self) -> bool {
        matches!(
            self,
            Self::Balanced | Self::LowMemory | Self::ExtremeLowMemory
        )
    }

    /// Minimum cooldown after a write or restore before a page may be reclaimed.
    pub fn reclaim_cooldown(self) -> Duration {
        match self {
            Self::Performance | Self::Compatibility => Duration::MAX,
            Self::Balanced => Duration::from_secs(10),
            Self::LowMemory => Duration::from_secs(4),
            Self::ExtremeLowMemory => Duration::from_secs(2),
        }
    }

    /// Soft upload-ring cap in bytes for Phase 2 / Phase 6.
    pub fn upload_cap_bytes(self) -> u64 {
        self.budgets().upload_pool_cap
    }
}

/// Instantaneous system pressure band with hysteresis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PressureLevel {
    #[default]
    Normal,
    Elevated,
    High,
    Critical,
}

impl PressureLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Elevated => "elevated",
            Self::High => "high",
            Self::Critical => "critical",
        }
    }
}

/// Tracks host commit/physical RAM and VRAM headroom with hysteresis so rapid
/// oscillations near a threshold don't thrash reclamation or prefetch.
#[derive(Debug)]
pub struct PressureTracker {
    policy: MemoryPolicy,
    level: PressureLevel,
    last_transition: Option<Instant>,
    min_dwell: Duration,
}

impl PressureTracker {
    pub fn new(policy: MemoryPolicy) -> Self {
        Self {
            policy,
            level: PressureLevel::Normal,
            last_transition: None,
            min_dwell: Duration::from_millis(500),
        }
    }

    pub fn policy(&self) -> MemoryPolicy {
        self.policy
    }

    pub fn set_policy(&mut self, policy: MemoryPolicy) {
        self.policy = policy;
    }

    pub fn level(&self) -> PressureLevel {
        self.level
    }

    /// Update pressure from available physical RAM, available commit, and
    /// optional `(vram_used, vram_budget)` bytes.
    pub fn update(
        &mut self,
        avail_phys: u64,
        avail_commit: u64,
        vram: Option<(u64, u64)>,
        now: Instant,
    ) -> PressureLevel {
        let ram_headroom = avail_phys.min(avail_commit);
        let vram_critical = vram
            .is_some_and(|(used, budget)| budget > 0 && used.saturating_add(512 * MIB) >= budget);
        let vram_high = vram
            .is_some_and(|(used, budget)| budget > 0 && used.saturating_add(1024 * MIB) >= budget);

        // Hysteresis: entering a higher pressure band happens immediately;
        // stepping down requires extra headroom AND dwell time.
        let target = if ram_headroom < 1536 * MIB || vram_critical {
            PressureLevel::Critical
        } else if ram_headroom < 3 * GIB || vram_high {
            PressureLevel::High
        } else if ram_headroom < 5 * GIB {
            PressureLevel::Elevated
        } else {
            PressureLevel::Normal
        };

        if target > self.level {
            self.level = target;
            self.last_transition = Some(now);
            return self.level;
        }

        if target < self.level {
            let dwelled = self
                .last_transition
                .is_none_or(|t| now.saturating_duration_since(t) >= self.min_dwell);
            if dwelled {
                // Require +1 GiB hysteresis margin before relaxing.
                let relaxed = match self.level {
                    PressureLevel::Critical => ram_headroom >= 2560 * MIB && !vram_critical,
                    PressureLevel::High => ram_headroom >= 4 * GIB && !vram_high,
                    PressureLevel::Elevated => ram_headroom >= 6 * GIB,
                    PressureLevel::Normal => true,
                };
                if relaxed {
                    self.level = target;
                    self.last_transition = Some(now);
                }
            }
        }

        self.level
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressure_escalates_immediately_and_relaxes_with_hysteresis() {
        let mut tracker = PressureTracker::new(MemoryPolicy::LowMemory);
        let t0 = Instant::now();
        assert_eq!(
            tracker.update(8 * GIB, 8 * GIB, None, t0),
            PressureLevel::Normal
        );
        assert_eq!(tracker.update(GIB, GIB, None, t0), PressureLevel::Critical);
        // Slightly above enter threshold (1.5 GiB) but below relax threshold (2.5 GiB): stays Critical.
        let t1 = t0 + Duration::from_secs(2);
        assert_eq!(
            tracker.update(2 * GIB, 2 * GIB, None, t1),
            PressureLevel::Critical
        );
        // Above relax threshold and dwelled: relaxes.
        assert_eq!(
            tracker.update(7 * GIB, 7 * GIB, None, t1),
            PressureLevel::Normal
        );
    }

    #[test]
    fn vram_budget_triggers_pressure_on_8gb_card() {
        let mut tracker = PressureTracker::new(MemoryPolicy::Balanced);
        let t0 = Instant::now();
        assert_eq!(
            tracker.update(16 * GIB, 16 * GIB, Some((7700 * MIB, 8 * GIB)), t0),
            PressureLevel::Critical
        );
    }
}

/// Enforced limits for reusable storage, not in-flight resources. Compatibility
/// preserves the pre-refactor pool behavior; no memory is evicted while in use.
#[derive(Clone, Copy, Debug)]
pub struct PolicyBudgets {
    pub upload_pool_cap: u64,
    pub spare_scratch_cap: u64,
    pub snapshot_pool_cap: u64,
    pub loose_window_idle_ms: u64,
    pub bury_lag_submissions: u64,
    pub reclaim_cooldown: Duration,
}
impl MemoryPolicy {
    pub fn budgets(self) -> PolicyBudgets {
        let (upload, scratch, snapshot, idle, lag) = match self {
            Self::Performance | Self::Compatibility => (2048, 1024, 512, 300_000, 64),
            Self::Balanced => (1024, 512, 256, 15_000, 32),
            Self::LowMemory => (512, 192, 64, 4_000, 16),
            Self::ExtremeLowMemory => (256, 64, 32, 1_000, 8),
        };
        PolicyBudgets {
            upload_pool_cap: upload * MIB,
            spare_scratch_cap: scratch * MIB,
            snapshot_pool_cap: snapshot * MIB,
            loose_window_idle_ms: idle,
            bury_lag_submissions: lag,
            reclaim_cooldown: self.reclaim_cooldown(),
        }
    }
}

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug)]
pub struct HostMemorySnapshot {
    pub total_phys: u64,
    pub avail_phys: u64,
    pub avail_commit: u64,
    pub private_bytes: u64,
    pub commit_charge_bytes: u64,
    pub working_set_bytes: u64,
    pub peak_working_set_bytes: u64,
    pub job_limit: u64,
}
impl Default for HostMemorySnapshot {
    fn default() -> Self {
        Self {
            total_phys: u64::MAX,
            avail_phys: u64::MAX,
            avail_commit: u64::MAX,
            private_bytes: 0,
            commit_charge_bytes: 0,
            working_set_bytes: 0,
            peak_working_set_bytes: 0,
            job_limit: u64::MAX,
        }
    }
}

/// One policy and pressure state shared by every HLE/GPU consumer. Snapshot
/// readers use a seqlock; only the periodic poller updates the tracker.
pub struct PressureController {
    policy: AtomicU8,
    level: AtomicU8,
    sequence: AtomicU64,
    snapshot: [AtomicU64; 8],
    next_poll: AtomicU64,
    polling: AtomicBool,
    tracker: Mutex<PressureTracker>,
    started: Instant,
}
impl PressureController {
    pub fn new(policy: MemoryPolicy) -> Self {
        Self {
            policy: AtomicU8::new(policy as u8),
            level: AtomicU8::new(0),
            sequence: AtomicU64::new(0),
            snapshot: [
                AtomicU64::new(u64::MAX),
                AtomicU64::new(u64::MAX),
                AtomicU64::new(u64::MAX),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(u64::MAX),
                AtomicU64::new(0),
            ],
            next_poll: AtomicU64::new(0),
            polling: AtomicBool::new(false),
            tracker: Mutex::new(PressureTracker::new(policy)),
            started: Instant::now(),
        }
    }
    pub fn policy(&self) -> MemoryPolicy {
        match self.policy.load(Ordering::Relaxed) {
            0 => MemoryPolicy::Performance,
            2 => MemoryPolicy::LowMemory,
            3 => MemoryPolicy::ExtremeLowMemory,
            4 => MemoryPolicy::Compatibility,
            _ => MemoryPolicy::Balanced,
        }
    }
    pub fn set_policy(&self, policy: MemoryPolicy) {
        self.policy.store(policy as u8, Ordering::Relaxed);
    }
    pub fn level(&self) -> PressureLevel {
        match self.level.load(Ordering::Relaxed) {
            1 => PressureLevel::Elevated,
            2 => PressureLevel::High,
            3 => PressureLevel::Critical,
            _ => PressureLevel::Normal,
        }
    }
    pub fn update_pressure(&self, vram: Option<(u64, u64)>) -> PressureLevel {
        let snapshot = self.snapshot();
        let mut tracker = self.tracker.lock().unwrap_or_else(|e| e.into_inner());
        tracker.set_policy(self.policy());
        let level = tracker.update(
            snapshot.avail_phys,
            snapshot.avail_commit,
            vram,
            Instant::now(),
        );
        self.level.store(level as u8, Ordering::Relaxed);
        level
    }
    pub fn allocation_failed(&self) {
        let mut tracker = self.tracker.lock().unwrap_or_else(|e| e.into_inner());
        tracker.level = PressureLevel::Critical;
        tracker.last_transition = Some(Instant::now());
        self.next_poll.store(0, Ordering::Release);
        self.level
            .store(PressureLevel::Critical as u8, Ordering::Relaxed);
    }
    pub fn snapshot(&self) -> HostMemorySnapshot {
        loop {
            let before = self.sequence.load(Ordering::SeqCst);
            if before & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let v = std::array::from_fn::<_, 8, _>(|i| self.snapshot[i].load(Ordering::SeqCst));
            if before == self.sequence.load(Ordering::SeqCst) {
                return HostMemorySnapshot {
                    total_phys: v[0],
                    avail_phys: v[1],
                    avail_commit: v[2],
                    private_bytes: v[3],
                    working_set_bytes: v[4],
                    peak_working_set_bytes: v[5],
                    job_limit: v[6],
                    commit_charge_bytes: v[7],
                };
            }
        }
    }
    /// At most one poll every 32 ms, including when many recording workers ask.
    pub fn refresh(&self, poll: impl FnOnce() -> Option<HostMemorySnapshot>) -> HostMemorySnapshot {
        let now = self.started.elapsed().as_millis() as u64;
        if now >= self.next_poll.load(Ordering::Acquire)
            && self
                .polling
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            if now >= self.next_poll.load(Ordering::Acquire) {
                if let Some(s) = poll() {
                    self.sequence.fetch_add(1, Ordering::SeqCst);
                    for (a, v) in self.snapshot.iter().zip([
                        s.total_phys,
                        s.avail_phys,
                        s.avail_commit,
                        s.private_bytes,
                        s.working_set_bytes,
                        s.peak_working_set_bytes,
                        s.job_limit,
                        s.commit_charge_bytes,
                    ]) {
                        a.store(v, Ordering::SeqCst);
                    }
                    self.sequence.fetch_add(1, Ordering::SeqCst);
                }
                self.next_poll
                    .store(now.saturating_add(32), Ordering::Release);
            }
            self.polling.store(false, Ordering::Release);
        }
        self.snapshot()
    }
}

pub fn controller() -> &'static PressureController {
    static CONTROLLER: OnceLock<PressureController> = OnceLock::new();
    CONTROLLER.get_or_init(|| PressureController::new(MemoryPolicy::from_env()))
}

#[cfg(test)]
mod controller_tests {
    use super::*;
    #[test]
    fn concurrent_polling_is_coalesced_and_failure_repolls() {
        let c = PressureController::new(MemoryPolicy::Balanced);
        let calls = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let c = &c;
                let calls = &calls;
                scope.spawn(move || {
                    for _ in 0..10 {
                        c.refresh(|| {
                            calls.fetch_add(1, Ordering::Relaxed);
                            Some(HostMemorySnapshot {
                                avail_phys: 17,
                                avail_commit: 19,
                                ..Default::default()
                            })
                        });
                    }
                });
            }
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(c.snapshot().avail_phys, 17);
        c.allocation_failed();
        c.refresh(|| {
            calls.fetch_add(1, Ordering::Relaxed);
            Some(HostMemorySnapshot::default())
        });
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(c.update_pressure(None), PressureLevel::Critical);
    }
}
