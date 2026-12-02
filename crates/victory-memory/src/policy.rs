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
        matches!(self, Self::Balanced | Self::LowMemory | Self::ExtremeLowMemory)
    }

    /// Whether redundant CPU backing reclamation is allowed under this policy.
    pub fn allows_reclamation(self) -> bool {
        matches!(self, Self::Balanced | Self::LowMemory | Self::ExtremeLowMemory)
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
        match self {
            Self::Performance | Self::Compatibility => 2 * GIB,
            Self::Balanced => 1024 * MIB,
            Self::LowMemory => 512 * MIB,
            Self::ExtremeLowMemory => 256 * MIB,
        }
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
        let vram_critical = vram.is_some_and(|(used, budget)| budget > 0 && used.saturating_add(512 * MIB) >= budget);
        let vram_high = vram.is_some_and(|(used, budget)| budget > 0 && used.saturating_add(1024 * MIB) >= budget);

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
        assert_eq!(tracker.update(8 * GIB, 8 * GIB, None, t0), PressureLevel::Normal);
        assert_eq!(tracker.update(1 * GIB, 1 * GIB, None, t0), PressureLevel::Critical);
        // Slightly above enter threshold (1.5 GiB) but below relax threshold (2.5 GiB): stays Critical.
        let t1 = t0 + Duration::from_secs(2);
        assert_eq!(tracker.update(2 * GIB, 2 * GIB, None, t1), PressureLevel::Critical);
        // Above relax threshold and dwelled: relaxes.
        assert_eq!(tracker.update(7 * GIB, 7 * GIB, None, t1), PressureLevel::Normal);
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
