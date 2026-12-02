//! Phase 1B / 3 / 4 Directional Memory Coherency (DMC) telemetry and patch primitives.
//!
//! Pure Rust (`#![forbid(unsafe_code)]`) lock-free counters for attributing host relay
//! accesses by [`TransferReason`], tracking write-combined (WC) CPU read audits,
//! deduplicating physical backings across virtual aliases, and representing GPU-side
//! partial-write patches ([`MemoryPatch`]).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Classification of every host-runtime or guest memory transfer / comparison.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransferReason {
    GuestCpuRead = 0,
    GuestCpuPartialWrite = 1,
    HostShadowComparison = 2,
    HostRelayCopy = 3,
    HostMerge = 4,
    GpuResourceConversion = 5,
    GpuResourceAliasing = 6,
    ExplicitGuestSynchronization = 7,
    ResourcePreservation = 8,
    Unknown = 9,
}

impl TransferReason {
    pub const COUNT: usize = 10;

    pub const ALL: [Self; Self::COUNT] = [
        Self::GuestCpuRead,
        Self::GuestCpuPartialWrite,
        Self::HostShadowComparison,
        Self::HostRelayCopy,
        Self::HostMerge,
        Self::GpuResourceConversion,
        Self::GpuResourceAliasing,
        Self::ExplicitGuestSynchronization,
        Self::ResourcePreservation,
        Self::Unknown,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::GuestCpuRead => "GuestCpuRead",
            Self::GuestCpuPartialWrite => "GuestCpuPartialWrite",
            Self::HostShadowComparison => "HostShadowComparison",
            Self::HostRelayCopy => "HostRelayCopy",
            Self::HostMerge => "HostMerge",
            Self::GpuResourceConversion => "GpuResourceConversion",
            Self::GpuResourceAliasing => "GpuResourceAliasing",
            Self::ExplicitGuestSynchronization => "ExplicitGuestSynchronization",
            Self::ResourcePreservation => "ResourcePreservation",
            Self::Unknown => "Unknown",
        }
    }
}

/// Physical backing identity (deduplicates across 100k+ virtual views).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BackingKey {
    /// Section/allocation ID (`0` for private virtual allocations).
    pub backing_id: u64,
    /// Offset within the physical backing (or 64 KiB-aligned virtual base if private).
    pub offset: u64,
}

/// Phase 4 GPU-side patch record for partial CPU overwrites of a `GpuAuthoritative` buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryPatch {
    pub backing_id: u64,
    pub dst_offset: u32,
    pub data_offset: u32,
    pub length: u32,
    pub generation: u32,
}

/// Per-reason lock-free counters.
struct ReasonBucket {
    calls: AtomicU64,
    bytes: AtomicU64,
    cpu_ns: AtomicU64,
    d3d12_copies: AtomicU64,
    fence_wait_ns: AtomicU64,
    wc_reads: AtomicU64,
    wc_read_bytes: AtomicU64,
}

impl ReasonBucket {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            cpu_ns: AtomicU64::new(0),
            d3d12_copies: AtomicU64::new(0),
            fence_wait_ns: AtomicU64::new(0),
            wc_reads: AtomicU64::new(0),
            wc_read_bytes: AtomicU64::new(0),
        }
    }
}

/// Snapshot row for one [`TransferReason`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReasonSnapshot {
    pub reason: TransferReason,
    pub calls: u64,
    pub bytes: u64,
    pub cpu_ns: u64,
    pub d3d12_copies: u64,
    pub fence_wait_ns: u64,
    pub wc_reads: u64,
    pub wc_read_bytes: u64,
}

/// Per-backing aggregate (deduplicated across virtual aliases).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackingAudit {
    pub calls: u64,
    pub bytes: u64,
    pub cpu_ns: u64,
    pub wc_tagged: bool,
}

/// Global Phase 1B host relay attribution & write-combined CPU read auditor.
pub struct RelayAudit {
    buckets: [ReasonBucket; TransferReason::COUNT],
    backings: Mutex<BTreeMap<BackingKey, BackingAudit>>,
}

impl RelayAudit {
    pub fn new() -> Self {
        Self {
            buckets: [const { ReasonBucket::new() }; TransferReason::COUNT],
            backings: Mutex::new(BTreeMap::new()),
        }
    }

    /// Record a host relay / comparison / merge event.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        reason: TransferReason,
        bytes: u64,
        cpu_ns: u64,
        d3d12_copies: u64,
        fence_wait_ns: u64,
        wc_cpu_read: bool,
        backing: Option<BackingKey>,
    ) {
        let b = &self.buckets[reason as usize];
        b.calls.fetch_add(1, Ordering::Relaxed);
        b.bytes.fetch_add(bytes, Ordering::Relaxed);
        b.cpu_ns.fetch_add(cpu_ns, Ordering::Relaxed);
        if d3d12_copies > 0 {
            b.d3d12_copies.fetch_add(d3d12_copies, Ordering::Relaxed);
        }
        if fence_wait_ns > 0 {
            b.fence_wait_ns.fetch_add(fence_wait_ns, Ordering::Relaxed);
        }
        if wc_cpu_read {
            b.wc_reads.fetch_add(1, Ordering::Relaxed);
            b.wc_read_bytes.fetch_add(bytes, Ordering::Relaxed);
        }
        if let Some(key) = backing {
            if let Ok(mut map) = self.backings.try_lock() {
                if map.len() < 4096 || map.contains_key(&key) {
                    let e = map.entry(key).or_default();
                    e.calls += 1;
                    e.bytes += bytes;
                    e.cpu_ns += cpu_ns;
                    e.wc_tagged |= wc_cpu_read;
                }
            }
        }
    }

    /// Snapshot all non-zero reasons sorted by CPU time descending.
    pub fn snapshot_ranked(&self) -> Vec<ReasonSnapshot> {
        let mut rows: Vec<ReasonSnapshot> = TransferReason::ALL
            .into_iter()
            .map(|reason| {
                let b = &self.buckets[reason as usize];
                ReasonSnapshot {
                    reason,
                    calls: b.calls.load(Ordering::Relaxed),
                    bytes: b.bytes.load(Ordering::Relaxed),
                    cpu_ns: b.cpu_ns.load(Ordering::Relaxed),
                    d3d12_copies: b.d3d12_copies.load(Ordering::Relaxed),
                    fence_wait_ns: b.fence_wait_ns.load(Ordering::Relaxed),
                    wc_reads: b.wc_reads.load(Ordering::Relaxed),
                    wc_read_bytes: b.wc_read_bytes.load(Ordering::Relaxed),
                }
            })
            .filter(|r| r.calls > 0)
            .collect();
        rows.sort_unstable_by(|a, b| b.cpu_ns.cmp(&a.cpu_ns).then_with(|| b.bytes.cmp(&a.bytes)));
        rows
    }

    /// Top deduplicated physical backings by bytes transferred.
    pub fn top_backings(&self, limit: usize) -> Vec<(BackingKey, BackingAudit)> {
        let map = self.backings.lock().unwrap_or_else(|e| e.into_inner());
        let mut v: Vec<(BackingKey, BackingAudit)> = map.iter().map(|(&k, &a)| (k, a)).collect();
        v.sort_unstable_by(|a, b| b.1.bytes.cmp(&a.1.bytes).then_with(|| b.1.cpu_ns.cmp(&a.1.cpu_ns)));
        v.truncate(limit);
        v
    }
}

impl Default for RelayAudit {
    fn default() -> Self {
        Self::new()
    }
}

/// Process-wide Phase 1B relay auditor.
pub fn global_relay_audit() -> &'static RelayAudit {
    static AUDIT: OnceLock<RelayAudit> = OnceLock::new();
    AUDIT.get_or_init(RelayAudit::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relay_audit_ranks_by_cpu_time_and_tracks_wc_reads() {
        let audit = RelayAudit::new();
        let key = BackingKey { backing_id: 42, offset: 0x10000 };
        audit.record(TransferReason::HostRelayCopy, 4 << 20, 2_000_000, 3, 500_000, false, Some(key));
        audit.record(TransferReason::HostMerge, 2 << 20, 5_000_000, 0, 0, true, Some(key));
        audit.record(TransferReason::HostShadowComparison, 8 << 20, 1_000_000, 0, 0, false, None);

        let ranked = audit.snapshot_ranked();
        assert_eq!(ranked.len(), 3);
        assert_eq!(ranked[0].reason, TransferReason::HostMerge);
        assert_eq!(ranked[0].wc_reads, 1);
        assert_eq!(ranked[0].wc_read_bytes, 2 << 20);
        assert_eq!(ranked[1].reason, TransferReason::HostRelayCopy);
        assert_eq!(ranked[1].d3d12_copies, 3);
        assert_eq!(ranked[1].fence_wait_ns, 500_000);

        let top = audit.top_backings(4);
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].0, key);
        assert_eq!(top[0].1.bytes, 6 << 20);
        assert!(top[0].1.wc_tagged);
    }
}
