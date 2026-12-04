//! Phase 1B / 3 / 4 Directional Memory Coherency (DMC) telemetry and patch primitives.
//!
//! Pure Rust (`#![forbid(unsafe_code)]`) lock-free counters for attributing host relay
//! accesses by [`TransferReason`], tracking write-combined (WC) CPU read audits,
//! deduplicating physical backings across virtual aliases, and representing GPU-side
//! partial-write patches ([`MemoryPatch`]).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Classification of every host-runtime or guest memory transfer / comparison.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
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

/// Exact byte runs changed since the last CPU upload. Never bridge unchanged
/// bytes: those may have newer GPU results even within the same dword.
pub fn changed_patches(
    before: &[u8],
    after: &[u8],
    backing_id: u64,
    dst_offset: u32,
    generation: u32,
) -> Vec<MemoryPatch> {
    assert_eq!(before.len(), after.len());
    assert!(before.len() <= (u32::MAX - dst_offset) as usize);
    let mut out = Vec::new();
    let mut i = 0;
    while i < before.len() {
        if before[i] == after[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < before.len() && before[i] != after[i] {
            i += 1;
        }
        out.push(MemoryPatch {
            backing_id,
            dst_offset: dst_offset + start as u32,
            data_offset: start as u32,
            length: (i - start) as u32,
            generation,
        });
    }
    out
}

pub fn strict_audit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DMC_STRICT_AUDIT").is_some_and(|v| v == "1"))
}

/// Cost/volume instrumentation around real transfer sites, including early exits.
pub struct TransferSpan {
    reason: TransferReason,
    bytes: u64,
    copies: u64,
    wait: bool,
    wc: bool,
    key: Option<BackingKey>,
    start: std::time::Instant,
}
impl TransferSpan {
    pub fn new(
        reason: TransferReason,
        addr: u64,
        bytes: u64,
        copies: u64,
        wait: bool,
        wc: bool,
    ) -> Self {
        Self {
            reason,
            bytes,
            copies,
            wait,
            wc,
            key: (bytes != 0).then(|| crate::topology::global().backing_page(addr)),
            start: std::time::Instant::now(),
        }
    }
}
impl Drop for TransferSpan {
    fn drop(&mut self) {
        let ns = self.start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        global_relay_audit().record(
            self.reason,
            self.bytes,
            ns,
            self.copies,
            if self.wait { ns } else { 0 },
            self.wc,
            self.key,
        );
    }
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackingAudit {
    pub calls: u64,
    pub bytes: u64,
    pub cpu_ns: u64,
    pub wc_tagged: bool,
}

/// Slots never move or recycle while writers are active. Racing insertions may
/// occupy separate slots; snapshots fold exact keys, so no event is discarded.
#[derive(Default)]
struct BackingBucket {
    state: AtomicU64,
    id: AtomicU64,
    offset: AtomicU64,
    calls: AtomicU64,
    bytes: AtomicU64,
    cpu_ns: AtomicU64,
    wc: AtomicU64,
}
impl BackingBucket {
    fn add(&self, bytes: u64, ns: u64, wc: bool) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
        self.cpu_ns.fetch_add(ns, Ordering::Relaxed);
        if wc {
            self.wc.store(1, Ordering::Relaxed);
        }
    }
    fn snapshot(&self) -> BackingAudit {
        BackingAudit {
            calls: self.calls.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
            cpu_ns: self.cpu_ns.load(Ordering::Relaxed),
            wc_tagged: self.wc.load(Ordering::Relaxed) != 0,
        }
    }
}

/// Global Phase 1B host relay attribution & write-combined CPU read auditor.
pub struct RelayAudit {
    buckets: [ReasonBucket; TransferReason::COUNT],
    backings: Box<[BackingBucket]>,
    overflow: BackingBucket,
}

impl RelayAudit {
    pub fn new() -> Self {
        Self {
            buckets: [const { ReasonBucket::new() }; TransferReason::COUNT],
            backings: (0..4096).map(|_| BackingBucket::default()).collect(),
            overflow: BackingBucket::default(),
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
            let mut hash = key
                .backing_id
                .wrapping_mul(0x9e3779b97f4a7c15)
                .wrapping_add(key.offset);
            hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d049bb133111eb);
            hash ^= hash >> 31;
            for probe in 0..4096 {
                let slot = &self.backings[(hash as usize + probe) & 4095];
                let state = slot.state.load(Ordering::Acquire);
                if state == 2
                    && slot.id.load(Ordering::Relaxed) == key.backing_id
                    && slot.offset.load(Ordering::Relaxed) == key.offset
                {
                    slot.add(bytes, cpu_ns, wc_cpu_read);
                    return;
                }
                if state == 0
                    && slot
                        .state
                        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
                        .is_ok()
                {
                    slot.id.store(key.backing_id, Ordering::Relaxed);
                    slot.offset.store(key.offset, Ordering::Relaxed);
                    slot.add(bytes, cpu_ns, wc_cpu_read);
                    slot.state.store(2, Ordering::Release);
                    return;
                }
            }
            // Cardinality exceeds capacity: preserve totals and expose loss of
            // attribution separately rather than silently dropping events.
            self.overflow.add(bytes, cpu_ns, wc_cpu_read);
        }
    }

    pub fn overflow(&self) -> BackingAudit {
        self.overflow.snapshot()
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
        let mut map: BTreeMap<BackingKey, BackingAudit> = BTreeMap::new();
        for slot in &self.backings {
            if slot.state.load(Ordering::Acquire) != 2 {
                continue;
            }
            let key = BackingKey {
                backing_id: slot.id.load(Ordering::Relaxed),
                offset: slot.offset.load(Ordering::Relaxed),
            };
            let row = slot.snapshot();
            let total = map.entry(key).or_default();
            total.calls += row.calls;
            total.bytes += row.bytes;
            total.cpu_ns += row.cpu_ns;
            total.wc_tagged |= row.wc_tagged;
        }
        let mut v: Vec<_> = map.into_iter().collect();
        v.sort_unstable_by(|a, b| {
            b.1.bytes
                .cmp(&a.1.bytes)
                .then_with(|| b.1.cpu_ns.cmp(&a.1.cpu_ns))
        });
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
        let key = BackingKey {
            backing_id: 42,
            offset: 0x10000,
        };
        audit.record(
            TransferReason::HostRelayCopy,
            4 << 20,
            2_000_000,
            3,
            500_000,
            false,
            Some(key),
        );
        audit.record(
            TransferReason::HostMerge,
            2 << 20,
            5_000_000,
            0,
            0,
            true,
            Some(key),
        );
        audit.record(
            TransferReason::HostShadowComparison,
            8 << 20,
            1_000_000,
            0,
            0,
            false,
            None,
        );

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

#[cfg(test)]
mod regression_tests {
    use super::*;
    #[test]
    fn partial_cpu_patch_preserves_gpu_bytes_in_the_same_dword() {
        let baseline = [0u8; 65536];
        let mut cpu = baseline;
        cpu[1] = 12;
        cpu[65535] = 34;
        let mut gpu = [99u8; 65536];
        for patch in changed_patches(&baseline, &cpu, 7, 0, 1) {
            let (a, b, n) = (
                patch.dst_offset as usize,
                patch.data_offset as usize,
                patch.length as usize,
            );
            gpu[a..a + n].copy_from_slice(&cpu[b..b + n]);
        }
        assert_eq!(&gpu[..4], &[99, 12, 99, 99]);
        assert_eq!(&gpu[65532..], &[99, 99, 99, 34]);
    }
    #[test]
    fn concurrent_attribution_never_loses_an_event() {
        let audit = RelayAudit::new();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let audit = &audit;
                scope.spawn(move || {
                    for i in 0..5000 {
                        audit.record(
                            TransferReason::HostMerge,
                            7,
                            3,
                            0,
                            0,
                            false,
                            Some(BackingKey {
                                backing_id: 1,
                                offset: (i % 32) * 65536,
                            }),
                        );
                    }
                });
            }
        });
        assert_eq!(
            audit
                .top_backings(4096)
                .iter()
                .map(|(_, r)| r.calls)
                .sum::<u64>(),
            40000
        );
        assert_eq!(audit.snapshot_ranked()[0].bytes, 280000);
        assert_eq!(audit.overflow().calls, 0);
    }
}
