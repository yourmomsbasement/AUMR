//! Persistent diagnostic guards for GPU-authoritative CPU pages.
//!
//! Entries are append-only for the process lifetime. Reuse/protection changes
//! are rejected by the runtime while guarded: this is a fail-stop audit, not a
//! demand-readback implementation. Fault lookups allocate nothing and take no locks.
#![forbid(unsafe_code)]

use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicUsize, Ordering},
};

pub const PAGE: usize = 65536;
const CAPACITY: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub start: usize,
    pub end: usize,
}
impl Range {
    pub fn pages(start: usize, len: usize) -> Option<Self> {
        if len == 0 {
            return None;
        }
        let end = start.checked_add(len)?.checked_add(PAGE - 1)? & !(PAGE - 1);
        Some(Self {
            start: start & !(PAGE - 1),
            end,
        })
    }
    pub fn overlaps(self, start: usize, len: usize) -> bool {
        len != 0 && start < self.end && start.saturating_add(len) > self.start
    }
}

struct Slot {
    start: AtomicUsize,
    end: AtomicUsize,
}
pub struct AuditTable {
    slots: Box<[Slot]>,
    count: AtomicUsize,
    writer: Mutex<()>,
}
impl AuditTable {
    pub fn new(capacity: usize) -> Self {
        Self {
            slots: (0..capacity)
                .map(|_| Slot {
                    start: AtomicUsize::new(0),
                    end: AtomicUsize::new(0),
                })
                .collect(),
            count: AtomicUsize::new(0),
            writer: Mutex::new(()),
        }
    }
    /// Publish before OS protection, and before GPU submission. Failure must
    /// terminate the audit; callers must never submit an unguarded GPU-only write.
    pub fn insert(&self, range: Range) -> bool {
        if range.start >= range.end {
            return false;
        }
        let _writer = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        let n = self.count.load(Ordering::Relaxed);
        for slot in &self.slots[..n] {
            if slot.start.load(Ordering::Relaxed) <= range.start
                && slot.end.load(Ordering::Relaxed) >= range.end
            {
                return true;
            }
        }
        let Some(slot) = self.slots.get(n) else {
            return false;
        };
        slot.start.store(range.start, Ordering::Relaxed);
        slot.end.store(range.end, Ordering::Relaxed);
        self.count.store(n + 1, Ordering::Release);
        true
    }
    pub fn find(&self, start: usize, len: usize) -> Option<Range> {
        let n = self.count.load(Ordering::Acquire);
        self.slots[..n].iter().find_map(|slot| {
            let range = Range {
                start: slot.start.load(Ordering::Relaxed),
                end: slot.end.load(Ordering::Relaxed),
            };
            range.overlaps(start, len).then_some(range)
        })
    }
    pub fn is_empty(&self) -> bool {
        self.count.load(Ordering::Acquire) == 0
    }
}
static TABLE: OnceLock<AuditTable> = OnceLock::new();
pub fn global() -> &'static AuditTable {
    TABLE.get_or_init(|| AuditTable::new(CAPACITY))
}
pub fn find(start: usize, len: usize) -> Option<Range> {
    TABLE.get()?.find(start, len)
}
pub fn active() -> bool {
    TABLE.get().is_some_and(|t| !t.is_empty())
}

/// All existing title aliases and the runtime's whole-section alias, including
/// soft views. Expand intersections rather than assuming a single backing.
pub fn aliases(range: Range, views: &crate::topology::SectionViewMap) -> Vec<Range> {
    let mut out = vec![range];
    for (&base, &(len, section, offset)) in &views.views {
        let start = range.start.max(base);
        let end = range.end.min(base.saturating_add(len));
        if start >= end {
            continue;
        }
        let lo = offset + (start - base) as u64;
        let hi = offset + (end - base) as u64;
        for (&other, &(bytes, backing, off)) in &views.views {
            if backing != section {
                continue;
            }
            let a = lo.max(off);
            let b = hi.min(off.saturating_add(bytes as u64));
            if a < b {
                out.push(
                    Range::pages(other + (a - off) as usize, (b - a) as usize)
                        .expect("registered alias range"),
                );
            }
        }
        for &(backing, whole) in &views.whole {
            if backing == section && whole != 0 {
                out.push(
                    Range::pages(whole + lo as usize, (hi - lo) as usize)
                        .expect("whole section alias"),
                );
            }
        }
    }
    out.sort_unstable_by_key(|r| (r.start, r.end));
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundaries_and_overflow() {
        let r = Range::pages(PAGE + 7, PAGE).unwrap();
        assert_eq!(
            r,
            Range {
                start: PAGE,
                end: PAGE * 3
            }
        );
        assert!(!r.overlaps(0, PAGE));
        assert!(!r.overlaps(r.end, 1));
        assert!(!r.overlaps(PAGE, 0));
        assert!(r.overlaps(PAGE - 1, 2));
        assert!(Range::pages(usize::MAX - 1, 4).is_none());
        assert!(Range::pages(1, 0).is_none());
    }
    #[test]
    fn capacity_duplicates_and_persistence() {
        let t = AuditTable::new(1);
        let r = Range::pages(PAGE, PAGE).unwrap();
        assert!(t.insert(r));
        assert!(t.insert(Range {
            start: PAGE + 1,
            end: PAGE + 2
        }));
        assert!(!t.insert(Range::pages(PAGE * 4, PAGE).unwrap()));
        assert_eq!(t.find(PAGE, 1), Some(r));
        assert_eq!(t.find(PAGE * 4, 1), None);
    }
    #[test]
    fn concurrent_publication_never_exposes_partial_ranges() {
        let t = AuditTable::new(1024);
        std::thread::scope(|s| {
            s.spawn(|| {
                for n in 1..=1024 {
                    assert!(t.insert(Range::pages(n * PAGE, PAGE).unwrap()));
                }
            });
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..8 {
                        for n in 1..=1024 {
                            if let Some(r) = t.find(n * PAGE, 1) {
                                assert_eq!(
                                    r,
                                    Range {
                                        start: n * PAGE,
                                        end: (n + 1) * PAGE
                                    }
                                );
                            }
                        }
                    }
                });
            }
        });
        for n in 1..=1024 {
            assert!(t.find(n * PAGE, 1).is_some());
        }
    }
    #[test]
    fn aliases_include_partial_soft_and_whole_views() {
        let mut v = crate::topology::SectionViewMap::default();
        v.views.insert(PAGE, (PAGE * 2, 7, PAGE as u64));
        v.views.insert(PAGE * 10, (PAGE * 3, 7, 0));
        v.views.insert(PAGE * 20, (PAGE, 8, PAGE as u64));
        v.soft.insert(PAGE * 10);
        v.whole.push((7, PAGE * 30));
        let a = aliases(Range::pages(PAGE + 1, 1).unwrap(), &v);
        assert_eq!(
            a,
            vec![
                Range::pages(PAGE, PAGE).unwrap(),
                Range::pages(PAGE * 11, PAGE).unwrap(),
                Range::pages(PAGE * 31, PAGE).unwrap()
            ]
        );
    }
}
