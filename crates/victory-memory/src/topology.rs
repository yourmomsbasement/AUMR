//! Shared address intervals. Mutation and reclamation use the same exclusion
//! gate; the exception handler never takes this gate or any topology lock.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

pub mod memory_props {
    pub const WRITE_COMBINED: u8 = 1 << 0;
    pub const GPU_READONLY: u8 = 1 << 1;
    pub const CPU_NOACCESS: u8 = 1 << 2;
    pub const GPU_OPTIMAL: u8 = 1 << 3;
    pub const GPU_COHERENT: u8 = 1 << 4;
    pub const GPU_NOCACHE: u8 = 1 << 5;
    pub const GPU_RW: u8 = 1 << 6;
}

/// Disjoint half-open intervals; zero properties are represented by gaps.
#[derive(Default, Debug)]
pub struct PropsMap(BTreeMap<u64, (u64, u8)>);

impl PropsMap {
    fn split(&mut self, at: u64) {
        if let Some((&start, &(end, props))) = self.0.range(..at).next_back()
            && at < end
        {
            self.0.insert(start, (at, props));
            self.0.insert(at, (end, props));
        }
    }

    pub fn set(&mut self, start: u64, len: u64, props: u8) {
        let end = start.saturating_add(len);
        if start >= end {
            return;
        }
        self.split(start);
        self.split(end);
        let keys: Vec<_> = self.0.range(start..end).map(|(&k, _)| k).collect();
        for k in keys {
            self.0.remove(&k);
        }
        if props != 0 {
            self.0.insert(start, (end, props));
        }
        self.coalesce();
    }

    fn coalesce(&mut self) {
        let mut previous = None;
        let entries: Vec<_> = self.0.iter().map(|(&a, &b)| (a, b)).collect();
        for (start, (end, props)) in entries {
            if let Some((from, to, p)) = previous
                && to == start
                && p == props
            {
                self.0.remove(&start);
                self.0.insert(from, (end, props));
                previous = Some((from, end, props));
            } else {
                previous = Some((start, end, props));
            }
        }
    }

    pub fn protect_changed(&mut self, start: u64, len: u64, protect: u32) {
        use memory_props::*;
        let end = start.saturating_add(len);
        if start >= end {
            return;
        }
        self.split(start);
        self.split(end);
        let mut spans = Vec::new();
        let mut cursor = start;
        for (&from, &(to, p)) in self.0.range(start..end) {
            if cursor < from {
                spans.push((cursor, from, 0));
            }
            spans.push((from, to, p));
            cursor = to;
        }
        if cursor < end {
            spans.push((cursor, end, 0));
        }
        for (from, to, mut p) in spans {
            p &= !(CPU_NOACCESS
                | WRITE_COMBINED
                | GPU_READONLY
                | GPU_RW
                | GPU_COHERENT
                | GPU_NOCACHE);
            if protect & 0xff == 1 {
                p |= CPU_NOACCESS;
            }
            if protect & 0x400 != 0 {
                p |= WRITE_COMBINED;
            }
            if protect & 0x2000 != 0 {
                p |= GPU_RW;
            } else if protect & 0x800 != 0 {
                p |= GPU_READONLY;
            }
            if protect & 0x20000 != 0 {
                p |= GPU_COHERENT;
            }
            if protect & 0x40000 != 0 {
                p |= GPU_NOCACHE;
            }
            if p == 0 {
                self.0.remove(&from);
            } else {
                self.0.insert(from, (to, p));
            }
        }
        self.coalesce();
    }

    /// Skip restrictions must hold everywhere; must-sync properties hold if
    /// present anywhere. Gaps therefore disable every skip restriction.
    pub fn get(&self, start: u64, len: u64) -> u8 {
        use memory_props::*;
        let end = start.saturating_add(len);
        if start >= end {
            return 0;
        }
        let restrictive = WRITE_COMBINED | GPU_READONLY | CPU_NOACCESS | GPU_OPTIMAL;
        let safety = GPU_COHERENT | GPU_NOCACHE | GPU_RW;
        let mut all = restrictive;
        let mut any = 0;
        let mut covered = start;
        let first = self
            .0
            .range(..=start)
            .next_back()
            .map_or(start, |(&k, _)| k);
        for (&from, &(to, p)) in self.0.range(first..end) {
            if to <= start {
                continue;
            }
            if from > covered {
                all = 0;
            }
            all &= p;
            any |= p & safety;
            covered = covered.max(to);
        }
        if covered < end {
            all = 0;
        }
        let mut out = (all & restrictive) | any;
        if out & GPU_RW != 0 {
            out &= !GPU_READONLY;
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewMapping {
    pub len: u64,
    pub backing_id: u64,
    pub offset: u64,
    pub is_soft: bool,
}

/// Shared physical view registry. GPU code keeps host handles in `whole`; all
/// address/alias queries use this same registry rather than a second GPU map.
#[derive(Default)]
pub struct SectionViewMap {
    pub views: BTreeMap<usize, (usize, usize, u64)>,
    pub pages: BTreeMap<(usize, u64), Vec<usize>>,
    pub pages_twice: usize,
    pub sections: Vec<(usize, u64, bool)>,
    pub whole: Vec<(usize, usize)>,
    pub soft: std::collections::BTreeSet<usize>,
}
impl SectionViewMap {
    fn insert(&mut self, at: usize, len: usize, section: usize, offset: u64) {
        if len == 0 {
            return;
        }
        self.views.insert(at, (len, section, offset));
        for k in 0..len.div_ceil(65536) {
            let shown = self
                .pages
                .entry((section, offset + (k * 65536) as u64))
                .or_default();
            shown.push(at + k * 65536);
            self.pages_twice += usize::from(shown.len() == 2);
        }
    }
    fn unmap(&mut self, at: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end = at.saturating_add(len);
        let first = self
            .views
            .range(..=at)
            .next_back()
            .filter(|(a, v)| a.saturating_add(v.0) > at)
            .map(|(&a, _)| a);
        let gone: Vec<_> = first
            .into_iter()
            .chain(self.views.range(at.saturating_add(1)..end).map(|(&a, _)| a))
            .collect();
        for base in gone {
            let Some((bytes, section, offset)) = self.views.remove(&base) else {
                continue;
            };
            let soft = self.soft.remove(&base);
            for k in 0..bytes.div_ceil(65536) {
                let key = (section, offset + (k * 65536) as u64);
                if let Some(shown) = self.pages.get_mut(&key) {
                    let before = shown.len();
                    shown.retain(|&p| p != base + k * 65536);
                    self.pages_twice -= usize::from(before >= 2 && shown.len() < 2);
                    if shown.is_empty() {
                        self.pages.remove(&key);
                    }
                }
            }
            if base < at {
                self.insert(base, at - base, section, offset);
                if soft {
                    self.soft.insert(base);
                }
            }
            let stop = base.saturating_add(bytes);
            if stop > end {
                self.insert(end, stop - end, section, offset + (end - base) as u64);
                if soft {
                    self.soft.insert(end);
                }
            }
        }
    }
}

#[derive(Default)]
pub struct AddressTopology {
    props: RwLock<PropsMap>,
    pub props_epoch: AtomicU64,
    views: RwLock<SectionViewMap>,
    pinned: RwLock<BTreeMap<(u64, u64), u64>>,
    /// Kernel I/O and allocation mutations exclude reclamation for their full
    /// duration. CPU fault restoration is independent of this gate.
    activity: RwLock<()>,
}

impl AddressTopology {
    pub fn activity(&self) -> RwLockReadGuard<'_, ()> {
        self.activity.read().unwrap_or_else(|e| e.into_inner())
    }

    pub fn try_reclaim(&self) -> Option<RwLockWriteGuard<'_, ()>> {
        self.activity.try_write().ok()
    }

    pub fn set_props(&self, start: u64, len: u64, props: u8) {
        self.props
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .set(start, len, props);
        self.props_epoch.fetch_add(1, Ordering::Release);
    }

    pub fn props(&self, start: u64, len: u64) -> u8 {
        self.props
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(start, len)
    }

    pub fn protect_changed(&self, start: u64, len: u64, protect: u32) {
        self.props
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .protect_changed(start, len, protect);
        self.props_epoch.fetch_add(1, Ordering::Release);
    }

    pub fn views(&self) -> RwLockReadGuard<'_, SectionViewMap> {
        self.views.read().unwrap_or_else(|e| e.into_inner())
    }
    pub fn views_mut(&self) -> RwLockWriteGuard<'_, SectionViewMap> {
        self.views.write().unwrap_or_else(|e| e.into_inner())
    }
    pub fn map(&self, base: u64, mapping: ViewMapping) {
        let mut views = self.views_mut();
        views.unmap(base as usize, mapping.len as usize);
        views.insert(
            base as usize,
            mapping.len as usize,
            mapping.backing_id as usize,
            mapping.offset,
        );
        if mapping.is_soft {
            views.soft.insert(base as usize);
        }
    }
    pub fn unmap(&self, base: u64, len: u64) {
        self.views_mut().unmap(base as usize, len as usize);
    }
    pub fn backing(&self, addr: u64) -> crate::dmc::BackingKey {
        let views = self.views();
        if let Some((&base, &(len, section, offset))) =
            views.views.range(..=addr as usize).next_back()
            && addr - (base as u64) < len as u64
        {
            return crate::dmc::BackingKey {
                backing_id: section as u64,
                offset: offset + addr - base as u64,
            };
        }
        crate::dmc::BackingKey {
            backing_id: 0,
            offset: addr,
        }
    }

    pub fn backing_page(&self, addr: u64) -> crate::dmc::BackingKey {
        let mut key = self.backing(addr);
        key.offset &= !(crate::state::PAGE_SIZE - 1);
        key
    }
    fn pin(&self, base: u64, len: u64) {
        *self
            .pinned
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .entry((base, len))
            .or_default() += 1;
    }
    fn unpin(&self, base: u64, len: u64) {
        let mut pins = self.pinned.write().unwrap_or_else(|e| e.into_inner());
        if let Some(n) = pins.get_mut(&(base, len)) {
            *n -= 1;
            if *n == 0 {
                pins.remove(&(base, len));
            }
        }
    }
    pub fn excluded(&self, base: u64, len: u64) -> bool {
        let end = base.saturating_add(len);
        self.pinned
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .range(..(end, 0))
            .any(|(&(at, n), _)| at.saturating_add(n) > base)
            || self
                .views()
                .views
                .range(..end as usize)
                .any(|(&at, v)| at.saturating_add(v.0) > base as usize)
    }
}

/// Keeps every GPU-visible or placed range out of the zero sweeper until its
/// final owner is released. Counting overlapping pins avoids early unpinning.
pub struct ReclaimPin {
    base: u64,
    len: u64,
}
pub fn pin_range(base: u64, len: u64) -> ReclaimPin {
    let _activity = global().activity();
    #[cfg(windows)]
    crate::os::ensure_committed_if_reclaimed(base as usize, len as usize);
    global().pin(base, len);
    ReclaimPin { base, len }
}
impl Drop for ReclaimPin {
    fn drop(&mut self) {
        global().unpin(self.base, self.len);
    }
}

pub fn global() -> &'static AddressTopology {
    static TOPOLOGY: OnceLock<AddressTopology> = OnceLock::new();
    TOPOLOGY.get_or_init(AddressTopology::default)
}

#[cfg(test)]
mod tests {
    use super::*;
    use memory_props::*;
    #[test]
    fn subrange_protection_and_free_preserve_neighbours() {
        let mut map = PropsMap::default();
        map.set(0x10000, 0x30000, WRITE_COMBINED | CPU_NOACCESS);
        map.protect_changed(0x20000, 0x10000, 4);
        assert_eq!(map.get(0x10000, 0x10000), WRITE_COMBINED | CPU_NOACCESS);
        assert_eq!(map.get(0x20000, 0x10000), 0);
        assert_eq!(map.get(0x30000, 0x10000), WRITE_COMBINED | CPU_NOACCESS);
        assert_eq!(map.get(0x10000, 0x30000), 0);
        map.set(0x21000, 0x1000, GPU_COHERENT);
        assert_eq!(map.get(0x10000, 0x30000), GPU_COHERENT);
    }
    #[test]
    fn aliases_and_partial_unmapping_preserve_backing_offsets() {
        let t = AddressTopology::default();
        let v = ViewMapping {
            len: 0x30000,
            backing_id: 5,
            offset: 0,
            is_soft: true,
        };
        t.map(0x10000, v);
        t.map(0x100000, v);
        assert_eq!(t.backing(0x11000), t.backing(0x101000));
        t.unmap(0x20000, 0x10000);
        assert_eq!(t.backing(0x30000).offset, 0x20000);
        assert_eq!(t.backing(0x20000).backing_id, 0);
    }
    #[test]
    fn kernel_lease_excludes_sweeper() {
        let t = AddressTopology::default();
        let lease = t.activity();
        assert!(t.try_reclaim().is_none());
        drop(lease);
        assert!(t.try_reclaim().is_some());
    }
}
