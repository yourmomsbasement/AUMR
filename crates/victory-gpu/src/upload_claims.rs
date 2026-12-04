//! Exact interval coverage for physical-tile upload deduplication.
#![forbid(unsafe_code)]

/// Keep a sorted union without treating gaps as uploaded bytes.
pub(crate) fn insert_run<T: Copy + Ord>(runs: &mut Vec<(T, T)>, mut lo: T, mut hi: T) {
    if lo >= hi {
        return;
    }
    let first = runs.partition_point(|r| r.1 < lo);
    let mut end = first;
    while end < runs.len() && runs[end].0 <= hi {
        lo = lo.min(runs[end].0);
        hi = hi.max(runs[end].1);
        end += 1;
    }
    runs.splice(first..end, [(lo, hi)]);
}

/// True when this epoch has not already covered the whole requested interval.
pub(crate) fn claim(entry: &mut (u64, Vec<(u32, u32)>), epoch: u64, lo: u32, hi: u32) -> bool {
    if lo >= hi {
        return false;
    }
    if epoch == 0 {
        return true;
    }
    if entry.0 != epoch {
        entry.0 = epoch;
        entry.1.clear();
    }
    if entry.1.iter().any(|&(a, b)| a <= lo && hi <= b) {
        return false;
    }
    insert_run(&mut entry.1, lo, hi);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gaps_are_not_claimed_by_their_neighbors() {
        let mut e = (0, vec![]);
        assert!(claim(&mut e, 7, 0, 64));
        assert!(claim(&mut e, 7, 128, 192));
        assert!(claim(&mut e, 7, 64, 128));
        assert!(!claim(&mut e, 7, 0, 192));
    }
    #[test]
    fn epoch_changes_and_zero_disable_old_coverage() {
        let mut e = (0, vec![]);
        assert!(claim(&mut e, 1, 0, 65536));
        assert!(!claim(&mut e, 1, 100, 200));
        assert!(claim(&mut e, 2, 100, 200));
        assert!(claim(&mut e, 0, 100, 200));
        assert!(claim(&mut e, 0, 100, 200));
    }
    #[test]
    fn descending_overlapping_and_touching_runs_are_preserved() {
        let mut runs = vec![];
        insert_run(&mut runs, 128, 192);
        insert_run(&mut runs, 0, 64);
        assert_eq!(runs, [(0, 64), (128, 192)]);
        insert_run(&mut runs, 32, 160);
        assert_eq!(runs, [(0, 192)]);
        insert_run(&mut runs, 192, 256);
        assert_eq!(runs, [(0, 256)]);
    }
    #[test]
    fn interval_union_matches_byte_coverage_for_all_orders() {
        for seed in 0..32u32 {
            let mut covered = [false; 256];
            let mut entry = (0, vec![]);
            for k in 0..128u32 {
                let lo = (seed * 17 + k * 37) % 256;
                let hi = (lo + 1 + k % 31).min(256);
                let needed = covered[lo as usize..hi as usize].iter().any(|&b| !b);
                assert_eq!(claim(&mut entry, 1, lo, hi), needed);
                covered[lo as usize..hi as usize].fill(true);
            }
        }
    }
}
