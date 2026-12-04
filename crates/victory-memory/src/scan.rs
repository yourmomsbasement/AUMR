//! Bounded, resumable windows for the cold-page scanner.
#![forbid(unsafe_code)]
const PAGE: u64 = 65536;

#[derive(Default)]
pub struct ScanCursor {
    next: u64,
}
impl ScanCursor {
    pub const fn new() -> Self {
        Self { next: 0 }
    }
    /// Plan no more than `max_pages` candidate pages, irrespective of whether
    /// any can be reclaimed. Resume at the next page on the following tick.
    pub fn windows(&mut self, ranges: &[(u64, u64)], max_pages: usize) -> Vec<(u64, u64)> {
        if max_pages == 0 {
            return Vec::new();
        }
        let mut ranges: Vec<_> = ranges
            .iter()
            .filter_map(|&(base, len)| {
                let start = base.checked_add(PAGE - 1)? & !(PAGE - 1);
                let end = base.saturating_add(len) & !(PAGE - 1);
                (start < end).then_some((start, end))
            })
            .collect();
        ranges.sort_unstable();
        let total = ranges
            .iter()
            .fold(0u64, |n, &(a, b)| n.saturating_add((b - a) / PAGE));
        let mut left = (max_pages as u64).min(total);
        if left == 0 {
            return Vec::new();
        }
        let mut i = ranges.partition_point(|&(_, end)| end <= self.next);
        if i == ranges.len() {
            i = 0;
            self.next = ranges[0].0;
        }
        let mut at = self.next.max(ranges[i].0);
        let mut out = Vec::new();
        while left != 0 {
            let pages = left.min((ranges[i].1 - at) / PAGE);
            out.push((at, pages * PAGE));
            left -= pages;
            at += pages * PAGE;
            self.next = at;
            if at == ranges[i].1 {
                i = (i + 1) % ranges.len();
                at = ranges[i].0;
                self.next = at;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_progress_reclaim_still_has_a_scan_budget_and_advances() {
        let mut cursor = ScanCursor::default();
        let ranges = [(PAGE, PAGE * 10000)];
        for tick in 0..20 {
            assert_eq!(
                cursor.windows(&ranges, 256),
                [(PAGE + tick * 256 * PAGE, 256 * PAGE)]
            );
        }
    }
    #[test]
    fn rotates_across_ranges_without_scanning_gaps_or_repeating() {
        let mut cursor = ScanCursor::default();
        let ranges = [(10 * PAGE, 2 * PAGE), (PAGE, 3 * PAGE)];
        assert_eq!(
            cursor.windows(&ranges, 4),
            [(PAGE, 3 * PAGE), (10 * PAGE, PAGE)]
        );
        assert_eq!(
            cursor.windows(&ranges, 4),
            [(11 * PAGE, PAGE), (PAGE, 3 * PAGE)]
        );
        let all = cursor.windows(&ranges, 100);
        assert_eq!(all.iter().map(|r| r.1 / PAGE).sum::<u64>(), 5);
    }
    #[test]
    fn survives_freed_reservations_and_partial_pages() {
        let mut cursor = ScanCursor::default();
        assert_eq!(cursor.windows(&[(PAGE, 10 * PAGE)], 2), [(PAGE, 2 * PAGE)]);
        assert_eq!(
            cursor.windows(&[(20 * PAGE + 1, 3 * PAGE)], 2),
            [(21 * PAGE, 2 * PAGE)]
        );
        assert!(cursor.windows(&[], 256).is_empty());
        assert!(cursor.windows(&[(u64::MAX - 1, 1)], 256).is_empty());
        assert!(cursor.windows(&[(PAGE, PAGE)], 0).is_empty());
    }
}
