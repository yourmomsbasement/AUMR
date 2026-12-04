//! Win32 access-violation operation/protection checks, independent of OS queries.
#![forbid(unsafe_code)]

/// `access` is ExceptionInformation[0]: 0 read, 1 write, 8 execute.
/// Reject PAGE_GUARD and unknown protections; MEM_COMMIT alone is insufficient.
pub fn protection_allows(protect: u32, access: usize) -> bool {
    if protect & 0x100 != 0 {
        return false;
    } // PAGE_GUARD
    // Win32 PAGE_* base protections; NOCACHE/WRITECOMBINE do not change access.
    match access {
        0 => matches!(protect & 0xff, 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80),
        1 => matches!(protect & 0xff, 0x04 | 0x08 | 0x40 | 0x80),
        8 => matches!(protect & 0xff, 0x10 | 0x20 | 0x40 | 0x80),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_write_guard_cannot_be_retried_as_a_restored_write() {
        assert!(protection_allows(0x02, 0));
        assert!(!protection_allows(0x02, 1));
        assert!(!protection_allows(0x04, 8));
        for access in [0, 1, 8, 9] {
            assert!(!protection_allows(0x01, access));
            assert!(!protection_allows(0x140, access));
        }
    }
    #[test]
    fn operation_matrix_and_cache_modifiers() {
        for (p, expected) in [
            (0x02, [true, false, false]),
            (0x04, [true, true, false]),
            (0x08, [true, true, false]),
            (0x10, [false, false, true]),
            (0x20, [true, false, true]),
            (0x40, [true, true, true]),
            (0x80, [true, true, true]),
        ] {
            for cache in [0, 0x200, 0x400] {
                for (i, a) in [0, 1, 8].into_iter().enumerate() {
                    assert_eq!(protection_allows(p | cache, a), expected[i]);
                }
            }
        }
    }
}
