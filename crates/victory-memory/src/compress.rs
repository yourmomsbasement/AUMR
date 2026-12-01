//! Zero-allocation pure-Rust LZ4 block codec for cold 64 KiB page compression.
//!
//! Both [`compress_into`] and [`decompress_into`] perform **zero heap allocations**
//! and contain **zero `unsafe` code**, making [`decompress_into`] safe to invoke
//! directly from the Phase 5 Win32 VEH restore handler.

#![forbid(unsafe_code)]

const MIN_MATCH: usize = 4;
const HASH_BITS: usize = 12;
const HASH_SIZE: usize = 1 << HASH_BITS;
const MAX_DISTANCE: usize = 65_535;
const MFLIMIT: usize = 12;
const LAST_LITERALS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressError {
    OutputTooSmall,
    CorruptInput,
}

/// Fast check whether a page is entirely zero bytes (stored as 0 bytes).
pub fn is_all_zero(buf: &[u8]) -> bool {
    let mut chunks = buf.chunks_exact(8);
    for c in &mut chunks {
        if u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) != 0 {
            return false;
        }
    }
    chunks.remainder().iter().all(|&b| b == 0)
}

#[inline]
fn read_u32_le(buf: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]])
}

#[inline]
fn hash4(val: u32) -> usize {
    (val.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize
}

fn write_len(mut len: usize, dst: &mut [u8], out: &mut usize) -> Result<(), CompressError> {
    while len >= 255 {
        if *out >= dst.len() {
            return Err(CompressError::OutputTooSmall);
        }
        dst[*out] = 255;
        *out += 1;
        len -= 255;
    }
    if *out >= dst.len() {
        return Err(CompressError::OutputTooSmall);
    }
    dst[*out] = len as u8;
    *out += 1;
    Ok(())
}

/// Compress `src` (up to 64 KiB) into `dst` using standard LZ4 block format.
/// Uses a fixed 8 KiB stack hash table and performs zero heap allocations.
pub fn compress_into(src: &[u8], dst: &mut [u8]) -> Result<usize, CompressError> {
    let n = src.len();
    if n == 0 {
        return Ok(0);
    }
    let mut table = [0u16; HASH_SIZE];
    let mut anchor = 0usize;
    let mut out = 0usize;

    if n >= MFLIMIT {
        let match_limit = n - LAST_LITERALS;
        let mf_limit = n - MFLIMIT;
        table[hash4(read_u32_le(src, 0))] = 0;
        let mut ip = 1usize;

        while ip <= mf_limit {
            let cur = read_u32_le(src, ip);
            let h = hash4(cur);
            let candidate = table[h] as usize;
            table[h] = ip as u16;

            if candidate < ip && ip - candidate <= MAX_DISTANCE && read_u32_le(src, candidate) == cur {
                // Emit literals [anchor..ip)
                let lit_len = ip - anchor;
                if out >= dst.len() {
                    return Err(CompressError::OutputTooSmall);
                }
                let token_pos = out;
                out += 1;
                if lit_len >= 15 {
                    dst[token_pos] = 0xF0;
                    write_len(lit_len - 15, dst, &mut out)?;
                } else {
                    dst[token_pos] = (lit_len as u8) << 4;
                }
                if out + lit_len > dst.len() {
                    return Err(CompressError::OutputTooSmall);
                }
                dst[out..out + lit_len].copy_from_slice(&src[anchor..ip]);
                out += lit_len;

                // Emit match offset (little-endian u16)
                let offset = (ip - candidate) as u16;
                if out + 2 > dst.len() {
                    return Err(CompressError::OutputTooSmall);
                }
                dst[out..out + 2].copy_from_slice(&offset.to_le_bytes());
                out += 2;

                // Extend match length
                let mut m_ip = ip + MIN_MATCH;
                let mut m_cand = candidate + MIN_MATCH;
                while m_ip < match_limit && src[m_ip] == src[m_cand] {
                    m_ip += 1;
                    m_cand += 1;
                }
                let match_extra = m_ip - (ip + MIN_MATCH);
                if match_extra >= 15 {
                    dst[token_pos] |= 0x0F;
                    write_len(match_extra - 15, dst, &mut out)?;
                } else {
                    dst[token_pos] |= match_extra as u8;
                }

                ip = m_ip;
                anchor = ip;
                if ip <= mf_limit {
                    table[hash4(read_u32_le(src, ip.saturating_sub(2)))] = ip.saturating_sub(2) as u16;
                }
            } else {
                ip += 1;
            }
        }
    }

    // Emit final literals [anchor..n)
    let lit_len = n - anchor;
    if out >= dst.len() {
        return Err(CompressError::OutputTooSmall);
    }
    let token_pos = out;
    out += 1;
    if lit_len >= 15 {
        dst[token_pos] = 0xF0;
        write_len(lit_len - 15, dst, &mut out)?;
    } else {
        dst[token_pos] = (lit_len as u8) << 4;
    }
    if out + lit_len > dst.len() {
        return Err(CompressError::OutputTooSmall);
    }
    dst[out..out + lit_len].copy_from_slice(&src[anchor..n]);
    out += lit_len;

    Ok(out)
}

/// Decompress an LZ4 block from `src` into `dst` with zero heap allocations.
/// Safe to invoke inside a Win32 VEH handler.
pub fn decompress_into(src: &[u8], dst: &mut [u8]) -> Result<usize, CompressError> {
    let mut ip = 0usize;
    let mut out = 0usize;

    while ip < src.len() {
        let token = src[ip];
        ip += 1;

        // Literal length
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                if ip >= src.len() {
                    return Err(CompressError::CorruptInput);
                }
                let extra = src[ip] as usize;
                ip += 1;
                lit_len = lit_len.checked_add(extra).ok_or(CompressError::CorruptInput)?;
                if extra != 255 {
                    break;
                }
            }
        }

        if ip + lit_len > src.len() {
            return Err(CompressError::CorruptInput);
        }
        if out + lit_len > dst.len() {
            return Err(CompressError::OutputTooSmall);
        }
        dst[out..out + lit_len].copy_from_slice(&src[ip..ip + lit_len]);
        ip += lit_len;
        out += lit_len;

        // End of block (final sequence has no match)
        if ip >= src.len() {
            break;
        }

        // Match offset
        if ip + 2 > src.len() {
            return Err(CompressError::CorruptInput);
        }
        let offset = u16::from_le_bytes([src[ip], src[ip + 1]]) as usize;
        ip += 2;
        if offset == 0 || offset > out {
            return Err(CompressError::CorruptInput);
        }

        // Match length
        let mut match_len = ((token & 0x0F) as usize) + MIN_MATCH;
        if (token & 0x0F) == 15 {
            loop {
                if ip >= src.len() {
                    return Err(CompressError::CorruptInput);
                }
                let extra = src[ip] as usize;
                ip += 1;
                match_len = match_len.checked_add(extra).ok_or(CompressError::CorruptInput)?;
                if extra != 255 {
                    break;
                }
            }
        }

        if out + match_len > dst.len() {
            return Err(CompressError::OutputTooSmall);
        }

        // Copy match (handles overlapping RLE matches byte-by-byte when offset < match_len)
        let mut match_src = out - offset;
        if offset >= match_len {
            dst.copy_within(match_src..match_src + match_len, out);
            out += match_len;
        } else {
            for _ in 0..match_len {
                let b = dst[match_src];
                dst[out] = b;
                match_src += 1;
                out += 1;
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_structured_64k_page() {
        let mut page = vec![0u8; 65_536];
        for (i, b) in page.iter_mut().enumerate() {
            *b = ((i / 16) ^ (i & 7)) as u8;
        }
        assert!(!is_all_zero(&page));
        let mut comp = vec![0u8; 65_536];
        let clen = compress_into(&page, &mut comp).expect("compress");
        assert!(clen < 8192, "expected strong compression on structured page, got {clen}");
        let mut out = vec![0u8; 65_536];
        let dlen = decompress_into(&comp[..clen], &mut out).expect("decompress");
        assert_eq!(dlen, 65_536);
        assert_eq!(out, page);
    }

    #[test]
    fn roundtrip_overlapping_rle_and_zeros() {
        let zeros = vec![0u8; 65_536];
        assert!(is_all_zero(&zeros));
        let repeated = vec![0xABu8; 65_536];
        let mut comp = vec![0u8; 1024];
        let clen = compress_into(&repeated, &mut comp).expect("compress rle");
        assert!(clen < 300);
        let mut out = vec![0u8; 65_536];
        let dlen = decompress_into(&comp[..clen], &mut out).expect("decompress rle");
        assert_eq!(dlen, 65_536);
        assert_eq!(out, repeated);
    }

    #[test]
    fn incompressible_page_rejects_cleanly_when_budget_exceeded() {
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut page = vec![0u8; 65_536];
        for b in &mut page {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            *b = rng as u8;
        }
        let mut small = vec![0u8; 49_152]; // 75% max ratio cap
        assert_eq!(compress_into(&page, &mut small), Err(CompressError::OutputTooSmall));
    }
}
