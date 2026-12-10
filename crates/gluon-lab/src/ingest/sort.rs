//! The seal's sort: record offsets in `(key ascending, seq descending)`.
//!
//! # The prefix sort ([`SealSort::Simd`])
//!
//! 1. **Column.** One `u64` per record: the 8 key bytes after the buffer's
//!    common prefix, big-endian and zero-padded, with the low `b` bits
//!    replaced by the record's inverted arrival index `n - 1 - i`, where
//!    `b` is the fewest bits that hold `n - 1`. The top `64 - b` bits are
//!    the **fixed-width prefix**; the index makes every value distinct, so
//!    the column sorts as plain integers, and among equal prefixes it puts
//!    later records (higher seqs) first.
//! 2. **Sort** the column with `gluon_simd::sort::sort_u64` at the chosen
//!    level: sorting networks on blocks of 16, then merge passes.
//! 3. **Fallback.** Records whose prefixes tie are re-sorted by full key,
//!    then seq descending. A tie run of one record is already placed.
//!
//! The prefix order agrees with key order wherever prefixes differ, and the
//! fallback fixes every tie, so the result equals the full comparison sort
//! exactly: [`SealSort::Scalar`] and every level build the same bytes.
//!
//! [`SealSort::PrefixOnlyCanary`] skips step 3. Benchmark comparators
//! ([`SealSort::PrefixStd`], [`SealSort::PrefixRadix`]) replace step 2 with
//! `sort_unstable` or an LSD radix sort and keep steps 1 and 3.

use gluon_simd::SimdLevel;

use super::SealSort;
use super::buffer::ActiveBuffer;

/// Record offsets of `buf` in `(key ascending, seq descending)` order (for
/// the canary, in prefix order only).
pub(super) fn seal_order(buf: &ActiveBuffer, sort: SealSort) -> Vec<u32> {
    let mut offs = buf.offsets();
    match sort {
        SealSort::Scalar => {
            offs.sort_unstable_by(|&a, &b| {
                buf.record(a as usize).cmp_internal(&buf.record(b as usize))
            });
            offs
        }
        SealSort::Simd(level) => prefix_order(buf, &offs, Sorter::Simd(level), true),
        SealSort::PrefixOnlyCanary(level) => prefix_order(buf, &offs, Sorter::Simd(level), false),
        SealSort::PrefixStd => prefix_order(buf, &offs, Sorter::Std, true),
        SealSort::PrefixRadix => prefix_order(buf, &offs, Sorter::Radix, true),
    }
}

#[derive(Debug, Clone, Copy)]
enum Sorter {
    Simd(SimdLevel),
    Std,
    Radix,
}

/// Bits that hold every index below `n`: at least 1.
fn index_bits(n: usize) -> u32 {
    64 - ((n.max(2) - 1) as u64).leading_zeros()
}

/// Step 1: the packed prefix column of the records at `offs` (arrival
/// order), and the mask of its index bits.
pub(super) fn prefix_column(buf: &ActiveBuffer, offs: &[u32]) -> (Vec<u64>, u64) {
    let n = offs.len();
    let cp = buf.common_prefix();
    let b = index_bits(n);
    let mask = (1u64 << b) - 1;
    let top = (n as u64).saturating_sub(1);
    let col = offs
        .iter()
        .enumerate()
        .map(|(i, &off)| {
            let rest = &buf.record(off as usize).key[cp..];
            let mut p = [0u8; 8];
            let m = rest.len().min(8);
            p[..m].copy_from_slice(&rest[..m]);
            (u64::from_be_bytes(p) & !mask) | (top - i as u64)
        })
        .collect();
    (col, mask)
}

fn prefix_order(buf: &ActiveBuffer, offs: &[u32], sorter: Sorter, fallback: bool) -> Vec<u32> {
    let n = offs.len();
    if n <= 1 {
        return offs.to_vec();
    }
    // 1. The column.
    let (mut col, mask) = prefix_column(buf, offs);
    let top = n as u64 - 1;

    // 2. The sort.
    match sorter {
        Sorter::Simd(level) => {
            let mut scratch = Vec::new();
            gluon_simd::sort::sort_u64(level, &mut col, &mut scratch)
                .unwrap_or_else(|e| panic!("SealSort::Simd: {e}"));
        }
        Sorter::Std => col.sort_unstable(),
        Sorter::Radix => radix_sort_u64(&mut col),
    }

    let mut order: Vec<u32> = col
        .iter()
        .map(|&v| offs[(top - (v & mask)) as usize])
        .collect();

    // 3. Full-key fallback on prefix ties.
    if fallback {
        let mut start = 0;
        while start < n {
            let p = col[start] & !mask;
            let mut end = start + 1;
            while end < n && col[end] & !mask == p {
                end += 1;
            }
            if end - start > 1 {
                order[start..end].sort_unstable_by(|&a, &b| {
                    buf.record(a as usize).cmp_internal(&buf.record(b as usize))
                });
            }
            start = end;
        }
    }
    order
}

/// LSD radix sort on 8-bit digits; a pass whose digit is the same in every
/// value is skipped. A benchmark comparator, not a kernel.
pub fn radix_sort_u64(v: &mut [u64]) {
    let n = v.len();
    if n <= 1 {
        return;
    }
    let mut counts = vec![[0usize; 256]; 8];
    for &x in v.iter() {
        for (d, c) in counts.iter_mut().enumerate() {
            c[(x >> (8 * d)) as usize & 0xFF] += 1;
        }
    }
    let mut tmp = vec![0u64; n];
    let mut src_is_v = true;
    for (d, c) in counts.iter().enumerate() {
        if c.contains(&n) {
            continue;
        }
        let mut pos = [0usize; 256];
        let mut sum = 0;
        for (p, &k) in pos.iter_mut().zip(c) {
            *p = sum;
            sum += k;
        }
        let (src, dst): (&[u64], &mut [u64]) = if src_is_v {
            (&*v, &mut tmp)
        } else {
            (&tmp, &mut *v)
        };
        for &x in src {
            let digit = (x >> (8 * d)) as usize & 0xFF;
            dst[pos[digit]] = x;
            pos[digit] += 1;
        }
        src_is_v = !src_is_v;
    }
    if !src_is_v {
        v.copy_from_slice(&tmp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_bits_hold_every_index() {
        for n in [2usize, 3, 4, 5, 255, 256, 257, 1 << 20] {
            let b = index_bits(n);
            assert!((n as u64 - 1) < 1u64 << b, "n {n}");
            assert!(b == 1 || (n as u64 - 1) >= 1u64 << (b - 1), "n {n}");
        }
    }

    #[test]
    fn radix_sort_matches_sort_unstable() {
        let mut s = 1u64;
        for n in [0usize, 1, 2, 3, 100, 1000, 5000] {
            for spread in [u64::MAX, 255, 3, 0] {
                let v: Vec<u64> = (0..n)
                    .map(|_| {
                        s = s
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        if spread == u64::MAX {
                            s
                        } else {
                            (s >> 33) % (spread + 1)
                        }
                    })
                    .collect();
                let mut want = v.clone();
                want.sort_unstable();
                let mut got = v;
                radix_sort_u64(&mut got);
                assert_eq!(got, want, "n {n} spread {spread}");
            }
        }
    }
}
