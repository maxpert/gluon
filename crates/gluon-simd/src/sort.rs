//! Sorting kernels for `u64` columns (spike P2: the seal's sort on key
//! prefixes, `the design notes`).
//!
//! [`sort_u64`] sorts a column ascending. A sorted permutation of `u64`
//! values is unique, so every level returns exactly what
//! [`slice::sort_unstable`] returns; that is the oracle of the differential
//! tests. The levels differ only in speed.
//!
//! # Algorithm (every level)
//!
//! 1. Copy the column into a scratch buffer padded to a multiple of 16 with
//!    `u64::MAX`. Padding sorts last, so the first `n` outputs are exactly
//!    the sorted input, even when the input holds `u64::MAX` itself.
//! 2. **Blocks of 16** are sorted by a fixed network: the 16 values are
//!    read as 8 pairs `[x2k, x2k+1]`; the optimal 19-comparator 8-input
//!    network sorts the two columns (`x0, x2, ..` and `x1, x3, ..`) at
//!    once; the two sorted columns then meet in a 16-wide bitonic merge
//!    (second column reversed, half-cleaners at distance 8, 4, 2, 1).
//! 3. **Merge passes** double the sorted run length until one run is left,
//!    ping-ponging between the two halves of the scratch buffer.
//!
//! All `unsafe` here is two NEON load and store helpers over fixed-size
//! arrays, and the calls into `#[target_feature]` code after an
//! availability check.
//!
//! The scalar level runs the networks with branchless `min`/`max` and
//! merges with a branchless two-way merge. The NEON level runs the same
//! networks on `u64x2` registers (one compare and two bit-selects per
//! comparator, two lanes at a time) and merges with a 4 + 4 bitonic merge
//! network that carries the upper half (Inoue et al., AA-sort; Chhugani et
//! al., VLDB 2008).
//!
//! The x86 levels run the scalar code for now. Reason: the spike is
//! measured on the dev Mac, which cannot run SSE4.2, AVX2 or AVX-512; a
//! kernel that cannot be tested here is not written here. The kernel table
//! of the engine slice that adopts this sort adds them.

use crate::{SimdError, SimdLevel};

/// Sorts `v` ascending with the kernels of `level`. `scratch` is reused
/// across calls; it grows to `2 × n` rounded up to 16 values.
///
/// Returns [`SimdError::Unavailable`] (and leaves `v` unchanged) when this
/// CPU lacks `level`.
pub fn sort_u64(level: SimdLevel, v: &mut [u64], scratch: &mut Vec<u64>) -> Result<(), SimdError> {
    if !level.is_available() {
        return Err(SimdError::Unavailable(level));
    }
    match level {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        SimdLevel::Neon => sort_with(
            v,
            scratch,
            // SAFETY: `level` is available (checked above), so the CPU has
            // NEON, the only requirement of these `#[target_feature]` fns.
            |buf| unsafe { neon::sort_blocks(buf) },
            // SAFETY: as above. (`sort_with` passes buffers and widths that
            // are multiples of 16, which `merge_pass` asserts.)
            |src, dst, width| unsafe { neon::merge_pass(src, dst, width) },
        ),
        _ => scalar::sort_u64(v, scratch),
    }
    Ok(())
}

/// The driver shared by every level: pad, sort blocks of 16, merge.
///
/// `blocks` sorts each 16-value chunk of a buffer whose length is a
/// multiple of 16. `pass(src, dst, width)` merges each pair of adjacent
/// sorted runs of `width` values of `src` into `dst` (see [`pairs`]).
fn sort_with(
    v: &mut [u64],
    scratch: &mut Vec<u64>,
    blocks: impl Fn(&mut [u64]),
    pass: impl Fn(&[u64], &mut [u64], usize),
) {
    let n = v.len();
    if n <= 1 {
        return;
    }
    let padded = n.next_multiple_of(BLOCK);
    if scratch.len() < 2 * padded {
        scratch.resize(2 * padded, 0);
    }
    let (mut src, rest) = scratch.split_at_mut(padded);
    let mut dst = &mut rest[..padded];
    src[..n].copy_from_slice(v);
    src[n..].fill(u64::MAX);
    blocks(src);
    let mut width = BLOCK;
    while width < padded {
        pass(src, dst, width);
        std::mem::swap(&mut src, &mut dst);
        width *= 2;
    }
    v.copy_from_slice(&src[..n]);
}

/// Values per network block.
const BLOCK: usize = 16;

/// One merge pass, a pair at a time: for each pair of adjacent runs of
/// `width` values of `src` (the last run may be shorter, and a lone last
/// run is copied), `merge(a, b, out)` with `out` the same range of `dst`.
/// Run lengths are multiples of 16 when `src.len()` and `width` are.
fn pairs(
    src: &[u64],
    dst: &mut [u64],
    width: usize,
    mut merge: impl FnMut(&[u64], &[u64], &mut [u64]),
) {
    let n = src.len();
    let mut start = 0;
    while start < n {
        let mid = (start + width).min(n);
        let end = (start + 2 * width).min(n);
        if mid == end {
            dst[start..end].copy_from_slice(&src[start..end]);
        } else {
            merge(&src[start..mid], &src[mid..end], &mut dst[start..end]);
        }
        start = end;
    }
}

/// The optimal 8-input sorting network: 19 comparators, depth 6 (Knuth,
/// TAOCP vol. 3, §5.3.4).
pub const NET8: [(usize, usize); 19] = [
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (2, 4),
    (3, 5),
    (1, 4),
    (3, 6),
    (1, 2),
    (3, 4),
    (5, 6),
];

/// Scalar kernels: the reference implementation of the algorithm above.
pub mod scalar {
    use super::{BLOCK, NET8, sort_with};

    /// Sorts `v` ascending: scalar networks on blocks of 16, then
    /// branchless merge passes.
    pub fn sort_u64(v: &mut [u64], scratch: &mut Vec<u64>) {
        sort_with(
            v,
            scratch,
            |buf| {
                for b in buf.as_chunks_mut::<BLOCK>().0 {
                    sort16(b);
                }
            },
            |src, dst, width| super::pairs(src, dst, width, merge),
        );
    }

    #[inline(always)]
    fn ce(x: &mut [u64; 16], i: usize, j: usize) {
        let (a, b) = (x[i], x[j]);
        x[i] = a.min(b);
        x[j] = a.max(b);
    }

    /// Sorts 16 values with the network of the module docs.
    #[inline]
    pub fn sort16(x: &mut [u64; 16]) {
        // Two columns of 8: even and odd positions.
        for &(i, j) in &NET8 {
            ce(x, 2 * i, 2 * j);
            ce(x, 2 * i + 1, 2 * j + 1);
        }
        // Column 0 ascending, then column 1 reversed: a bitonic sequence.
        let mut s = [0u64; 16];
        for k in 0..8 {
            s[k] = x[2 * k];
            s[15 - k] = x[2 * k + 1];
        }
        for d in [8, 4, 2, 1] {
            for i in 0..16 {
                if i & d == 0 {
                    ce(&mut s, i, i + d);
                }
            }
        }
        *x = s;
    }

    /// Merges sorted `a` and `b` into `out` (`out.len() == a.len() + b.len()`),
    /// without data-dependent branches in the main loop.
    pub fn merge(a: &[u64], b: &[u64], out: &mut [u64]) {
        assert_eq!(out.len(), a.len() + b.len(), "merge output length");
        let (mut i, mut j, mut k) = (0, 0, 0);
        while i < a.len() && j < b.len() {
            let (x, y) = (a[i], b[j]);
            let take_b = y < x;
            out[k] = if take_b { y } else { x };
            j += usize::from(take_b);
            i += usize::from(!take_b);
            k += 1;
        }
        if i < a.len() {
            out[k..].copy_from_slice(&a[i..]);
        } else {
            out[k..].copy_from_slice(&b[j..]);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon {
    //! NEON: the networks on `u64x2` registers. AArch64 has `vcgtq_u64`
    //! but no 64-bit `min`/`max`, so a comparator is one compare and two
    //! bit-selects over two lanes.

    use core::arch::aarch64::*;

    /// Compare-exchange of two registers, lane by lane: `(min, max)`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn ce(a: uint64x2_t, b: uint64x2_t) -> (uint64x2_t, uint64x2_t) {
        let gt = vcgtq_u64(a, b);
        (vbslq_u64(gt, b, a), vbslq_u64(gt, a, b))
    }

    /// Swaps the two lanes.
    #[inline]
    #[target_feature(enable = "neon")]
    fn rev(v: uint64x2_t) -> uint64x2_t {
        vextq_u64::<1>(v, v)
    }

    /// The distance-1 stage of a bitonic merge on two registers: sorts the
    /// lanes of `x`, and the lanes of `y`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn sort_lanes(x: uint64x2_t, y: uint64x2_t) -> (uint64x2_t, uint64x2_t) {
        let (lo, hi) = ce(vzip1q_u64(x, y), vzip2q_u64(x, y));
        (vzip1q_u64(lo, hi), vzip2q_u64(lo, hi))
    }

    /// Merges two sorted groups of 4 (`x0 x1`, `y0 y1`, each register two
    /// ascending values) into the lower 4 and the upper 4, both ascending.
    #[inline]
    #[target_feature(enable = "neon")]
    fn merge4(x0: uint64x2_t, x1: uint64x2_t, y0: uint64x2_t, y1: uint64x2_t) -> [uint64x2_t; 4] {
        // x ascending, y reversed: bitonic. Distance 4.
        let (l0, h0) = ce(x0, rev(y1));
        let (l1, h1) = ce(x1, rev(y0));
        // Distance 2.
        let (l0, l1) = ce(l0, l1);
        let (h0, h1) = ce(h0, h1);
        // Distance 1.
        let (l0, l1) = sort_lanes(l0, l1);
        let (h0, h1) = sort_lanes(h0, h1);
        [l0, l1, h0, h1]
    }

    /// Loads two values.
    #[inline]
    #[target_feature(enable = "neon")]
    fn load2(s: &[u64; 2]) -> uint64x2_t {
        // SAFETY: `s` is two readable `u64`s; vld1q_u64 needs no alignment
        // beyond `u64`'s.
        unsafe { vld1q_u64(s.as_ptr()) }
    }

    /// Stores two values.
    #[inline]
    #[target_feature(enable = "neon")]
    fn store2(d: &mut [u64; 2], v: uint64x2_t) {
        // SAFETY: `d` is two writable `u64`s; vst1q_u64 needs no alignment
        // beyond `u64`'s.
        unsafe { vst1q_u64(d.as_mut_ptr(), v) }
    }

    /// Loads four values as two registers.
    #[inline]
    #[target_feature(enable = "neon")]
    fn load4(s: &[u64; 4]) -> (uint64x2_t, uint64x2_t) {
        let (pairs, _) = s.as_chunks::<2>();
        (load2(&pairs[0]), load2(&pairs[1]))
    }

    /// Stores two registers as four values.
    #[inline]
    #[target_feature(enable = "neon")]
    fn store4(d: &mut [u64; 4], lo: uint64x2_t, hi: uint64x2_t) {
        let (pairs, _) = d.as_chunks_mut::<2>();
        store2(&mut pairs[0], lo);
        store2(&mut pairs[1], hi);
    }

    /// Sorts every 16-value chunk of `buf`; a shorter tail is left alone
    /// (`sort_with` never passes one).
    #[target_feature(enable = "neon")]
    pub(super) fn sort_blocks(buf: &mut [u64]) {
        for chunk in buf.as_chunks_mut::<16>().0 {
            let (pairs, _) = chunk.as_chunks_mut::<2>();
            let mut r: [uint64x2_t; 8] = core::array::from_fn(|k| load2(&pairs[k]));
            // Both lane columns through the 8-input network.
            for &(i, j) in &super::NET8 {
                let (lo, hi) = ce(r[i], r[j]);
                r[i] = lo;
                r[j] = hi;
            }
            // Transpose: a = column 0 (lane 0 of r0..r7), b = column 1.
            let a = [
                vzip1q_u64(r[0], r[1]),
                vzip1q_u64(r[2], r[3]),
                vzip1q_u64(r[4], r[5]),
                vzip1q_u64(r[6], r[7]),
            ];
            let b = [
                vzip2q_u64(r[0], r[1]),
                vzip2q_u64(r[2], r[3]),
                vzip2q_u64(r[4], r[5]),
                vzip2q_u64(r[6], r[7]),
            ];
            // a ascending then b reversed is bitonic. Distance 8.
            let (l0, h0) = ce(a[0], rev(b[3]));
            let (l1, h1) = ce(a[1], rev(b[2]));
            let (l2, h2) = ce(a[2], rev(b[1]));
            let (l3, h3) = ce(a[3], rev(b[0]));
            // Distance 4.
            let (l0, l2) = ce(l0, l2);
            let (l1, l3) = ce(l1, l3);
            let (h0, h2) = ce(h0, h2);
            let (h1, h3) = ce(h1, h3);
            // Distance 2.
            let (l0, l1) = ce(l0, l1);
            let (l2, l3) = ce(l2, l3);
            let (h0, h1) = ce(h0, h1);
            let (h2, h3) = ce(h2, h3);
            // Distance 1.
            let (l0, l1) = sort_lanes(l0, l1);
            let (l2, l3) = sort_lanes(l2, l3);
            let (h0, h1) = sort_lanes(h0, h1);
            let (h2, h3) = sort_lanes(h2, h3);
            for (d, v) in pairs.iter_mut().zip([l0, l1, l2, l3, h0, h1, h2, h3]) {
                store2(d, v);
            }
        }
    }

    /// One 4 + 4 bitonic merge in progress: two sorted inputs, the output,
    /// and the carried upper half.
    struct Stream<'a> {
        a: &'a [[u64; 4]],
        b: &'a [[u64; 4]],
        out: &'a mut [[u64; 4]],
        ia: usize,
        ib: usize,
        o: usize,
        c0: uint64x2_t,
        c1: uint64x2_t,
    }

    impl<'a> Stream<'a> {
        /// Merges the first group of each input and carries the upper half.
        ///
        /// # Panics
        ///
        /// Unless `a.len()` and `b.len()` are non-zero multiples of 4 and
        /// `out.len() == a.len() + b.len()`.
        #[target_feature(enable = "neon")]
        fn new(a: &'a [u64], b: &'a [u64], out: &'a mut [u64]) -> Stream<'a> {
            assert!(
                a.len().is_multiple_of(4)
                    && b.len().is_multiple_of(4)
                    && !a.is_empty()
                    && !b.is_empty()
                    && out.len() == a.len() + b.len(),
                "neon merge: lengths {} + {} -> {}",
                a.len(),
                b.len(),
                out.len()
            );
            let (a, _) = a.as_chunks::<4>();
            let (b, _) = b.as_chunks::<4>();
            let (out, _) = out.as_chunks_mut::<4>();
            let (x0, x1) = load4(&a[0]);
            let (y0, y1) = load4(&b[0]);
            let [l0, l1, c0, c1] = merge4(x0, x1, y0, y1);
            store4(&mut out[0], l0, l1);
            Stream {
                a,
                b,
                out,
                ia: 1,
                ib: 1,
                o: 1,
                c0,
                c1,
            }
        }

        /// Calls of [`Stream::step`] left before [`Stream::finish`].
        fn steps(&self) -> usize {
            self.out.len() - 1 - self.o
        }

        /// Merges the next group from whichever input has the smaller
        /// head into the carry, and stores the lower half.
        #[inline]
        #[target_feature(enable = "neon")]
        fn step(&mut self) {
            let take_a = self.ib == self.b.len()
                || (self.ia < self.a.len() && self.a[self.ia][0] <= self.b[self.ib][0]);
            let (y0, y1) = if take_a {
                self.ia += 1;
                load4(&self.a[self.ia - 1])
            } else {
                self.ib += 1;
                load4(&self.b[self.ib - 1])
            };
            let [l0, l1, h0, h1] = merge4(self.c0, self.c1, y0, y1);
            store4(&mut self.out[self.o], l0, l1);
            self.o += 1;
            (self.c0, self.c1) = (h0, h1);
        }

        /// Stores the carry as the last group.
        #[target_feature(enable = "neon")]
        fn finish(self) {
            let last = self.out.len() - 1;
            store4(&mut self.out[last], self.c0, self.c1);
        }
    }

    /// Merges sorted `a` and `b` into `out`.
    ///
    /// # Panics
    ///
    /// As [`Stream::new`].
    #[target_feature(enable = "neon")]
    pub(super) fn merge(a: &[u64], b: &[u64], out: &mut [u64]) {
        let mut s = Stream::new(a, b, out);
        for _ in 0..s.steps() {
            s.step();
        }
        s.finish();
    }

    /// One merge pass (see `super::pairs`), running two merges in lockstep:
    /// each merge is a serial chain through its carry, and two independent
    /// chains let the core overlap them.
    ///
    /// # Panics
    ///
    /// Unless `src.len() == dst.len()` and both it and `width` are
    /// multiples of 16.
    #[target_feature(enable = "neon")]
    pub(super) fn merge_pass(src: &[u64], dst: &mut [u64], width: usize) {
        let n = src.len();
        assert!(
            n == dst.len() && n.is_multiple_of(16) && width.is_multiple_of(16) && width > 0,
            "neon merge_pass: {n} -> {}, width {width}",
            dst.len()
        );
        let span = 2 * width;
        let mut start = 0;
        // Two full pairs at a time.
        while start + 2 * span <= n {
            let (s1, s2) = src[start..start + 2 * span].split_at(span);
            let (d1, d2) = dst[start..start + 2 * span].split_at_mut(span);
            let (a1, b1) = s1.split_at(width);
            let (a2, b2) = s2.split_at(width);
            let mut m1 = Stream::new(a1, b1, d1);
            let mut m2 = Stream::new(a2, b2, d2);
            for _ in 0..m1.steps() {
                m1.step();
                m2.step();
            }
            m1.finish();
            m2.finish();
            start += 2 * span;
        }
        super::pairs(&src[start..], &mut dst[start..], width, |a, b, out| {
            merge(a, b, out)
        });
    }

    #[cfg(test)]
    mod tests {
        /// 0-1 principle: a network that sorts every 0/1 input sorts every
        /// input. All 2^16 inputs of the NEON block network.
        #[test]
        fn neon_block_network_sorts_every_zero_one_input() {
            if !std::arch::is_aarch64_feature_detected!("neon") {
                return;
            }
            for bits in 0u32..1 << 16 {
                let mut x: [u64; 16] = core::array::from_fn(|i| u64::from(bits >> i & 1));
                let mut want = x;
                want.sort_unstable();
                // SAFETY: NEON was detected.
                unsafe { super::sort_blocks(&mut x) };
                assert_eq!(x, want, "input bits {bits:#06x}");
            }
        }

        /// Every split of 0/1 runs into two sorted groups of 4 + 4 .. 8 + 8.
        #[test]
        fn neon_merge_is_exact_on_zero_one_runs() {
            if !std::arch::is_aarch64_feature_detected!("neon") {
                return;
            }
            for (na, nb) in [(4, 4), (4, 8), (8, 4), (8, 8), (12, 4), (4, 12)] {
                for za in 0..=na {
                    for zb in 0..=nb {
                        let a: Vec<u64> = (0..na).map(|i| u64::from(i >= za)).collect();
                        let b: Vec<u64> = (0..nb).map(|i| u64::from(i >= zb)).collect();
                        let mut out = vec![9; na + nb];
                        // SAFETY: NEON was detected.
                        unsafe { super::merge(&a, &b, &mut out) };
                        let mut want: Vec<u64> = a.iter().chain(&b).copied().collect();
                        want.sort_unstable();
                        assert_eq!(out, want, "na {na} nb {nb} za {za} zb {zb}");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 0-1 principle for the 8-input network and the scalar 16-block.
    #[test]
    fn networks_sort_every_zero_one_input() {
        for bits in 0u32..1 << 8 {
            let mut x: [u64; 8] = core::array::from_fn(|i| u64::from(bits >> i & 1));
            for &(i, j) in &NET8 {
                if x[i] > x[j] {
                    x.swap(i, j);
                }
            }
            assert!(x.is_sorted(), "NET8 on {bits:#04x}");
        }
        for bits in 0u32..1 << 16 {
            let mut x: [u64; 16] = core::array::from_fn(|i| u64::from(bits >> i & 1));
            scalar::sort16(&mut x);
            assert!(x.is_sorted(), "sort16 on {bits:#06x}");
        }
    }

    #[test]
    fn unavailable_level_is_an_error_and_changes_nothing() {
        let mut v = vec![3, 1, 2];
        let mut s = Vec::new();
        for level in SimdLevel::ALL {
            if !level.is_available() {
                assert_eq!(
                    sort_u64(level, &mut v, &mut s),
                    Err(SimdError::Unavailable(level))
                );
                assert_eq!(v, [3, 1, 2]);
            }
        }
    }
}
