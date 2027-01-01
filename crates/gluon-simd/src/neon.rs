//! AArch64 Advanced SIMD (NEON) kernels. 128-bit vectors.
//!
//! NEON has no `movemask`. `rank16_i32` sums compare results instead of
//! building a mask; `match16_u8` turns byte masks into bits by AND-ing with
//! per-lane bit weights and adding across each half.

use core::arch::aarch64::*;

use crate::{Kernels, SimdLevel};

pub(crate) static KERNELS: Kernels = Kernels {
    level: SimdLevel::Neon,
    rank16_i32,
    match16_u8,
    mismatch,
    xxh3_4088: crate::page::neon::xxh3_4088,
    validate_groups: crate::page::neon::validate_groups,
    heads16: crate::page::neon::heads16,
    prefix_sum_u16: crate::page::neon::prefix_sum_u16,
    seq_column: crate::page::neon::seq_column,
    copy_slack: crate::page::neon::copy_slack,
    order_heads: crate::page::neon::order_heads,
    value_rules: crate::page::neon::value_rules,
    rank16_u64,
    first_le_u64,
    rank_planes,
};

/// Bit weights 1, 2, 4, ... 128 for each half of a 16-byte mask.
const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

#[target_feature(enable = "neon")]
unsafe fn rank16_i32(group: &[u8; 64], needle: i32) -> (u32, u32) {
    let n = vdupq_n_s32(needle);
    let p = group.as_ptr();
    let mut lt = vdupq_n_s32(0);
    let mut le = vdupq_n_s32(0);
    for i in 0..4 {
        // SAFETY: `group` is 64 bytes, so bytes 16*i .. 16*i+16 are in bounds for i < 4.
        // vld1q_u8 has no alignment requirement; lanes are little-endian, as is this target.
        let g = vreinterpretq_s32_u8(unsafe { vld1q_u8(p.add(16 * i)) });
        // A true compare lane is all ones (-1 as i32); subtracting it adds 1.
        lt = vsubq_s32(lt, vreinterpretq_s32_u32(vcltq_s32(g, n)));
        le = vsubq_s32(le, vreinterpretq_s32_u32(vcleq_s32(g, n)));
    }
    (vaddvq_s32(lt) as u32, vaddvq_s32(le) as u32)
}

#[target_feature(enable = "neon")]
unsafe fn match16_u8(tags: &[u8; 16], tag: u8) -> u16 {
    // SAFETY: both arrays are exactly 16 bytes.
    let (t, w) = unsafe { (vld1q_u8(tags.as_ptr()), vld1q_u8(BIT_WEIGHTS.as_ptr())) };
    let bits = vandq_u8(vceqq_u8(t, vdupq_n_u8(tag)), w);
    let lo = vaddv_u8(vget_low_u8(bits)) as u16;
    let hi = vaddv_u8(vget_high_u8(bits)) as u16;
    lo | (hi << 8)
}

#[target_feature(enable = "neon")]
unsafe fn mismatch(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;
    while i + 16 <= n {
        // SAFETY: i + 16 <= n <= len of both slices.
        let (va, vb) = unsafe { (vld1q_u8(pa.add(i)), vld1q_u8(pb.add(i))) };
        let eq = vceqq_u8(va, vb);
        if vminvq_u8(eq) != 0xFF {
            // Narrow each byte mask to a nibble: 64 bits, 4 per byte, 0xF where equal.
            let nibbles = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(
                vreinterpretq_u16_u8(eq),
            )));
            return i + ((!nibbles).trailing_zeros() / 4) as usize;
        }
        i += 16;
    }
    i + crate::scalar::mismatch(&a[i..n], &b[i..n])
}

/// Below this many lanes, [`rank16_u64`] compares them one by one: a
/// shorter dependency chain than 16 lanes of vectors (no moves between
/// general and vector registers), which `MemFrags` leaves (16 to 32
/// fragments, so 0 to 16 in their second half) need. With 4, NEON is slower
/// than scalar on `mem_cover`.
const RANK_SCALAR_BELOW: usize = 8;

/// Unsigned `(lt, le)` over `heads[..n]`. AArch64 has unsigned 64-bit
/// compares, so no bias is needed. Three paths:
///
/// - A full node (16 lanes) takes the portable loop
///   ([`crate::scalar::rank16_u64`] with a constant count), which LLVM unrolls
///   into 2-lane compares and `add` trees, as fast as such code by hand.
/// - 8 to 15 lanes: the first 8 as four 2-lane compares per side, summed
///   as a tree with one `addv`, then the rest one by one. No lane past `n`
///   is read: it may lie in a cache line of its own.
/// - Below 8 lanes, a scalar loop ([`RANK_SCALAR_BELOW`]).
#[target_feature(enable = "neon")]
unsafe fn rank16_u64(heads: &[u64; 16], n: usize, needle: u64) -> (u32, u32) {
    if n >= 16 {
        return crate::scalar::rank16_u64(heads, 16, needle);
    }
    if n < RANK_SCALAR_BELOW {
        let (mut lt, mut le) = (0u32, 0u32);
        for &h in heads.iter().take(n) {
            lt += u32::from(h < needle);
            le += u32::from(h <= needle);
        }
        return (lt, le);
    }
    // 8 to 15 lanes: the first 8 as four 2-lane compares per side, the
    // rest one by one, so no lane past `n` is read.
    let nd = vdupq_n_u64(needle);
    let p = heads.as_ptr();
    // SAFETY: `heads` is 16 `u64`s, so lanes 2j and 2j + 1 are in bounds
    // for j < 4; vld1q_u64 needs only `u64` alignment, which the
    // reference gives.
    let h: [uint64x2_t; 4] = core::array::from_fn(|j| unsafe { vld1q_u64(p.add(2 * j)) });
    // A true lane is all ones (-1 as two's complement): the sums are the
    // counts negated.
    let sum = |v: [uint64x2_t; 4]| {
        let s = vaddq_u64(vaddq_u64(v[0], v[1]), vaddq_u64(v[2], v[3]));
        (vaddvq_u64(s) as u32).wrapping_neg()
    };
    let (mut lt, mut le) = (
        sum(core::array::from_fn(|j| vcltq_u64(h[j], nd))),
        sum(core::array::from_fn(|j| vcleq_u64(h[j], nd))),
    );
    for &x in heads.iter().take(n).skip(8) {
        lt += u32::from(x < needle);
        le += u32::from(x <= needle);
    }
    (lt, le)
}

/// How many of `seqs` are `> snapshot` (unsigned), four lanes per step in two
/// vectors, then a scalar tail of at most three.
#[target_feature(enable = "neon")]
unsafe fn first_le_u64(seqs: &[u64], snapshot: u64) -> usize {
    let s = vdupq_n_u64(snapshot);
    let p = seqs.as_ptr();
    let len = seqs.len();
    let mut acc0 = vdupq_n_u64(0);
    let mut acc1 = vdupq_n_u64(0);
    let mut i = 0;
    while i + 4 <= len {
        // SAFETY: i + 4 <= len, so lanes i .. i + 4 are in bounds; vld1q_u64
        // needs only `u64` alignment, which the slice gives.
        let (a, b) = unsafe { (vld1q_u64(p.add(i)), vld1q_u64(p.add(i + 2))) };
        acc0 = vsubq_u64(acc0, vcgtq_u64(a, s));
        acc1 = vsubq_u64(acc1, vcgtq_u64(b, s));
        i += 4;
    }
    let mut count = vaddvq_u64(vaddq_u64(acc0, acc1)) as usize;
    for &x in &seqs[i..] {
        count += usize::from(x > snapshot);
    }
    count
}

/// 16 keys at once, plane by plane, until none of them is equal so far. Lanes
/// behind the last key hold bytes of the next plane, or zeros; they start as
/// not equal, so they count nowhere.
#[target_feature(enable = "neon")]
unsafe fn rank_planes(planes: &[u8], n: usize, needle: &[u8]) -> (usize, usize) {
    const NO: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    // SAFETY: the array is 16 bytes.
    let no = unsafe { vld1q_u8(NO.as_ptr()) };
    let one = vdupq_n_u8(1);
    let (mut below, mut equal) = (0, 0);
    for i in (0..n).step_by(16) {
        let mut eq = vcltq_u8(no, vdupq_n_u8((n - i).min(16) as u8));
        let mut lt = vdupq_n_u8(0);
        for (b, &c) in needle.iter().enumerate() {
            let lanes: [u8; 16] = crate::scalar::lanes_at(planes, b * n + i);
            // SAFETY: the array is 16 bytes.
            let v = unsafe { vld1q_u8(lanes.as_ptr()) };
            let c = vdupq_n_u8(c);
            lt = vorrq_u8(lt, vandq_u8(eq, vcltq_u8(v, c)));
            eq = vandq_u8(eq, vceqq_u8(v, c));
            if vmaxvq_u8(eq) == 0 {
                break;
            }
        }
        below += usize::from(vaddvq_u8(vandq_u8(lt, one)));
        equal += usize::from(vaddvq_u8(vandq_u8(eq, one)));
    }
    (below, equal)
}
