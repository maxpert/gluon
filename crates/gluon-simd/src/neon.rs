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
    xxh3_4096: crate::page::neon::xxh3_4096,
    validate_groups: crate::page::neon::validate_groups,
    heads16: crate::page::neon::heads16,
    prefix_sum_u16: crate::page::neon::prefix_sum_u16,
    prefix_sum_u32: crate::page::neon::prefix_sum_u32,
    leaf_position_sum: crate::page::neon::leaf_position_sum,
    seq_column: crate::page::neon::seq_column,
    copy_slack: crate::page::neon::copy_slack,
    wanted_pages: crate::page::neon::wanted_pages,
    order_heads: crate::page::neon::order_heads,
    value_rules: crate::page::neon::value_rules,
    rank16_u64,
    first_le_u64,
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

/// Lane numbers 0 to 15, four per `u32` vector: the mask of the lanes
/// below `n` in [`rank16_u64`].
const LANE_IDX: [u32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Below this many lanes, [`rank16_u64`] compares them one by one: a
/// shorter dependency chain than 16 lanes of vectors (no moves between
/// general and vector registers), which `MemFrags` leaves (16 to 32
/// fragments, so 0 to 16 in their second half) need. Measured (§5 bench
/// round 3): 8 keeps NEON at or below scalar on `mem_cover`, 4 did not.
const RANK_SCALAR_BELOW: usize = 8;

/// Slice 049b: unsigned `(lt, le)` over `heads[..n]`. AArch64 has unsigned
/// 64-bit compares, so no bias is needed.
///
/// §5 bench ruling C2: all 16 lanes are compared at once (eight
/// independent 2-lane compares per side), each pair of 64-bit masks is
/// narrowed to four 32-bit lanes (`uzp1`), the four are summed as a tree,
/// and one `addv` per side reduces them: no chain of per-pair adds and no
/// branch per pair. A node of 8 to 15 real lanes ANDs the narrowed masks
/// with "lane < n" (the lanes past `n` are read, as the array is 16 long,
/// but never counted). Below 8 lanes, a scalar loop.
///
/// §5 bench round 3, ruling D2: a full node (16 lanes) takes the portable
/// loop ([`crate::scalar::rank16_u64`] with a constant count), which LLVM
/// unrolls into NEON compares of its own (checked by disassembly).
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
    let nd = vdupq_n_u64(needle);
    let p = heads.as_ptr();
    // SAFETY: `heads` is 16 `u64`s, so lanes 2j and 2j + 1 are in bounds
    // for j < 8; vld1q_u64 needs only `u64` alignment, which the
    // reference gives.
    let h: [uint64x2_t; 8] = core::array::from_fn(|j| unsafe { vld1q_u64(p.add(2 * j)) });
    // Masks narrowed to 32 bits: lanes 4j..4j+4 of each side, all ones
    // where true (lane order kept: `uzp1` takes the low halves of `a`'s
    // two lanes, then of `b`'s).
    let narrow = |a: uint64x2_t, b: uint64x2_t| {
        vuzp1q_u32(vreinterpretq_u32_u64(a), vreinterpretq_u32_u64(b))
    };
    let mut lt: [uint32x4_t; 4] =
        core::array::from_fn(|j| narrow(vcltq_u64(h[2 * j], nd), vcltq_u64(h[2 * j + 1], nd)));
    let mut le: [uint32x4_t; 4] =
        core::array::from_fn(|j| narrow(vcleq_u64(h[2 * j], nd), vcleq_u64(h[2 * j + 1], nd)));
    // 8 to 15 real lanes: count only those.
    let nv = vdupq_n_u32(n as u32);
    let ix = LANE_IDX.as_ptr();
    for j in 0..4 {
        // SAFETY: LANE_IDX is 16 `u32`s; lanes 4j..4j+4 for j < 4.
        let valid = vcltq_u32(unsafe { vld1q_u32(ix.add(4 * j)) }, nv);
        lt[j] = vandq_u32(lt[j], valid);
        le[j] = vandq_u32(le[j], valid);
    }
    // A true lane is all ones (-1 as two's complement): the sums are the
    // counts negated.
    let sum = |v: [uint32x4_t; 4]| {
        let s = vaddq_u32(vaddq_u32(v[0], v[1]), vaddq_u32(v[2], v[3]));
        vaddvq_u32(s).wrapping_neg()
    };
    (sum(lt), sum(le))
}

/// Slice 049b: how many of `seqs` are `> snapshot` (unsigned), four lanes
/// per step in two vectors, then a scalar tail of at most three.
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
