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
    // Slice 049b red-commit stubs: the scalar kernels until the NEON ones land.
    rank16_u64: crate::scalar::rank16_u64_unsafe,
    first_le_u64: crate::scalar::first_le_u64_unsafe,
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
