//! AArch64 NEON primitives.

use core::arch::aarch64::*;

use super::{kernels_of, Kernels, Simd, MASKS32, STRIDE32};
use crate::dec::Spl;
use crate::{Error, Isa};

#[derive(Clone, Copy)]
pub(crate) struct Neon;

// NEON is baseline on AArch64: no target_feature attribute needed.
mod e {
    use super::Neon;
    crate::simd::level_entries!(Neon);
}

pub(crate) static KERNELS: Kernels = kernels_of!(Isa::Neon, e);

impl Simd for Neon {
    const CMP_W: usize = 16;
    #[inline(always)]
    unsafe fn mismatch_w(a: *const u8, b: *const u8) -> usize {
        // SAFETY: the caller guarantees 16 readable bytes at a and b.
        let eq = unsafe { vceqq_u8(vld1q_u8(a), vld1q_u8(b)) };
        // 4 bits per byte lane: all ones where equal
        let m = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(
            eq,
        ))));
        if m == u64::MAX {
            16
        } else {
            ((!m).trailing_zeros() >> 2) as usize
        }
    }
    #[inline(always)]
    unsafe fn copy16(d: *mut u8, s: *const u8) {
        // SAFETY: caller guarantees 16 readable bytes at s, 16 writable at d.
        unsafe { vst1q_u8(d, vld1q_u8(s)) }
    }
    #[inline(always)]
    unsafe fn copy32(d: *mut u8, s: *const u8) {
        // SAFETY: caller guarantees 32 readable bytes at s, 32 writable at d; both loads first.
        unsafe {
            let a = vld1q_u8(s);
            let b = vld1q_u8(s.add(16));
            vst1q_u8(d, a);
            vst1q_u8(d.add(16), b);
        }
    }
    #[inline(always)]
    unsafe fn fill16(d: *mut u8, v: u8) {
        // SAFETY: caller guarantees 16 writable bytes at d.
        unsafe { vst1q_u8(d, vdupq_n_u8(v)) }
    }
    #[inline(always)]
    unsafe fn narrow_u16(dst: *mut u8, s: *const u16, n: usize) {
        let mut i = 0;
        // SAFETY: caller guarantees n elements at s and n bytes at dst.
        unsafe {
            while i + 16 <= n {
                let a = vld1q_u16(s.add(i));
                let b = vld1q_u16(s.add(i + 8));
                vst1q_u8(dst.add(i), vcombine_u8(vmovn_u16(a), vmovn_u16(b)));
                i += 16;
            }
            while i < n {
                *dst.add(i) = *s.add(i) as u8;
                i += 1;
            }
        }
    }
    #[inline(always)]
    unsafe fn run4_count(p: *const u8, n: usize) -> (usize, usize) {
        let mut q = 0usize;
        let mut i = 0usize;
        // SAFETY: each iteration reads p[i .. i + 19] with i + 19 <= n.
        unsafe {
            let mut acc = vdupq_n_u8(0);
            let mut chunks = 0;
            while i + 19 <= n {
                let a = vld1q_u8(p.add(i));
                let b = vld1q_u8(p.add(i + 1));
                let c = vld1q_u8(p.add(i + 2));
                let d = vld1q_u8(p.add(i + 3));
                let e = vandq_u8(vandq_u8(vceqq_u8(a, b), vceqq_u8(b, c)), vceqq_u8(c, d));
                acc = vsubq_u8(acc, e); // +1 per hit lane
                i += 16;
                chunks += 1;
                if chunks == 255 {
                    q += vaddlvq_u8(acc) as usize;
                    acc = vdupq_n_u8(0);
                    chunks = 0;
                }
            }
            q += vaddlvq_u8(acc) as usize;
        }
        (q, i)
    }
    #[inline(always)]
    unsafe fn overlap_short(dst: *mut u8, off: usize, ml: usize) {
        // SAFETY: caller guarantees dst - off .. dst - off + 32 readable (16 when ml <= 16) and
        // the stores writable; MASKS32 rows are 32 bytes with values < off <= 31, so tbl1 (first
        // 16 lanes, values < 16) and tbl2 (32-byte table) never zero a lane.
        unsafe {
            let s = dst.sub(off);
            let m = MASKS32.0.as_ptr().add(off) as *const u8;
            let s0 = vld1q_u8(s);
            vst1q_u8(dst, vqtbl1q_u8(s0, vld1q_u8(m)));
            if ml > 16 {
                let t = uint8x16x2_t(s0, vld1q_u8(s.add(16)));
                vst1q_u8(dst.add(16), vqtbl2q_u8(t, vld1q_u8(m.add(16))));
            }
        }
    }
    #[inline(always)]
    unsafe fn overlap_run32(dst: *mut u8, off: usize, ml: usize) {
        // SAFETY: as overlap_short; stores end below dst + roundup(ml, st) + 32.
        unsafe {
            let st = *STRIDE32.as_ptr().add(off) as usize;
            let s = dst.sub(off);
            let m = MASKS32.0.as_ptr().add(off) as *const u8;
            let t = uint8x16x2_t(vld1q_u8(s), vld1q_u8(s.add(16)));
            let lo = vqtbl2q_u8(t, vld1q_u8(m));
            let hi = vqtbl2q_u8(t, vld1q_u8(m.add(16)));
            let mut c = 0;
            loop {
                vst1q_u8(dst.add(c), lo);
                vst1q_u8(dst.add(c + 16), hi);
                c += st;
                if c >= ml {
                    break;
                }
            }
        }
    }
    #[inline(always)]
    unsafe fn spl<const DICT: bool, const OFF8: bool, const MODE: u8>(
        s: &Spl<'_>,
        dst: *mut u8,
        cap: usize,
        dn: usize,
    ) -> Result<*const u8, Error> {
        // SAFETY: forwarded caller contract.
        unsafe { e::spl::<DICT, OFF8, MODE>(s, dst, cap, dn) }
    }
}
