//! x86-64 primitives: SSE4.2 (x86-64-v2) and AVX2 (x86-64-v3).
//!
//! The SSE4.2 level uses SSSE3 `pshufb` and SSE4.1 `pblendw`. The AVX2 level is the same code, VEX-encoded
//! inside its entry points, where the copies of 32 bytes are done in one piece.

use core::arch::x86_64::*;

use super::{kernels_of, load, offsets12_by_two, store, Kernels, Simd};
use crate::Isa;

pub(crate) fn has_sse42() -> bool {
    is_x86_feature_detected!("sse4.2") && is_x86_feature_detected!("popcnt")
}

pub(crate) fn has_avx2() -> bool {
    has_sse42()
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("lzcnt")
}

#[derive(Clone, Copy)]
pub(crate) struct Sse42;
#[derive(Clone, Copy)]
pub(crate) struct Avx2;

mod sse42 {
    use super::Sse42;
    crate::simd::level_entries!(Sse42, "sse4.2,popcnt");
}
mod avx2 {
    use super::Avx2;
    crate::simd::level_entries!(Avx2, "avx2,bmi1,bmi2,lzcnt,popcnt");
}

pub(crate) static SSE42: Kernels = kernels_of!(Isa::Sse42, sse42);
pub(crate) static AVX2: Kernels = kernels_of!(Isa::Avx2, avx2);

impl Simd for Sse42 {
    type Block = __m128i;
    #[inline(always)]
    unsafe fn offsets12(end: *const u8, first: *const u8, n: usize, out: *mut u16) {
        let (mut end, mut out, mut left) = (end, out, n);
        // SAFETY: each step reads 16 bytes, if they are behind `first`, and writes 8 values, of which
        // at least one was asked for. The shuffle and the blend are part of SSE4.2 and of AVX2.
        unsafe {
            // The two bytes that hold each offset, the last offset first.
            let bytes = _mm_setr_epi8(4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 11, 12, 13, 14, 14, 15);
            let mask = _mm_set1_epi16(0xFFF);
            while left > 0 && end.offset_from(first) >= 16 {
                let v = _mm_shuffle_epi8(_mm_loadu_si128(end.sub(16).cast()), bytes);
                let v = _mm_blend_epi16::<0xAA>(_mm_and_si128(v, mask), _mm_srli_epi16::<4>(v));
                out = out.sub(8);
                _mm_storeu_si128(out.cast(), v);
                end = end.sub(12);
                left = left.saturating_sub(8);
            }
            offsets12_by_two(end, first, left, out);
        }
    }
}

impl Simd for Avx2 {
    type Block = __m128i;
    #[inline(always)]
    unsafe fn copy32(d: *mut u8, s: *const u8) {
        // SAFETY: caller guarantees 32 readable bytes at s, 32 writable at d; one load then one store.
        unsafe { store(d, load::<__m256i>(s)) }
    }
    #[inline(always)]
    unsafe fn offsets12(end: *const u8, first: *const u8, n: usize, out: *mut u16) {
        // SAFETY: forwarded caller contract.
        unsafe { <Sse42 as Simd>::offsets12(end, first, n, out) }
    }
}
