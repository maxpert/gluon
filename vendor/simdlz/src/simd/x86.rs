//! x86-64 primitives: SSE4.2 (x86-64-v2) and AVX2 (x86-64-v3).
//!
//! The SSE4.2 level uses SSE2 compares and moves, SSE2 `sad` and `packus`, and SSSE3 `pshufb`.
//! AVX2 widens the match compare (32 B), the 32 B copy, the offset narrowing and the RLE
//! prefilter; the rest is the SSE4.2 code (VEX-encoded inside the AVX2 entry points).

use core::arch::x86_64::*;

use super::{kernels_of, Kernels, Simd, MASKS32, STRIDE32};
use crate::dec::Spl;
use crate::{Error, Isa};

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
    const CMP_W: usize = 16;
    // DEC_OFF_LOADS: one load per sequence instead of the batch's offsets word. The word cost
    // a register across the batch: in MODE_UNINIT it was spilled (stored and reloaded every
    // batch, reloaded in the escape paths), and extracting offsets 1..3 took 2-3 instructions
    // each against one load. Measured on Ivy Bridge (`simdlz-gate counters`, crate / baseline,
    // worst-cell cycles, median of 3 runs): P1-into-hot 1.019 -> 0.993, P2-ref 1.031 -> 0.995,
    // P3-append-hot 1.028 -> 0.993, P4-into-hot 1.029 -> 0.992; instructions per block
    // -3.5% (MODE_PAD) and -3.7% (MODE_UNINIT, callgrind). Also loading each token byte on its
    // own cut instructions 5% more but not cycles (worst cells 1.00-1.01): not taken.
    const DEC_OFF_LOADS: bool = true;
    // DEC_TOKEN_END_SAFE / _FAST: none. Measured on Ivy Bridge (crate / baseline cycles): in
    // MODE_UNINIT the token end cost 3% (P3-append-hot geomean 1.02 -> 1.05); in MODE_PAD's FAST
    // loop 1-3% on the 64 KiB dictionary cells; in MODE_PAD's SAFE loop alone it moved single
    // cells by +-2% between builds with no net gain (P1-into-hot / P2-ref geomean 0.99 / 0.99
    // either way). AVX2 takes the SSE4.2 choice (no AVX2 machine measured).
    #[inline(always)]
    unsafe fn mismatch_w(a: *const u8, b: *const u8) -> usize {
        // SAFETY: the caller guarantees 16 readable bytes at a and b; loadu has no alignment
        // requirement; SSE2 is baseline on x86-64.
        let eq = unsafe {
            _mm_movemask_epi8(_mm_cmpeq_epi8(
                _mm_loadu_si128(a.cast()),
                _mm_loadu_si128(b.cast()),
            ))
        } as u32;
        if eq == 0xFFFF {
            16
        } else {
            (!eq).trailing_zeros() as usize
        }
    }
    #[inline(always)]
    unsafe fn copy16(d: *mut u8, s: *const u8) {
        // SAFETY: caller guarantees 16 readable bytes at s, 16 writable at d.
        unsafe { _mm_storeu_si128(d.cast(), _mm_loadu_si128(s.cast())) }
    }
    #[inline(always)]
    unsafe fn copy32(d: *mut u8, s: *const u8) {
        // SAFETY: caller guarantees 32 readable at s, 32 writable at d; both loads first.
        unsafe {
            let a = _mm_loadu_si128(s.cast());
            let b = _mm_loadu_si128(s.add(16).cast());
            _mm_storeu_si128(d.cast(), a);
            _mm_storeu_si128(d.add(16).cast(), b);
        }
    }
    #[inline(always)]
    unsafe fn fill16(d: *mut u8, v: u8) {
        // SAFETY: caller guarantees 16 writable bytes at d.
        unsafe { _mm_storeu_si128(d.cast(), _mm_set1_epi8(v as i8)) }
    }
    #[inline(always)]
    unsafe fn narrow_u16(dst: *mut u8, s: *const u16, n: usize) {
        let mut i = 0;
        // SAFETY: caller guarantees n elements at s and n bytes at dst. Masking to the low
        // byte first makes packus (saturating) equal to truncation.
        unsafe {
            let lo = _mm_set1_epi16(0x00FF);
            while i + 16 <= n {
                let a = _mm_and_si128(_mm_loadu_si128(s.add(i).cast()), lo);
                let b = _mm_and_si128(_mm_loadu_si128(s.add(i + 8).cast()), lo);
                _mm_storeu_si128(dst.add(i).cast(), _mm_packus_epi16(a, b));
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
            let z = _mm_setzero_si128();
            let mut acc = z;
            let mut chunks = 0;
            let hsum = |acc: __m128i| -> usize {
                let s = _mm_sad_epu8(acc, z);
                (_mm_cvtsi128_si64(s) + _mm_cvtsi128_si64(_mm_unpackhi_epi64(s, s))) as usize
            };
            while i + 19 <= n {
                let a = _mm_loadu_si128(p.add(i).cast());
                let b = _mm_loadu_si128(p.add(i + 1).cast());
                let c = _mm_loadu_si128(p.add(i + 2).cast());
                let d = _mm_loadu_si128(p.add(i + 3).cast());
                let e = _mm_and_si128(
                    _mm_and_si128(_mm_cmpeq_epi8(a, b), _mm_cmpeq_epi8(b, c)),
                    _mm_cmpeq_epi8(c, d),
                );
                acc = _mm_sub_epi8(acc, e); // +1 per hit lane
                i += 16;
                chunks += 1;
                if chunks == 255 {
                    q += hsum(acc);
                    acc = z;
                    chunks = 0;
                }
            }
            q += hsum(acc);
        }
        (q, i)
    }
    #[inline(always)]
    unsafe fn overlap_short(dst: *mut u8, off: usize, ml: usize) {
        // SAFETY: caller guarantees 32 readable bytes at dst - off and the stores writable.
        unsafe {
            let (lo, hi) = pattern32_sse(dst, off);
            _mm_storeu_si128(dst.cast(), lo);
            if ml > 16 {
                _mm_storeu_si128(dst.add(16).cast(), hi);
            }
        }
    }
    #[inline(always)]
    unsafe fn overlap_run32(dst: *mut u8, off: usize, ml: usize) {
        // SAFETY: as overlap_short; stores end below dst + roundup(ml, st) + 32.
        unsafe {
            let st = *STRIDE32.as_ptr().add(off) as usize;
            let (lo, hi) = pattern32_sse(dst, off);
            let mut c = 0;
            loop {
                _mm_storeu_si128(dst.add(c).cast(), lo);
                _mm_storeu_si128(dst.add(c + 16).cast(), hi);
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
        // SAFETY: forwarded; only reached from Sse42 entry points, which run only when
        // has_sse42() (Kernels::for_isa).
        unsafe { sse42::spl::<DICT, OFF8, MODE>(s, dst, cap, dn) }
    }
}

impl Simd for Avx2 {
    const CMP_W: usize = 32;
    // The SSE4.2 choice (no AVX2 machine measured).
    const DEC_OFF_LOADS: bool = true;
    #[inline(always)]
    unsafe fn mismatch_w(a: *const u8, b: *const u8) -> usize {
        // SAFETY: the caller guarantees 32 readable bytes at a and b; only compiled into the
        // AVX2 entry points.
        let eq = unsafe {
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                _mm256_loadu_si256(a.cast()),
                _mm256_loadu_si256(b.cast()),
            ))
        } as u32;
        if eq == u32::MAX {
            32
        } else {
            (!eq).trailing_zeros() as usize
        }
    }
    #[inline(always)]
    unsafe fn copy16(d: *mut u8, s: *const u8) {
        // SAFETY: as Sse42.
        unsafe { <Sse42 as Simd>::copy16(d, s) }
    }
    #[inline(always)]
    unsafe fn copy32(d: *mut u8, s: *const u8) {
        // SAFETY: caller guarantees 32 readable at s, 32 writable at d; one load then one store.
        unsafe { _mm256_storeu_si256(d.cast(), _mm256_loadu_si256(s.cast())) }
    }
    #[inline(always)]
    unsafe fn fill16(d: *mut u8, v: u8) {
        // SAFETY: as Sse42.
        unsafe { <Sse42 as Simd>::fill16(d, v) }
    }
    #[inline(always)]
    unsafe fn narrow_u16(dst: *mut u8, s: *const u16, n: usize) {
        let mut i = 0;
        // SAFETY: caller guarantees n elements at s and n bytes at dst. packus works per
        // 128-bit lane, giving a0-7 b0-7 a8-15 b8-15; the permute restores order.
        unsafe {
            let lo = _mm256_set1_epi16(0x00FF);
            while i + 32 <= n {
                let a = _mm256_and_si256(_mm256_loadu_si256(s.add(i).cast()), lo);
                let b = _mm256_and_si256(_mm256_loadu_si256(s.add(i + 16).cast()), lo);
                let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(a, b));
                _mm256_storeu_si256(dst.add(i).cast(), p);
                i += 32;
            }
            <Sse42 as Simd>::narrow_u16(dst.add(i), s.add(i), n - i);
        }
    }
    #[inline(always)]
    unsafe fn run4_count(p: *const u8, n: usize) -> (usize, usize) {
        let mut q = 0usize;
        let mut i = 0usize;
        // SAFETY: each iteration reads p[i .. i + 35] with i + 35 <= n.
        unsafe {
            let z = _mm256_setzero_si256();
            let mut acc = z;
            let mut chunks = 0;
            let hsum = |acc: __m256i| -> usize {
                let s = _mm256_sad_epu8(acc, z);
                let t = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
                (_mm_cvtsi128_si64(t) + _mm_cvtsi128_si64(_mm_unpackhi_epi64(t, t))) as usize
            };
            while i + 35 <= n {
                let a = _mm256_loadu_si256(p.add(i).cast());
                let b = _mm256_loadu_si256(p.add(i + 1).cast());
                let c = _mm256_loadu_si256(p.add(i + 2).cast());
                let d = _mm256_loadu_si256(p.add(i + 3).cast());
                let e = _mm256_and_si256(
                    _mm256_and_si256(_mm256_cmpeq_epi8(a, b), _mm256_cmpeq_epi8(b, c)),
                    _mm256_cmpeq_epi8(c, d),
                );
                acc = _mm256_sub_epi8(acc, e);
                i += 32;
                chunks += 1;
                if chunks == 255 {
                    q += hsum(acc);
                    acc = z;
                    chunks = 0;
                }
            }
            q += hsum(acc);
            let (q2, i2) = <Sse42 as Simd>::run4_count(p.add(i), n - i);
            (q + q2, i + i2)
        }
    }
    #[inline(always)]
    unsafe fn overlap_short(dst: *mut u8, off: usize, ml: usize) {
        // SAFETY: as Sse42 (VEX-encoded inside the AVX2 entry points).
        unsafe { <Sse42 as Simd>::overlap_short(dst, off, ml) }
    }
    #[inline(always)]
    unsafe fn overlap_run32(dst: *mut u8, off: usize, ml: usize) {
        // SAFETY: caller guarantees 32 readable bytes at dst - off and dst .. dst + roundup(ml, st)
        // + 32 writable. The two 16-byte halves are joined into one 32-byte store.
        unsafe {
            let st = *STRIDE32.as_ptr().add(off) as usize;
            let (lo, hi) = pattern32_sse(dst, off);
            let p = _mm256_set_m128i(hi, lo);
            let mut c = 0;
            loop {
                _mm256_storeu_si256(dst.add(c).cast(), p);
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
        // SAFETY: forwarded; only reached from AVX2 entry points (has_avx2()).
        unsafe { avx2::spl::<DICT, OFF8, MODE>(s, dst, cap, dn) }
    }
}

/// The 32-byte overlap pattern `p[i] = *(dst - off + i % off)` (off 2..=31) as two halves.
/// Low half: `pshufb` of the first 16 source bytes (indices < 16). High half: indices up to 30,
/// so two `pshufb`s: on the first 16 bytes with `idx +sat 0x70` (indices >= 16 get bit 7 set and
/// read as zero) and on the next 16 with `idx - 16` (indices < 16 wrap to >= 0xF0, zero), OR-ed.
#[inline(always)]
unsafe fn pattern32_sse(dst: *mut u8, off: usize) -> (__m128i, __m128i) {
    // SAFETY: the caller guarantees 32 readable bytes at dst - off; MASKS32 rows are 32-byte
    // aligned (repr(align(32))) so the aligned loads are valid. pshufb is SSSE3, available in
    // every entry point that monomorphises Sse42 or Avx2.
    unsafe {
        let s = dst.sub(off);
        let s0 = _mm_loadu_si128(s.cast());
        let s1 = _mm_loadu_si128(s.add(16).cast());
        let m = MASKS32.0.as_ptr().add(off) as *const u8;
        let m0 = _mm_load_si128(m.cast());
        let m1 = _mm_load_si128(m.add(16).cast());
        let lo = _mm_shuffle_epi8(s0, m0);
        let a = _mm_shuffle_epi8(s0, _mm_adds_epu8(m1, _mm_set1_epi8(0x70)));
        let b = _mm_shuffle_epi8(s1, _mm_sub_epi8(m1, _mm_set1_epi8(16)));
        (lo, _mm_or_si128(a, b))
    }
}
