//! x86-64 kernels: SSE4.2 (x86-64-v2), AVX2 (x86-64-v3) and AVX-512.

use core::arch::x86_64::*;

use crate::{Kernels, SimdLevel};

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

pub(crate) fn has_avx512() -> bool {
    has_avx2()
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vbmi")
        && is_x86_feature_detected!("avx512vbmi2")
}

pub(crate) static SSE42: Kernels = Kernels {
    level: SimdLevel::Sse42,
    rank16_i32: sse42::rank16_i32,
    match16_u8: sse42::match16_u8,
    mismatch: sse42::mismatch,
    xxh3_4088: crate::page::x86::sse42::xxh3_4088,
    xxh3_4096: crate::page::x86::sse42::xxh3_4096,
    validate_groups: crate::page::x86::sse42::validate_groups,
    heads16: crate::page::x86::sse42::heads16,
    prefix_sum_u16: crate::page::x86::sse42::prefix_sum_u16,
    prefix_sum_u32: crate::page::x86::sse42::prefix_sum_u32,
    leaf_position_sum: crate::page::x86::sse42::leaf_position_sum,
    seq_column: crate::page::x86::sse42::seq_column,
    copy_slack: crate::page::x86::sse42::copy_slack,
    wanted_pages: crate::page::x86::sse42::wanted_pages,
    order_heads: crate::page::x86::sse42::order_heads,
    value_rules: crate::page::x86::sse42::value_rules,
    // Slice 049b red-commit stubs: the scalar kernels until the x86 ones land.
    rank16_u64: crate::scalar::rank16_u64_unsafe,
    first_le_u64: crate::scalar::first_le_u64_unsafe,
};

pub(crate) static AVX2: Kernels = Kernels {
    level: SimdLevel::Avx2,
    rank16_i32: avx2::rank16_i32,
    match16_u8: avx2::match16_u8,
    mismatch: avx2::mismatch,
    xxh3_4088: crate::page::x86::avx2::xxh3_4088,
    xxh3_4096: crate::page::x86::avx2::xxh3_4096,
    validate_groups: crate::page::x86::avx2::validate_groups,
    heads16: crate::page::x86::avx2::heads16,
    prefix_sum_u16: crate::page::x86::avx2::prefix_sum_u16,
    prefix_sum_u32: crate::page::x86::avx2::prefix_sum_u32,
    leaf_position_sum: crate::page::x86::avx2::leaf_position_sum,
    seq_column: crate::page::x86::avx2::seq_column,
    copy_slack: crate::page::x86::avx2::copy_slack,
    wanted_pages: crate::page::x86::avx2::wanted_pages,
    order_heads: crate::page::x86::avx2::order_heads,
    value_rules: crate::page::x86::avx2::value_rules,
    // Slice 049b red-commit stubs: the scalar kernels until the x86 ones land.
    rank16_u64: crate::scalar::rank16_u64_unsafe,
    first_le_u64: crate::scalar::first_le_u64_unsafe,
};

pub(crate) static AVX512: Kernels = Kernels {
    level: SimdLevel::Avx512,
    rank16_i32: avx512::rank16_i32,
    match16_u8: avx512::match16_u8,
    mismatch: avx512::mismatch,
    // GB2 page kernels: the AVX2 ones (slice 035).
    xxh3_4088: crate::page::x86::avx2::xxh3_4088,
    xxh3_4096: crate::page::x86::avx2::xxh3_4096,
    validate_groups: crate::page::x86::avx2::validate_groups,
    heads16: crate::page::x86::avx2::heads16,
    prefix_sum_u16: crate::page::x86::avx2::prefix_sum_u16,
    prefix_sum_u32: crate::page::x86::avx2::prefix_sum_u32,
    leaf_position_sum: crate::page::x86::avx2::leaf_position_sum,
    seq_column: crate::page::x86::avx2::seq_column,
    copy_slack: crate::page::x86::avx2::copy_slack,
    wanted_pages: crate::page::x86::avx2::wanted_pages,
    order_heads: crate::page::x86::avx2::order_heads,
    value_rules: crate::page::x86::avx2::value_rules,
    // Slice 049b red-commit stubs: the scalar kernels until the x86 ones land.
    rank16_u64: crate::scalar::rank16_u64_unsafe,
    first_le_u64: crate::scalar::first_le_u64_unsafe,
};

mod sse42 {
    use super::*;

    #[target_feature(enable = "sse4.2,popcnt")]
    pub(super) unsafe fn rank16_i32(group: &[u8; 64], needle: i32) -> (u32, u32) {
        let n = _mm_set1_epi32(needle);
        let p = group.as_ptr().cast::<__m128i>();
        let (mut lt, mut gt) = (0u32, 0u32);
        for i in 0..4 {
            // SAFETY: `group` is 64 bytes, so four unaligned 16-byte loads are in bounds.
            let g = unsafe { _mm_loadu_si128(p.add(i)) };
            lt += (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmplt_epi32(g, n))) as u32).count_ones();
            gt += (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(g, n))) as u32).count_ones();
        }
        (lt, 16 - gt)
    }

    #[target_feature(enable = "sse4.2,popcnt")]
    pub(super) unsafe fn match16_u8(tags: &[u8; 16], tag: u8) -> u16 {
        // SAFETY: `tags` is exactly 16 bytes.
        let t = unsafe { _mm_loadu_si128(tags.as_ptr().cast()) };
        _mm_movemask_epi8(_mm_cmpeq_epi8(t, _mm_set1_epi8(tag as i8))) as u16
    }

    #[target_feature(enable = "sse4.2,popcnt")]
    pub(super) unsafe fn mismatch(a: &[u8], b: &[u8]) -> usize {
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut i = 0;
        while i + 16 <= n {
            // SAFETY: i + 16 <= n <= len of both slices.
            let (va, vb) = unsafe {
                (
                    _mm_loadu_si128(pa.add(i).cast()),
                    _mm_loadu_si128(pb.add(i).cast()),
                )
            };
            let eq = _mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) as u32;
            if eq != 0xFFFF {
                return i + (!eq).trailing_zeros() as usize;
            }
            i += 16;
        }
        i + crate::scalar::mismatch(&a[i..n], &b[i..n])
    }
}

mod avx2 {
    use super::*;

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(super) unsafe fn rank16_i32(group: &[u8; 64], needle: i32) -> (u32, u32) {
        let n = _mm256_set1_epi32(needle);
        let p = group.as_ptr().cast::<__m256i>();
        // SAFETY: `group` is 64 bytes, so two unaligned 32-byte loads are in bounds.
        let (g0, g1) = unsafe { (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1))) };
        let mask = |v: __m256i| _mm256_movemask_ps(_mm256_castsi256_ps(v)) as u32;
        let lt = mask(_mm256_cmpgt_epi32(n, g0)).count_ones()
            + mask(_mm256_cmpgt_epi32(n, g1)).count_ones();
        let gt = mask(_mm256_cmpgt_epi32(g0, n)).count_ones()
            + mask(_mm256_cmpgt_epi32(g1, n)).count_ones();
        (lt, 16 - gt)
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(super) unsafe fn match16_u8(tags: &[u8; 16], tag: u8) -> u16 {
        // SAFETY: `tags` is exactly 16 bytes.
        let t = unsafe { _mm_loadu_si128(tags.as_ptr().cast()) };
        _mm_movemask_epi8(_mm_cmpeq_epi8(t, _mm_set1_epi8(tag as i8))) as u16
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(super) unsafe fn mismatch(a: &[u8], b: &[u8]) -> usize {
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut i = 0;
        while i + 32 <= n {
            // SAFETY: i + 32 <= n <= len of both slices.
            let (va, vb) = unsafe {
                (
                    _mm256_loadu_si256(pa.add(i).cast()),
                    _mm256_loadu_si256(pb.add(i).cast()),
                )
            };
            let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) as u32;
            if eq != u32::MAX {
                return i + (!eq).trailing_zeros() as usize;
            }
            i += 32;
        }
        i + crate::scalar::mismatch(&a[i..n], &b[i..n])
    }
}

mod avx512 {
    use super::*;

    #[target_feature(
        enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,avx2,bmi1,bmi2,lzcnt,popcnt"
    )]
    pub(super) unsafe fn rank16_i32(group: &[u8; 64], needle: i32) -> (u32, u32) {
        // SAFETY: `group` is exactly 64 bytes, one 512-bit vector.
        let g = unsafe { _mm512_loadu_si512(group.as_ptr().cast()) };
        let n = _mm512_set1_epi32(needle);
        (
            _mm512_cmplt_epi32_mask(g, n).count_ones(),
            _mm512_cmple_epi32_mask(g, n).count_ones(),
        )
    }

    #[target_feature(
        enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,avx2,bmi1,bmi2,lzcnt,popcnt"
    )]
    pub(super) unsafe fn match16_u8(tags: &[u8; 16], tag: u8) -> u16 {
        // SAFETY: `tags` is exactly 16 bytes.
        let t = unsafe { _mm_loadu_si128(tags.as_ptr().cast()) };
        _mm_cmpeq_epi8_mask(t, _mm_set1_epi8(tag as i8))
    }

    #[target_feature(
        enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,avx2,bmi1,bmi2,lzcnt,popcnt"
    )]
    pub(super) unsafe fn mismatch(a: &[u8], b: &[u8]) -> usize {
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut i = 0;
        while i + 64 <= n {
            // SAFETY: i + 64 <= n <= len of both slices.
            let (va, vb) = unsafe {
                (
                    _mm512_loadu_si512(pa.add(i).cast()),
                    _mm512_loadu_si512(pb.add(i).cast()),
                )
            };
            let ne = _mm512_cmpneq_epi8_mask(va, vb);
            if ne != 0 {
                return i + ne.trailing_zeros() as usize;
            }
            i += 64;
        }
        // SAFETY: AVX2 is part of this level; the AVX2 kernel handles the tail.
        i + unsafe { super::avx2::mismatch(&a[i..n], &b[i..n]) }
    }
}
