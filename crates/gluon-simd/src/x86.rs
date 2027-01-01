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
    validate_groups: crate::page::x86::sse42::validate_groups,
    heads16: crate::page::x86::sse42::heads16,
    prefix_sum_u16: crate::page::x86::sse42::prefix_sum_u16,
    seq_column: crate::page::x86::sse42::seq_column,
    copy_slack: crate::page::x86::sse42::copy_slack,
    order_heads: crate::page::x86::sse42::order_heads,
    value_rules: crate::page::x86::sse42::value_rules,
    rank16_u64: sse42::rank16_u64,
    first_le_u64: sse42::first_le_u64,
    rank_planes: sse42::rank_planes,
};

pub(crate) static AVX2: Kernels = Kernels {
    level: SimdLevel::Avx2,
    rank16_i32: avx2::rank16_i32,
    match16_u8: avx2::match16_u8,
    mismatch: avx2::mismatch,
    xxh3_4088: crate::page::x86::avx2::xxh3_4088,
    validate_groups: crate::page::x86::avx2::validate_groups,
    heads16: crate::page::x86::avx2::heads16,
    prefix_sum_u16: crate::page::x86::avx2::prefix_sum_u16,
    seq_column: crate::page::x86::avx2::seq_column,
    copy_slack: crate::page::x86::avx2::copy_slack,
    order_heads: crate::page::x86::avx2::order_heads,
    value_rules: crate::page::x86::avx2::value_rules,
    rank16_u64: avx2::rank16_u64,
    first_le_u64: avx2::first_le_u64,
    rank_planes: avx2::rank_planes,
};

pub(crate) static AVX512: Kernels = Kernels {
    level: SimdLevel::Avx512,
    rank16_i32: avx512::rank16_i32,
    match16_u8: avx512::match16_u8,
    mismatch: avx512::mismatch,
    // GB2 page kernels: the AVX2 ones.
    xxh3_4088: crate::page::x86::avx2::xxh3_4088,
    validate_groups: crate::page::x86::avx2::validate_groups,
    heads16: crate::page::x86::avx2::heads16,
    prefix_sum_u16: crate::page::x86::avx2::prefix_sum_u16,
    seq_column: crate::page::x86::avx2::seq_column,
    copy_slack: crate::page::x86::avx2::copy_slack,
    order_heads: crate::page::x86::avx2::order_heads,
    value_rules: crate::page::x86::avx2::value_rules,
    rank16_u64: avx512::rank16_u64,
    first_le_u64: avx512::first_le_u64,
    // Half of a frame's keys fill one vector of 32 bytes.
    rank_planes: avx2::rank_planes,
};

/// Flips the top bit of each `u64` lane: `pcmpgtq` compares signed, and
/// `x ^ (1 << 63)` maps unsigned order onto signed order.
const BIAS: i64 = i64::MIN;

/// The low `n` bits set, for `n <= 16`.
#[inline(always)]
fn low_bits(n: usize) -> u32 {
    (1u32 << n.min(16)) - 1
}

mod sse42 {
    use super::*;

    /// Unsigned `(lt, le)` over `heads[..n]`. `pcmpgtq` is signed, so both
    /// sides are biased by the top bit; the 2-bit masks of the vectors make
    /// one 16-bit mask, cut to the low `n` lanes. Only the `ceil(n / 2)`
    /// vectors that hold a lane below `n` are loaded.
    #[target_feature(enable = "sse4.2,popcnt")]
    pub(super) unsafe fn rank16_u64(heads: &[u64; 16], n: usize, needle: u64) -> (u32, u32) {
        let bias = _mm_set1_epi64x(BIAS);
        let nd = _mm_xor_si128(_mm_set1_epi64x(needle as i64), bias);
        let p = heads.as_ptr().cast::<__m128i>();
        let (mut lt, mut gt) = (0u32, 0u32);
        for i in 0..n.min(16).div_ceil(2) {
            // SAFETY: `heads` is 128 bytes, so eight unaligned 16-byte loads are in bounds.
            let h = _mm_xor_si128(unsafe { _mm_loadu_si128(p.add(i)) }, bias);
            let m = |v: __m128i| _mm_movemask_pd(_mm_castsi128_pd(v)) as u32;
            lt |= m(_mm_cmpgt_epi64(nd, h)) << (2 * i);
            gt |= m(_mm_cmpgt_epi64(h, nd)) << (2 * i);
        }
        let valid = low_bits(n);
        let n = valid.count_ones();
        ((lt & valid).count_ones(), n - (gt & valid).count_ones())
    }

    /// How many of `seqs` are `> snapshot` (unsigned, biased as in
    /// `rank16_u64`), two lanes per step, then a scalar tail of at most one.
    #[target_feature(enable = "sse4.2,popcnt")]
    pub(super) unsafe fn first_le_u64(seqs: &[u64], snapshot: u64) -> usize {
        let bias = _mm_set1_epi64x(BIAS);
        let s = _mm_xor_si128(_mm_set1_epi64x(snapshot as i64), bias);
        let p = seqs.as_ptr();
        let len = seqs.len();
        let mut count = 0usize;
        let mut i = 0;
        while i + 2 <= len {
            // SAFETY: i + 2 <= len, so lanes i .. i + 2 are in bounds; the load is unaligned.
            let v = _mm_xor_si128(unsafe { _mm_loadu_si128(p.add(i).cast()) }, bias);
            count += (_mm_movemask_pd(_mm_castsi128_pd(_mm_cmpgt_epi64(v, s))) as u32).count_ones()
                as usize;
            i += 2;
        }
        for &x in &seqs[i..] {
            count += usize::from(x > snapshot);
        }
        count
    }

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

    /// 16 keys at once, plane by plane, until none of them is equal so far.
    /// A byte is below `c` if the smaller of both is not `c`. Lanes behind the
    /// last key start as not equal, so they count nowhere.
    #[target_feature(enable = "sse4.2,popcnt")]
    pub(super) unsafe fn rank_planes(planes: &[u8], n: usize, needle: &[u8]) -> (usize, usize) {
        let (mut below, mut equal) = (0, 0);
        for i in (0..n).step_by(16) {
            let mut eq = u32::MAX >> (32 - (n - i).min(16));
            let mut lt = 0;
            for (b, &c) in needle.iter().enumerate() {
                let lanes: [u8; 16] = crate::scalar::lanes_at(planes, b * n + i);
                // SAFETY: the array is 16 bytes; the load is unaligned.
                let v = unsafe { _mm_loadu_si128(lanes.as_ptr().cast()) };
                let c = _mm_set1_epi8(c as i8);
                let same = _mm_movemask_epi8(_mm_cmpeq_epi8(v, c)) as u32;
                let above = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(v, c), c)) as u32;
                lt |= eq & !above;
                eq &= same;
                if eq == 0 {
                    break;
                }
            }
            below += lt.count_ones() as usize;
            equal += eq.count_ones() as usize;
        }
        (below, equal)
    }
}

mod avx2 {
    use super::*;

    /// Unsigned `(lt, le)` over `heads[..n]`, as the SSE4.2 kernel with 4-lane
    /// vectors (`vpcmpgtq` is signed too), loading only the `ceil(n / 4)` that
    /// hold a lane below `n`.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(super) unsafe fn rank16_u64(heads: &[u64; 16], n: usize, needle: u64) -> (u32, u32) {
        let bias = _mm256_set1_epi64x(BIAS);
        let nd = _mm256_xor_si256(_mm256_set1_epi64x(needle as i64), bias);
        let p = heads.as_ptr().cast::<__m256i>();
        let (mut lt, mut gt) = (0u32, 0u32);
        for i in 0..n.min(16).div_ceil(4) {
            // SAFETY: `heads` is 128 bytes, so four unaligned 32-byte loads are in bounds.
            let h = _mm256_xor_si256(unsafe { _mm256_loadu_si256(p.add(i)) }, bias);
            let m = |v: __m256i| _mm256_movemask_pd(_mm256_castsi256_pd(v)) as u32;
            lt |= m(_mm256_cmpgt_epi64(nd, h)) << (4 * i);
            gt |= m(_mm256_cmpgt_epi64(h, nd)) << (4 * i);
        }
        let valid = low_bits(n);
        let n = valid.count_ones();
        ((lt & valid).count_ones(), n - (gt & valid).count_ones())
    }

    /// How many of `seqs` are `> snapshot`, four lanes per step (biased), then
    /// the SSE4.2 kernel on the tail of at most three.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(super) unsafe fn first_le_u64(seqs: &[u64], snapshot: u64) -> usize {
        let bias = _mm256_set1_epi64x(BIAS);
        let s = _mm256_xor_si256(_mm256_set1_epi64x(snapshot as i64), bias);
        let p = seqs.as_ptr();
        let len = seqs.len();
        let mut count = 0usize;
        let mut i = 0;
        while i + 4 <= len {
            // SAFETY: i + 4 <= len, so lanes i .. i + 4 are in bounds; the load is unaligned.
            let v = _mm256_xor_si256(unsafe { _mm256_loadu_si256(p.add(i).cast()) }, bias);
            count += (_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(v, s))) as u32)
                .count_ones() as usize;
            i += 4;
        }
        // SAFETY: SSE4.2 and POPCNT are part of this level.
        count + unsafe { super::sse42::first_le_u64(&seqs[i..], snapshot) }
    }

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

    /// 32 keys at once, plane by plane, until none of them is equal so far.
    /// A byte is below `c` if the smaller of both is not `c`. Lanes behind the
    /// last key start as not equal, so they count nowhere.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(super) unsafe fn rank_planes(planes: &[u8], n: usize, needle: &[u8]) -> (usize, usize) {
        let (mut below, mut equal) = (0, 0);
        for i in (0..n).step_by(32) {
            let mut eq = u32::MAX >> (32 - (n - i).min(32));
            let mut lt = 0;
            for (b, &c) in needle.iter().enumerate() {
                let lanes: [u8; 32] = crate::scalar::lanes_at(planes, b * n + i);
                // SAFETY: the array is 32 bytes; the load is unaligned.
                let v = unsafe { _mm256_loadu_si256(lanes.as_ptr().cast()) };
                let c = _mm256_set1_epi8(c as i8);
                let same = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, c)) as u32;
                let above =
                    _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(v, c), c)) as u32;
                lt |= eq & !above;
                eq &= same;
                if eq == 0 {
                    break;
                }
            }
            below += lt.count_ones() as usize;
            equal += eq.count_ones() as usize;
        }
        (below, equal)
    }
}

mod avx512 {
    use super::*;

    /// Unsigned `(lt, le)` over `heads[..n]`: AVX-512 has unsigned 64-bit
    /// compares into mask registers, two 8-lane vectors.
    #[target_feature(
        enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,avx2,bmi1,bmi2,lzcnt,popcnt"
    )]
    pub(super) unsafe fn rank16_u64(heads: &[u64; 16], n: usize, needle: u64) -> (u32, u32) {
        let nd = _mm512_set1_epi64(needle as i64);
        let p = heads.as_ptr();
        // SAFETY: `heads` is 128 bytes, two unaligned 64-byte loads.
        let (h0, h1) = unsafe {
            (
                _mm512_loadu_si512(p.cast()),
                _mm512_loadu_si512(p.add(8).cast()),
            )
        };
        let lt = u32::from(_mm512_cmplt_epu64_mask(h0, nd))
            | u32::from(_mm512_cmplt_epu64_mask(h1, nd)) << 8;
        let le = u32::from(_mm512_cmple_epu64_mask(h0, nd))
            | u32::from(_mm512_cmple_epu64_mask(h1, nd)) << 8;
        let valid = low_bits(n);
        ((lt & valid).count_ones(), (le & valid).count_ones())
    }

    /// How many of `seqs` are `> snapshot`, eight lanes per step (unsigned
    /// mask compares), then the AVX2 kernel on the tail.
    #[target_feature(
        enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,avx2,bmi1,bmi2,lzcnt,popcnt"
    )]
    pub(super) unsafe fn first_le_u64(seqs: &[u64], snapshot: u64) -> usize {
        let s = _mm512_set1_epi64(snapshot as i64);
        let p = seqs.as_ptr();
        let len = seqs.len();
        let mut count = 0usize;
        let mut i = 0;
        while i + 8 <= len {
            // SAFETY: i + 8 <= len, so lanes i .. i + 8 are in bounds; the load is unaligned.
            let v = unsafe { _mm512_loadu_si512(p.add(i).cast()) };
            count += _mm512_cmpgt_epu64_mask(v, s).count_ones() as usize;
            i += 8;
        }
        // SAFETY: AVX2 is part of this level.
        count + unsafe { super::avx2::first_le_u64(&seqs[i..], snapshot) }
    }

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
