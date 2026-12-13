//! x86-64 kernels of the `GB2` page (slice 035): [`sse42`] (x86-64-v2) and
//! [`avx2`] (x86-64-v3). The AVX-512 table reuses the AVX2 kernels. Each
//! table entry is an `unsafe fn` with the level's `#[target_feature]`; its
//! scalar reference and documented semantics are in [`super`].
//!
//! Shared bodies: K4 and K11's leaf sum are 128-bit code (a group's
//! columns are 16 lanes), written once under SSE4.2 and inlined into the
//! AVX2 frame too; K15 is the word walk of [`super::wanted_pages_words`].
//!
//! All `unsafe` here is unaligned load and store helpers over fixed-size
//! arrays.

use core::arch::x86_64::*;

use super::{
    BLOCK, CHECKSUM_LEN, FULL_BLOCKS, G_KEND, G_KINDS, G_TAGS, GROUP_SIZE, GROUPS_OFF, GroupCheck,
    HINTS_OFF, INIT_ACC, LAST_STRIPE_KEY, PAGE_LEN, SCRAMBLE_KEY, SCRAMBLE_PRIME, STRIPE,
    TAIL_STRIPES, check_params, hints_want, merge_accs, secret_for, seq_rules, wanted_pages_words,
};

// ───────────────────────────── helpers ─────────────────────────────

/// Loads 16 bytes.
#[inline(always)]
fn ld(b: &[u8; 16]) -> __m128i {
    // SAFETY: `b` is 16 readable bytes; the load is unaligned. SSE2 is part
    // of the x86-64 baseline.
    unsafe { _mm_loadu_si128(b.as_ptr().cast()) }
}

/// Stores 16 bytes.
#[inline(always)]
fn st(b: &mut [u8; 16], v: __m128i) {
    // SAFETY: `b` is 16 writable bytes; the store is unaligned. SSE2 is
    // part of the x86-64 baseline.
    unsafe { _mm_storeu_si128(b.as_mut_ptr().cast(), v) }
}

/// Stores the low 8 bytes.
#[inline(always)]
fn st_lo(b: &mut [u8; 8], v: __m128i) {
    // SAFETY: `b` is 8 writable bytes; `movq` stores exactly the low 8
    // bytes, unaligned. SSE2 is part of the x86-64 baseline.
    unsafe { _mm_storel_epi64(b.as_mut_ptr().cast(), v) }
}

/// Loads 32 bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn ld32(b: &[u8; 32]) -> __m256i {
    // SAFETY: `b` is 32 readable bytes; the load is unaligned.
    unsafe { _mm256_loadu_si256(b.as_ptr().cast()) }
}

/// Stores 32 bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn st32(b: &mut [u8; 32], v: __m256i) {
    // SAFETY: `b` is 32 writable bytes; the store is unaligned.
    unsafe { _mm256_storeu_si256(b.as_mut_ptr().cast(), v) }
}

/// Loads `N` integers as one vector (x86-64 is little-endian, so their
/// bytes are the values' little-endian bytes).
macro_rules! typed_io {
    ($ld:ident, $st:ident, $t:ty, $n:literal, $v:ty, $load:ident, $store:ident, $feat:literal) => {
        #[inline]
        #[target_feature(enable = $feat)]
        fn $ld(s: &[$t; $n]) -> $v {
            // SAFETY: `s` is `size_of::<$v>()` readable bytes; the load is
            // unaligned.
            unsafe { $load(s.as_ptr().cast()) }
        }

        #[inline]
        #[target_feature(enable = $feat)]
        fn $st(d: &mut [$t; $n], v: $v) {
            // SAFETY: `d` is `size_of::<$v>()` writable bytes; the store is
            // unaligned.
            unsafe { $store(d.as_mut_ptr().cast(), v) }
        }
    };
}

typed_io!(
    ld_u16x8,
    st_u16x8,
    u16,
    8,
    __m128i,
    _mm_loadu_si128,
    _mm_storeu_si128,
    "sse2"
);
typed_io!(
    ld_u32x4,
    st_u32x4,
    u32,
    4,
    __m128i,
    _mm_loadu_si128,
    _mm_storeu_si128,
    "sse2"
);
typed_io!(
    ld_u64x2,
    st_u64x2,
    u64,
    2,
    __m128i,
    _mm_loadu_si128,
    _mm_storeu_si128,
    "sse2"
);
typed_io!(
    ld_u16x16,
    st_u16x16,
    u16,
    16,
    __m256i,
    _mm256_loadu_si256,
    _mm256_storeu_si256,
    "avx2"
);
typed_io!(
    ld_u32x8,
    st_u32x8,
    u32,
    8,
    __m256i,
    _mm256_loadu_si256,
    _mm256_storeu_si256,
    "avx2"
);
typed_io!(
    ld_u64x4,
    st_u64x4,
    u64,
    4,
    __m256i,
    _mm256_loadu_si256,
    _mm256_storeu_si256,
    "avx2"
);

/// The `N` bytes of `b` at `at` (a fixed-size view; in bounds by the
/// callers' arithmetic).
#[inline(always)]
fn chunk<const N: usize>(b: &[u8], at: usize) -> &[u8; N] {
    match b[at..].first_chunk::<N>() {
        Some(c) => c,
        None => panic!(
            "page kernel: {N} bytes at {at} pass a {}-byte input",
            b.len()
        ),
    }
}

#[inline(always)]
fn chunk_mut<const N: usize>(b: &mut [u8], at: usize) -> &mut [u8; N] {
    let len = b.len();
    match b[at..].first_chunk_mut::<N>() {
        Some(c) => c,
        None => panic!("page kernel: {N} bytes at {at} pass a {len}-byte output"),
    }
}

/// Lane index of each byte of quarter `q` of 16 four-byte lanes.
const EXPAND: [[u8; 16]; 4] = [
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
    [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7],
    [8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11],
    [
        12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15,
    ],
];
const IOTA: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
const POS: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
const FLIP: [u8; 16] = [0, 0, 0, 0x80, 0, 0, 0, 0x80, 0, 0, 0, 0x80, 0, 0, 0, 0x80];
/// Byte-reverses each 4-byte lane.
const REV32: [u8; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];
/// `pshufb` controls: the low 2 bytes, and the low byte, of each `u64`.
const LO2_OF_U64: [u8; 16] = [
    0, 1, 8, 9, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
];
const LO1_OF_U64: [u8; 16] = [
    0, 8, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
];
/// `pshufb` controls: the low 2 bytes, and the low byte, of each `u32`.
const LO2_OF_U32: [u8; 16] = [
    0, 1, 4, 5, 8, 9, 12, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
];
const LO1_OF_U32: [u8; 16] = [
    0, 4, 8, 12, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
];

/// Two 16-byte tables side by side, for 256-bit in-lane shuffles.
const fn pair(a: [u8; 16], b: [u8; 16]) -> [u8; 32] {
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 16 {
        out[i] = a[i];
        out[16 + i] = b[i];
        i += 1;
    }
    out
}

/// The scalar tail of a seq column: entries `done..`.
#[inline(always)]
fn seq_tail(seqs: &[u64], base: u64, width: usize, out: &mut [u8], done: usize) {
    for (o, &s) in out[done * width..]
        .chunks_exact_mut(width)
        .zip(&seqs[done..])
    {
        o.copy_from_slice(&s.wrapping_sub(base).to_le_bytes()[..width]);
    }
}

/// The scalar tail of a short copy (below 16 bytes), with overlapping
/// fixed-size moves.
#[inline(always)]
fn copy_short(d: &mut [u8], src: &[u8]) {
    let len = src.len();
    if len >= 8 {
        d[..8].copy_from_slice(&src[..8]);
        d[len - 8..].copy_from_slice(&src[len - 8..]);
    } else if len >= 4 {
        d[..4].copy_from_slice(&src[..4]);
        d[len - 4..].copy_from_slice(&src[len - 4..]);
    } else {
        d.copy_from_slice(src);
    }
}

/// K4 and the leaf sum: 128-bit code shared by both levels.
mod shared {
    use super::*;

    #[inline]
    #[target_feature(enable = "sse4.2")]
    pub(super) fn validate(page: &[u8; PAGE_LEN], p: &GroupCheck) -> bool {
        let Some((n, w)) = check_params(p) else {
            return false;
        };
        let g = n.div_ceil(16);
        let zero = _mm_setzero_si128();
        let ones = _mm_cmpeq_epi8(zero, zero);
        let seven = _mm_set1_epi8(7);
        let pos = ld(&POS);
        let flip = ld(&FLIP);
        let kheap = _mm_set1_epi16(p.kheap_len as i16);
        // Any non-zero byte of `bad` fails the page.
        let mut bad = zero;
        // Lane 7 holds the previous group's last kend (cp_len before group 0).
        let mut prev = _mm_set1_epi16(p.cp_len as i16);
        let mut same = [0u64; 4];
        for gi in 0..g {
            let go = GROUPS_OFF + GROUP_SIZE * gi;
            let kinds = ld(chunk(page, go + G_KINDS));
            // Rule 1. Codes and hc are 0..=7, so signed compares are exact.
            let code = _mm_and_si128(kinds, seven);
            let hc = _mm_and_si128(_mm_srli_epi16::<3>(kinds), seven);
            bad = _mm_or_si128(bad, _mm_cmpeq_epi8(code, _mm_set1_epi8(2)));
            bad = _mm_or_si128(bad, _mm_cmpgt_epi8(code, _mm_set1_epi8(4)));
            let bit6 = _mm_set1_epi8(0x40);
            bad = _mm_or_si128(bad, _mm_cmpeq_epi8(_mm_and_si128(kinds, bit6), bit6));
            bad = _mm_or_si128(bad, _mm_cmpgt_epi8(hc, _mm_set1_epi8(4)));
            // Rule 2: stored bytes b < hc must be zero after the sign flip.
            for (q, e) in EXPAND.iter().enumerate() {
                let h = _mm_xor_si128(ld(chunk(page, go + 16 * q)), flip);
                let past = _mm_cmpgt_epi8(_mm_shuffle_epi8(hc, ld(e)), pos);
                bad = _mm_or_si128(bad, _mm_and_si128(h, past));
            }
            // Rule 3.
            let k0 = ld(chunk(page, go + G_KEND));
            let k1 = ld(chunk(page, go + G_KEND + 16));
            let p0 = _mm_alignr_epi8::<14>(k0, prev);
            let p1 = _mm_alignr_epi8::<14>(k1, k0);
            prev = k1;
            let short0 = _mm_andnot_si128(_mm_cmpeq_epi16(_mm_cvtepu8_epi16(hc), zero), ones);
            let short1 = _mm_andnot_si128(
                _mm_cmpeq_epi16(_mm_cvtepu8_epi16(_mm_srli_si128::<8>(hc)), zero),
                ones,
            );
            for (k, pk, short) in [(k0, p0, short0), (k1, p1, short1)] {
                let ge = _mm_cmpeq_epi16(_mm_max_epu16(k, pk), k);
                let le = _mm_cmpeq_epi16(_mm_min_epu16(k, kheap), k);
                let eq = _mm_cmpeq_epi16(k, pk);
                bad = _mm_or_si128(bad, _mm_andnot_si128(ge, ones));
                bad = _mm_or_si128(bad, _mm_andnot_si128(le, ones));
                bad = _mm_or_si128(bad, _mm_andnot_si128(eq, short));
            }
            // SAME_KEY bits, for rule 4: bit 7 of each kinds byte.
            let m = _mm_movemask_epi8(kinds) as u32 as u64 & 0xFFFF;
            same[gi / 4] |= m << (16 * (gi % 4));
        }
        // Rule 6: the unused lanes of the last group.
        let lanes = n - 16 * (g - 1);
        if lanes < 16 {
            let go = GROUPS_OFF + GROUP_SIZE * (g - 1);
            let unused = _mm_cmpgt_epi8(ld(&IOTA), _mm_set1_epi8(lanes as i8 - 1));
            let kinds = ld(chunk(page, go + G_KINDS));
            let tags = ld(chunk(page, go + G_TAGS));
            bad = _mm_or_si128(bad, _mm_and_si128(_mm_or_si128(kinds, tags), unused));
            let u0 = _mm_unpacklo_epi8(unused, unused);
            let u1 = _mm_unpackhi_epi8(unused, unused);
            let k0 = ld(chunk(page, go + G_KEND));
            let k1 = ld(chunk(page, go + G_KEND + 16));
            for (k, u) in [(k0, u0), (k1, u1)] {
                bad = _mm_or_si128(bad, _mm_andnot_si128(_mm_cmpeq_epi16(k, kheap), u));
            }
            let pad = _mm_set1_epi32(0x7FFF_FFFF);
            for (q, e) in EXPAND.iter().enumerate() {
                let h = ld(chunk(page, go + 16 * q));
                let u = _mm_shuffle_epi8(unused, ld(e));
                bad = _mm_or_si128(bad, _mm_andnot_si128(_mm_cmpeq_epi8(h, pad), u));
            }
        }
        // Rule 7.
        let want = hints_want(page, n);
        for q in 0..4 {
            let have = ld(chunk(page, HINTS_OFF + 16 * q));
            let eq = _mm_cmpeq_epi8(have, ld(chunk(&want, 16 * q)));
            bad = _mm_or_si128(bad, _mm_andnot_si128(eq, ones));
        }
        // Rule 5's kend.
        let last = n - 1;
        let at = GROUPS_OFF + GROUP_SIZE * (last / 16) + G_KEND + 2 * (last % 16);
        if _mm_testz_si128(bad, bad) == 0
            || u16::from_le_bytes([page[at], page[at + 1]]) != p.kheap_len
        {
            return false;
        }
        seq_rules(page, usize::from(p.seq_off), n, w, p.seq_span, &same)
    }

    #[inline]
    #[target_feature(enable = "sse4.2")]
    pub(super) fn leaf_sum(run: &[u8; 16], k: usize) -> u32 {
        let live = _mm_cmpgt_epi8(_mm_set1_epi8(k.min(16) as i8), ld(&IOTA));
        let s = _mm_sad_epu8(_mm_and_si128(ld(run), live), _mm_setzero_si128());
        (_mm_extract_epi64::<0>(s) + _mm_extract_epi64::<1>(s)) as u32
    }
}

// ───────────────────────────── SSE4.2 ─────────────────────────────

pub(crate) mod sse42 {
    use super::*;

    // K1.

    #[inline]
    #[target_feature(enable = "sse4.2")]
    fn accumulate(acc: &mut [__m128i; 4], input: &[u8; 64], key: &[u8; 64]) {
        let (ic, _) = input.as_chunks::<16>();
        let (kc, _) = key.as_chunks::<16>();
        for i in 0..4 {
            let d = ld(&ic[i]);
            let dk = _mm_xor_si128(d, ld(&kc[i]));
            let prod = _mm_mul_epu32(dk, _mm_srli_epi64::<32>(dk));
            let swap = _mm_shuffle_epi32::<0x4E>(d);
            acc[i] = _mm_add_epi64(acc[i], _mm_add_epi64(swap, prod));
        }
    }

    #[inline]
    #[target_feature(enable = "sse4.2")]
    fn scramble(acc: &mut [__m128i; 4], key: &[u8; 64]) {
        let (kc, _) = key.as_chunks::<16>();
        let prime = _mm_set1_epi32(SCRAMBLE_PRIME as i32);
        for i in 0..4 {
            let a = acc[i];
            let a = _mm_xor_si128(a, _mm_srli_epi64::<47>(a));
            let a = _mm_xor_si128(a, ld(&kc[i]));
            let lo = _mm_mul_epu32(a, prime);
            let hi = _mm_mul_epu32(_mm_srli_epi64::<32>(a), prime);
            acc[i] = _mm_add_epi64(lo, _mm_slli_epi64::<32>(hi));
        }
    }

    #[inline]
    #[target_feature(enable = "sse4.2")]
    fn xxh3_long(data: &[u8], seed: u64) -> u64 {
        let secret = secret_for(seed);
        let (ic, _) = INIT_ACC.as_chunks::<2>();
        let mut acc = [
            ld_u64x2(&ic[0]),
            ld_u64x2(&ic[1]),
            ld_u64x2(&ic[2]),
            ld_u64x2(&ic[3]),
        ];
        for b in 0..FULL_BLOCKS {
            for s in 0..BLOCK / STRIPE {
                accumulate(
                    &mut acc,
                    chunk(data, b * BLOCK + s * STRIPE),
                    chunk(&secret, 8 * s),
                );
            }
            scramble(&mut acc, chunk(&secret, SCRAMBLE_KEY));
        }
        for s in 0..TAIL_STRIPES {
            accumulate(
                &mut acc,
                chunk(data, FULL_BLOCKS * BLOCK + s * STRIPE),
                chunk(&secret, 8 * s),
            );
        }
        accumulate(
            &mut acc,
            chunk(data, data.len() - STRIPE),
            chunk(&secret, LAST_STRIPE_KEY),
        );
        let mut out = [0u64; 8];
        let (oc, _) = out.as_chunks_mut::<2>();
        for (o, a) in oc.iter_mut().zip(acc) {
            st_u64x2(o, a);
        }
        merge_accs(&out, &secret, data.len())
    }

    #[target_feature(enable = "sse4.2,popcnt")]
    pub(crate) unsafe fn xxh3_4088(data: &[u8; CHECKSUM_LEN], seed: u64) -> u64 {
        xxh3_long(data, seed)
    }

    #[target_feature(enable = "sse4.2,popcnt")]
    pub(crate) unsafe fn xxh3_4096(data: &[u8; PAGE_LEN], seed: u64) -> u64 {
        xxh3_long(data, seed)
    }

    // K4.

    #[target_feature(enable = "sse4.2,popcnt")]
    pub(crate) unsafe fn validate_groups(page: &[u8; PAGE_LEN], p: &GroupCheck) -> bool {
        shared::validate(page, p)
    }

    // K10.

    #[target_feature(enable = "sse4.2,popcnt")]
    pub(crate) unsafe fn heads16(raw: &[u8; 64], valid: &[u8; 16], lanes: usize) -> [u8; 64] {
        let v = _mm_min_epu8(ld(valid), _mm_set1_epi8(4));
        let live = _mm_cmpgt_epi8(_mm_set1_epi8(lanes.min(16) as i8), ld(&IOTA));
        let pos = ld(&POS);
        let flip = ld(&FLIP);
        let rev = ld(&REV32);
        let pad = _mm_set1_epi32(0x7FFF_FFFF);
        let mut out = [0u8; 64];
        let (rc, _) = raw.as_chunks::<16>();
        let (oc, _) = out.as_chunks_mut::<16>();
        for q in 0..4 {
            let e = ld(&EXPAND[q]);
            let keep = _mm_cmpgt_epi8(_mm_shuffle_epi8(v, e), pos);
            let h = _mm_xor_si128(_mm_shuffle_epi8(_mm_and_si128(ld(&rc[q]), keep), rev), flip);
            st(
                &mut oc[q],
                _mm_blendv_epi8(pad, h, _mm_shuffle_epi8(live, e)),
            );
        }
        out
    }

    // K11.

    #[target_feature(enable = "sse4.2,popcnt")]
    pub(crate) unsafe fn prefix_sum_u16(lens: &[u16], start: u16, out: &mut [u16]) {
        let (lc, lt) = lens.as_chunks::<8>();
        let (oc, ot) = out.as_chunks_mut::<8>();
        let mut carry = _mm_set1_epi16(start as i16);
        for (l, o) in lc.iter().zip(oc.iter_mut()) {
            let mut x = ld_u16x8(l);
            x = _mm_add_epi16(x, _mm_slli_si128::<2>(x));
            x = _mm_add_epi16(x, _mm_slli_si128::<4>(x));
            x = _mm_add_epi16(x, _mm_slli_si128::<8>(x));
            x = _mm_add_epi16(x, carry);
            st_u16x8(o, x);
            // Word 7 in every lane.
            let hi = _mm_shufflehi_epi16::<0xFF>(x);
            carry = _mm_unpackhi_epi64(hi, hi);
        }
        let mut acc = start;
        if let Some(last) = oc.last() {
            acc = last[7];
        }
        for (o, &l) in ot.iter_mut().zip(lt) {
            acc = acc.wrapping_add(l);
            *o = acc;
        }
    }

    #[target_feature(enable = "sse4.2,popcnt")]
    pub(crate) unsafe fn prefix_sum_u32(lens: &[u32], start: u32, out: &mut [u32]) {
        let (lc, lt) = lens.as_chunks::<4>();
        let (oc, ot) = out.as_chunks_mut::<4>();
        let mut carry = _mm_set1_epi32(start as i32);
        for (l, o) in lc.iter().zip(oc.iter_mut()) {
            let mut x = ld_u32x4(l);
            x = _mm_add_epi32(x, _mm_slli_si128::<4>(x));
            x = _mm_add_epi32(x, _mm_slli_si128::<8>(x));
            x = _mm_add_epi32(x, carry);
            st_u32x4(o, x);
            carry = _mm_shuffle_epi32::<0xFF>(x);
        }
        let mut acc = start;
        if let Some(last) = oc.last() {
            acc = last[3];
        }
        for (o, &l) in ot.iter_mut().zip(lt) {
            acc = acc.wrapping_add(l);
            *o = acc;
        }
    }

    #[target_feature(enable = "sse4.2,popcnt")]
    pub(crate) unsafe fn leaf_position_sum(run: &[u8; 16], k: usize) -> u32 {
        shared::leaf_sum(run, k)
    }

    // K12.

    /// `s[0..2] − base`.
    #[inline]
    #[target_feature(enable = "sse4.2")]
    fn rebased(s: &[u64; 2], base: __m128i) -> __m128i {
        _mm_sub_epi64(ld_u64x2(s), base)
    }

    #[target_feature(enable = "sse4.2,popcnt")]
    pub(crate) unsafe fn seq_column(seqs: &[u64], base: u64, width: usize, out: &mut [u8]) {
        let bv = _mm_set1_epi64x(base as i64);
        let done = match width {
            8 => {
                let (sc, _) = seqs.as_chunks::<2>();
                let (oc, _) = out.as_chunks_mut::<16>();
                for (s, o) in sc.iter().zip(oc.iter_mut()) {
                    st(o, rebased(s, bv));
                }
                2 * sc.len()
            }
            4 => {
                let (sc, _) = seqs.as_chunks::<4>();
                let (oc, _) = out.as_chunks_mut::<16>();
                for (s, o) in sc.iter().zip(oc.iter_mut()) {
                    let (p, _) = s.as_chunks::<2>();
                    // Dwords 0 and 2 are the low halves of the two u64s.
                    let a = _mm_shuffle_epi32::<0b10_00_10_00>(rebased(&p[0], bv));
                    let b = _mm_shuffle_epi32::<0b10_00_10_00>(rebased(&p[1], bv));
                    st(o, _mm_unpacklo_epi64(a, b));
                }
                4 * sc.len()
            }
            2 => {
                let (sc, _) = seqs.as_chunks::<8>();
                let (oc, _) = out.as_chunks_mut::<16>();
                let ctl = ld(&LO2_OF_U64);
                for (s, o) in sc.iter().zip(oc.iter_mut()) {
                    let (p, _) = s.as_chunks::<2>();
                    let v = [
                        _mm_shuffle_epi8(rebased(&p[0], bv), ctl),
                        _mm_shuffle_epi8(rebased(&p[1], bv), ctl),
                        _mm_shuffle_epi8(rebased(&p[2], bv), ctl),
                        _mm_shuffle_epi8(rebased(&p[3], bv), ctl),
                    ];
                    let ab = _mm_unpacklo_epi32(v[0], v[1]);
                    let cd = _mm_unpacklo_epi32(v[2], v[3]);
                    st(o, _mm_unpacklo_epi64(ab, cd));
                }
                8 * sc.len()
            }
            1 => {
                let (sc, _) = seqs.as_chunks::<8>();
                let (oc, _) = out.as_chunks_mut::<8>();
                let ctl = ld(&LO1_OF_U64);
                for (s, o) in sc.iter().zip(oc.iter_mut()) {
                    let (p, _) = s.as_chunks::<2>();
                    let v = [
                        _mm_shuffle_epi8(rebased(&p[0], bv), ctl),
                        _mm_shuffle_epi8(rebased(&p[1], bv), ctl),
                        _mm_shuffle_epi8(rebased(&p[2], bv), ctl),
                        _mm_shuffle_epi8(rebased(&p[3], bv), ctl),
                    ];
                    let ab = _mm_unpacklo_epi16(v[0], v[1]);
                    let cd = _mm_unpacklo_epi16(v[2], v[3]);
                    st_lo(o, _mm_unpacklo_epi32(ab, cd));
                }
                8 * sc.len()
            }
            _ => return,
        };
        seq_tail(seqs, base, width, out, done);
    }

    // K13.

    #[target_feature(enable = "sse4.2,popcnt")]
    pub(crate) unsafe fn copy_slack(dst: &mut [u8], at: usize, src: &[u8]) {
        let len = src.len();
        let d = &mut dst[at..at + len];
        if len >= 16 {
            let (sc, _) = src.as_chunks::<16>();
            let (dc, _) = d.as_chunks_mut::<16>();
            for (s, o) in sc.iter().zip(dc.iter_mut()) {
                st(o, ld(s));
            }
            if !len.is_multiple_of(16) {
                st(chunk_mut(d, len - 16), ld(chunk(src, len - 16)));
            }
        } else {
            copy_short(d, src);
        }
    }

    // K15.

    #[target_feature(enable = "sse4.2,popcnt")]
    pub(crate) unsafe fn wanted_pages(select: &[u64; 4], rend: &[u8]) -> u64 {
        wanted_pages_words(select, rend)
    }
}

// ───────────────────────────── AVX2 ─────────────────────────────

pub(crate) mod avx2 {
    use super::*;

    // K1.

    #[inline]
    #[target_feature(enable = "avx2")]
    fn accumulate(acc: &mut [__m256i; 2], input: &[u8; 64], key: &[u8; 64]) {
        let (ic, _) = input.as_chunks::<32>();
        let (kc, _) = key.as_chunks::<32>();
        for i in 0..2 {
            let d = ld32(&ic[i]);
            let dk = _mm256_xor_si256(d, ld32(&kc[i]));
            let prod = _mm256_mul_epu32(dk, _mm256_srli_epi64::<32>(dk));
            let swap = _mm256_shuffle_epi32::<0x4E>(d);
            acc[i] = _mm256_add_epi64(acc[i], _mm256_add_epi64(swap, prod));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn scramble(acc: &mut [__m256i; 2], key: &[u8; 64]) {
        let (kc, _) = key.as_chunks::<32>();
        let prime = _mm256_set1_epi32(SCRAMBLE_PRIME as i32);
        for i in 0..2 {
            let a = acc[i];
            let a = _mm256_xor_si256(a, _mm256_srli_epi64::<47>(a));
            let a = _mm256_xor_si256(a, ld32(&kc[i]));
            let lo = _mm256_mul_epu32(a, prime);
            let hi = _mm256_mul_epu32(_mm256_srli_epi64::<32>(a), prime);
            acc[i] = _mm256_add_epi64(lo, _mm256_slli_epi64::<32>(hi));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn xxh3_long(data: &[u8], seed: u64) -> u64 {
        let secret = secret_for(seed);
        let (ic, _) = INIT_ACC.as_chunks::<4>();
        let mut acc = [ld_u64x4(&ic[0]), ld_u64x4(&ic[1])];
        for b in 0..FULL_BLOCKS {
            for s in 0..BLOCK / STRIPE {
                accumulate(
                    &mut acc,
                    chunk(data, b * BLOCK + s * STRIPE),
                    chunk(&secret, 8 * s),
                );
            }
            scramble(&mut acc, chunk(&secret, SCRAMBLE_KEY));
        }
        for s in 0..TAIL_STRIPES {
            accumulate(
                &mut acc,
                chunk(data, FULL_BLOCKS * BLOCK + s * STRIPE),
                chunk(&secret, 8 * s),
            );
        }
        accumulate(
            &mut acc,
            chunk(data, data.len() - STRIPE),
            chunk(&secret, LAST_STRIPE_KEY),
        );
        let mut out = [0u64; 8];
        let (oc, _) = out.as_chunks_mut::<4>();
        for (o, a) in oc.iter_mut().zip(acc) {
            st_u64x4(o, a);
        }
        merge_accs(&out, &secret, data.len())
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(crate) unsafe fn xxh3_4088(data: &[u8; CHECKSUM_LEN], seed: u64) -> u64 {
        xxh3_long(data, seed)
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(crate) unsafe fn xxh3_4096(data: &[u8; PAGE_LEN], seed: u64) -> u64 {
        xxh3_long(data, seed)
    }

    // K4.

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(crate) unsafe fn validate_groups(page: &[u8; PAGE_LEN], p: &GroupCheck) -> bool {
        shared::validate(page, p)
    }

    // K10.

    const EXPAND_LO: [u8; 32] = pair(EXPAND[0], EXPAND[1]);
    const EXPAND_HI: [u8; 32] = pair(EXPAND[2], EXPAND[3]);
    const POS2: [u8; 32] = pair(POS, POS);
    const FLIP2: [u8; 32] = pair(FLIP, FLIP);
    const REV2: [u8; 32] = pair(REV32, REV32);

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(crate) unsafe fn heads16(raw: &[u8; 64], valid: &[u8; 16], lanes: usize) -> [u8; 64] {
        let v = _mm_min_epu8(ld(valid), _mm_set1_epi8(4));
        let live = _mm_cmpgt_epi8(_mm_set1_epi8(lanes.min(16) as i8), ld(&IOTA));
        // Both 128-bit halves hold the 16 lanes' bytes, for in-lane shuffles.
        let v2 = _mm256_broadcastsi128_si256(v);
        let live2 = _mm256_broadcastsi128_si256(live);
        let pos = ld32(&POS2);
        let flip = ld32(&FLIP2);
        let rev = ld32(&REV2);
        let pad = _mm256_set1_epi32(0x7FFF_FFFF);
        let mut out = [0u8; 64];
        let (rc, _) = raw.as_chunks::<32>();
        let (oc, _) = out.as_chunks_mut::<32>();
        for (q, e) in [EXPAND_LO, EXPAND_HI].iter().enumerate() {
            let e = ld32(e);
            let keep = _mm256_cmpgt_epi8(_mm256_shuffle_epi8(v2, e), pos);
            let m = _mm256_and_si256(ld32(&rc[q]), keep);
            let h = _mm256_xor_si256(_mm256_shuffle_epi8(m, rev), flip);
            let l = _mm256_shuffle_epi8(live2, e);
            st32(&mut oc[q], _mm256_blendv_epi8(pad, h, l));
        }
        out
    }

    // K11.

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(crate) unsafe fn prefix_sum_u16(lens: &[u16], start: u16, out: &mut [u16]) {
        let (lc, lt) = lens.as_chunks::<16>();
        let (oc, ot) = out.as_chunks_mut::<16>();
        let mut carry = _mm256_set1_epi16(start as i16);
        for (l, o) in lc.iter().zip(oc.iter_mut()) {
            let mut x = ld_u16x16(l);
            // Inclusive scans of each 128-bit half.
            x = _mm256_add_epi16(x, _mm256_slli_si256::<2>(x));
            x = _mm256_add_epi16(x, _mm256_slli_si256::<4>(x));
            x = _mm256_add_epi16(x, _mm256_slli_si256::<8>(x));
            // The low half's total (its word 7) added to the high half.
            let w7 = _mm256_unpackhi_epi64(
                _mm256_shufflehi_epi16::<0xFF>(x),
                _mm256_shufflehi_epi16::<0xFF>(x),
            );
            x = _mm256_add_epi16(x, _mm256_permute2x128_si256::<0x08>(w7, w7));
            x = _mm256_add_epi16(x, carry);
            st_u16x16(o, x);
            // Word 15 in every lane.
            let hi = _mm256_shufflehi_epi16::<0xFF>(x);
            let hi = _mm256_unpackhi_epi64(hi, hi);
            carry = _mm256_permute2x128_si256::<0x11>(hi, hi);
        }
        let mut acc = start;
        if let Some(last) = oc.last() {
            acc = last[15];
        }
        for (o, &l) in ot.iter_mut().zip(lt) {
            acc = acc.wrapping_add(l);
            *o = acc;
        }
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(crate) unsafe fn prefix_sum_u32(lens: &[u32], start: u32, out: &mut [u32]) {
        let (lc, lt) = lens.as_chunks::<8>();
        let (oc, ot) = out.as_chunks_mut::<8>();
        let mut carry = _mm256_set1_epi32(start as i32);
        let three = _mm256_set1_epi32(3);
        let seven = _mm256_set1_epi32(7);
        for (l, o) in lc.iter().zip(oc.iter_mut()) {
            let mut x = ld_u32x8(l);
            x = _mm256_add_epi32(x, _mm256_slli_si256::<4>(x));
            x = _mm256_add_epi32(x, _mm256_slli_si256::<8>(x));
            // The low half's total (element 3) added to the high half.
            let t = _mm256_permutevar8x32_epi32(x, three);
            x = _mm256_add_epi32(x, _mm256_blend_epi32::<0xF0>(_mm256_setzero_si256(), t));
            x = _mm256_add_epi32(x, carry);
            st_u32x8(o, x);
            carry = _mm256_permutevar8x32_epi32(x, seven);
        }
        let mut acc = start;
        if let Some(last) = oc.last() {
            acc = last[7];
        }
        for (o, &l) in ot.iter_mut().zip(lt) {
            acc = acc.wrapping_add(l);
            *o = acc;
        }
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(crate) unsafe fn leaf_position_sum(run: &[u8; 16], k: usize) -> u32 {
        shared::leaf_sum(run, k)
    }

    // K12.

    /// `s[0..4] − base`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn rebased(s: &[u64; 4], base: __m256i) -> __m256i {
        _mm256_sub_epi64(ld_u64x4(s), base)
    }

    /// The low dwords of four `u64` lanes, in the low 128 bits.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn low_dwords(v: __m256i) -> __m128i {
        let idx = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(v, idx))
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(crate) unsafe fn seq_column(seqs: &[u64], base: u64, width: usize, out: &mut [u8]) {
        let bv = _mm256_set1_epi64x(base as i64);
        let done = match width {
            8 => {
                let (sc, _) = seqs.as_chunks::<4>();
                let (oc, _) = out.as_chunks_mut::<32>();
                for (s, o) in sc.iter().zip(oc.iter_mut()) {
                    st32(o, rebased(s, bv));
                }
                4 * sc.len()
            }
            4 => {
                let (sc, _) = seqs.as_chunks::<8>();
                let (oc, _) = out.as_chunks_mut::<32>();
                for (s, o) in sc.iter().zip(oc.iter_mut()) {
                    let (p, _) = s.as_chunks::<4>();
                    let a = low_dwords(rebased(&p[0], bv));
                    let b = low_dwords(rebased(&p[1], bv));
                    st32(o, _mm256_setr_m128i(a, b));
                }
                8 * sc.len()
            }
            2 => {
                let (sc, _) = seqs.as_chunks::<8>();
                let (oc, _) = out.as_chunks_mut::<16>();
                let ctl = ld(&LO2_OF_U32);
                for (s, o) in sc.iter().zip(oc.iter_mut()) {
                    let (p, _) = s.as_chunks::<4>();
                    let a = _mm_shuffle_epi8(low_dwords(rebased(&p[0], bv)), ctl);
                    let b = _mm_shuffle_epi8(low_dwords(rebased(&p[1], bv)), ctl);
                    st(o, _mm_unpacklo_epi64(a, b));
                }
                8 * sc.len()
            }
            1 => {
                let (sc, _) = seqs.as_chunks::<8>();
                let (oc, _) = out.as_chunks_mut::<8>();
                let ctl = ld(&LO1_OF_U32);
                for (s, o) in sc.iter().zip(oc.iter_mut()) {
                    let (p, _) = s.as_chunks::<4>();
                    let a = _mm_shuffle_epi8(low_dwords(rebased(&p[0], bv)), ctl);
                    let b = _mm_shuffle_epi8(low_dwords(rebased(&p[1], bv)), ctl);
                    st_lo(o, _mm_unpacklo_epi32(a, b));
                }
                8 * sc.len()
            }
            _ => return,
        };
        seq_tail(seqs, base, width, out, done);
    }

    // K13.

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(crate) unsafe fn copy_slack(dst: &mut [u8], at: usize, src: &[u8]) {
        let len = src.len();
        let d = &mut dst[at..at + len];
        if len >= 32 {
            let (sc, _) = src.as_chunks::<32>();
            let (dc, _) = d.as_chunks_mut::<32>();
            for (s, o) in sc.iter().zip(dc.iter_mut()) {
                st32(o, ld32(s));
            }
            if !len.is_multiple_of(32) {
                st32(chunk_mut(d, len - 32), ld32(chunk(src, len - 32)));
            }
        } else if len >= 16 {
            st(chunk_mut(d, 0), ld(chunk(src, 0)));
            st(chunk_mut(d, len - 16), ld(chunk(src, len - 16)));
        } else {
            copy_short(d, src);
        }
    }

    // K15.

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(crate) unsafe fn wanted_pages(select: &[u64; 4], rend: &[u8]) -> u64 {
        wanted_pages_words(select, rend)
    }
}
