//! NEON kernels of the `GB2` page (slice 035). Each is an `unsafe fn` with
//! `#[target_feature(enable = "neon")]`, for the kernel table only; its
//! scalar reference and documented semantics are in [`super`].
//!
//! All `unsafe` here is four load and store helpers over fixed-size arrays.

use core::arch::aarch64::*;

use super::{
    BLOCK, CHECKSUM_LEN, FULL_BLOCKS, G_KEND, G_KINDS, G_TAGS, GROUP_SIZE, GROUPS_OFF, GroupCheck,
    HINTS_OFF, INIT_ACC, LAST_STRIPE_KEY, PAGE_LEN, SCRAMBLE_KEY, SCRAMBLE_PRIME, SECRET_LEN,
    STRIPE, TAIL_STRIPES, check_params, hints_want, merge_accs, secret_for, seq_rules,
    wanted_pages_words,
};

// ───────────────────────────── helpers ─────────────────────────────

/// Loads 16 bytes.
#[inline]
#[target_feature(enable = "neon")]
fn ld(b: &[u8; 16]) -> uint8x16_t {
    // SAFETY: `b` is 16 readable bytes; vld1q_u8 has no alignment
    // requirement.
    unsafe { vld1q_u8(b.as_ptr()) }
}

/// Stores 16 bytes.
#[inline]
#[target_feature(enable = "neon")]
fn st(b: &mut [u8; 16], v: uint8x16_t) {
    // SAFETY: `b` is 16 writable bytes; vst1q_u8 has no alignment
    // requirement.
    unsafe { vst1q_u8(b.as_mut_ptr(), v) }
}

/// Stores 8 bytes.
#[inline]
#[target_feature(enable = "neon")]
fn st_half(b: &mut [u8; 8], v: uint8x8_t) {
    // SAFETY: `b` is 8 writable bytes; vst1_u8 has no alignment
    // requirement.
    unsafe { vst1_u8(b.as_mut_ptr(), v) }
}

/// The `N` bytes of `b` at `at` (a fixed-size view; in bounds by the
/// callers' arithmetic on fixed page offsets).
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

/// Byte `i` of lane `i / 4`'s four bytes: the lane index of each byte of a
/// quarter `q` of 16 lanes, for `vqtbl1q_u8`.
const EXPAND: [[u8; 16]; 4] = [
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
    [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7],
    [8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11],
    [
        12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15,
    ],
];
/// Lane index of each byte.
const IOTA: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
/// Byte position inside each 4-byte head.
const POS: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
/// The head's sign flip, on stored byte 3 of each lane.
const FLIP: [u8; 16] = [0, 0, 0, 0x80, 0, 0, 0, 0x80, 0, 0, 0, 0x80, 0, 0, 0, 0x80];
/// Bit weights 1, 2, 4, ... 128 for each half of a 16-byte mask.
const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// A 16-byte mask (each byte 0 or `FF`) to 16 bits.
#[inline]
#[target_feature(enable = "neon")]
fn movemask(m: uint8x16_t) -> u16 {
    let bits = vandq_u8(m, ld(&BIT_WEIGHTS));
    u16::from(vaddv_u8(vget_low_u8(bits))) | (u16::from(vaddv_u8(vget_high_u8(bits))) << 8)
}

// ───────────────────────────── K1 ─────────────────────────────

/// One stripe: `acc[i ^ 1] += d[i]`, `acc[i] += lo32(d ^ k) × hi32(d ^ k)`.
#[inline]
#[target_feature(enable = "neon")]
fn accumulate(acc: &mut [uint64x2_t; 4], input: &[u8; 64], key: &[u8; 64]) {
    let (ic, _) = input.as_chunks::<16>();
    let (kc, _) = key.as_chunks::<16>();
    for i in 0..4 {
        let d = vreinterpretq_u64_u8(ld(&ic[i]));
        let dk = veorq_u64(d, vreinterpretq_u64_u8(ld(&kc[i])));
        let swap = vextq_u64::<1>(d, d);
        let sum = vaddq_u64(acc[i], swap);
        acc[i] = vmlal_u32(sum, vmovn_u64(dk), vshrn_n_u64::<32>(dk));
    }
}

/// `acc = (acc ^ (acc >> 47) ^ key) × PRIME32_1`, the 64-bit product built
/// from two 32 × 32 → 64 multiplies.
#[inline]
#[target_feature(enable = "neon")]
fn scramble(acc: &mut [uint64x2_t; 4], key: &[u8; 64]) {
    let (kc, _) = key.as_chunks::<16>();
    let prime = vdup_n_u32(SCRAMBLE_PRIME);
    for i in 0..4 {
        let a = acc[i];
        let a = veorq_u64(a, vshrq_n_u64::<47>(a));
        let a = veorq_u64(a, vreinterpretq_u64_u8(ld(&kc[i])));
        let hi = vmull_u32(vshrn_n_u64::<32>(a), prime);
        acc[i] = vmlal_u32(vshlq_n_u64::<32>(hi), vmovn_u64(a), prime);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn xxh3_long(data: &[u8], seed: u64) -> u64 {
    let secret = secret_for(seed);
    let mut acc = [vdupq_n_u64(0); 4];
    for (i, a) in acc.iter_mut().enumerate() {
        *a = vcombine_u64(
            vcreate_u64(INIT_ACC[2 * i]),
            vcreate_u64(INIT_ACC[2 * i + 1]),
        );
    }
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
    for (i, a) in acc.iter().enumerate() {
        out[2 * i] = vgetq_lane_u64::<0>(*a);
        out[2 * i + 1] = vgetq_lane_u64::<1>(*a);
    }
    merge_accs(&out, &secret, data.len())
}

const _: () = assert!(SECRET_LEN >= LAST_STRIPE_KEY + STRIPE);

#[target_feature(enable = "neon")]
pub(crate) unsafe fn xxh3_4088(data: &[u8; CHECKSUM_LEN], seed: u64) -> u64 {
    xxh3_long(data, seed)
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn xxh3_4096(data: &[u8; PAGE_LEN], seed: u64) -> u64 {
    xxh3_long(data, seed)
}

// ───────────────────────────── K4 ─────────────────────────────

#[target_feature(enable = "neon")]
pub(crate) unsafe fn validate_groups(page: &[u8; PAGE_LEN], p: &GroupCheck) -> bool {
    let Some((n, w)) = check_params(p) else {
        return false;
    };
    let g = n.div_ceil(16);
    let seven = vdupq_n_u8(7);
    let pos = ld(&POS);
    let flip = ld(&FLIP);
    let kheap = vdupq_n_u16(p.kheap_len);
    // Any non-zero byte of `bad` fails the page.
    let mut bad = vdupq_n_u8(0);
    // Lane 7 holds the previous group's last `kend` (`cp_len` before group 0).
    let mut prev = vdupq_n_u16(p.cp_len);
    let mut same = [0u64; 4];
    for gi in 0..g {
        let go = GROUPS_OFF + GROUP_SIZE * gi;
        let kinds = ld(chunk(page, go + G_KINDS));
        // Rule 1: kind codes 0, 1, 3, 4; bit 6 clear; hc at most 4.
        let code = vandq_u8(kinds, seven);
        let hc = vandq_u8(vshrq_n_u8::<3>(kinds), seven);
        bad = vorrq_u8(bad, vceqq_u8(code, vdupq_n_u8(2)));
        bad = vorrq_u8(bad, vcgeq_u8(code, vdupq_n_u8(5)));
        bad = vorrq_u8(bad, vtstq_u8(kinds, vdupq_n_u8(0x40)));
        bad = vorrq_u8(bad, vcgeq_u8(hc, vdupq_n_u8(5)));
        // Rule 2: stored head byte b holds key byte 3 − b, so the key bytes
        // past `valid = 4 − hc` are the stored bytes b < hc, which must be
        // zero after the sign flip.
        for (q, e) in EXPAND.iter().enumerate() {
            let h = veorq_u8(ld(chunk(page, go + 16 * q)), flip);
            let past = vcltq_u8(pos, vqtbl1q_u8(hc, ld(e)));
            bad = vorrq_u8(bad, vandq_u8(h, past));
        }
        // Rule 3: kend non-decreasing from the previous one, at most
        // kheap_len, and equal to the previous one for a short head.
        let k0 = vreinterpretq_u16_u8(ld(chunk(page, go + G_KEND)));
        let k1 = vreinterpretq_u16_u8(ld(chunk(page, go + G_KEND + 16)));
        let p0 = vextq_u16::<7>(prev, k0);
        let p1 = vextq_u16::<7>(k0, k1);
        prev = k1;
        let short0 = vtstq_u16(vmovl_u8(vget_low_u8(hc)), vdupq_n_u16(0xFF));
        let short1 = vtstq_u16(vmovl_u8(vget_high_u8(hc)), vdupq_n_u16(0xFF));
        for (k, pk, short) in [(k0, p0, short0), (k1, p1, short1)] {
            let mut b16 = vcltq_u16(k, pk);
            b16 = vorrq_u16(b16, vcgtq_u16(k, kheap));
            b16 = vorrq_u16(b16, vandq_u16(short, vmvnq_u16(vceqq_u16(k, pk))));
            bad = vorrq_u8(bad, vreinterpretq_u8_u16(b16));
        }
        // SAME_KEY bits, for rule 4.
        let m = u64::from(movemask(vtstq_u8(kinds, vdupq_n_u8(0x80))));
        same[gi / 4] |= m << (16 * (gi % 4));
    }
    // Rule 6: the unused lanes of the last group.
    let lanes = n - 16 * (g - 1);
    if lanes < 16 {
        let go = GROUPS_OFF + GROUP_SIZE * (g - 1);
        let unused = vcgeq_u8(ld(&IOTA), vdupq_n_u8(lanes as u8));
        let kinds = ld(chunk(page, go + G_KINDS));
        let tags = ld(chunk(page, go + G_TAGS));
        bad = vorrq_u8(bad, vandq_u8(vorrq_u8(kinds, tags), unused));
        let u0 = vreinterpretq_u16_u8(vzip1q_u8(unused, unused));
        let u1 = vreinterpretq_u16_u8(vzip2q_u8(unused, unused));
        let k0 = vreinterpretq_u16_u8(ld(chunk(page, go + G_KEND)));
        let k1 = vreinterpretq_u16_u8(ld(chunk(page, go + G_KEND + 16)));
        for (k, u) in [(k0, u0), (k1, u1)] {
            let ne = vmvnq_u16(vceqq_u16(k, kheap));
            bad = vorrq_u8(bad, vreinterpretq_u8_u16(vandq_u16(ne, u)));
        }
        let pad = vreinterpretq_u8_u32(vdupq_n_u32(0x7FFF_FFFF));
        for (q, e) in EXPAND.iter().enumerate() {
            let h = ld(chunk(page, go + 16 * q));
            let u = vqtbl1q_u8(unused, ld(e));
            bad = vorrq_u8(bad, vandq_u8(vmvnq_u8(vceqq_u8(h, pad)), u));
        }
    }
    // Rule 7: the hint line.
    let want = hints_want(page, n);
    for q in 0..4 {
        let have = ld(chunk(page, HINTS_OFF + 16 * q));
        bad = vorrq_u8(bad, vmvnq_u8(vceqq_u8(have, ld(chunk(&want, 16 * q)))));
    }
    // Rule 5's kend: the last entry's kend fills the key heap.
    let last = n - 1;
    let at = GROUPS_OFF + GROUP_SIZE * (last / 16) + G_KEND + 2 * (last % 16);
    if vmaxvq_u8(bad) != 0 || u16::from_le_bytes([page[at], page[at + 1]]) != p.kheap_len {
        return false;
    }
    // Rules 4 and 5 on the seq column.
    seq_rules(page, usize::from(p.seq_off), n, w, p.seq_span, &same)
}

// ───────────────────────────── K10 ─────────────────────────────

#[target_feature(enable = "neon")]
pub(crate) unsafe fn heads16(raw: &[u8; 64], valid: &[u8; 16], lanes: usize) -> [u8; 64] {
    let v = vminq_u8(ld(valid), vdupq_n_u8(4));
    let live = vcltq_u8(ld(&IOTA), vdupq_n_u8(lanes.min(16) as u8));
    let pos = ld(&POS);
    let flip = ld(&FLIP);
    let pad = vreinterpretq_u8_u32(vdupq_n_u32(0x7FFF_FFFF));
    let mut out = [0u8; 64];
    let (rc, _) = raw.as_chunks::<16>();
    let (oc, _) = out.as_chunks_mut::<16>();
    for q in 0..4 {
        let e = ld(&EXPAND[q]);
        // Key bytes at positions below `valid`, then reversed per lane
        // (big-endian), sign-flipped, and padding where the lane is unused.
        let keep = vcltq_u8(pos, vqtbl1q_u8(v, e));
        let h = veorq_u8(vrev32q_u8(vandq_u8(ld(&rc[q]), keep)), flip);
        st(&mut oc[q], vbslq_u8(vqtbl1q_u8(live, e), h, pad));
    }
    out
}

// ───────────────────────────── K11 ─────────────────────────────

#[target_feature(enable = "neon")]
pub(crate) unsafe fn prefix_sum_u16(lens: &[u16], start: u16, out: &mut [u16]) {
    let (lc, lt) = lens.as_chunks::<8>();
    let (oc, ot) = out.as_chunks_mut::<8>();
    let z = vdupq_n_u16(0);
    let mut carry = vdupq_n_u16(start);
    for (l, o) in lc.iter().zip(oc.iter_mut()) {
        // SAFETY: `l` is 8 readable `u16`s; vld1q_u16 needs `u16` alignment,
        // which `&[u16; 8]` has.
        let mut x = unsafe { vld1q_u16(l.as_ptr()) };
        x = vaddq_u16(x, vextq_u16::<7>(z, x));
        x = vaddq_u16(x, vextq_u16::<6>(z, x));
        x = vaddq_u16(x, vextq_u16::<4>(z, x));
        x = vaddq_u16(x, carry);
        // SAFETY: `o` is 8 writable `u16`s, `u16`-aligned.
        unsafe { vst1q_u16(o.as_mut_ptr(), x) };
        carry = vdupq_laneq_u16::<7>(x);
    }
    let mut acc = vgetq_lane_u16::<0>(carry);
    for (o, &l) in ot.iter_mut().zip(lt) {
        acc = acc.wrapping_add(l);
        *o = acc;
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn prefix_sum_u32(lens: &[u32], start: u32, out: &mut [u32]) {
    let (lc, lt) = lens.as_chunks::<4>();
    let (oc, ot) = out.as_chunks_mut::<4>();
    let z = vdupq_n_u32(0);
    let mut carry = vdupq_n_u32(start);
    for (l, o) in lc.iter().zip(oc.iter_mut()) {
        // SAFETY: `l` is 4 readable `u32`s, `u32`-aligned.
        let mut x = unsafe { vld1q_u32(l.as_ptr()) };
        x = vaddq_u32(x, vextq_u32::<3>(z, x));
        x = vaddq_u32(x, vextq_u32::<2>(z, x));
        x = vaddq_u32(x, carry);
        // SAFETY: `o` is 4 writable `u32`s, `u32`-aligned.
        unsafe { vst1q_u32(o.as_mut_ptr(), x) };
        carry = vdupq_laneq_u32::<3>(x);
    }
    let mut acc = vgetq_lane_u32::<0>(carry);
    for (o, &l) in ot.iter_mut().zip(lt) {
        acc = acc.wrapping_add(l);
        *o = acc;
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn leaf_position_sum(run: &[u8; 16], k: usize) -> u32 {
    let live = vcltq_u8(ld(&IOTA), vdupq_n_u8(k.min(16) as u8));
    u32::from(vaddlvq_u8(vandq_u8(ld(run), live)))
}

// ───────────────────────────── K12 ─────────────────────────────

/// `seqs[0..2] − base`.
#[inline]
#[target_feature(enable = "neon")]
fn rebased(s: &[u64; 2], base: uint64x2_t) -> uint64x2_t {
    // SAFETY: `s` is 2 readable `u64`s, `u64`-aligned.
    vsubq_u64(unsafe { vld1q_u64(s.as_ptr()) }, base)
}

/// Eight rebased seqs narrowed to their low 32 bits.
#[inline]
#[target_feature(enable = "neon")]
fn narrow8_u32(s: &[u64; 8], base: uint64x2_t) -> (uint32x4_t, uint32x4_t) {
    let (p, _) = s.as_chunks::<2>();
    let a = vcombine_u32(
        vmovn_u64(rebased(&p[0], base)),
        vmovn_u64(rebased(&p[1], base)),
    );
    let b = vcombine_u32(
        vmovn_u64(rebased(&p[2], base)),
        vmovn_u64(rebased(&p[3], base)),
    );
    (a, b)
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn seq_column(seqs: &[u64], base: u64, width: usize, out: &mut [u8]) {
    let bv = vdupq_n_u64(base);
    let done = match width {
        8 => {
            let (sc, _) = seqs.as_chunks::<2>();
            let (oc, _) = out.as_chunks_mut::<16>();
            for (s, o) in sc.iter().zip(oc.iter_mut()) {
                st(o, vreinterpretq_u8_u64(rebased(s, bv)));
            }
            2 * sc.len()
        }
        4 => {
            let (sc, _) = seqs.as_chunks::<4>();
            let (oc, _) = out.as_chunks_mut::<16>();
            for (s, o) in sc.iter().zip(oc.iter_mut()) {
                let (p, _) = s.as_chunks::<2>();
                let v = vcombine_u32(vmovn_u64(rebased(&p[0], bv)), vmovn_u64(rebased(&p[1], bv)));
                st(o, vreinterpretq_u8_u32(v));
            }
            4 * sc.len()
        }
        2 => {
            let (sc, _) = seqs.as_chunks::<8>();
            let (oc, _) = out.as_chunks_mut::<16>();
            for (s, o) in sc.iter().zip(oc.iter_mut()) {
                let (a, b) = narrow8_u32(s, bv);
                st(
                    o,
                    vreinterpretq_u8_u16(vcombine_u16(vmovn_u32(a), vmovn_u32(b))),
                );
            }
            8 * sc.len()
        }
        1 => {
            let (sc, _) = seqs.as_chunks::<8>();
            let (oc, _) = out.as_chunks_mut::<8>();
            for (s, o) in sc.iter().zip(oc.iter_mut()) {
                let (a, b) = narrow8_u32(s, bv);
                st_half(o, vmovn_u16(vcombine_u16(vmovn_u32(a), vmovn_u32(b))));
            }
            8 * sc.len()
        }
        _ => return,
    };
    for (o, &s) in out[done * width..]
        .chunks_exact_mut(width)
        .zip(&seqs[done..])
    {
        o.copy_from_slice(&s.wrapping_sub(base).to_le_bytes()[..width]);
    }
}

// ───────────────────────────── K13 ─────────────────────────────

#[target_feature(enable = "neon")]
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
            // The last 16 bytes, overlapping the previous store.
            st(chunk_mut(d, len - 16), ld(chunk(src, len - 16)));
        }
    } else if len >= 8 {
        d[..8].copy_from_slice(&src[..8]);
        d[len - 8..].copy_from_slice(&src[len - 8..]);
    } else if len >= 4 {
        d[..4].copy_from_slice(&src[..4]);
        d[len - 4..].copy_from_slice(&src[len - 4..]);
    } else {
        d.copy_from_slice(src);
    }
}

// ───────────────────────────── K15 ─────────────────────────────

#[target_feature(enable = "neon")]
pub(crate) unsafe fn wanted_pages(select: &[u64; 4], rend: &[u8]) -> u64 {
    wanted_pages_words(select, rend)
}
