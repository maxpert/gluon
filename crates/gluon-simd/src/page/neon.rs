//! NEON kernels of the `GB2` page. Each is an `unsafe fn` with
//! `#[target_feature(enable = "neon")]`, for the kernel table only; its scalar
//! reference and documented semantics are in [`super`].
//!
//! All `unsafe` here is loads and stores over fixed-size arrays.

use core::arch::aarch64::*;

use super::{
    BLOCK, CHECKSUM_LEN, FULL_BLOCKS, G_KEND, G_KINDS, G_RESERVED, GROUP_SIZE, GROUPS_OFF,
    GroupCheck, HINTS_OFF, HeadOrder, INIT_ACC, KINDS_ZERO, LAST_STRIPE_KEY, MAX_ENTRIES, PAGE_LEN,
    SCRAMBLE_KEY, SCRAMBLE_PRIME, SECRET_LEN, STRIPE, TAIL_STRIPES, ValueCheck, check_params,
    hints_want, merge_accs, secret_for, seq_rules, value_params,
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
//
// The reference XXH3 NEON layout (`umull` pairs per 16 B half): lanes 0 to 5
// in three NEON vectors, lanes 6 and 7 in general registers, so the integer
// pipes take a quarter of the work while the vector pipes take the rest. Per
// stripe, each lane's contribution `d[i ^ 1] + lo32(d ^ k) × hi32(d ^ k)` is
// formed off the accumulator chain (`umlal` into the swapped data), then added
// to the accumulator: the chain is one add per stripe, and two accumulator
// sets halve it again. Vectors 0 and 1 are unzipped together (`uzp1`/`uzp2`)
// so one pair of instructions yields the low and high halves of four lanes.

/// The eight XXH3 accumulators: lanes 0 to 5 as vectors, 6 and 7 scalar.
#[derive(Clone, Copy)]
struct Acc {
    v: [uint64x2_t; 3],
    s: [u64; 2],
}

/// Lane `i` of a stripe or key, as a little-endian `u64`.
#[inline(always)]
fn lane(b: &[u8; 64], i: usize) -> u64 {
    u64::from_le_bytes(*chunk::<8>(b, 8 * i))
}

/// One stripe: `acc[i ^ 1] += d[i]`, `acc[i] += lo32(d ^ k) × hi32(d ^ k)`.
#[inline]
#[target_feature(enable = "neon")]
fn accumulate(acc: &mut Acc, input: &[u8; 64], key: &[u8; 64]) {
    let (ic, _) = input.as_chunks::<16>();
    let (kc, _) = key.as_chunks::<16>();
    // Lanes 0 to 3: two vectors, unzipped together.
    let d0 = vreinterpretq_u64_u8(ld(&ic[0]));
    let d1 = vreinterpretq_u64_u8(ld(&ic[1]));
    let dk0 = veorq_u64(d0, vreinterpretq_u64_u8(ld(&kc[0])));
    let dk1 = veorq_u64(d1, vreinterpretq_u64_u8(ld(&kc[1])));
    let uzp = vuzpq_u32(vreinterpretq_u32_u64(dk0), vreinterpretq_u32_u64(dk1));
    let (lo, hi) = (uzp.0, uzp.1);
    let s0 = vmlal_u32(vextq_u64::<1>(d0, d0), vget_low_u32(lo), vget_low_u32(hi));
    let s1 = vmlal_high_u32(vextq_u64::<1>(d1, d1), lo, hi);
    acc.v[0] = vaddq_u64(acc.v[0], s0);
    acc.v[1] = vaddq_u64(acc.v[1], s1);
    // Lanes 4 and 5: one vector.
    let d2 = vreinterpretq_u64_u8(ld(&ic[2]));
    let dk2 = veorq_u64(d2, vreinterpretq_u64_u8(ld(&kc[2])));
    let s2 = vmlal_u32(
        vextq_u64::<1>(d2, d2),
        vmovn_u64(dk2),
        vshrn_n_u64::<32>(dk2),
    );
    acc.v[2] = vaddq_u64(acc.v[2], s2);
    // Lanes 6 and 7: general registers.
    let (d6, d7) = (lane(input, 6), lane(input, 7));
    let (dk6, dk7) = (d6 ^ lane(key, 6), d7 ^ lane(key, 7));
    acc.s[0] = acc.s[0]
        .wrapping_add(d7)
        .wrapping_add((dk6 & 0xFFFF_FFFF) * (dk6 >> 32));
    acc.s[1] = acc.s[1]
        .wrapping_add(d6)
        .wrapping_add((dk7 & 0xFFFF_FFFF) * (dk7 >> 32));
}

/// `acc = (acc ^ (acc >> 47) ^ key) × PRIME32_1`, the vector lanes' 64-bit
/// product built from two 32 × 32 → 64 multiplies.
#[inline]
#[target_feature(enable = "neon")]
fn scramble(acc: &mut Acc, key: &[u8; 64]) {
    let (kc, _) = key.as_chunks::<16>();
    let prime = vdup_n_u32(SCRAMBLE_PRIME);
    for (a, k) in acc.v.iter_mut().zip(kc) {
        let x = veorq_u64(*a, vshrq_n_u64::<47>(*a));
        let x = veorq_u64(x, vreinterpretq_u64_u8(ld(k)));
        let hi = vmull_u32(vshrn_n_u64::<32>(x), prime);
        *a = vmlal_u32(vshlq_n_u64::<32>(hi), vmovn_u64(x), prime);
    }
    for (j, s) in acc.s.iter_mut().enumerate() {
        let x = *s ^ (*s >> 47) ^ lane(key, 6 + j);
        *s = x.wrapping_mul(u64::from(SCRAMBLE_PRIME));
    }
}

/// `a += b`, lane by lane; `b = 0`.
#[inline]
#[target_feature(enable = "neon")]
fn fold(a: &mut Acc, b: &mut Acc) {
    for (x, y) in a.v.iter_mut().zip(b.v.iter_mut()) {
        *x = vaddq_u64(*x, *y);
        *y = vdupq_n_u64(0);
    }
    for (x, y) in a.s.iter_mut().zip(b.s.iter_mut()) {
        *x = x.wrapping_add(*y);
        *y = 0;
    }
}

/// Two accumulator sets, even and odd stripes, halve the loop-carried
/// chain; they are folded before each scramble and at the end (stripe
/// contributions are plain sums mod 2⁶⁴, so the split changes no bit).
#[inline]
#[target_feature(enable = "neon")]
fn xxh3_long(data: &[u8], seed: u64) -> u64 {
    let secret = secret_for(seed);
    let mut a = Acc {
        v: [vdupq_n_u64(0); 3],
        s: [INIT_ACC[6], INIT_ACC[7]],
    };
    for (i, v) in a.v.iter_mut().enumerate() {
        *v = vcombine_u64(
            vcreate_u64(INIT_ACC[2 * i]),
            vcreate_u64(INIT_ACC[2 * i + 1]),
        );
    }
    let mut b = Acc {
        v: [vdupq_n_u64(0); 3],
        s: [0; 2],
    };
    for blk in 0..FULL_BLOCKS {
        let base = blk * BLOCK;
        for s in (0..BLOCK / STRIPE).step_by(2) {
            accumulate(
                &mut a,
                chunk(data, base + s * STRIPE),
                chunk(&secret, 8 * s),
            );
            accumulate(
                &mut b,
                chunk(data, base + (s + 1) * STRIPE),
                chunk(&secret, 8 * (s + 1)),
            );
        }
        fold(&mut a, &mut b);
        scramble(&mut a, chunk(&secret, SCRAMBLE_KEY));
    }
    let base = FULL_BLOCKS * BLOCK;
    for s in 0..TAIL_STRIPES {
        let acc = if s % 2 == 0 { &mut a } else { &mut b };
        accumulate(acc, chunk(data, base + s * STRIPE), chunk(&secret, 8 * s));
    }
    accumulate(
        &mut b,
        chunk(data, data.len() - STRIPE),
        chunk(&secret, LAST_STRIPE_KEY),
    );
    fold(&mut a, &mut b);
    let mut out = [0u64; 8];
    for (i, v) in a.v.iter().enumerate() {
        out[2 * i] = vgetq_lane_u64::<0>(*v);
        out[2 * i + 1] = vgetq_lane_u64::<1>(*v);
    }
    out[6] = a.s[0];
    out[7] = a.s[1];
    merge_accs(&out, &secret, data.len())
}

const _: () = assert!(SECRET_LEN >= LAST_STRIPE_KEY + STRIPE);

#[target_feature(enable = "neon")]
pub(crate) unsafe fn xxh3_4088(data: &[u8; CHECKSUM_LEN], seed: u64) -> u64 {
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
        // Rule 1: bits 0-2 and 6 clear; hc at most 4.
        let hc = vandq_u8(vshrq_n_u8::<3>(kinds), seven);
        bad = vorrq_u8(bad, vtstq_u8(kinds, vdupq_n_u8(KINDS_ZERO)));
        bad = vorrq_u8(bad, vcgeq_u8(hc, vdupq_n_u8(5)));
        // Rule 8.
        bad = vorrq_u8(bad, ld(chunk(page, go + G_RESERVED)));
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
        bad = vorrq_u8(bad, vandq_u8(kinds, unused));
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

// ───────────────────────────── K16 ─────────────────────────────

/// Four `u32` lane masks (each 0 or all ones) narrowed to 16 byte masks,
/// in lane order.
#[inline]
#[target_feature(enable = "neon")]
fn narrow_masks(m: [uint32x4_t; 4]) -> uint8x16_t {
    let a = vuzp1q_u16(vreinterpretq_u16_u32(m[0]), vreinterpretq_u16_u32(m[1]));
    let b = vuzp1q_u16(vreinterpretq_u16_u32(m[2]), vreinterpretq_u16_u32(m[3]));
    vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b))
}

/// Byte masks of the lanes `lo..hi` of a group (`lo ≤ hi ≤ 16`).
#[inline]
#[target_feature(enable = "neon")]
fn lanes_u8(lo: usize, hi: usize) -> uint8x16_t {
    let iota = ld(&IOTA);
    vandq_u8(
        vcgeq_u8(iota, vdupq_n_u8(lo as u8)),
        vcltq_u8(iota, vdupq_n_u8(hi as u8)),
    )
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn order_heads(page: &[u8; PAGE_LEN], n: usize) -> HeadOrder {
    if n == 0 || n > MAX_ENTRIES {
        return HeadOrder::FAIL;
    }
    let mut out = HeadOrder {
        ok: true,
        ties: [0; 4],
    };
    let mut bad = vdupq_n_u8(0);
    // Lane 3 holds the previous group's last head.
    let mut prev = vdupq_n_s32(0);
    for gi in 0..n.div_ceil(16) {
        let go = GROUPS_OFF + GROUP_SIZE * gi;
        let h = [
            vreinterpretq_s32_u8(ld(chunk(page, go))),
            vreinterpretq_s32_u8(ld(chunk(page, go + 16))),
            vreinterpretq_s32_u8(ld(chunk(page, go + 32))),
            vreinterpretq_s32_u8(ld(chunk(page, go + 48))),
        ];
        let p = [
            vextq_s32::<3>(prev, h[0]),
            vextq_s32::<3>(h[0], h[1]),
            vextq_s32::<3>(h[1], h[2]),
            vextq_s32::<3>(h[2], h[3]),
        ];
        prev = h[3];
        let lt = narrow_masks([
            vcltq_s32(h[0], p[0]),
            vcltq_s32(h[1], p[1]),
            vcltq_s32(h[2], p[2]),
            vcltq_s32(h[3], p[3]),
        ]);
        let gt = narrow_masks([
            vcgtq_s32(h[0], p[0]),
            vcgtq_s32(h[1], p[1]),
            vcgtq_s32(h[2], p[2]),
            vcgtq_s32(h[3], p[3]),
        ]);
        let eq = narrow_masks([
            vceqq_s32(h[0], p[0]),
            vceqq_s32(h[1], p[1]),
            vceqq_s32(h[2], p[2]),
            vceqq_s32(h[3], p[3]),
        ]);
        let same = vtstq_u8(ld(chunk(page, go + G_KINDS)), vdupq_n_u8(0x80));
        // Entries 1..n of this group.
        let live = lanes_u8(usize::from(gi == 0), (n - 16 * gi).min(16));
        bad = vorrq_u8(bad, vandq_u8(vorrq_u8(lt, vandq_u8(gt, same)), live));
        out.ties[gi / 4] |= u64::from(movemask(vandq_u8(eq, live))) << (16 * (gi % 4));
    }
    out.ok = vmaxvq_u8(bad) == 0;
    out
}

// ───────────────────────────── K17 ─────────────────────────────

/// Lane index of 8 `u16` lanes, as bytes.
const IOTA16: [u8; 16] = [0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0];

/// K17 ([`super::value_rules`]).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn value_rules(page: &[u8; PAGE_LEN], p: &ValueCheck) -> bool {
    let Some(n) = value_params(p) else {
        return false;
    };
    let vend_off = usize::from(p.vend_off);
    let (lim, vheap) = (vdupq_n_u16(p.limit), vdupq_n_u16(p.vheap_len));
    let iota = vreinterpretq_u16_u8(ld(&IOTA16));
    // Any non-zero lane fails the page (after the live mask).
    let mut bad = vdupq_n_u16(0);
    // Lane 7 holds the previous `vend`.
    let mut vprev = vdupq_n_u16(0);
    for base in (0..n).step_by(8) {
        let idx = vaddq_u16(iota, vdupq_n_u16(base as u16));
        let live = vcltq_u16(idx, vdupq_n_u16(n as u16));
        let v = vreinterpretq_u16_u8(ld(chunk(page, vend_off + 2 * base)));
        let vp = vextq_u16::<7>(vprev, v);
        vprev = v;
        let order = vorrq_u16(vcltq_u16(v, vp), vcgtq_u16(v, vheap));
        let b = vorrq_u16(order, vcgtq_u16(vsubq_u16(v, vp), lim));
        bad = vorrq_u16(bad, vandq_u16(b, live));
    }
    let last_vend = u16::from_le_bytes(*chunk::<2>(page, vend_off + 2 * (n - 1)));
    vmaxvq_u16(bad) == 0 && last_vend == p.vheap_len
}
