//! NEON kernels of the `GB2` page (slice 035). Each is an `unsafe fn` with
//! `#[target_feature(enable = "neon")]`, for the kernel table only; its
//! scalar reference and documented semantics are in [`super`].
//!
//! All `unsafe` here is four load and store helpers over fixed-size arrays.

use core::arch::aarch64::*;

use super::{
    BLOCK, CHECKSUM_LEN, FLAG_ALL_PLAIN, FLAG_HAS_LARGE, FLAG_HAS_RUN, FLAG_HAS_TOMBSTONE,
    FLAG_UNIQUE_KEYS, FULL_BLOCKS, G_KEND, G_KINDS, G_TAGS, GROUP_SIZE, GROUPS_OFF, GroupCheck,
    HINTS_OFF, HeadOrder, INDEX_RUN_MAX, INIT_ACC, KIND_PACKED_RUN, LARGE_REF_LEN, LAST_STRIPE_KEY,
    MAX_ENTRIES, MAX_RUN_BYTES, PACKED_KIND_LUT, PAGE_LEN, RUN_VALUE_MAX, SCRAMBLE_KEY,
    SCRAMBLE_PRIME, SECRET_LEN, STRIPE, TAIL_STRIPES, ValueCheck, ValueRole, ValueSummary,
    check_params, hints_want, merge_accs, role_limits, secret_for, seq_rules, value_params,
    vend_source, wanted_pages_words,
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
// The reference XXH3 NEON layout (D03 §9.2: `umull` pairs per 16 B half):
// lanes 0 to 5 in three NEON vectors, lanes 6 and 7 in general registers,
// so the integer pipes take a quarter of the work while the vector pipes
// take the rest. Per stripe, each lane's contribution `d[i ^ 1] + lo32(d ^
// k) × hi32(d ^ k)` is formed off the accumulator chain (`umlal` into the
// swapped data), then added to the accumulator: the chain is one add per
// stripe, and two accumulator sets halve it again. Vectors 0 and 1 are unzipped together (`uzp1`/`uzp2`) so one
// pair of instructions yields the low and high halves of four lanes.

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
        // Rule 1: kind codes 0 to 5 (slice CB: 2 and 5 are the packed
        // kinds); bit 6 clear; hc at most 4.
        let code = vandq_u8(kinds, seven);
        let hc = vandq_u8(vshrq_n_u8::<3>(kinds), seven);
        bad = vorrq_u8(bad, vcgtq_u8(code, vdupq_n_u8(KIND_PACKED_RUN)));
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

/// Bit weights 1 to 128 of 8 lanes, one per `u16` lane's low byte.
const BIT_WEIGHTS16: [u8; 16] = [1, 0, 2, 0, 4, 0, 8, 0, 16, 0, 32, 0, 64, 0, 128, 0];
/// Lane index of 8 `u16` lanes, as bytes.
const IOTA16: [u8; 16] = [0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0];

/// An 8-lane `u16` mask (each 0 or all ones) to 8 bits.
#[inline]
#[target_feature(enable = "neon")]
fn movemask16(m: uint16x8_t) -> u8 {
    let w = vreinterpretq_u16_u8(ld(&BIT_WEIGHTS16));
    // At most 255: each weight is one bit of the low byte.
    vaddvq_u16(vandq_u16(m, w)) as u8
}

/// A `u16` lane mask widened to two `u32` lane masks (lanes 0-3, 4-7).
#[inline]
#[target_feature(enable = "neon")]
fn widen_mask(m: uint16x8_t) -> [uint32x4_t; 2] {
    let s = vreinterpretq_s16_u16(m);
    [
        vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(s))),
        vreinterpretq_u32_s32(vmovl_high_s16(s)),
    ]
}

/// K17 ([`super::value_rules`]): the plain pass, which also looks for a
/// packed kind code; a page with one (slice CB: a codec-1 page) is run
/// again by the packed pass. A codec-0 page costs the plain pass and one
/// table lookup per group.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn value_rules(page: &[u8; PAGE_LEN], p: &ValueCheck) -> ValueSummary {
    let (plain, packed) = value_rules_k::<false, true>(page, p);
    if packed {
        value_rules_k::<true, false>(page, p).0
    } else {
        plain
    }
}

/// K17 on a codec-0 page ([`super::value_rules_plain`]).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn value_rules_plain(page: &[u8; PAGE_LEN], p: &ValueCheck) -> ValueSummary {
    value_rules_k::<false, false>(page, p).0
}

/// K17 on a codec-1 page: [`super::value_rules`] without the plain pass.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn value_rules_packed(page: &[u8; PAGE_LEN], p: &ValueCheck) -> ValueSummary {
    value_rules_k::<true, false>(page, p).0
}

/// K17's one loop. `PACKED`: codes 2 and 5 are value classes (slice CB,
/// [`super::value_rules`]); otherwise they break rule 3 and the loop is
/// `main`'s, op for op ([`super::value_rules_plain`]). `DETECT` (plain
/// only): the second result is whether a kinds byte of the groups read,
/// live or not, has code 2 or 5 (a superset of the live lanes, so `false`
/// means the plain summary is the packed one).
#[inline]
#[target_feature(enable = "neon")]
fn value_rules_k<const PACKED: bool, const DETECT: bool>(
    page: &[u8; PAGE_LEN],
    p: &ValueCheck,
) -> (ValueSummary, bool) {
    let Some(n) = value_params(p) else {
        return (ValueSummary::FAIL, false);
    };
    let (c, o) = role_limits(p.role);
    // Slice 060: a page without a `vend` column reads a zero block.
    let (vsrc, vend_off) = vend_source(page, p);
    let rend_off = usize::from(p.rend_off);
    let vheap_off = usize::from(p.vheap_off);
    let z16 = vdupq_n_u16(0);
    let (cv, ov) = (vdupq_n_u16(c), vdupq_n_u16(o));
    let vheap = vdupq_n_u16(p.vheap_len);
    let iota = vreinterpretq_u16_u8(ld(&IOTA16));
    // Any non-zero lane fails the page (after the live mask).
    let mut bad = z16;
    // Flag accumulators: any live lane with the property.
    let (mut same_any, mut fancy_any) = (z16, z16);
    let (mut tomb_any, mut large_any, mut run_any, mut not_run_any) = (z16, z16, z16, z16);
    let mut large = [0u64; 4];
    // Lane 7 holds the previous `vend`; lane 3 the previous `rend`.
    let mut vprev = z16;
    let mut rprev = vdupq_n_u32(0);
    // `DETECT`: any kinds byte with code 2 or 5.
    let lut = ld(&PACKED_KIND_LUT);
    let mut packed_any = vdupq_n_u8(0);
    for gi in 0..n.div_ceil(16) {
        let go = GROUPS_OFF + GROUP_SIZE * gi;
        let kinds = ld(chunk(page, go + G_KINDS));
        if DETECT {
            let code8 = vandq_u8(kinds, vdupq_n_u8(7));
            packed_any = vorrq_u8(packed_any, vqtbl1q_u8(lut, code8));
        }
        for half in 0..2 {
            let base = 16 * gi + 8 * half;
            if base >= n {
                break;
            }
            let k = vmovl_u8(if half == 0 {
                vget_low_u8(kinds)
            } else {
                vget_high_u8(kinds)
            });
            let idx = vaddq_u16(iota, vdupq_n_u16(base as u16));
            let live = vcltq_u16(idx, vdupq_n_u16(n as u16));
            let code = vandq_u16(k, vdupq_n_u16(7));
            let same = vtstq_u16(k, vdupq_n_u16(0x80));
            let is0 = vceqq_u16(code, z16);
            let is1 = vceqq_u16(code, vdupq_n_u16(1));
            let is3 = vceqq_u16(code, vdupq_n_u16(3));
            // The run values: code 4, and with `PACKED` code 5 (slice CB:
            // `code & 6 == 4`).
            let isrun = if PACKED {
                vceqq_u16(vandq_u16(code, vdupq_n_u16(6)), vdupq_n_u16(4))
            } else {
                vceqq_u16(code, vdupq_n_u16(4))
            };
            // Rule 1.
            let v = vreinterpretq_u16_u8(ld(chunk(vsrc, vend_off + 2 * base)));
            let vp = vextq_u16::<7>(vprev, v);
            vprev = v;
            let vlen = vsubq_u16(v, vp);
            let mut b = vorrq_u16(vcltq_u16(v, vp), vcgtq_u16(v, vheap));
            // Rule 2: the step, per `u32` lane, against the kind and limit.
            let lim = vbslq_u16(same, ov, cv);
            let step_bad = if rend_off != 0 {
                let at = rend_off + 4 * base;
                let r0 = vreinterpretq_u32_u8(ld(chunk(page, at)));
                // Lanes 4-7 exist only when entry base + 4 does: past the
                // last entry they could pass the page.
                let r1 = if base + 4 < n {
                    vreinterpretq_u32_u8(ld(chunk(page, at + 16)))
                } else {
                    vdupq_n_u32(0)
                };
                let rp0 = vextq_u32::<3>(rprev, r0);
                let rp1 = vextq_u32::<3>(r0, r1);
                rprev = r1;
                let run = widen_mask(isrun);
                let rr = [(r0, rp0), (r1, rp1)];
                let mut sb = [vdupq_n_u32(0); 2];
                if PACKED {
                    // Slice CB (F5): a kind 5 step is in `2..=65,535`: a
                    // step at or under `max(lim, 1)` is bad, and so is one
                    // above 65,535; a kind 4 step's bounds are `lim` and
                    // 65,536.
                    let is5 = vceqq_u16(code, vdupq_n_u16(5));
                    let floor = vmaxq_u16(lim, vandq_u16(is5, vdupq_n_u16(1)));
                    let lim32 = [vmovl_u16(vget_low_u16(floor)), vmovl_high_u16(floor)];
                    let five = widen_mask(is5);
                    for j in 0..2 {
                        let (r, rp) = rr[j];
                        let step = vsubq_u32(r, rp);
                        let order =
                            vorrq_u32(vcltq_u32(r, rp), vcgtq_u32(r, vdupq_n_u32(MAX_RUN_BYTES)));
                        // `RUN_VALUE_MAX` less 1 on a kind 5 lane (its mask
                        // is all ones, so the add subtracts one).
                        let cap = vaddq_u32(vdupq_n_u32(RUN_VALUE_MAX), five[j]);
                        let run_bad = vorrq_u32(vcgtq_u32(step, cap), vcleq_u32(step, lim32[j]));
                        let other_bad = vtstq_u32(step, step);
                        sb[j] = vorrq_u32(order, vbslq_u32(run[j], run_bad, other_bad));
                    }
                } else {
                    let lim32 = [vmovl_u16(vget_low_u16(lim)), vmovl_high_u16(lim)];
                    for j in 0..2 {
                        let (r, rp) = rr[j];
                        let step = vsubq_u32(r, rp);
                        let order =
                            vorrq_u32(vcltq_u32(r, rp), vcgtq_u32(r, vdupq_n_u32(MAX_RUN_BYTES)));
                        // A run: 1 ≤ step ≤ 65,536 and step > lim (lim ≥ 0,
                        // so the second also rules out 0).
                        let run_bad = vorrq_u32(
                            vcgtq_u32(step, vdupq_n_u32(RUN_VALUE_MAX)),
                            vcleq_u32(step, lim32[j]),
                        );
                        let other_bad = vtstq_u32(step, step);
                        sb[j] = vorrq_u32(order, vbslq_u32(run[j], run_bad, other_bad));
                    }
                }
                vcombine_u16(vmovn_u32(sb[0]), vmovn_u32(sb[1]))
            } else {
                // No run bytes: every step is 0, which no run allows.
                isrun
            };
            b = vorrq_u16(b, step_bad);
            // Rule 3.
            let rule3 = match p.role {
                ValueRole::Key { .. } if PACKED => {
                    // `vlen` in `vmin..=vmax`: codes 0 and 2 (`code & 5 ==
                    // 0`) up to `lim`, code 2 from 2 (slice CB, F5, F8);
                    // code 3 exactly 16; codes 1, 4 and 5 exactly 0. Codes
                    // 6 and 7 are unknown.
                    let is2 = vceqq_u16(code, vdupq_n_u16(2));
                    let inl = vceqq_u16(vandq_u16(code, vdupq_n_u16(5)), z16);
                    let t16 = vandq_u16(is3, vdupq_n_u16(LARGE_REF_LEN));
                    let vmax = vbslq_u16(inl, lim, t16);
                    let vmin = vbslq_u16(is2, vdupq_n_u16(2), t16);
                    let x = vorrq_u16(vcgtq_u16(vlen, vmax), vcltq_u16(vlen, vmin));
                    vorrq_u16(x, vcgtq_u16(code, vdupq_n_u16(5)))
                }
                ValueRole::Key { .. } => {
                    // `isrun` is code 4 here.
                    let nz = vtstq_u16(vlen, vlen);
                    let mut x = vandq_u16(is0, vcgtq_u16(vlen, lim));
                    x = vorrq_u16(x, vandq_u16(vorrq_u16(is1, isrun), nz));
                    let not16 = vmvnq_u16(vceqq_u16(vlen, vdupq_n_u16(LARGE_REF_LEN)));
                    x = vorrq_u16(x, vandq_u16(is3, not16));
                    let known = vorrq_u16(vorrq_u16(is0, is1), vorrq_u16(is3, isrun));
                    vorrq_u16(x, vmvnq_u16(known))
                }
                ValueRole::Index0 => {
                    let want = vshlq_n_u16::<1>(vaddq_u16(idx, vdupq_n_u16(1)));
                    let pairs = vreinterpretq_u16_u8(ld(chunk(page, vheap_off + 2 * base)));
                    let run = vandq_u16(pairs, vdupq_n_u16(0xFF));
                    let front = vshrq_n_u16::<8>(pairs);
                    let max = vdupq_n_u16(u16::from(INDEX_RUN_MAX));
                    let mut x = vmvnq_u16(vandq_u16(is0, vceqq_u16(v, want)));
                    x = vorrq_u16(x, vcgtq_u16(run, max));
                    x = vorrq_u16(x, vceqq_u16(front, z16));
                    vorrq_u16(x, vcgtq_u16(front, max))
                }
                ValueRole::IndexUpper => vmvnq_u16(vandq_u16(is0, vceqq_u16(v, z16))),
            };
            b = vorrq_u16(b, rule3);
            bad = vorrq_u16(bad, vandq_u16(b, live));
            // The flags.
            let later = vandq_u16(live, vcgeq_u16(idx, vdupq_n_u16(1)));
            same_any = vorrq_u16(same_any, vandq_u16(same, later));
            let fancy = vtstq_u16(k, vdupq_n_u16(0x3F));
            fancy_any = vorrq_u16(fancy_any, vandq_u16(fancy, live));
            tomb_any = vorrq_u16(tomb_any, vandq_u16(is1, live));
            let big = vandq_u16(is3, live);
            large_any = vorrq_u16(large_any, big);
            large[base / 64] |= u64::from(movemask16(big)) << (base % 64);
            run_any = vorrq_u16(run_any, vandq_u16(isrun, live));
            not_run_any = vorrq_u16(not_run_any, vandq_u16(vmvnq_u16(isrun), live));
        }
    }
    let any = |m: uint16x8_t| vmaxvq_u16(m) != 0;
    let mut flags = 0u16;
    if !any(same_any) {
        flags |= FLAG_UNIQUE_KEYS;
    }
    if !any(fancy_any) {
        flags |= FLAG_ALL_PLAIN;
    }
    if any(tomb_any) {
        flags |= FLAG_HAS_TOMBSTONE;
    }
    if any(large_any) {
        flags |= FLAG_HAS_LARGE;
    }
    if any(run_any) {
        flags |= FLAG_HAS_RUN;
    }
    let last_vend = u16::from_le_bytes(*chunk::<2>(vsrc, vend_off + 2 * (n - 1)));
    let run_len = if rend_off != 0 {
        u32::from_le_bytes(*chunk::<4>(page, rend_off + 4 * (n - 1)))
    } else {
        0
    };
    let summary = ValueSummary {
        ok: !any(bad) && last_vend == p.vheap_len,
        flags,
        all_run: !any(not_run_any),
        run_len,
        large,
    };
    (summary, DETECT && vmaxvq_u8(packed_any) != 0)
}
