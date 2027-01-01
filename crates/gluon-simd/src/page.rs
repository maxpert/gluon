//! `GB2` page kernels (FORMAT.md §5.7). Comments and tests name them by
//! number: K1 the page checksum ([`xxh3_4088`]), K4 [`validate_groups`], K10
//! [`heads16`], K11 the prefix sum ([`prefix_sum_u16`]), K12 [`seq_column`],
//! K13 [`copy_slack`], K16 [`order_heads`], K17 [`value_rules`].
//!
//! Every public function in this module is the **scalar reference** of one
//! kernel: it defines the kernel's result for every input, and the
//! per-level entry points behind [`crate::Kernels`] must return exactly the
//! same thing. K2 (page seek) is a stage in `gluon-storage` built from the
//! existing `rank16_i32` and `mismatch` primitives, so it has no entry here.
//!
//! The page layout these kernels read is the `GB2` index page: the hint line at
//! `0x40` (16 × 4 bytes), then groups of 16 entries from `0x80`, 128 bytes
//! each: heads at `+0x00` (16 × 4 bytes, stored little-endian), 16 reserved
//! bytes at `+0x40`, `kend` at `+0x50` (16 × `u16` little-endian), `kinds`
//! at `+0x70` (16 × `u8`).
//!
//! The vector kernels live in [`neon`] (AArch64) and `x86` (SSE4.2 and
//! AVX2; the AVX-512 table reuses the AVX2 ones). Two pieces are shared
//! by every vector level as `#[inline(always)]` code, compiled into each
//! level's `#[target_feature]` frame:
//!
//! - K4's seq rules ([`seq_rules`]): one width-specialised pass over the
//!   seq column, whose loads are the column's own width;
//! - the XXH3 secret derivation and final merge of K1 ([`secret_for`],
//!   [`merge_accs`]), which are scalar in every implementation of XXH3.

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(crate) mod neon;

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;

use crate::SimdLevel;

/// Bytes K1 hashes for a page checksum: a page without its 8-byte
/// checksum field.
pub const CHECKSUM_LEN: usize = 4088;
/// Bytes of one page, checksum included.
pub const PAGE_LEN: usize = 4096;
/// End of a page's payload; the trailer starts here.
pub const PAYLOAD_END: usize = 0xFE8;
/// Stored bytes of an unused head lane or hint: `i32::MAX` little-endian.
pub const HEAD_PAD_BYTES: [u8; 4] = [0xFF, 0xFF, 0xFF, 0x7F];
/// Most entries of a page.
pub const MAX_ENTRIES: usize = 256;
/// For tests. Bytes of slack K13 may write past the end of a copy.
#[doc(hidden)]
pub const COPY_SLACK: usize = 32;

// Column positions of a page. Public so that the storage crate can assert
// at compile time that they equal its layout.
/// Offset of the 16 hints.
pub const HINTS_OFF: usize = 0x40;
/// Offset of group 0.
pub const GROUPS_OFF: usize = 0x80;
/// Bytes of one group of 16 entries.
pub const GROUP_SIZE: usize = 128;
/// Group-relative offset of the 16 reserved bytes, which are 0.
pub const G_RESERVED: usize = 0x40;
/// Group-relative offset of the key-end lanes.
pub const G_KEND: usize = 0x50;
/// Group-relative offset of the kinds lanes.
pub const G_KINDS: usize = 0x70;

// The `kinds` byte: bits 0-2 and 6 zero, bits 3-5 `4 − valid head bytes`, bit 7
// `SAME_KEY`. The kernels (K4, K16, K17, at every level) hard-code these values as
// literals or bit tricks (x86 reads `SAME_KEY` as the sign bit); the asserts below
// pin the constants to those values, and the storage crate pins its layout to the
// constants, so a layout change that the kernels miss does not compile.
/// Bits 0-2 and 6: always zero.
pub const KINDS_ZERO: u8 = 0x47;
/// Shift of the head-count field (`4 − valid head bytes`).
pub const KINDS_HC_SHIFT: u32 = 3;
/// Bits 3-5: the head-count field.
pub const KINDS_HC: u8 = 0x07 << KINDS_HC_SHIFT;
/// Bit 7: the entry's key equals the previous entry's.
pub const SAME_KEY: u8 = 0x80;

const _: () = {
    assert!(KINDS_ZERO == 0x47);
    assert!(KINDS_HC_SHIFT == 3 && KINDS_HC == 0x38);
    assert!(SAME_KEY == 0x80);
    assert!(HINTS_OFF == 0x40 && GROUPS_OFF == 0x80 && GROUP_SIZE == 128);
    assert!(G_RESERVED == 0x40 && G_KEND == 0x50 && G_KINDS == 0x70);
    assert!(PAYLOAD_END == 0xFE8 && MAX_ENTRIES == 256 && PAGE_LEN == 4096);
};

#[inline(always)]
fn rd16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

#[inline(always)]
pub(crate) fn rd64(b: &[u8], at: usize) -> u64 {
    let mut d = [0u8; 8];
    d.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(d)
}

// ───────────────────────────── K1 ─────────────────────────────

/// XXH3's default secret (the reference implementation's `kSecret`).
pub(crate) const SECRET_LEN: usize = 192;
const DEFAULT_SECRET: [u8; SECRET_LEN] = [
    0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
    0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
    0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
    0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
    0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb, 0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3,
    0x71, 0x64, 0x48, 0x97, 0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
    0xa8, 0xfa, 0x76, 0x3f, 0xe3, 0x9c, 0x34, 0x3f, 0xf9, 0xdc, 0xbb, 0xc7, 0xc7, 0x0b, 0x4f, 0x1d,
    0x8a, 0x51, 0xe0, 0x4b, 0xcd, 0xb4, 0x59, 0x31, 0xc8, 0x9f, 0x7e, 0xc9, 0xd9, 0x78, 0x73, 0x64,
    0xea, 0xc5, 0xac, 0x83, 0x34, 0xd3, 0xeb, 0xc3, 0xc5, 0x81, 0xa0, 0xff, 0xfa, 0x13, 0x63, 0xeb,
    0x17, 0x0d, 0xdd, 0x51, 0xb7, 0xf0, 0xda, 0x49, 0xd3, 0x16, 0x55, 0x26, 0x29, 0xd4, 0x68, 0x9e,
    0x2b, 0x16, 0xbe, 0x58, 0x7d, 0x47, 0xa1, 0xfc, 0x8f, 0xf8, 0xb8, 0xd1, 0x7a, 0xd0, 0x31, 0xce,
    0x45, 0xcb, 0x3a, 0x8f, 0x95, 0x16, 0x04, 0x28, 0xaf, 0xd7, 0xfb, 0xca, 0xbb, 0x4b, 0x40, 0x7e,
];

const PRIME32_1: u64 = 0x9E37_79B1;
const PRIME32_2: u64 = 0x85EB_CA77;
const PRIME32_3: u64 = 0xC2B2_AE3D;
const PRIME64_1: u64 = 0x9E37_79B1_85EB_CA87;
const PRIME64_2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const PRIME64_3: u64 = 0x1656_67B1_9E37_79F9;
const PRIME64_4: u64 = 0x85EB_CA77_C2B2_AE63;
const PRIME64_5: u64 = 0x27D4_EB2F_1656_67C5;

/// The multiplier of XXH3's scramble step (a 32-bit prime).
pub(crate) const SCRAMBLE_PRIME: u32 = PRIME32_1 as u32;

/// XXH3's initial accumulators.
pub(crate) const INIT_ACC: [u64; 8] = [
    PRIME32_3, PRIME64_1, PRIME64_2, PRIME64_3, PRIME64_4, PRIME32_2, PRIME64_5, PRIME32_1,
];

/// Bytes of one stripe, and of one block of 16 stripes.
pub(crate) const STRIPE: usize = 64;
pub(crate) const BLOCK: usize = 1024;
/// The shape of [`CHECKSUM_LEN`] bytes on XXH3's long path:
/// `(len − 1) / 1,024 = 3` full blocks (each 16 stripes, then a scramble),
/// then `((len − 1) − 3,072) / 64 = 15` stripes, then the last 64 bytes.
pub(crate) const FULL_BLOCKS: usize = 3;
pub(crate) const TAIL_STRIPES: usize = 15;
/// Offsets into the secret: the scramble key, the last stripe's key and
/// the merge keys.
pub(crate) const SCRAMBLE_KEY: usize = SECRET_LEN - STRIPE;
pub(crate) const LAST_STRIPE_KEY: usize = SECRET_LEN - STRIPE - 7;
const MERGE_KEY: usize = 11;

const _: () = {
    assert!((CHECKSUM_LEN - 1) / BLOCK == FULL_BLOCKS);
    assert!(((CHECKSUM_LEN - 1) - FULL_BLOCKS * BLOCK) / STRIPE == TAIL_STRIPES);
};

/// XXH3's secret for `seed`: each 16-byte word pair of the default secret,
/// the first plus `seed`, the second minus `seed` (0 gives the default).
#[inline(always)]
pub(crate) fn secret_for(seed: u64) -> [u8; SECRET_LEN] {
    let mut s = [0u8; SECRET_LEN];
    for i in 0..SECRET_LEN / 16 {
        let lo = rd64(&DEFAULT_SECRET, 16 * i).wrapping_add(seed);
        let hi = rd64(&DEFAULT_SECRET, 16 * i + 8).wrapping_sub(seed);
        s[16 * i..16 * i + 8].copy_from_slice(&lo.to_le_bytes());
        s[16 * i + 8..16 * i + 16].copy_from_slice(&hi.to_le_bytes());
    }
    s
}

#[inline(always)]
fn mul128_fold64(a: u64, b: u64) -> u64 {
    let p = u128::from(a) * u128::from(b);
    (p as u64) ^ ((p >> 64) as u64)
}

#[inline(always)]
fn avalanche(mut h: u64) -> u64 {
    h ^= h >> 37;
    h = h.wrapping_mul(0x1656_6791_9E37_79F9);
    h ^ (h >> 32)
}

/// XXH3's final merge of the eight accumulators of an input of `len`
/// bytes.
#[inline(always)]
pub(crate) fn merge_accs(acc: &[u64; 8], secret: &[u8; SECRET_LEN], len: usize) -> u64 {
    let mut r = (len as u64).wrapping_mul(PRIME64_1);
    for i in 0..4 {
        let k = MERGE_KEY + 16 * i;
        r = r.wrapping_add(mul128_fold64(
            acc[2 * i] ^ rd64(secret, k),
            acc[2 * i + 1] ^ rd64(secret, k + 8),
        ));
    }
    avalanche(r)
}

/// One stripe: 64 input bytes against 64 secret bytes.
#[inline(always)]
fn accumulate(acc: &mut [u64; 8], input: &[u8], key: &[u8]) {
    for i in 0..8 {
        let d = rd64(input, 8 * i);
        let dk = d ^ rd64(key, 8 * i);
        acc[i ^ 1] = acc[i ^ 1].wrapping_add(d);
        acc[i] = acc[i].wrapping_add((dk & 0xFFFF_FFFF).wrapping_mul(dk >> 32));
    }
}

#[inline(always)]
fn scramble(acc: &mut [u64; 8], secret: &[u8; SECRET_LEN]) {
    for (i, a) in acc.iter_mut().enumerate() {
        let mut v = *a;
        v ^= v >> 47;
        v ^= rd64(secret, SCRAMBLE_KEY + 8 * i);
        *a = v.wrapping_mul(PRIME32_1);
    }
}

/// XXH3-64's long path over `data` (4,088 bytes), scalar.
fn xxh3_long(data: &[u8], seed: u64) -> u64 {
    let secret = secret_for(seed);
    let mut acc = INIT_ACC;
    for b in 0..FULL_BLOCKS {
        for s in 0..BLOCK / STRIPE {
            accumulate(&mut acc, &data[b * BLOCK + s * STRIPE..], &secret[8 * s..]);
        }
        scramble(&mut acc, &secret);
    }
    for s in 0..TAIL_STRIPES {
        accumulate(
            &mut acc,
            &data[FULL_BLOCKS * BLOCK + s * STRIPE..],
            &secret[8 * s..],
        );
    }
    accumulate(
        &mut acc,
        &data[data.len() - STRIPE..],
        &secret[LAST_STRIPE_KEY..],
    );
    merge_accs(&acc, &secret, data.len())
}

/// **K1**, page checksum: XXH3-64 of exactly 4,088 bytes with `seed`.
///
/// The value is XXH3-64 as the `xxhash-rust` crate (and the reference
/// implementation) defines it: `xxh3_64_with_seed(data, seed)`. Inputs of
/// 4,088 bytes always take XXH3's long path, so the kernel has no length
/// branch. No alignment is required. SIMD never changes the value.
pub fn xxh3_4088(data: &[u8; CHECKSUM_LEN], seed: u64) -> u64 {
    xxh3_long(data, seed)
}

// ───────────────────────────── K4 ─────────────────────────────

/// The header numbers K4 needs, taken from the page's header by the
/// caller. The kernel trusts none of them: out-of-range values make it
/// return `false`, never read out of bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupCheck {
    /// Entries, `1..=256`.
    pub n: u16,
    /// `cp_len`: `kend[-1]`, the first suffix starts there.
    pub cp_len: u16,
    /// `kheap_len`: every `kend` is at most this, `kend[n-1]` equals it,
    /// and unused lanes hold it.
    pub kheap_len: u16,
    /// Offset of the seq column in the page; ignored when `seq_w` is 0.
    pub seq_off: u16,
    /// Bytes per seq delta: 0, 1, 2, 4 or 8.
    pub seq_w: u8,
    /// `seq_max − seq_base`: every delta is at most this, the smallest
    /// delta is 0 and the largest is exactly this.
    pub seq_span: u64,
}

/// The parameter checks every level makes first: `Some((n, seq_w))` when
/// the kernel may read the page.
#[inline(always)]
pub(crate) fn check_params(p: &GroupCheck) -> Option<(usize, usize)> {
    let n = usize::from(p.n);
    let w = usize::from(p.seq_w);
    if n == 0 || n > MAX_ENTRIES || !matches!(w, 0 | 1 | 2 | 4 | 8) {
        return None;
    }
    if w > 0 && usize::from(p.seq_off) + n * w > PAYLOAD_END {
        return None;
    }
    Some((n, w))
}

fn head_at(i: usize) -> usize {
    GROUPS_OFF + GROUP_SIZE * (i / 16) + 4 * (i % 16)
}

fn reserved_at(i: usize) -> usize {
    GROUPS_OFF + GROUP_SIZE * (i / 16) + G_RESERVED + i % 16
}

fn kend_at(i: usize) -> usize {
    GROUPS_OFF + GROUP_SIZE * (i / 16) + G_KEND + 2 * (i % 16)
}

fn kinds_at(i: usize) -> usize {
    GROUPS_OFF + GROUP_SIZE * (i / 16) + G_KINDS + i % 16
}

/// The hint line rule 7 requires: hint `j < ceil(n / 16)` is the head of
/// entry `min(16j + 15, n − 1)`, the others [`HEAD_PAD_BYTES`]. `n` is in
/// `1..=256`.
#[inline(always)]
pub(crate) fn hints_want(page: &[u8; PAGE_LEN], n: usize) -> [u8; 64] {
    let mut want = [0u8; 64];
    let g = n.div_ceil(16);
    for j in 0..16 {
        let h: [u8; 4] = if j < g {
            let at = head_at((16 * j + 15).min(n - 1));
            [page[at], page[at + 1], page[at + 2], page[at + 3]]
        } else {
            HEAD_PAD_BYTES
        };
        want[4 * j..4 * j + 4].copy_from_slice(&h);
    }
    want
}

/// K4's rules 4 and 5 on the seq column, for every level: each delta at
/// most `span`, a `SAME_KEY` entry (bit `i` of `same`) below the delta
/// before it, the smallest delta 0 and the largest `span`. The parameters
/// passed [`check_params`].
#[inline(always)]
pub(crate) fn seq_rules(
    page: &[u8; PAGE_LEN],
    seq_off: usize,
    n: usize,
    w: usize,
    span: u64,
    same: &[u64; 4],
) -> bool {
    match w {
        0 => {
            // Every delta is 0: the span must be 0, and no entry after the
            // first may claim to descend.
            let mut later = *same;
            later[0] &= !1;
            for (k, word) in later.iter_mut().enumerate() {
                let lo = 64 * k;
                if n <= lo {
                    *word = 0;
                } else if n - lo < 64 {
                    *word &= (1u64 << (n - lo)) - 1;
                }
            }
            span == 0 && later == [0; 4]
        }
        1 => seq_rules_w::<1>(page, seq_off, n, span, same),
        2 => seq_rules_w::<2>(page, seq_off, n, span, same),
        4 => seq_rules_w::<4>(page, seq_off, n, span, same),
        _ => seq_rules_w::<8>(page, seq_off, n, span, same),
    }
}

#[inline(always)]
fn seq_rules_w<const W: usize>(
    page: &[u8; PAGE_LEN],
    seq_off: usize,
    n: usize,
    span: u64,
    same: &[u64; 4],
) -> bool {
    let col = &page[seq_off..seq_off + n * W];
    let (deltas, _) = col.as_chunks::<W>();
    let mut ok = true;
    let mut lo = u64::MAX;
    let mut hi = 0u64;
    let mut prev = u64::MAX;
    for (i, d) in deltas.iter().enumerate() {
        let mut b = [0u8; 8];
        b[..W].copy_from_slice(d);
        let d = u64::from_le_bytes(b);
        let s = (same[i / 64] >> (i % 64)) & 1 == 1;
        // Entry 0 has prev = MAX, so its SAME_KEY bit never fails here
        // (the rule starts at i = 1); a delta of MAX at entry 0 is then
        // judged by the span rule alone.
        ok &= d <= span && !(s && i > 0 && d >= prev);
        lo = lo.min(d);
        hi = hi.max(d);
        prev = d;
    }
    ok && lo == 0 && hi == span
}

/// **K4**, page validate: the column rules that the page parser checks per
/// entry, over the hint line, the groups and the seq column of a page.
/// Returns `true` exactly when every rule below holds.
///
/// `false` without reading the page when the parameters are out of range:
/// `n` outside `1..=256`, `seq_w` not in {0, 1, 2, 4, 8}, or, when
/// `seq_w` is not 0, the seq column `seq_off .. seq_off + n × seq_w`
/// passing [`PAYLOAD_END`].
///
/// For each entry `i < n` (lane `i mod 16` of group `i / 16`), with `k` its
/// `kinds` byte, `hc = (k >> 3) & 7` and `valid = 4 − hc`:
/// 1. `k & 0x47` is 0; `hc ≤ 4`.
/// 2. The head's key bytes past `valid` are zero. (The key bytes of a
///    stored head `h` are the big-endian bytes of `u32::from_le_bytes(h) ^
///    0x8000_0000`.)
/// 3. `kend[i] ≥ kend[i−1]` (with `kend[−1] = cp_len`) and `kend[i] ≤
///    kheap_len`; when `valid < 4`, `kend[i] = kend[i−1]`.
/// 4. The seq delta `d[i]` (`seq_w` little-endian bytes at `seq_off + i ×
///    seq_w`, 0 when `seq_w` = 0) is at most `seq_span`; for `i ≥ 1` with
///    `SAME_KEY` (`k & 0x80`), `d[i] < d[i−1]`.
///
/// Then, over the page:
/// 5. `kend[n−1] = kheap_len`; the smallest delta is 0 and the largest is
///    `seq_span`.
/// 6. Unused lanes `n .. 16 × ceil(n / 16)`: head [`HEAD_PAD_BYTES`], `kend` =
///    `kheap_len`, `kinds` 0.
/// 7. Hints: for `j < ceil(n / 16)`, hint `j` equals the head of entry
///    `min(16j + 15, n − 1)`; for the other `j < 16`, it is
///    [`HEAD_PAD_BYTES`].
/// 8. The 16 reserved bytes of each group, at [`G_RESERVED`], are 0.
///
/// Nothing else is checked (key order, `vend`, flags and the
/// header are the caller's). The result is a pure function of the page and
/// `p`.
pub fn validate_groups(page: &[u8; PAGE_LEN], p: &GroupCheck) -> bool {
    match hook_k4(page, p) {
        Some(fixed) => validate_groups_ref(&fixed, p),
        None => validate_groups_ref(page, p),
    }
}

fn validate_groups_ref(page: &[u8; PAGE_LEN], p: &GroupCheck) -> bool {
    let Some((n, w)) = check_params(p) else {
        return false;
    };
    let kheap = usize::from(p.kheap_len);
    let delta = |i: usize| -> u64 {
        if w == 0 {
            return 0;
        }
        let at = usize::from(p.seq_off) + i * w;
        let mut d = [0u8; 8];
        d[..w].copy_from_slice(&page[at..at + w]);
        u64::from_le_bytes(d)
    };
    let mut kprev = usize::from(p.cp_len);
    let (mut dmin, mut dmax) = (u64::MAX, 0u64);
    for i in 0..n {
        let k = page[kinds_at(i)];
        let hc = usize::from((k >> 3) & 7);
        // Rule 1.
        if k & KINDS_ZERO != 0 || hc > 4 {
            return false;
        }
        let valid = 4 - hc;
        // Rule 2.
        let h = [
            page[head_at(i)],
            page[head_at(i) + 1],
            page[head_at(i) + 2],
            page[head_at(i) + 3],
        ];
        let key_bytes = (u32::from_le_bytes(h) ^ 0x8000_0000).to_be_bytes();
        if key_bytes[valid..].iter().any(|&b| b != 0) {
            return false;
        }
        // Rule 3.
        let ke = usize::from(rd16(page, kend_at(i)));
        if ke < kprev || ke > kheap || (valid < 4 && ke != kprev) {
            return false;
        }
        kprev = ke;
        // Rule 4.
        let d = delta(i);
        if d > p.seq_span || (i >= 1 && k & 0x80 != 0 && d >= delta(i - 1)) {
            return false;
        }
        dmin = dmin.min(d);
        dmax = dmax.max(d);
    }
    // Rule 5.
    if kprev != kheap || dmin != 0 || dmax != p.seq_span {
        return false;
    }
    // Rule 6.
    let g = n.div_ceil(16);
    for lane in n..16 * g {
        if page[head_at(lane)..head_at(lane) + 4] != HEAD_PAD_BYTES
            || usize::from(rd16(page, kend_at(lane))) != kheap
            || page[kinds_at(lane)] != 0
        {
            return false;
        }
    }
    // Rule 8.
    if (0..16 * g).any(|lane| page[reserved_at(lane)] != 0) {
        return false;
    }
    // Rule 7.
    page[HINTS_OFF..HINTS_OFF + 64] == hints_want(page, n)
}

// ───────────────────────────── K10 ─────────────────────────────

/// **K10**, build heads: 16 keys to their stored heads.
///
/// - `raw[4i .. 4i + 4]` holds key `i`'s first four bytes past the page's
///   common prefix, in key order. Bytes at positions `≥ valid[i]` are
///   ignored (read as zero), so a caller may load them from slack.
/// - `valid[i]` is how many of those bytes are key bytes; values above 4
///   count as 4.
/// - Lanes `i ≥ lanes` are unused: their output is [`HEAD_PAD_BYTES`]
///   whatever `raw` and `valid` hold. `lanes` above 16 counts as 16.
///
/// Lane `i` of the result (bytes `4i .. 4i + 4`) is the stored head: the
/// four (masked) bytes read big-endian, XOR `0x8000_0000`, written
/// little-endian.
pub fn heads16(raw: &[u8; 64], valid: &[u8; 16], lanes: usize) -> [u8; 64] {
    let mut out = heads16_ref(raw, valid, lanes);
    hook_k10(&mut out, lanes);
    out
}

fn heads16_ref(raw: &[u8; 64], valid: &[u8; 16], lanes: usize) -> [u8; 64] {
    let mut out = [0u8; 64];
    for i in 0..16 {
        let h = if i < lanes.min(16) {
            let v = usize::from(valid[i]).min(4);
            let mut b = [0u8; 4];
            b[..v].copy_from_slice(&raw[4 * i..4 * i + v]);
            (u32::from_be_bytes(b) ^ 0x8000_0000).to_le_bytes()
        } else {
            HEAD_PAD_BYTES
        };
        out[4 * i..4 * i + 4].copy_from_slice(&h);
    }
    out
}

// ───────────────────────────── K11 ─────────────────────────────

/// **K11**, `kend` and `vend`: an inclusive `u16` prefix sum,
/// `out[i] = start + lens[0] + … + lens[i]`, wrapping modulo 2¹⁶.
///
/// The safe wrapper panics when `out.len() != lens.len()` (a caller bug).
pub fn prefix_sum_u16(lens: &[u16], start: u16, out: &mut [u16]) {
    let mut acc = start;
    for (o, &l) in out.iter_mut().zip(lens) {
        acc = acc.wrapping_add(l);
        *o = acc;
    }
}

// ───────────────────────────── K12 ─────────────────────────────

/// **K12**, the seq column: `out[i × width .. (i + 1) × width]` is the low
/// `width` bytes, little-endian, of `seqs[i].wrapping_sub(base)`.
///
/// The safe wrapper panics when `width` is not 0, 1, 2, 4 or 8, or when
/// `out.len() != seqs.len() × width` (caller bugs).
pub fn seq_column(seqs: &[u64], base: u64, width: usize, out: &mut [u8]) {
    seq_column_ref(seqs, base, width, out);
    hook_k12(seqs, width, out);
}

fn seq_column_ref(seqs: &[u64], base: u64, width: usize, out: &mut [u8]) {
    if width == 0 {
        return;
    }
    for (o, &s) in out.chunks_exact_mut(width).zip(seqs) {
        o.copy_from_slice(&s.wrapping_sub(base).to_le_bytes()[..width]);
    }
}

// ───────────────────────────── K13 ─────────────────────────────

/// **K13**, key stitch and long copies: copies `src` to `dst[at .. at +
/// src.len()]`.
///
/// **Slack.** The kernel may also overwrite
/// `dst[at + src.len() .. min(dst.len(), at + src.len() + 32)]` with any
/// bytes; a caller that stitches pieces writes them in order, so each piece
/// covers the previous one's slack, and ignores the slack after the last.
/// Every other byte of `dst` is unchanged. Without 32 bytes of room after
/// the copy, the kernel writes no further than `dst.len()`. It reads only
/// `src`.
///
/// The safe wrapper panics when `at + src.len() > dst.len()`, as
/// `copy_from_slice` would.
pub fn copy_slack(dst: &mut [u8], at: usize, src: &[u8]) {
    let saved = hook_k13_pre(dst, at, src);
    copy_slack_ref(dst, at, src);
    hook_k13_post(dst, at, src, saved);
}

fn copy_slack_ref(dst: &mut [u8], at: usize, src: &[u8]) {
    dst[at..at + src.len()].copy_from_slice(src);
}

// ───────────────────────────── K16 ─────────────────────────────

/// What [`order_heads`] finds on the head column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadOrder {
    /// No entry `1 ≤ i < n` has a head below entry `i − 1`'s, and none
    /// whose head is above entry `i − 1`'s has `SAME_KEY`.
    pub ok: bool,
    /// Bit `i` (`ties[i / 64] >> (i % 64)`) is set exactly when
    /// `1 ≤ i < n` and entry `i`'s head equals entry `i − 1`'s, whatever
    /// `ok` is.
    pub ties: [u64; 4],
}

impl HeadOrder {
    /// What `n` outside `1..=256` gives.
    pub const FAIL: HeadOrder = HeadOrder {
        ok: false,
        ties: [0; 4],
    };
}

/// The stored head of entry `i` as the signed integer the order is on.
#[inline(always)]
pub(crate) fn head_i32(page: &[u8; PAGE_LEN], i: usize) -> i32 {
    let at = head_at(i);
    i32::from_le_bytes([page[at], page[at + 1], page[at + 2], page[at + 3]])
}

/// **K16**, the key order on the head column: for each entry `1 ≤ i < n` of a
/// page, its stored head `h[i]` (a little-endian `i32` in lane `i mod 16`
/// of group `i / 16`) against `h[i − 1]`, signed:
///
/// - `h[i] < h[i − 1]` breaks the order;
/// - `h[i] > h[i − 1]` with `SAME_KEY` (bit 7 of entry `i`'s `kinds` byte)
///   breaks the `SAME_KEY` rule;
/// - `h[i] = h[i − 1]` is a tie: the caller orders the two entries by
///   their valid head bytes and suffixes.
///
/// Returns [`HeadOrder::FAIL`] without reading the page when `n` is outside
/// `1..=256`. Entry 0 and lanes at or past `n` are never compared. The
/// result is a pure function of the page and `n`.
pub fn order_heads(page: &[u8; PAGE_LEN], n: usize) -> HeadOrder {
    if n == 0 || n > MAX_ENTRIES {
        return HeadOrder::FAIL;
    }
    let mut out = HeadOrder {
        ok: true,
        ties: [0; 4],
    };
    let mut prev = head_i32(page, 0);
    for i in 1..n {
        let h = head_i32(page, i);
        let same = page[kinds_at(i)] & 0x80 != 0;
        if h < prev || (h > prev && same) {
            out.ok = false;
        }
        if h == prev {
            out.ties[i / 64] |= 1 << (i % 64);
        }
        prev = h;
    }
    out
}

// ───────────────────────────── K17 ─────────────────────────────

/// The header numbers [`value_rules`] needs, taken from the page by the
/// caller. The kernel trusts none of them: out-of-range values make it
/// return `false`, never read out of bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueCheck {
    /// Entries, `1..=256`.
    pub n: u16,
    /// Offset of the `vend` column (`n` little-endian `u16`s).
    pub vend_off: u16,
    /// `vheap_len`.
    pub vheap_len: u16,
    /// Most bytes of one value.
    pub limit: u16,
}

/// The parameter checks every level makes first: `Some(n)` when the
/// kernel may read the page.
#[inline(always)]
pub(crate) fn value_params(p: &ValueCheck) -> Option<usize> {
    let n = usize::from(p.n);
    let fits = usize::from(p.vend_off) + 2 * n <= PAYLOAD_END;
    ((1..=MAX_ENTRIES).contains(&n) && fits).then_some(n)
}

/// **K17**, the value column of a page: whether the end and the length of every
/// value hold its rules.
///
/// `false` without reading the page when `n` is outside `1..=256`
/// or `vend_off + 2n` past [`PAYLOAD_END`].
///
/// For each entry `i < n`, with `vend[i]` the `u16` at `vend_off + 2i` and
/// `vend[−1] = 0`: `vend[i − 1] ≤ vend[i] ≤ vheap_len` and `vend[i] − vend[i − 1] ≤
/// limit`. Then `vend[n − 1] = vheap_len`. The result is a pure function of the page
/// and `p`.
pub fn value_rules(page: &[u8; PAGE_LEN], p: &ValueCheck) -> bool {
    let Some(n) = value_params(p) else {
        return false;
    };
    let mut ok = true;
    let mut prev = 0u16;
    for i in 0..n {
        let v = rd16(page, usize::from(p.vend_off) + 2 * i);
        ok &= prev <= v && v <= p.vheap_len && v.wrapping_sub(prev) <= p.limit;
        prev = v;
    }
    ok && prev == p.vheap_len
}

// ───────────────────────────── table shims ─────────────────────────────

// `unsafe fn` shims so the scalar code fits the kernel table. They have no
// safety requirements. They call the references without the canary hooks:
// the safe wrappers in `lib.rs` apply those, once, at every level.

pub(crate) unsafe fn xxh3_4088_unsafe(data: &[u8; CHECKSUM_LEN], seed: u64) -> u64 {
    xxh3_long(data, seed)
}

pub(crate) unsafe fn validate_groups_unsafe(page: &[u8; PAGE_LEN], p: &GroupCheck) -> bool {
    validate_groups_ref(page, p)
}

pub(crate) unsafe fn heads16_unsafe(raw: &[u8; 64], valid: &[u8; 16], lanes: usize) -> [u8; 64] {
    heads16_ref(raw, valid, lanes)
}

pub(crate) unsafe fn prefix_sum_u16_unsafe(lens: &[u16], start: u16, out: &mut [u16]) {
    prefix_sum_u16(lens, start, out)
}

pub(crate) unsafe fn seq_column_unsafe(seqs: &[u64], base: u64, width: usize, out: &mut [u8]) {
    seq_column_ref(seqs, base, width, out)
}

pub(crate) unsafe fn copy_slack_unsafe(dst: &mut [u8], at: usize, src: &[u8]) {
    copy_slack_ref(dst, at, src)
}

pub(crate) unsafe fn order_heads_unsafe(page: &[u8; PAGE_LEN], n: usize) -> HeadOrder {
    order_heads(page, n)
}

pub(crate) unsafe fn value_rules_unsafe(page: &[u8; PAGE_LEN], p: &ValueCheck) -> bool {
    value_rules(page, p)
}

// ───────────────────────────── canary hooks ─────────────────────────────

// Each hook applies one planted bug (`canary`) to a kernel call. They run
// in the scalar references above and in the safe wrappers of `Kernels`, so
// a planted bug shows at every level (or, for K1, at the one it names).
// Without `--cfg gluon_canary` every hook is an empty inline function.

#[cfg(gluon_canary)]
fn is_planted(c: canary::Canary) -> bool {
    canary::planted() == Some(c)
}

/// K1: `Some(input with its last byte zeroed)` when `K1LastByteAt(level)`
/// is planted.
#[inline(always)]
pub(crate) fn hook_k1(level: SimdLevel, data: &[u8; CHECKSUM_LEN]) -> Option<[u8; CHECKSUM_LEN]> {
    #[cfg(gluon_canary)]
    if is_planted(canary::Canary::K1LastByteAt(level)) {
        let mut d = *data;
        if let Some(b) = d.last_mut() {
            *b = 0;
        }
        return Some(d);
    }
    let _ = (level, data);
    None
}

/// K4: `Some(page with the hint line it should have)` when `K4SkipHints`
/// is planted, so rule 7 always holds.
#[inline(always)]
pub(crate) fn hook_k4(page: &[u8; PAGE_LEN], p: &GroupCheck) -> Option<[u8; PAGE_LEN]> {
    #[cfg(gluon_canary)]
    if is_planted(canary::Canary::K4SkipHints)
        && let Some((n, _)) = check_params(p)
    {
        let mut fixed = *page;
        fixed[HINTS_OFF..HINTS_OFF + 64].copy_from_slice(&hints_want(page, n));
        return Some(fixed);
    }
    let _ = (page, p);
    None
}

/// K10: lane 15 gets lane 14's head when `K10WrongLane` is planted.
#[inline(always)]
pub(crate) fn hook_k10(out: &mut [u8; 64], lanes: usize) {
    #[cfg(gluon_canary)]
    if is_planted(canary::Canary::K10WrongLane) && lanes >= 16 {
        out.copy_within(56..60, 60);
    }
    let _ = (out, lanes);
}

/// K12: the last seq is written without subtracting `base` when
/// `K12LastNotRebased` is planted.
#[inline(always)]
pub(crate) fn hook_k12(seqs: &[u64], width: usize, out: &mut [u8]) {
    #[cfg(gluon_canary)]
    if is_planted(canary::Canary::K12LastNotRebased)
        && width > 0
        && let Some(&last) = seqs.last()
    {
        let at = out.len() - width;
        out[at..].copy_from_slice(&last.to_le_bytes()[..width]);
    }
    let _ = (seqs, width, out);
}

/// K13, before the copy: the byte the planted bug leaves uncopied.
#[inline(always)]
pub(crate) fn hook_k13_pre(dst: &[u8], at: usize, src: &[u8]) -> Option<u8> {
    #[cfg(gluon_canary)]
    if is_planted(canary::Canary::K13ShortLongCopy) && src.len() > 32 {
        return Some(dst[at + src.len() - 1]);
    }
    let _ = (dst, at, src);
    None
}

/// K13, after the copy: restores that byte (one byte copied less).
#[inline(always)]
pub(crate) fn hook_k13_post(dst: &mut [u8], at: usize, src: &[u8], saved: Option<u8>) {
    if let Some(b) = saved {
        dst[at + src.len() - 1] = b;
    }
}

// ───────────────────────────── canaries ─────────────────────────────

/// Planted bugs for the canary tests, compiled only with `RUSTFLAGS='--cfg
/// gluon_canary'`, as in `gluon-storage`'s `page::canary`. A planted bug
/// applies to the planting thread only, at every level unless the variant
/// names one.
#[cfg(gluon_canary)]
pub mod canary {
    use std::cell::Cell;

    use crate::SimdLevel;

    /// One planted kernel bug.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Canary {
        /// K1 at this level only: the input's last byte is
        /// read as zero.
        K1LastByteAt(SimdLevel),
        /// K4 skips rule 7 (the hints).
        K4SkipHints,
        /// K10: when `lanes` is 16, lane 15 gets lane 14's head.
        K10WrongLane,
        /// K12 does not subtract `base` from the last seq.
        K12LastNotRebased,
        /// K13 copies one byte less when `src` is longer than 32 bytes.
        K13ShortLongCopy,
    }

    thread_local! {
        static PLANTED: Cell<Option<Canary>> = const { Cell::new(None) };
    }

    /// Plants `c` on this thread (`None` clears it).
    pub fn plant(c: Option<Canary>) {
        PLANTED.with(|p| p.set(c));
    }

    /// The bug planted on this thread.
    pub fn planted() -> Option<Canary> {
        PLANTED.with(|p| p.get())
    }
}
