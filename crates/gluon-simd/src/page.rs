//! `GB2` page kernels (slice 035, G2): K1 at 4,088 and 4,096 bytes, K4,
//! K10 to K13 and K15. See `the design notes`,
//! design 04 §1.3, §2.2, §3.4 and §5.1, and design 03 §9.2 to §9.4.
//!
//! Every public function in this module is the **scalar reference** of one
//! kernel: it defines the kernel's result for every input, and the
//! per-level entry points behind [`crate::Kernels`] must return exactly the
//! same thing. K2 and K3 (page seek and point search) are stages in
//! `gluon-storage` built from the existing `rank16_i32`, `match16_u8` and
//! `mismatch` primitives, so they have no entry here.
//!
//! The page layout these kernels read is the `GB2` key page of design 04
//! §1.3: the hint line at `0x40` (16 × 4 bytes), then groups of 16 entries
//! from `0x80`, 128 bytes each: heads at `+0x00` (16 × 4 bytes, stored
//! little-endian), tags at `+0x40` (16 × `u8`), `kend` at `+0x50` (16 ×
//! `u16` little-endian), `kinds` at `+0x70` (16 × `u8`).
//!
//! The vector kernels live in [`neon`] (AArch64) and `x86` (SSE4.2 and
//! AVX2; the AVX-512 table reuses the AVX2 ones). Three pieces are shared
//! by every vector level as `#[inline(always)]` code, compiled into each
//! level's `#[target_feature]` frame:
//!
//! - K4's seq rules ([`seq_rules`]): one width-specialised pass over the
//!   seq column, whose loads are the column's own width;
//! - K15's stretch walk ([`wanted_pages_words`]): design 04 §7 defines
//!   K15's vector path as word operations over the selection mask, so each
//!   level runs the same word-at-a-time walk (two loads and one mask per
//!   stretch, §3.4) under its own feature set (`tzcnt` and `popcnt` on
//!   x86-64), against the per-entry scalar reference;
//! - the XXH3 secret derivation and final merge of K1 ([`secret_for`],
//!   [`merge_accs`]), which are scalar in every implementation of XXH3.

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(crate) mod neon;

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;

use crate::SimdLevel;

/// Bytes K1 hashes for a page checksum: a page without its 8-byte
/// checksum field (design 03 §1.2, §9.3).
pub const CHECKSUM_LEN: usize = 4088;
/// Bytes of one page, the length K1 hashes for `rhash` (design 04 §1.2).
pub const PAGE_LEN: usize = 4096;
/// End of a key page's payload; the trailer starts here.
pub const PAYLOAD_END: usize = 0xFE8;
/// Stored bytes of an unused head lane or hint: `i32::MAX` little-endian.
pub const HEAD_PAD_BYTES: [u8; 4] = [0xFF, 0xFF, 0xFF, 0x7F];
/// Most entries of a key page, and the bits of a K15 selection.
pub const MAX_ENTRIES: usize = 256;
/// Bytes of slack K13 may write past the end of a copy.
pub const COPY_SLACK: usize = 32;

// Column positions of a key page (design 04 §1.3). Public so that the
// storage crate can assert at compile time that they equal its layout.
/// Offset of the 16 hints.
pub const HINTS_OFF: usize = 0x40;
/// Offset of group 0.
pub const GROUPS_OFF: usize = 0x80;
/// Bytes of one group of 16 entries.
pub const GROUP_SIZE: usize = 128;
/// Group-relative offset of the tag lanes.
pub const G_TAGS: usize = 0x40;
/// Group-relative offset of the key-end lanes.
pub const G_KEND: usize = 0x50;
/// Group-relative offset of the kinds lanes.
pub const G_KINDS: usize = 0x70;

// The `kinds` byte (design 04 §1.3): bits 0-2 the value kind, bits 3-5
// `4 − valid head bytes`, bit 6 zero, bit 7 `SAME_KEY`. The kernels
// (K4, K16, K17, at every level) hard-code these values as literals or bit
// tricks (x86 reads `SAME_KEY` as the sign bit); the asserts below pin the
// constants to those values, and the storage crate pins its layout to the
// constants, so a layout change that the kernels miss does not compile.
/// Bits 0-2: the value kind.
pub const KINDS_CODE: u8 = 0x07;
/// Shift of the head-count field (`4 − valid head bytes`).
pub const KINDS_HC_SHIFT: u32 = 3;
/// Bits 3-5: the head-count field.
pub const KINDS_HC: u8 = 0x07 << KINDS_HC_SHIFT;
/// Bit 6: always zero.
pub const KINDS_BIT6: u8 = 0x40;
/// Bit 7: the entry's key equals the previous entry's.
pub const SAME_KEY: u8 = 0x80;
/// The bits `FLAG_ALL_PLAIN` requires zero on every entry: an inline value
/// and four valid head bytes.
pub const KINDS_PLAIN_MASK: u8 = KINDS_CODE | KINDS_HC;
/// Value kind 0: inline in the value heap.
pub const KIND_INLINE: u8 = 0;
/// Value kind 1: a tombstone.
pub const KIND_TOMBSTONE: u8 = 1;
/// Value kind 3: a large reference.
pub const KIND_LARGE: u8 = 3;
/// Value kind 4: in the group's run.
pub const KIND_RUN: u8 = 4;
/// Slice CB (design 06 §3.1): value kind 2, a packed value in the value
/// heap.
pub const KIND_PACKED_VALUE: u8 = 2;
/// Slice CB (design 06 §3.1, §I.8): value kind 5, a packed value out of
/// the key page (the run, or an ILV table's stream). The largest code.
pub const KIND_PACKED_RUN: u8 = 5;
/// Slice CB (F5): the smallest step of a packed value (`vend` for kind 2,
/// `rend` for kind 5).
pub const PACKED_MIN: u32 = 2;
/// Slice CB (F5): the largest `rend` step of a kind 5 value (a packed value
/// is smaller than its raw length, at most 65,536).
pub const PACKED_RUN_MAX: u32 = 65_535;

const _: () = {
    assert!(KINDS_CODE == 0x07);
    assert!(KINDS_HC_SHIFT == 3 && KINDS_HC == 0x38);
    assert!(KINDS_BIT6 == 0x40);
    assert!(SAME_KEY == 0x80);
    assert!(KINDS_PLAIN_MASK == 0x3F);
    assert!(KIND_INLINE == 0 && KIND_TOMBSTONE == 1 && KIND_LARGE == 3 && KIND_RUN == 4);
    assert!(KIND_PACKED_VALUE == 2 && KIND_PACKED_RUN == 5);
    assert!(PACKED_MIN == 2 && PACKED_RUN_MAX == 65_535);
    assert!(HINTS_OFF == 0x40 && GROUPS_OFF == 0x80 && GROUP_SIZE == 128);
    assert!(G_TAGS == 0x40 && G_KEND == 0x50 && G_KINDS == 0x70);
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
/// Both fixed lengths take the same shape on XXH3's long path:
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
    assert!((PAGE_LEN - 1) / BLOCK == FULL_BLOCKS);
    assert!(((CHECKSUM_LEN - 1) - FULL_BLOCKS * BLOCK) / STRIPE == TAIL_STRIPES);
    assert!(((PAGE_LEN - 1) - FULL_BLOCKS * BLOCK) / STRIPE == TAIL_STRIPES);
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

/// XXH3-64's long path over `data` (4,088 or 4,096 bytes), scalar.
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

/// **K1**, `rhash` and large segments: XXH3-64 of exactly 4,096 bytes with
/// `seed`, as [`xxh3_4088`] (`xxh3_64_with_seed(data, seed)`).
pub fn xxh3_4096(data: &[u8; PAGE_LEN], seed: u64) -> u64 {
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

fn tag_at(i: usize) -> usize {
    GROUPS_OFF + GROUP_SIZE * (i / 16) + G_TAGS + i % 16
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

/// **K4**, page validate: the column rules of design 04 §1.8 that G1's
/// parser checks per entry, over the hint line, the groups and the seq
/// column of a key page. Returns `true` exactly when every rule below
/// holds.
///
/// `false` without reading the page when the parameters are out of range:
/// `n` outside `1..=256`, `seq_w` not in {0, 1, 2, 4, 8}, or, when
/// `seq_w` is not 0, the seq column `seq_off .. seq_off + n × seq_w`
/// passing [`PAYLOAD_END`].
///
/// For each entry `i < n` (lane `i mod 16` of group `i / 16`), with `k` its
/// `kinds` byte, `hc = (k >> 3) & 7` and `valid = 4 − hc`:
/// 1. `k & 7` is 0 to 5 (slice CB, design 06 §3.1: codes 2,
///    `PackedValue`, and 5, `PackedRun`, beside 0, 1, 3 and 4); `k & 0x40`
///    is 0; `hc ≤ 4`.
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
/// 6. Unused lanes `n .. 16 × ceil(n / 16)`: head [`HEAD_PAD_BYTES`], tag
///    0, `kend` = `kheap_len`, `kinds` 0.
/// 7. Hints: for `j < ceil(n / 16)`, hint `j` equals the head of entry
///    `min(16j + 15, n − 1)`; for the other `j < 16`, it is
///    [`HEAD_PAD_BYTES`].
///
/// Nothing else is checked (tags, key order, `vend`, `rend`, flags and the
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
        // Rule 1 (codes 2 and 5: slice CB).
        if k & 7 > KIND_PACKED_RUN || k & 0x40 != 0 || hc > 4 {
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
            || page[tag_at(lane)] != 0
            || usize::from(rd16(page, kend_at(lane))) != kheap
            || page[kinds_at(lane)] != 0
        {
            return false;
        }
    }
    // Rule 7.
    page[HINTS_OFF..HINTS_OFF + 64] == hints_want(page, n)
}

// ───────────────────────────── K10 ─────────────────────────────

/// **K10**, build heads: 16 keys to their stored heads (design 01 §6.1).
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

/// **K11**, `rend` (design 04 §5.1): an inclusive `u32` prefix sum,
/// `out[i] = start + lens[0] + … + lens[i]`, wrapping modulo 2³².
///
/// The safe wrapper panics when `out.len() != lens.len()` (a caller bug).
pub fn prefix_sum_u32(lens: &[u32], start: u32, out: &mut [u32]) {
    prefix_sum_u32_ref(lens, start, out);
    hook_k11_rend(lens, out);
}

fn prefix_sum_u32_ref(lens: &[u32], start: u32, out: &mut [u32]) {
    let mut acc = start;
    for (o, &l) in out.iter_mut().zip(lens) {
        acc = acc.wrapping_add(l);
        *o = acc;
    }
}

/// **K11**, the fence-leaf position sum (design 04 §2.2): the masked
/// horizontal sum `run[0] + … + run[k−1]` over 16 bytes. `k` above 16
/// counts as 16. The caller adds `base + k` to get the logical page.
pub fn leaf_position_sum(run: &[u8; 16], k: usize) -> u32 {
    run[..k.min(16)].iter().map(|&b| u32::from(b)).sum()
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

// ───────────────────────────── K15 ─────────────────────────────

/// **K15**, the wanted-page bitmap (design 04 §3.4).
///
/// - `rend` is the page's `rend` column as stored: `n = rend.len() / 4`
///   little-endian `u32`s (a trailing partial `u32` is ignored), with
///   `rend[−1] = 0`. Entries past 256 are ignored.
/// - Bit `i` of `select` (`select[i / 64] >> (i % 64)`) selects entry `i`;
///   bits at `i ≥ n` are ignored.
///
/// For a valid column (`rend` non-decreasing, `rend[n−1] ≤ 262,144`) the
/// result has bit `j` set exactly when some selected entry `i` has
/// `rend[i] > rend[i−1]` and `rend[i−1] / 4096 ≤ j ≤ (rend[i] − 1) / 4096`:
/// the run pages that hold a byte of a selected value. Entries whose step
/// is 0 (not a `RunValue`) add nothing, whatever their selection bit.
///
/// For a column that decreases somewhere or passes 262,144 the result is
/// unspecified, but the kernel never panics and never reads outside
/// `rend`. The parser rejects such pages before K15 runs.
pub fn wanted_pages(select: &[u64; 4], rend: &[u8]) -> u64 {
    match hook_k15(select, rend) {
        Some(sel) => wanted_pages_ref(&sel, rend),
        None => wanted_pages_ref(select, rend),
    }
}

/// Bits `lo ..= hi` of a `u64`, the part below 64; nothing when `lo > hi`.
#[inline(always)]
pub(crate) fn page_bits(lo: u32, hi: u32) -> u64 {
    if lo > hi || lo >= 64 {
        return 0;
    }
    (u64::MAX >> (63 - hi.min(63))) & (u64::MAX << lo)
}

/// The reference: one selected entry at a time.
fn wanted_pages_ref(select: &[u64; 4], rend: &[u8]) -> u64 {
    let (cols, _) = rend.as_chunks::<4>();
    let mut want = 0u64;
    let mut prev = 0u32;
    for (i, c) in cols.iter().enumerate().take(MAX_ENTRIES) {
        let r = u32::from_le_bytes(*c);
        if (select[i / 64] >> (i % 64)) & 1 == 1 && r > prev {
            want |= page_bits(prev / 4096, (r - 1) / 4096);
        }
        prev = r;
    }
    want
}

/// `rend[i − 1]` of a column (`rend[−1] = 0`): the run bytes before
/// entry `i`. `i` is at most the column's length.
#[inline(always)]
fn rend_at(cols: &[[u8; 4]], i: usize) -> u32 {
    match i.checked_sub(1) {
        None => 0,
        Some(j) => u32::from_le_bytes(cols[j]),
    }
}

/// K15 as every vector level runs it: word operations over the selection
/// mask, or the per-entry form when the mask has many stretches. For each
/// maximal stretch `a..=b` of selected entries, the wanted
/// pages are `rend[a−1] / 4096 ..= (rend[b] − 1) / 4096` when
/// `rend[b] > rend[a−1]` (design 04 §3.4); on a valid column that is the
/// union of the stretch's entries' pages, because the run bytes of entries
/// `a..=b` are exactly `rend[a−1] .. rend[b]`.
#[inline(always)]
pub(crate) fn wanted_pages_words(select: &[u64; 4], rend: &[u8]) -> u64 {
    let (cols, _) = rend.as_chunks::<4>();
    let n = cols.len().min(MAX_ENTRIES);
    let mut sel = *select;
    for (k, word) in sel.iter_mut().enumerate() {
        let lo = 64 * k;
        if n <= lo {
            *word = 0;
        } else if n - lo < 64 {
            *word &= (1u64 << (n - lo)) - 1;
        }
    }
    // The walk costs about one step per stretch, the per-entry form about
    // a third of that per entry: with many stretches (an alternating
    // mask), the per-entry form is the faster one, so no level is slower
    // than scalar. Both give the same bits.
    let mut stretches = 0usize;
    let mut carry = 0u64;
    for &w in &sel {
        stretches += (w & !((w << 1) | carry)).count_ones() as usize;
        carry = w >> 63;
    }
    if 3 * stretches >= n {
        return wanted_pages_ref(&sel, rend);
    }
    let mut want = 0u64;
    // The stretch `a..e` (`e` exclusive) adds the pages of run bytes
    // `rend[a − 1] .. rend[e − 1]`.
    let mut add = |a: usize, e: usize| {
        let (s, t) = (rend_at(cols, a), rend_at(cols, e));
        if t > s {
            want |= page_bits(s / 4096, (t - 1) / 4096);
        }
    };
    // The first entry of the open stretch, if one is open.
    let mut open: Option<usize> = None;
    for (k, &w) in sel.iter().enumerate() {
        let base = 64 * k;
        let mut pos = 0u32;
        loop {
            let a = match open {
                Some(a) => a,
                None => {
                    // The next selected bit at or after `pos`.
                    let rest = w.checked_shr(pos).unwrap_or(0);
                    if rest == 0 {
                        break;
                    }
                    pos += rest.trailing_zeros();
                    base + pos as usize
                }
            };
            // The next unselected bit at or after `pos` ends the stretch.
            let gaps = (!w).checked_shr(pos).unwrap_or(0);
            if gaps == 0 {
                // It runs past this word.
                open = Some(a);
                break;
            }
            pos += gaps.trailing_zeros();
            add(a, base + pos as usize);
            open = None;
        }
    }
    if let Some(a) = open {
        add(a, n);
    }
    want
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

/// **K16**, the key order on the head column (slice 042): for each entry
/// `1 ≤ i < n` of a key page, its stored head `h[i]` (a little-endian
/// `i32` in lane `i mod 16` of group `i / 16`) against `h[i − 1]`, signed:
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

/// Header flag bits (design 04 §1.3) that [`value_rules`] derives from the
/// entries.
pub const FLAG_UNIQUE_KEYS: u16 = 1 << 0;
pub const FLAG_ALL_PLAIN: u16 = 1 << 1;
pub const FLAG_HAS_TOMBSTONE: u16 = 1 << 4;
pub const FLAG_HAS_LARGE: u16 = 1 << 5;
pub const FLAG_HAS_RUN: u16 = 1 << 6;

/// Longest inline value (design 04 §1.1).
pub const INLINE_LIMIT: u16 = 2048;
/// Longest `RunValue` (design 04 §1.1).
pub const RUN_VALUE_MAX: u32 = 65_536;
/// Most run bytes of a group: 64 run pages (design 04 §1.3).
pub const MAX_RUN_BYTES: u32 = 64 * PAGE_LEN as u32;
/// Bytes of a large reference in the value heap (design 04 §1.5).
pub const LARGE_REF_LEN: u16 = 16;
/// Most run pages an index level 0 value names, and the largest front.
pub const INDEX_RUN_MAX: u8 = 64;

/// The value rule a page's entries are checked under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueRole {
    /// A key page of a table built with `(C, O)` = `(inline_max,
    /// old_inline_max)`.
    Key {
        inline_max: u16,
        old_inline_max: u16,
    },
    /// An index page at level 0: every value is `[run, front]`.
    Index0,
    /// An index page above level 0: every value is empty.
    IndexUpper,
}

/// The header numbers [`value_rules`] needs, taken from the page by the
/// caller. The kernel trusts none of them: out-of-range values make it
/// return [`ValueSummary::FAIL`], never read out of bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueCheck {
    /// Entries, `1..=256`.
    pub n: u16,
    /// Offset of the `vend` column (`n` little-endian `u16`s). Slice 060:
    /// 0 means the page has no column (a `NO_VEND` key page) and every
    /// `vend` is 0; the kernel then reads no page byte as the column.
    pub vend_off: u16,
    /// Offset of the value heap (read on index level 0 only).
    pub vheap_off: u16,
    /// `vheap_len`.
    pub vheap_len: u16,
    /// Offset of the `rend` column (`n` little-endian `u32`s); 0 when the
    /// page has none.
    pub rend_off: u16,
    pub role: ValueRole,
}

/// What [`value_rules`] finds on the value columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueSummary {
    /// Every rule of [`value_rules`] holds.
    pub ok: bool,
    /// The flag bits the entries imply (`FLAG_UNIQUE_KEYS`,
    /// `FLAG_ALL_PLAIN`, `FLAG_HAS_TOMBSTONE`, `FLAG_HAS_LARGE`,
    /// `FLAG_HAS_RUN`), whatever `ok` is.
    pub flags: u16,
    /// Every entry's code is 4 (`RunValue`) or 5 (`PackedRun`): every
    /// value's bytes are `rend[i-1]..rend[i]` (slice CB).
    pub all_run: bool,
    /// `rend[n − 1]`; 0 without a `rend` column.
    pub run_len: u32,
    /// Bit `i` set when entry `i`'s code is 3 (a large reference): the
    /// caller checks its extent.
    pub large: [u64; 4],
}

impl ValueSummary {
    /// What out-of-range parameters give.
    pub const FAIL: ValueSummary = ValueSummary {
        ok: false,
        flags: 0,
        all_run: false,
        run_len: 0,
        large: [0; 4],
    };
}

/// Slice 060 (§3): the `vend` column K17 reads on a page without one
/// (`ValueCheck::vend_off` = 0): 256 zero `u16`s and 16 bytes of slack, so
/// a 16-byte load at any entry of a group stays inside it. A static zero
/// block, so every level runs its one loop with no branch per entry.
static ZERO_VEND: [u8; 2 * MAX_ENTRIES + 16] = [0; 2 * MAX_ENTRIES + 16];

/// Where K17 reads the `vend` column: `(bytes, offset of vend[0] in
/// them)`. The page at `vend_off`, or [`ZERO_VEND`] at 0 when `vend_off`
/// is 0 (no column). Every level reads through it.
#[inline(always)]
pub(crate) fn vend_source<'a>(page: &'a [u8; PAGE_LEN], p: &ValueCheck) -> (&'a [u8], usize) {
    if p.vend_off == 0 {
        (&ZERO_VEND, 0)
    } else {
        (page, usize::from(p.vend_off))
    }
}

/// The parameter checks every level makes first: `Some(n)` when the
/// kernel may read the page.
#[inline(always)]
pub(crate) fn value_params(p: &ValueCheck) -> Option<usize> {
    let n = usize::from(p.n);
    if n == 0 || n > MAX_ENTRIES || usize::from(p.vend_off) + 2 * n > PAYLOAD_END {
        return None;
    }
    if p.rend_off != 0 && usize::from(p.rend_off) + 4 * n > PAYLOAD_END {
        return None;
    }
    if p.role == ValueRole::Index0 && usize::from(p.vheap_off) + 2 * n > PAYLOAD_END {
        return None;
    }
    Some(n)
}

/// `(C, O)` of a role, each at most [`INLINE_LIMIT`] (index roles: 0).
#[inline(always)]
pub(crate) fn role_limits(role: ValueRole) -> (u16, u16) {
    match role {
        ValueRole::Key {
            inline_max,
            old_inline_max,
        } => (
            inline_max.min(INLINE_LIMIT),
            old_inline_max.min(INLINE_LIMIT),
        ),
        _ => (0, 0),
    }
}

/// **K17**, the value columns of a key or index page (slice 042): the
/// `vend` and `rend` rules and the value class of every entry, under
/// `p.role`, and the flags the entries imply.
///
/// [`ValueSummary::FAIL`] without reading the page when the parameters are
/// out of range: `n` outside `1..=256`, `vend_off + 2n` past
/// [`PAYLOAD_END`], a non-zero `rend_off` with `rend_off + 4n` past it,
/// or, on index level 0, `vheap_off + 2n` past it.
///
/// For each entry `i < n`, with `k` its `kinds` byte (lane `i mod 16` of
/// group `i / 16`), `code = k & 7`, `same = k & 0x80 ≠ 0`, `vend[i]` the
/// `u16` at `vend_off + 2i` (`vend[−1] = 0`; slice 060: 0 for every `i`
/// when `vend_off` is 0, a page without the column, whose `page[0..2n]`
/// is the header and never read as one) and `vlen = vend[i] −
/// vend[i − 1]`:
///
/// 1. `vend[i − 1] ≤ vend[i] ≤ vheap_len`.
/// 2. With a `rend` column (`rend[i]` the `u32` at `rend_off + 4i`,
///    `rend[−1] = 0`): `rend[i − 1] ≤ rend[i] ≤` [`MAX_RUN_BYTES`]; the step
///    `rend[i] − rend[i − 1]` is in `1..=`[`RUN_VALUE_MAX`] when `code` is 4,
///    in `2..=65,535` when `code` is 5 (slice CB, F5), else 0. Without one,
///    every step is 0.
/// 3. `Key { inline_max: C, old_inline_max: O }`, with `lim = min(same ? O
///    : C, 2048)`: code 0 has `vlen ≤ lim`; code 1 has `vlen = 0`; code 2
///    has `2 ≤ vlen ≤ lim` (F5, F8); code 3 has `vlen = 16`; codes 4 and 5
///    have `vlen = 0` and a step above `lim` (F8); any other code breaks
///    the rule.
///    `Index0`: `code = 0`, `vend[i] = 2(i + 1)`, and the bytes at
///    `vheap_off + 2i` (`run`) and `vheap_off + 2i + 1` (`front`) have
///    `run ≤ 64` and `1 ≤ front ≤ 64`.
///    `IndexUpper`: `code = 0` and `vend[i] = 0`.
///
/// Then `vend[n − 1] = vheap_len`.
///
/// `flags`, `all_run`, `run_len` and `large` are computed over the `n`
/// entries whatever `ok` is: `FLAG_UNIQUE_KEYS` when no entry `i ≥ 1` has
/// `same`; `FLAG_ALL_PLAIN` when every `k & 0x3F` is 0; `FLAG_HAS_TOMBSTONE`,
/// `FLAG_HAS_LARGE`, `FLAG_HAS_RUN` when some code is 1, 3, 4 or 5;
/// `all_run` when every code is 4 or 5 (slice CB: a kind 5 entry is a run
/// value whose bytes are packed; `all_run` says where the bytes are, not
/// what they are). The result is a pure function of the page and `p`.
pub fn value_rules(page: &[u8; PAGE_LEN], p: &ValueCheck) -> ValueSummary {
    value_rules_ref::<true>(page, p)
}

/// **K17 on a codec-0 page** (slice CB speed fix; F1, F2: a page holds
/// kinds 2 and 5 only when its trailer codec is 1): [`value_rules`] as it
/// was before slice CB. Codes 2 and 5 are not value classes: they break
/// rule 3 (on every role), a code 5 step must be 0, and neither sets
/// `FLAG_HAS_RUN` or keeps `all_run`.
///
/// So when no entry `i < n` has code 2 or 5 the result is
/// [`value_rules`]`(page, p)`, field for field; when one does, `ok` is
/// false. The parsers call it on every page whose trailer codec is 0 (an
/// index page's always is), and [`value_rules`] on a codec-1 page.
pub fn value_rules_plain(page: &[u8; PAGE_LEN], p: &ValueCheck) -> ValueSummary {
    value_rules_ref::<false>(page, p)
}

/// [`value_rules`] (`PACKED`) or [`value_rules_plain`] (not `PACKED`).
#[inline(always)]
fn value_rules_ref<const PACKED: bool>(page: &[u8; PAGE_LEN], p: &ValueCheck) -> ValueSummary {
    let Some(n) = value_params(p) else {
        return ValueSummary::FAIL;
    };
    let (c, o) = role_limits(p.role);
    // The `NoVendKernelReadsHeader` canary reads the header as the column.
    let (vsrc, vend_off) = match hook_k17_vend(page, p) {
        Some(header) => (header, 0),
        None => vend_source(page, p),
    };
    let rend_off = usize::from(p.rend_off);
    let vheap_off = usize::from(p.vheap_off);
    let mut out = ValueSummary {
        ok: true,
        flags: FLAG_UNIQUE_KEYS | FLAG_ALL_PLAIN,
        all_run: true,
        run_len: 0,
        large: [0; 4],
    };
    let mut vprev = 0u16;
    let mut rprev = 0u32;
    for i in 0..n {
        let k = page[kinds_at(i)];
        let code = k & 7;
        let same = k & 0x80 != 0;
        let v = rd16(vsrc, vend_off + 2 * i);
        let mut ok = vprev <= v && v <= p.vheap_len;
        let vlen = v.wrapping_sub(vprev);
        let step = if rend_off != 0 {
            let at = rend_off + 4 * i;
            let r = u32::from_le_bytes([page[at], page[at + 1], page[at + 2], page[at + 3]]);
            let step = r.wrapping_sub(rprev);
            ok &= rprev <= r && r <= MAX_RUN_BYTES;
            ok &= match code {
                KIND_RUN => (1..=RUN_VALUE_MAX).contains(&step),
                KIND_PACKED_RUN if PACKED => (PACKED_MIN..=PACKED_RUN_MAX).contains(&step),
                _ => step == 0,
            };
            rprev = r;
            out.run_len = r;
            step
        } else {
            0
        };
        ok &= match p.role {
            ValueRole::Key { .. } => {
                let lim = if same { o } else { c };
                match code {
                    0 => vlen <= lim,
                    1 => vlen == 0,
                    KIND_PACKED_VALUE if PACKED => (PACKED_MIN as u16..=lim).contains(&vlen),
                    3 => vlen == LARGE_REF_LEN,
                    4 => vlen == 0 && step > u32::from(lim),
                    KIND_PACKED_RUN if PACKED => vlen == 0 && step > u32::from(lim),
                    _ => false,
                }
            }
            ValueRole::Index0 => {
                let (run, front) = (page[vheap_off + 2 * i], page[vheap_off + 2 * i + 1]);
                code == 0
                    && usize::from(v) == 2 * (i + 1)
                    && run <= INDEX_RUN_MAX
                    && (1..=INDEX_RUN_MAX).contains(&front)
            }
            ValueRole::IndexUpper => code == 0 && v == 0,
        };
        out.ok &= ok;
        if i > 0 && same {
            out.flags &= !FLAG_UNIQUE_KEYS;
        }
        if k & 0x3F != 0 {
            out.flags &= !FLAG_ALL_PLAIN;
        }
        match code {
            1 => out.flags |= FLAG_HAS_TOMBSTONE,
            3 => {
                out.flags |= FLAG_HAS_LARGE;
                out.large[i / 64] |= 1 << (i % 64);
            }
            4 => out.flags |= FLAG_HAS_RUN,
            KIND_PACKED_RUN if PACKED => out.flags |= FLAG_HAS_RUN,
            _ => {}
        }
        out.all_run &= if PACKED { code & 6 == 4 } else { code == 4 };
        vprev = v;
    }
    out.ok &= vprev == p.vheap_len;
    out
}

// ───────────────────────────── table shims ─────────────────────────────

// `unsafe fn` shims so the scalar code fits the kernel table. They have no
// safety requirements. They call the references without the canary hooks:
// the safe wrappers in `lib.rs` apply those, once, at every level.

pub(crate) unsafe fn xxh3_4088_unsafe(data: &[u8; CHECKSUM_LEN], seed: u64) -> u64 {
    xxh3_long(data, seed)
}

pub(crate) unsafe fn xxh3_4096_unsafe(data: &[u8; PAGE_LEN], seed: u64) -> u64 {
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

pub(crate) unsafe fn prefix_sum_u32_unsafe(lens: &[u32], start: u32, out: &mut [u32]) {
    prefix_sum_u32_ref(lens, start, out)
}

pub(crate) unsafe fn leaf_position_sum_unsafe(run: &[u8; 16], k: usize) -> u32 {
    leaf_position_sum(run, k)
}

pub(crate) unsafe fn seq_column_unsafe(seqs: &[u64], base: u64, width: usize, out: &mut [u8]) {
    seq_column_ref(seqs, base, width, out)
}

pub(crate) unsafe fn copy_slack_unsafe(dst: &mut [u8], at: usize, src: &[u8]) {
    copy_slack_ref(dst, at, src)
}

pub(crate) unsafe fn wanted_pages_unsafe(select: &[u64; 4], rend: &[u8]) -> u64 {
    wanted_pages_ref(select, rend)
}

pub(crate) unsafe fn order_heads_unsafe(page: &[u8; PAGE_LEN], n: usize) -> HeadOrder {
    order_heads(page, n)
}

pub(crate) unsafe fn value_rules_unsafe(page: &[u8; PAGE_LEN], p: &ValueCheck) -> ValueSummary {
    value_rules(page, p)
}

pub(crate) unsafe fn value_rules_plain_unsafe(
    page: &[u8; PAGE_LEN],
    p: &ValueCheck,
) -> ValueSummary {
    value_rules_plain(page, p)
}

/// Slice CB speed fix: `PACKED_KIND_LUT[code]` is `0xFF` for the packed
/// kind codes 2 and 5, else 0 (16 entries, for a byte table lookup on
/// `kinds & 7`). The vector levels' [`value_rules`] look the codes up in
/// it on the plain pass and rerun the packed pass when one is set.
pub(crate) const PACKED_KIND_LUT: [u8; 16] = {
    let mut t = [0u8; 16];
    t[KIND_PACKED_VALUE as usize] = 0xFF;
    t[KIND_PACKED_RUN as usize] = 0xFF;
    t
};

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
pub(crate) fn hook_k1<const L: usize>(level: SimdLevel, data: &[u8; L]) -> Option<[u8; L]> {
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

/// K11: the `u32` prefix sum becomes exclusive when `K11RendOffByOne` is
/// planted.
#[inline(always)]
pub(crate) fn hook_k11_rend(lens: &[u32], out: &mut [u32]) {
    #[cfg(gluon_canary)]
    if is_planted(canary::Canary::K11RendOffByOne) {
        for (o, &l) in out.iter_mut().zip(lens) {
            *o = o.wrapping_sub(l);
        }
    }
    let _ = (lens, out);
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

/// K17: `Some(page)` when `NoVendKernelReadsHeader` is planted and the
/// page has no `vend` column: the scalar then reads `page[0..2n]` as one.
#[inline(always)]
fn hook_k17_vend<'a>(page: &'a [u8; PAGE_LEN], p: &ValueCheck) -> Option<&'a [u8]> {
    #[cfg(gluon_canary)]
    if p.vend_off == 0 && is_planted(canary::Canary::NoVendKernelReadsHeader) {
        return Some(page);
    }
    let _ = (page, p);
    None
}

/// K15: `Some(selection without its last stretch)` when `K15DropStretch`
/// is planted and the selection (below `n`) has two or more stretches.
#[inline(always)]
pub(crate) fn hook_k15(select: &[u64; 4], rend: &[u8]) -> Option<[u64; 4]> {
    #[cfg(gluon_canary)]
    if is_planted(canary::Canary::K15DropStretch) {
        let n = (rend.len() / 4).min(MAX_ENTRIES);
        let bit = |i: usize| (select[i / 64] >> (i % 64)) & 1 == 1;
        let starts: Vec<usize> = (0..n)
            .filter(|&i| bit(i) && (i == 0 || !bit(i - 1)))
            .collect();
        if starts.len() >= 2 {
            let mut sel = *select;
            let mut i = starts[starts.len() - 1];
            while i < n && bit(i) {
                sel[i / 64] &= !(1u64 << (i % 64));
                i += 1;
            }
            return Some(sel);
        }
    }
    let _ = (select, rend);
    None
}

// ───────────────────────────── canaries ─────────────────────────────

/// Planted bugs for the canary tests (slice 035, acceptance 5), compiled
/// only with `RUSTFLAGS='--cfg gluon_canary'`, as in `gluon-storage`'s
/// `page::canary`. A planted bug applies to the planting thread only, at
/// every level unless the variant names one.
#[cfg(gluon_canary)]
pub mod canary {
    use std::cell::Cell;

    use crate::SimdLevel;

    /// One planted kernel bug.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Canary {
        /// K1 at this level only (both lengths): the input's last byte is
        /// read as zero.
        K1LastByteAt(SimdLevel),
        /// K4 skips rule 7 (the hints).
        K4SkipHints,
        /// K10: when `lanes` is 16, lane 15 gets lane 14's head.
        K10WrongLane,
        /// K11's `u32` prefix sum (`rend`) is exclusive: `out[i] = start +
        /// lens[0] + … + lens[i−1]`.
        K11RendOffByOne,
        /// K12 does not subtract `base` from the last seq.
        K12LastNotRebased,
        /// K13 copies one byte less when `src` is longer than 32 bytes.
        K13ShortLongCopy,
        /// K15 ignores the last stretch of the selection when it has two or
        /// more.
        K15DropStretch,
        /// Slice 060 (§4.5): K17's scalar reads `page[0..2n]` (the header)
        /// as the `vend` column when `vend_off` is 0, instead of zeros.
        /// Must fail `novend_kernels`.
        NoVendKernelReadsHeader,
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
