//! `GB2` page kernels (slice 035, G2): K1 at 4,088 and 4,096 bytes, K4,
//! K10 to K13 and K15. See `the design notes`,
//! design 04 §1.3, §2.2, §3.4 and §5.1, and design 03 §9.2 to §9.4.
//!
//! Every function in this module is the **scalar reference** of one kernel:
//! it defines the kernel's result for every input, and the per-level entry
//! points behind [`crate::Kernels`] must return exactly the same thing. K2
//! and K3 (page seek and point search) are stages in `gluon-storage` built
//! from the existing `rank16_i32`, `match16_u8` and `mismatch` primitives,
//! so they have no entry here.
//!
//! The page layout these kernels read is the `GB2` key page of design 04
//! §1.3: the hint line at `0x40` (16 × 4 bytes), then groups of 16 entries
//! from `0x80`, 128 bytes each: heads at `+0x00` (16 × 4 bytes, stored
//! little-endian), tags at `+0x40` (16 × `u8`), `kend` at `+0x50` (16 ×
//! `u16` little-endian), `kinds` at `+0x70` (16 × `u8`).
//!
//! **Slice 035 red commit:** the bodies are `unimplemented!()` stubs. The
//! signatures and the documented semantics are what the red tests pin.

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

// ───────────────────────────── K1 ─────────────────────────────

/// **K1**, page checksum: XXH3-64 of exactly 4,088 bytes with `seed`.
///
/// The value is XXH3-64 as the `xxhash-rust` crate (and the reference
/// implementation) defines it: `xxh3_64_with_seed(data, seed)`. Inputs of
/// 4,088 bytes always take XXH3's long path, so the kernel has no length
/// branch. No alignment is required. SIMD never changes the value.
pub fn xxh3_4088(data: &[u8; CHECKSUM_LEN], seed: u64) -> u64 {
    let _ = (data, seed);
    unimplemented!("slice 035: K1 xxh3_4088")
}

/// **K1**, `rhash` and large segments: XXH3-64 of exactly 4,096 bytes with
/// `seed`, as [`xxh3_4088`] (`xxh3_64_with_seed(data, seed)`).
pub fn xxh3_4096(data: &[u8; PAGE_LEN], seed: u64) -> u64 {
    let _ = (data, seed);
    unimplemented!("slice 035: K1 xxh3_4096")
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
/// 1. `k & 7` is 0, 1, 3 or 4; `k & 0x40` is 0; `hc ≤ 4`.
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
    let _ = (page, p);
    unimplemented!("slice 035: K4 validate_groups")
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
    let _ = (raw, valid, lanes);
    unimplemented!("slice 035: K10 heads16")
}

// ───────────────────────────── K11 ─────────────────────────────

/// **K11**, `kend` and `vend`: an inclusive `u16` prefix sum,
/// `out[i] = start + lens[0] + … + lens[i]`, wrapping modulo 2¹⁶.
///
/// The safe wrapper panics when `out.len() != lens.len()` (a caller bug).
pub fn prefix_sum_u16(lens: &[u16], start: u16, out: &mut [u16]) {
    let _ = (lens, start, out);
    unimplemented!("slice 035: K11 prefix_sum_u16")
}

/// **K11**, `rend` (design 04 §5.1): an inclusive `u32` prefix sum,
/// `out[i] = start + lens[0] + … + lens[i]`, wrapping modulo 2³².
///
/// The safe wrapper panics when `out.len() != lens.len()` (a caller bug).
pub fn prefix_sum_u32(lens: &[u32], start: u32, out: &mut [u32]) {
    let _ = (lens, start, out);
    unimplemented!("slice 035: K11 prefix_sum_u32")
}

/// **K11**, the fence-leaf position sum (design 04 §2.2): the masked
/// horizontal sum `run[0] + … + run[k−1]` over 16 bytes. `k` above 16
/// counts as 16. The caller adds `base + k` to get the logical page.
pub fn leaf_position_sum(run: &[u8; 16], k: usize) -> u32 {
    let _ = (run, k);
    unimplemented!("slice 035: K11 leaf_position_sum")
}

// ───────────────────────────── K12 ─────────────────────────────

/// **K12**, the seq column: `out[i × width .. (i + 1) × width]` is the low
/// `width` bytes, little-endian, of `seqs[i].wrapping_sub(base)`.
///
/// The safe wrapper panics when `width` is not 0, 1, 2, 4 or 8, or when
/// `out.len() != seqs.len() × width` (caller bugs).
pub fn seq_column(seqs: &[u64], base: u64, width: usize, out: &mut [u8]) {
    let _ = (seqs, base, width, out);
    unimplemented!("slice 035: K12 seq_column")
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
    let _ = (dst, at, src);
    unimplemented!("slice 035: K13 copy_slack")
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
    let _ = (select, rend);
    unimplemented!("slice 035: K15 wanted_pages")
}

// ───────────────────────────── table shims ─────────────────────────────

// `unsafe fn` shims so the scalar code fits the kernel table. They have no
// safety requirements.

pub(crate) unsafe fn xxh3_4088_unsafe(data: &[u8; CHECKSUM_LEN], seed: u64) -> u64 {
    xxh3_4088(data, seed)
}

pub(crate) unsafe fn xxh3_4096_unsafe(data: &[u8; PAGE_LEN], seed: u64) -> u64 {
    xxh3_4096(data, seed)
}

pub(crate) unsafe fn validate_groups_unsafe(page: &[u8; PAGE_LEN], p: &GroupCheck) -> bool {
    validate_groups(page, p)
}

pub(crate) unsafe fn heads16_unsafe(raw: &[u8; 64], valid: &[u8; 16], lanes: usize) -> [u8; 64] {
    heads16(raw, valid, lanes)
}

pub(crate) unsafe fn prefix_sum_u16_unsafe(lens: &[u16], start: u16, out: &mut [u16]) {
    prefix_sum_u16(lens, start, out)
}

pub(crate) unsafe fn prefix_sum_u32_unsafe(lens: &[u32], start: u32, out: &mut [u32]) {
    prefix_sum_u32(lens, start, out)
}

pub(crate) unsafe fn leaf_position_sum_unsafe(run: &[u8; 16], k: usize) -> u32 {
    leaf_position_sum(run, k)
}

pub(crate) unsafe fn seq_column_unsafe(seqs: &[u64], base: u64, width: usize, out: &mut [u8]) {
    seq_column(seqs, base, width, out)
}

pub(crate) unsafe fn copy_slack_unsafe(dst: &mut [u8], at: usize, src: &[u8]) {
    copy_slack(dst, at, src)
}

pub(crate) unsafe fn wanted_pages_unsafe(select: &[u64; 4], rend: &[u8]) -> u64 {
    wanted_pages(select, rend)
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
