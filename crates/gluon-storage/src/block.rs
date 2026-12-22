//! `GB1` data blocks: design §6.3, as amended by the M0 plan, §P3.
//!
//! Byte layout (all integers little-endian):
//!
//! ```text
//! 0x00 header (64 B)  0x40 hints (16 x i32)  0x80 groups (g x 128 B, or 192 B with WIDE)
//! then, each at the next multiple of 8: seq column, value-end column, key heap, value heap.
//! ```
//!
//! Rules the design left open (slice 002):
//! - unused `kinds` lanes are byte 0;
//! - the builder ends a block at the end of its value heap (no trailing
//!   padding); the reader also accepts zero bytes after the value heap
//!   (guardrail G2, traversal design §13.1), and nothing else;
//! - `cp_len` is the common prefix of the first and last key, capped at 65,535;
//! - `SAME_KEY` is block-local: entry 0 always has it clear.
//!
//! The reader parses the header once ([`BlockLayout`]) and from then on
//! indexes the columns directly. Seek and get never allocate: they rank the
//! needle's head over the hints line and then over one or more group head
//! lines (`rank16_i32`), filter the tie run with `match16_u8` on tags (get
//! only), and compare key remainders with `mismatch`.

use std::cmp::Ordering;
use std::ops::Range;

use gluon_simd::Kernels;

use crate::coding::{get_u16, get_u32, get_u64};
use crate::error::{Error, Result};
use crate::key::{HEAD_PAD, Kind, Seq, head, key_hash, tag};

/// Most entries in one block.
pub const BLOCK_MAX_ENTRIES: usize = 256;

/// Default target size of a block in bytes.
pub const DEFAULT_BLOCK_BYTES: usize = 8 << 10;

/// Largest `cp_len` (a `u16` field).
const MAX_CP: usize = u16::MAX as usize;
/// A heap longer than this needs `WIDE` (u32 offsets). D-M16 rule.
const NARROW_MAX: u64 = u16::MAX as u64;

const LAYOUT_V1: u8 = 0x01;
const KIND_DATA: u8 = 0x00;

const FLAG_UNIQUE_KEYS: u16 = 1 << 0;
const FLAG_ALL_PLAIN: u16 = 1 << 1;
const FLAG_WIDE: u16 = 1 << 2;
const FLAGS_KNOWN: u16 = FLAG_UNIQUE_KEYS | FLAG_ALL_PLAIN | FLAG_WIDE;

/// `kinds` byte: bit 7.
const SAME_KEY: u8 = 0x80;
/// `kinds` byte: bit 6, always zero.
const KINDS_RESERVED: u8 = 0x40;

const HINTS_OFF: usize = 0x40;
const GROUPS_OFF: usize = 0x80;
/// Group-relative offsets.
const G_TAGS: usize = 0x40;
const G_KEND: usize = 0x50;

const HEAD_PAD_BYTES: [u8; 4] = HEAD_PAD.to_le_bytes();

fn corrupt(msg: &str) -> Error {
    Error::corruption(format!("GB1 block: {msg}"))
}

fn align8(x: u64) -> u64 {
    x.div_ceil(8) * 8
}

/// Smallest allowed width (0, 1, 2, 4 or 8 bytes) that holds `span`.
fn seq_width(span: u64) -> usize {
    match span {
        0 => 0,
        1..=0xFF => 1,
        0x100..=0xFFFF => 2,
        0x1_0000..=0xFFFF_FFFF => 4,
        _ => 8,
    }
}

fn group_size(wide: bool) -> usize {
    if wide { 192 } else { 128 }
}

fn off_width(wide: bool) -> usize {
    if wide { 4 } else { 2 }
}

fn kinds_at(wide: bool) -> usize {
    if wide { 0x90 } else { 0x70 }
}

/// Section offsets of a block, all derived from five header values. Both the
/// builder (to encode and to size) and the reader (to check that the header
/// is canonical) use this, so a block has exactly one valid layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Offsets {
    seq_off: u64,
    vend_off: u64,
    kheap_off: u64,
    vheap_off: u64,
    total: u64,
}

/// Inputs are at most `u32` values (or 256 for `n`), so `u64` cannot overflow.
fn offsets(n: u64, seq_w: u64, wide: bool, kheap_len: u64, vheap_len: u64) -> Offsets {
    let g = n.div_ceil(16);
    let groups_end = GROUPS_OFF as u64 + g * group_size(wide) as u64;
    let (seq_off, after_seq) = if seq_w == 0 {
        (0, groups_end)
    } else {
        (groups_end, groups_end + n * seq_w)
    };
    let vend_off = align8(after_seq);
    let kheap_off = align8(vend_off + n * off_width(wide) as u64);
    let vheap_off = align8(kheap_off + kheap_len);
    Offsets {
        seq_off,
        vend_off,
        kheap_off,
        vheap_off,
        total: vheap_off + vheap_len,
    }
}

/// One decoded entry, owned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// The user key.
    pub key: Vec<u8>,
    /// Its sequence number.
    pub seq: Seq,
    /// What the entry does to its key.
    pub kind: Kind,
    /// The value; empty for a tombstone.
    pub value: Vec<u8>,
}

// ───────────────────────────── builder ─────────────────────────────

/// Running key-heap size, kept exact as `cp_len` shrinks.
///
/// Each key contributes `max(0, rest - 4)` suffix bytes, where
/// `rest = key.len() - cp`. Keys arrive sorted, so `cp` (the common prefix of
/// the first and last key) only shrinks, and every key in the block is at
/// least `cp` long. Rests below 4 are bucketed so a shrink is O(1).
#[derive(Debug, Default, Clone, Copy)]
struct HeapAcc {
    /// Keys whose rest is 0, 1, 2 or 3 bytes.
    short: [usize; 4],
    /// Keys whose rest is at least 4 bytes.
    long_n: usize,
    /// Sum of `rest - 4` over those keys.
    long_sum: usize,
}

impl HeapAcc {
    fn push(&mut self, rest: usize) {
        if rest >= 4 {
            self.long_n += 1;
            self.long_sum += rest - 4;
        } else {
            self.short[rest] += 1;
        }
    }

    /// The accumulator after every rest grows by `d` (cp shrank by `d`).
    fn shifted(&self, d: usize) -> HeapAcc {
        if d == 0 {
            return *self;
        }
        let mut out = HeapAcc {
            short: [0; 4],
            long_n: self.long_n,
            long_sum: self.long_sum + self.long_n * d,
        };
        for (r, &c) in self.short.iter().enumerate() {
            let r2 = r + d;
            if r2 >= 4 {
                out.long_n += c;
                out.long_sum += c * (r2 - 4);
            } else {
                out.short[r2] += c;
            }
        }
        out
    }
}

/// Builds one `GB1` data block from entries added in internal order
/// (user key ascending, seq descending).
///
/// Entries are kept in flat column buffers (no allocation per entry once the
/// buffers have grown), and the exact encoded size is tracked incrementally so
/// the table builder can apply the cut rule without encoding.
///
/// Precondition (not checked in release builds): entries arrive in internal
/// order and the block stays below 4 GiB. `TableBuilder` enforces both.
#[derive(Debug, Default)]
pub struct BlockBuilder {
    /// User keys, concatenated.
    keys: Vec<u8>,
    /// End of key `i` in `keys`.
    key_ends: Vec<usize>,
    /// Values, concatenated: the value heap.
    values: Vec<u8>,
    /// End of value `i` in `values`: the value-end column.
    value_ends: Vec<usize>,
    seqs: Vec<Seq>,
    /// `kind | SAME_KEY`; the valid-byte count is added at `finish`.
    kinds: Vec<u8>,
    tags: Vec<u8>,
    /// Common prefix of the first and last key, capped at 65,535.
    cp: usize,
    acc: HeapAcc,
    seq_min: Seq,
    seq_max: Seq,
}

impl BlockBuilder {
    /// An empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    fn key(&self, i: usize) -> &[u8] {
        let start = if i == 0 { 0 } else { self.key_ends[i - 1] };
        &self.keys[start..self.key_ends[i]]
    }

    /// State after adding `key` with `seq`: (cp, heap accumulator, seq_min, seq_max).
    fn plan(&self, key: &[u8], seq: Seq) -> (usize, HeapAcc, Seq, Seq) {
        let (cp, mut acc, lo, hi) = if self.is_empty() {
            (key.len().min(MAX_CP), HeapAcc::default(), seq, seq)
        } else {
            let lcp = gluon_simd::kernels().mismatch(self.key(0), key);
            let cp = lcp.min(self.cp);
            (
                cp,
                self.acc.shifted(self.cp - cp),
                self.seq_min.min(seq),
                self.seq_max.max(seq),
            )
        };
        acc.push(key.len() - cp);
        (cp, acc, lo, hi)
    }

    fn total_for(
        n: usize,
        cp: usize,
        acc: &HeapAcc,
        seq_min: Seq,
        seq_max: Seq,
        vheap_len: usize,
    ) -> usize {
        let kheap_len = (cp + acc.long_sum) as u64;
        let vheap_len = vheap_len as u64;
        let wide = kheap_len > NARROW_MAX || vheap_len > NARROW_MAX;
        let seq_w = seq_width(seq_max - seq_min) as u64;
        offsets(n as u64, seq_w, wide, kheap_len, vheap_len).total as usize
    }

    /// Exact length `finish` would return if `key`/`seq` with a value of
    /// `value_len` bytes were added now.
    pub(crate) fn size_with(&self, key: &[u8], seq: Seq, value_len: usize) -> usize {
        let (cp, acc, lo, hi) = self.plan(key, seq);
        Self::total_for(
            self.len() + 1,
            cp,
            &acc,
            lo,
            hi,
            self.values.len() + value_len,
        )
    }

    /// Appends an entry. Entries must arrive in internal order.
    pub fn add(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) {
        let same = !self.is_empty() && self.key(self.len() - 1) == key;
        let t = if same {
            self.tags[self.len() - 1]
        } else {
            tag(key_hash(key))
        };
        self.push(key, same, t, seq, kind, value);
    }

    /// As [`BlockBuilder::add`], with the caller's `key_hash(key)`.
    pub(crate) fn add_hashed(&mut self, key: &[u8], hash: u64, seq: Seq, kind: Kind, value: &[u8]) {
        let same = !self.is_empty() && self.key(self.len() - 1) == key;
        self.push(key, same, tag(hash), seq, kind, value);
    }

    fn push(&mut self, key: &[u8], same: bool, t: u8, seq: Seq, kind: Kind, value: &[u8]) {
        debug_assert!(
            self.is_empty() || {
                let last = self.key(self.len() - 1);
                last < key || (same && *self.seqs.last().unwrap_or(&0) > seq)
            },
            "BlockBuilder::add: entries out of internal order"
        );
        let (cp, acc, lo, hi) = self.plan(key, seq);
        self.cp = cp;
        self.acc = acc;
        self.seq_min = lo;
        self.seq_max = hi;
        self.keys.extend_from_slice(key);
        self.key_ends.push(self.keys.len());
        self.values.extend_from_slice(value);
        self.value_ends.push(self.values.len());
        self.seqs.push(seq);
        self.kinds
            .push(kind as u8 | if same { SAME_KEY } else { 0 });
        self.tags.push(t);
    }

    /// Entries added since the last `finish`.
    pub fn len(&self) -> usize {
        self.key_ends.len()
    }

    /// Whether no entry has been added since the last `finish`.
    pub fn is_empty(&self) -> bool {
        self.key_ends.is_empty()
    }

    /// Size in bytes of the block `finish` would return now (exact; 0 when
    /// empty).
    pub fn estimated_size(&self) -> usize {
        if self.is_empty() {
            return 0;
        }
        Self::total_for(
            self.len(),
            self.cp,
            &self.acc,
            self.seq_min,
            self.seq_max,
            self.values.len(),
        )
    }

    /// Encodes the block and leaves the builder empty, ready for the next
    /// block. Must not be called on an empty builder.
    pub fn finish(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        self.finish_into(&mut out);
        out
    }

    /// As [`BlockBuilder::finish`], writing into `out` (cleared first) so a
    /// caller can reuse one buffer for every block.
    pub(crate) fn finish_into(&mut self, out: &mut Vec<u8>) {
        let n = self.len();
        assert!(
            (1..=BLOCK_MAX_ENTRIES).contains(&n),
            "BlockBuilder::finish with {n} entries"
        );
        let cp = self.cp;
        let kheap_len = cp + self.acc.long_sum;
        let vheap_len = self.values.len();
        let wide = kheap_len as u64 > NARROW_MAX || vheap_len as u64 > NARROW_MAX;
        let seq_w = seq_width(self.seq_max - self.seq_min);
        let o = offsets(
            n as u64,
            seq_w as u64,
            wide,
            kheap_len as u64,
            vheap_len as u64,
        );
        let to_u32 = |v: u64| u32::try_from(v).expect("GB1 block larger than 4 GiB");
        let (seq_off, vend_off, kheap_off, vheap_off) = (
            o.seq_off as usize,
            o.vend_off as usize,
            o.kheap_off as usize,
            o.vheap_off as usize,
        );
        let g = n.div_ceil(16);
        let gsize = group_size(wide);
        let ow = off_width(wide);
        let k_at = kinds_at(wide);

        out.clear();
        out.resize(o.total as usize, 0);
        let b = out.as_mut_slice();

        // Header. Flags are filled in after the entry pass.
        b[0x00] = LAYOUT_V1;
        b[0x01] = KIND_DATA;
        b[0x04..0x06].copy_from_slice(&(n as u16).to_le_bytes());
        b[0x06..0x08].copy_from_slice(&(cp as u16).to_le_bytes());
        b[0x08] = seq_w as u8;
        b[0x0C..0x10].copy_from_slice(&to_u32(o.seq_off).to_le_bytes());
        b[0x10..0x14].copy_from_slice(&to_u32(o.vend_off).to_le_bytes());
        b[0x14..0x18].copy_from_slice(&to_u32(o.kheap_off).to_le_bytes());
        b[0x18..0x1C].copy_from_slice(&to_u32(kheap_len as u64).to_le_bytes());
        b[0x1C..0x20].copy_from_slice(&to_u32(o.vheap_off).to_le_bytes());
        b[0x20..0x24].copy_from_slice(&to_u32(vheap_len as u64).to_le_bytes());
        b[0x28..0x30].copy_from_slice(&self.seq_min.to_le_bytes());
        b[0x30..0x38].copy_from_slice(&self.seq_max.to_le_bytes());

        // Hints: padding everywhere, then overwritten for j < g below.
        for j in 0..16 {
            b[HINTS_OFF + 4 * j..HINTS_OFF + 4 * j + 4].copy_from_slice(&HEAD_PAD_BYTES);
        }
        // Unused lanes of the last group: heads = padding, tags = 0,
        // kend = kheap_len, kinds = 0.
        let last_grp = GROUPS_OFF + (g - 1) * gsize;
        for lane in (n - 16 * (g - 1))..16 {
            b[last_grp + 4 * lane..last_grp + 4 * lane + 4].copy_from_slice(&HEAD_PAD_BYTES);
            let at = last_grp + G_KEND + ow * lane;
            b[at..at + ow].copy_from_slice(&(kheap_len as u32).to_le_bytes()[..ow]);
        }

        // Key heap prefix.
        b[kheap_off..kheap_off + cp].copy_from_slice(&self.keys[..cp]);
        let mut kpos = cp;
        let (mut unique, mut plain) = (true, true);
        let mut key_start = 0;
        for i in 0..n {
            let key = &self.keys[key_start..self.key_ends[i]];
            key_start = self.key_ends[i];
            let rest = &key[cp..];
            let valid = rest.len().min(4);
            let stored = head(rest).to_le_bytes();
            let kb = self.kinds[i];
            unique &= kb & SAME_KEY == 0;
            plain &= kb & 0x07 == Kind::Value as u8 && valid == 4;

            let suffix = &rest[valid..];
            b[kheap_off + kpos..kheap_off + kpos + suffix.len()].copy_from_slice(suffix);
            kpos += suffix.len();

            let (grp, lane) = (i / 16, i % 16);
            let go = GROUPS_OFF + grp * gsize;
            b[go + 4 * lane..go + 4 * lane + 4].copy_from_slice(&stored);
            b[go + G_TAGS + lane] = self.tags[i];
            let at = go + G_KEND + ow * lane;
            b[at..at + ow].copy_from_slice(&(kpos as u32).to_le_bytes()[..ow]);
            b[go + k_at + lane] = kb | (((4 - valid) as u8) << 3);
            if lane == 15 || i == n - 1 {
                b[HINTS_OFF + 4 * grp..HINTS_OFF + 4 * grp + 4].copy_from_slice(&stored);
            }

            if seq_w > 0 {
                let d = (self.seqs[i] - self.seq_min).to_le_bytes();
                let at = seq_off + i * seq_w;
                b[at..at + seq_w].copy_from_slice(&d[..seq_w]);
            }
            let at = vend_off + i * ow;
            b[at..at + ow].copy_from_slice(&(self.value_ends[i] as u32).to_le_bytes()[..ow]);
        }
        debug_assert_eq!(kpos, kheap_len);
        b[vheap_off..].copy_from_slice(&self.values);

        let flags = if unique { FLAG_UNIQUE_KEYS } else { 0 }
            | if plain { FLAG_ALL_PLAIN } else { 0 }
            | if wide { FLAG_WIDE } else { 0 };
        b[0x02..0x04].copy_from_slice(&flags.to_le_bytes());

        self.reset();
    }

    fn reset(&mut self) {
        self.keys.clear();
        self.key_ends.clear();
        self.values.clear();
        self.value_ends.clear();
        self.seqs.clear();
        self.kinds.clear();
        self.tags.clear();
        self.cp = 0;
        self.acc = HeapAcc::default();
        self.seq_min = 0;
        self.seq_max = 0;
    }
}

// ───────────────────────────── reader ─────────────────────────────

/// The parsed, checked header of a block. Plain data, so a caller that owns
/// the block bytes (a table iterator) can keep it beside them and rebuild a
/// [`BlockReader`] without parsing again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockLayout {
    n: usize,
    g: usize,
    cp: usize,
    flags: u16,
    wide: bool,
    seq_w: usize,
    seq_off: usize,
    vend_off: usize,
    kheap_off: usize,
    kheap_len: usize,
    vheap_off: usize,
    vheap_len: usize,
    seq_base: Seq,
    seq_max: Seq,
}

impl BlockLayout {
    /// Constant-time checks: layout and kind bytes, flags, reserved fields,
    /// `1 <= n <= 256`, `seq_w` canonical for the seq range, `WIDE` exactly
    /// when a heap exceeds 65,535 bytes, and every section offset equal to
    /// the one canonical layout, ending at or before `data.len()` with only
    /// zero bytes after the value heap (G2). Then the O(n) kinds check.
    pub(crate) fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < GROUPS_OFF {
            return Err(corrupt("shorter than header and hints"));
        }
        if data[0x00] != LAYOUT_V1 {
            return Err(corrupt("unknown layout"));
        }
        if data[0x01] != KIND_DATA {
            return Err(corrupt("not a data block"));
        }
        let flags = get_u16(data, 0x02);
        if flags & !FLAGS_KNOWN != 0 {
            return Err(corrupt("unknown flags"));
        }
        let n = usize::from(get_u16(data, 0x04));
        if !(1..=BLOCK_MAX_ENTRIES).contains(&n) {
            return Err(corrupt("entry count out of range"));
        }
        let cp = usize::from(get_u16(data, 0x06));
        let seq_w = data[0x08];
        if !matches!(seq_w, 0 | 1 | 2 | 4 | 8) {
            return Err(corrupt("bad seq width"));
        }
        if data[0x09..0x0C] != [0, 0, 0] || get_u32(data, 0x24) != 0 || get_u64(data, 0x38) != 0 {
            return Err(corrupt("reserved field not zero"));
        }
        let seq_off = u64::from(get_u32(data, 0x0C));
        let vend_off = u64::from(get_u32(data, 0x10));
        let kheap_off = u64::from(get_u32(data, 0x14));
        let kheap_len = u64::from(get_u32(data, 0x18));
        let vheap_off = u64::from(get_u32(data, 0x1C));
        let vheap_len = u64::from(get_u32(data, 0x20));
        let seq_base = get_u64(data, 0x28);
        let seq_max = get_u64(data, 0x30);
        if seq_max < seq_base || seq_width(seq_max - seq_base) != usize::from(seq_w) {
            return Err(corrupt("seq range does not match seq width"));
        }
        let wide = flags & FLAG_WIDE != 0;
        if wide != (kheap_len > NARROW_MAX || vheap_len > NARROW_MAX) {
            return Err(corrupt("WIDE flag does not match heap sizes"));
        }
        if cp as u64 > kheap_len {
            return Err(corrupt("common prefix longer than key heap"));
        }
        let want = offsets(n as u64, u64::from(seq_w), wide, kheap_len, vheap_len);
        let got = Offsets {
            seq_off,
            vend_off,
            kheap_off,
            vheap_off,
            total: want.total,
        };
        if got != want || want.total > data.len() as u64 {
            return Err(corrupt("section offsets or length do not match the layout"));
        }
        // Guardrail G2 (traversal design §13.1): bytes after the value heap
        // are allowed, so page-exact blocks need only a builder change, but
        // they must be zero.
        if data[want.total as usize..].iter().any(|&b| b != 0) {
            return Err(corrupt("non-zero bytes after the value heap"));
        }
        Self::check_kinds(data, n, wide, flags)?;
        // Every value below is at most `data.len()`, so it fits in usize.
        Ok(BlockLayout {
            n,
            g: n.div_ceil(16),
            cp,
            flags,
            wide,
            seq_w: usize::from(seq_w),
            seq_off: seq_off as usize,
            vend_off: vend_off as usize,
            kheap_off: kheap_off as usize,
            kheap_len: kheap_len as usize,
            vheap_off: vheap_off as usize,
            vheap_len: vheap_len as usize,
            seq_base,
            seq_max,
        })
    }

    /// O(n) over the kinds column (review item 13). Every kinds byte is
    /// well formed, entry 0 has no `SAME_KEY`, unused lanes are 0, and the
    /// flags the reader relies on are exact: `UNIQUE_KEYS` iff no `SAME_KEY`
    /// bit, `ALL_PLAIN` iff every entry is a Value with 4 valid head bytes.
    fn check_kinds(data: &[u8], n: usize, wide: bool, flags: u16) -> Result<()> {
        let (mut any_same, mut all_plain) = (false, true);
        let g = n.div_ceil(16);
        for grp in 0..g {
            let at = GROUPS_OFF + grp * group_size(wide) + kinds_at(wide);
            for (lane, &kb) in data[at..at + 16].iter().enumerate() {
                let i = 16 * grp + lane;
                if i >= n {
                    if kb != 0 {
                        return Err(corrupt("unused kinds lane not zero"));
                    }
                    continue;
                }
                let kind = kb & 0x07;
                let pad = (kb >> 3) & 0x07;
                if kb & KINDS_RESERVED != 0 || Kind::from_u8(kind).is_none() || pad > 4 {
                    return Err(corrupt("bad kinds byte"));
                }
                if kb & SAME_KEY != 0 {
                    if i == 0 {
                        return Err(corrupt("SAME_KEY on entry 0"));
                    }
                    any_same = true;
                }
                all_plain &= kind == Kind::Value as u8 && pad == 0;
            }
        }
        if (flags & FLAG_UNIQUE_KEYS != 0) == any_same {
            return Err(corrupt("UNIQUE_KEYS flag does not match SAME_KEY bits"));
        }
        if (flags & FLAG_ALL_PLAIN != 0) != all_plain {
            return Err(corrupt("ALL_PLAIN flag does not match the entries"));
        }
        Ok(())
    }

    pub(crate) fn len(&self) -> usize {
        self.n
    }

    /// The layout of `data`, a block that [`BlockLayout::parse`] accepted
    /// before, read back from the header's fixed offsets with no check
    /// (slice 024): a cached block keeps only its bytes, and a hit reads
    /// its layout from the header line it touches first anyway. Gives what
    /// `parse` gave for the same bytes; a `data` shorter than the header is
    /// an error, never a panic. Callers must hold bytes that `parse`
    /// accepted and that have not changed since (`table::CachedBlock`).
    pub(crate) fn from_verified(data: &[u8]) -> Result<Self> {
        if data.len() < GROUPS_OFF {
            return Err(corrupt("shorter than header and hints"));
        }
        let flags = get_u16(data, 0x02);
        let n = usize::from(get_u16(data, 0x04));
        let layout = BlockLayout {
            n,
            g: n.div_ceil(16),
            cp: usize::from(get_u16(data, 0x06)),
            flags,
            wide: flags & FLAG_WIDE != 0,
            seq_w: usize::from(data[0x08]),
            seq_off: get_u32(data, 0x0C) as usize,
            vend_off: get_u32(data, 0x10) as usize,
            kheap_off: get_u32(data, 0x14) as usize,
            kheap_len: get_u32(data, 0x18) as usize,
            vheap_off: get_u32(data, 0x1C) as usize,
            vheap_len: get_u32(data, 0x20) as usize,
            seq_base: get_u64(data, 0x28),
            seq_max: get_u64(data, 0x30),
        };
        debug_assert!(
            Self::parse(data).is_ok_and(|p| p == layout),
            "from_verified on a block parse does not accept, or reads it differently"
        );
        Ok(layout)
    }

    /// Bytes from the block's start to its value heap: every byte a point
    /// read touches besides the value (header, hints, groups, seq and
    /// value-end columns, key heap). What a cache hit prefetches (slice
    /// 024, requirement 3).
    pub(crate) fn front_len(&self) -> usize {
        self.vheap_off
    }
}

/// A parsed, bounds-checked view of one `GB1` data block.
#[derive(Debug, Clone, Copy)]
pub struct BlockReader<'a> {
    data: &'a [u8],
    kernels: &'static Kernels,
    layout: BlockLayout,
}

/// `Less`/`Equal`/`Greater` of `a` against `b`, bytewise, via `mismatch`.
#[inline]
fn cmp_bytes(k: &Kernels, a: &[u8], b: &[u8]) -> Ordering {
    let m = k.mismatch(a, b);
    if m < a.len() && m < b.len() {
        a[m].cmp(&b[m])
    } else {
        a.len().cmp(&b.len())
    }
}

/// Bits `lo..hi` set, for `lo <= hi <= 16`.
#[inline]
fn lane_mask(lo: usize, hi: usize) -> u32 {
    ((1u32 << hi) - 1) & !((1u32 << lo) - 1)
}

/// The needle's view after the block prefix: its head, valid-byte count and
/// the bytes past the head.
#[derive(Clone, Copy)]
struct Needle<'k> {
    head: i32,
    valid: usize,
    suffix: &'k [u8],
}

impl<'a> BlockReader<'a> {
    /// Parses `data` with the process-wide kernels (`gluon_simd::kernels()`).
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        Self::parse_with_kernels(data, gluon_simd::kernels())
    }

    /// Parses `data`, using `kernels` for every seek and get. Tests use this
    /// to force a SIMD level; results must not depend on it.
    pub fn parse_with_kernels(data: &'a [u8], kernels: &'static Kernels) -> Result<Self> {
        let layout = BlockLayout::parse(data)?;
        Ok(BlockReader {
            data,
            kernels,
            layout,
        })
    }

    /// A reader over `data` whose header was already parsed into `layout`
    /// (by [`BlockLayout::parse`] on these same bytes).
    pub(crate) fn from_layout(
        data: &'a [u8],
        layout: BlockLayout,
        kernels: &'static Kernels,
    ) -> Self {
        BlockReader {
            data,
            kernels,
            layout,
        }
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.layout.n
    }

    /// Always false for a parsed block (`n >= 1`).
    pub fn is_empty(&self) -> bool {
        self.layout.n == 0
    }

    // Column access. `parse` checked that every section lies inside `data`
    // at its canonical offset, so for `grp < g` and `i < n` these indices
    // are in bounds. Values read from the columns are checked before use.

    fn group_off(&self, grp: usize) -> usize {
        GROUPS_OFF + grp * group_size(self.layout.wide)
    }

    fn hints(&self) -> Result<&'a [u8; 64]> {
        let d: &'a [u8] = self.data;
        <&[u8; 64]>::try_from(&d[HINTS_OFF..HINTS_OFF + 64]).map_err(|_| corrupt("hints"))
    }

    fn heads(&self, grp: usize) -> Result<&'a [u8; 64]> {
        let d: &'a [u8] = self.data;
        let at = self.group_off(grp);
        <&[u8; 64]>::try_from(&d[at..at + 64]).map_err(|_| corrupt("heads"))
    }

    fn tags(&self, grp: usize) -> Result<&'a [u8; 16]> {
        let d: &'a [u8] = self.data;
        let at = self.group_off(grp) + G_TAGS;
        <&[u8; 16]>::try_from(&d[at..at + 16]).map_err(|_| corrupt("tags"))
    }

    fn kend(&self, i: usize) -> usize {
        let at = self.group_off(i / 16) + G_KEND;
        if self.layout.wide {
            get_u32(self.data, at + 4 * (i % 16)) as usize
        } else {
            usize::from(get_u16(self.data, at + 2 * (i % 16)))
        }
    }

    fn kind_byte(&self, i: usize) -> u8 {
        self.data[self.group_off(i / 16) + kinds_at(self.layout.wide) + i % 16]
    }

    fn vend(&self, i: usize) -> usize {
        if self.layout.wide {
            get_u32(self.data, self.layout.vend_off + 4 * i) as usize
        } else {
            usize::from(get_u16(self.data, self.layout.vend_off + 2 * i))
        }
    }

    fn kheap(&self) -> &'a [u8] {
        let d: &'a [u8] = self.data;
        &d[self.layout.kheap_off..self.layout.kheap_off + self.layout.kheap_len]
    }

    fn prefix(&self) -> &'a [u8] {
        &self.kheap()[..self.layout.cp]
    }

    /// Valid head bytes of entry `i` (0..=4).
    fn valid(&self, i: usize) -> Result<usize> {
        let pad = usize::from((self.kind_byte(i) >> 3) & 0x07);
        4usize
            .checked_sub(pad)
            .ok_or_else(|| corrupt("valid-byte count above 4"))
    }

    /// Key bytes of entry `i` past its head.
    fn suffix(&self, i: usize) -> Result<&'a [u8]> {
        let start = if i == 0 {
            self.layout.cp
        } else {
            self.kend(i - 1)
        };
        self.kheap()
            .get(start..self.kend(i))
            .ok_or_else(|| corrupt("key end offsets out of order or past the key heap"))
    }

    fn seq(&self, i: usize) -> Result<Seq> {
        let w = self.layout.seq_w;
        if w == 0 {
            return Ok(self.layout.seq_base);
        }
        let at = self.layout.seq_off + i * w;
        let mut d = [0u8; 8];
        d[..w].copy_from_slice(&self.data[at..at + w]);
        let delta = u64::from_le_bytes(d);
        if delta > self.layout.seq_max - self.layout.seq_base {
            return Err(corrupt("seq delta above seq_max"));
        }
        Ok(self.layout.seq_base + delta)
    }

    fn kind(&self, i: usize) -> Result<Kind> {
        Kind::from_u8(self.kind_byte(i) & 0x07).ok_or_else(|| corrupt("unknown entry kind"))
    }

    fn value(&self, i: usize) -> Result<&'a [u8]> {
        let d: &'a [u8] = self.data;
        let vheap = &d[self.layout.vheap_off..self.layout.vheap_off + self.layout.vheap_len];
        let start = if i == 0 { 0 } else { self.vend(i - 1) };
        vheap
            .get(start..self.vend(i))
            .ok_or_else(|| corrupt("value end offsets out of order or past the value heap"))
    }

    /// Entry `i`, for `i < len()`.
    pub fn entry(&self, i: usize) -> Result<Entry> {
        let mut key = Vec::new();
        let (seq, kind, value) = self.entry_into(i, &mut key, false)?;
        let value = self
            .data
            .get(value)
            .ok_or_else(|| corrupt("value past the block"))?;
        Ok(Entry {
            key,
            seq,
            kind,
            value: value.to_vec(),
        })
    }

    /// Entry `i`, for `i < len()`, without allocating (slice 019): its user
    /// key is assembled into `key` (its capacity is reused), and its value
    /// is returned as a byte range of the block's data, which is checked to
    /// lie in the value heap.
    ///
    /// `has_prefix` says that `key` holds a key this call decoded from
    /// this same block, so it already starts with the block's common
    /// prefix, which is then kept rather than copied again. (A false claim
    /// gives a wrong key, never a panic.)
    pub(crate) fn entry_into(
        &self,
        i: usize,
        key: &mut Vec<u8>,
        has_prefix: bool,
    ) -> Result<(Seq, Kind, Range<usize>)> {
        if i >= self.layout.n {
            return Err(Error::InvalidArgument(format!(
                "entry {i} of a {}-entry block",
                self.layout.n
            )));
        }
        let kb = self.kind_byte(i);
        if kb & KINDS_RESERVED != 0 || (i == 0 && kb & SAME_KEY != 0) {
            return Err(corrupt("bad kinds byte"));
        }
        let kind = self.kind(i)?;
        let valid = self.valid(i)?;
        let suffix = self.suffix(i)?;
        let s = self.heads(i / 16)?;
        let lane = 4 * (i % 16);
        let hb = [s[lane + 3] ^ 0x80, s[lane + 2], s[lane + 1], s[lane]];
        if valid < 4 && (!suffix.is_empty() || hb[valid..].iter().any(|&x| x != 0)) {
            return Err(corrupt("short key with stray head or suffix bytes"));
        }
        let cp = self.layout.cp;
        if has_prefix && key.len() >= cp {
            key.truncate(cp);
        } else {
            key.clear();
            key.extend_from_slice(self.prefix());
        }
        key.reserve(4 + suffix.len());
        // All four head bytes (a fixed-size copy), then cut to the valid ones.
        key.extend_from_slice(&hb);
        key.truncate(cp + valid);
        key.extend_from_slice(suffix);
        Ok((self.seq(i)?, kind, self.value_range(i)?))
    }

    /// Prefetches the lines of entry `i`'s value (slice 024, requirement
    /// 3), if prefetch is on; a value range that does not check out is
    /// skipped here and reported by the read that uses it.
    #[inline]
    fn prefetch_value(&self, i: usize) {
        if !crate::table::prefetch_on() {
            return;
        }
        if let Ok(r) = self.value_range(i) {
            let end = r
                .end
                .min(r.start.saturating_add(crate::table::VALUE_PREFETCH_BYTES));
            crate::table::prefetch_span(self.data, r.start, end);
        }
    }

    /// The byte range of entry `i`'s value in `data`, checked as
    /// [`BlockReader::value`] checks it.
    fn value_range(&self, i: usize) -> Result<Range<usize>> {
        let start = if i == 0 { 0 } else { self.vend(i - 1) };
        let end = self.vend(i);
        if start > end || end > self.layout.vheap_len {
            return Err(corrupt(
                "value end offsets out of order or past the value heap",
            ));
        }
        Ok(self.layout.vheap_off + start..self.layout.vheap_off + end)
    }

    /// Splits `key` against the block prefix. `Err(ord)` when `key` does not
    /// start with the prefix: `Less` if it sorts before every entry,
    /// `Greater` if after.
    fn needle<'k>(&self, key: &'k [u8]) -> std::result::Result<Needle<'k>, Ordering> {
        let p = self.prefix();
        let m = self.kernels.mismatch(key, p);
        if m < p.len() {
            return Err(if m == key.len() || key[m] < p[m] {
                Ordering::Less
            } else {
                Ordering::Greater
            });
        }
        let rest = &key[p.len()..];
        let valid = rest.len().min(4);
        Ok(Needle {
            head: head(rest),
            valid,
            suffix: &rest[valid..],
        })
    }

    /// Order of entry `i` against the needle, given that their heads are
    /// equal: the valid-byte counts decide first (a shorter rest is a prefix
    /// of the longer one), then the suffixes.
    fn cmp_tied(&self, i: usize, nd: &Needle<'_>) -> Result<Ordering> {
        let v = self.valid(i)?;
        if v != nd.valid {
            return Ok(v.cmp(&nd.valid));
        }
        Ok(cmp_bytes(self.kernels, self.suffix(i)?, nd.suffix))
    }

    /// Stored head of entry `i`, as the `i32` lane value.
    fn head_of(&self, i: usize) -> Result<i32> {
        let s = self.heads(i / 16)?;
        let lane = 4 * (i % 16);
        Ok(i32::from_le_bytes([
            s[lane],
            s[lane + 1],
            s[lane + 2],
            s[lane + 3],
        ]))
    }

    /// Whether entry `i`'s user key equals the needle: head, valid-byte
    /// count and suffix. The head is compared too, so the answer does not
    /// rest on rank counts over a group that might not be sorted.
    fn key_equals(&self, i: usize, nd: &Needle<'_>) -> Result<bool> {
        Ok(self.head_of(i)? == nd.head && self.cmp_tied(i, nd)? == Ordering::Equal)
    }

    /// First group whose hint is `>= head`, or `None` past the last group.
    fn first_group(&self, h: i32) -> Result<Option<usize>> {
        let (lt, _) = self.kernels.rank16_i32(self.hints()?, h);
        let grp = lt as usize;
        Ok((grp < self.layout.g).then_some(grp))
    }

    /// Entries `lo..hi` whose head equals `h`; everything before `lo` has a
    /// smaller head and everything from `hi` a larger one. The run may cross
    /// group boundaries (E-M1); positions are clamped to `n`, which removes
    /// padding lanes when `h` equals `HEAD_PAD`.
    fn tie_run(&self, h: i32) -> Result<(usize, usize)> {
        let n = self.layout.n;
        let Some(mut grp) = self.first_group(h)? else {
            return Ok((n, n));
        };
        let (lt, mut le) = self.kernels.rank16_i32(self.heads(grp)?, h);
        let lo = (16 * grp + lt as usize).min(n);
        let mut hi = (16 * grp + le as usize).min(n);
        while le == 16 && grp + 1 < self.layout.g {
            grp += 1;
            le = self.kernels.rank16_i32(self.heads(grp)?, h).1;
            hi = (16 * grp + le as usize).min(n);
        }
        Ok((lo, hi.max(lo)))
    }

    /// Lower bound: index of the first entry whose user key is `>= key`, or
    /// `len()` if there is none.
    pub fn seek(&self, key: &[u8]) -> Result<usize> {
        let nd = match self.needle(key) {
            Ok(nd) => nd,
            Err(Ordering::Less) => return Ok(0),
            Err(_) => return Ok(self.layout.n),
        };
        let (mut lo, mut hi) = self.tie_run(nd.head)?;
        // Binary search by full key inside the tie run (E-M1 fix 1): heads
        // can degenerate, so the run may be long.
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.cmp_tied(mid, &nd)? == Ordering::Less {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Ok(lo)
    }

    /// Index of the first entry whose user key equals `key`, if any. Tags
    /// filter the tie run before any key byte is read; the run is followed
    /// into later groups while it fills a group to its end (E-M1).
    fn find_key(&self, nd: &Needle<'_>, hash: u64) -> Result<Option<usize>> {
        let Some(mut grp) = self.first_group(nd.head)? else {
            return Ok(None);
        };
        let n = self.layout.n;
        let t = tag(hash);
        let (mut lt, mut le) = self.kernels.rank16_i32(self.heads(grp)?, nd.head);
        loop {
            let base = 16 * grp;
            let end = (base + le as usize).min(n);
            let start = (base + lt as usize).min(end);
            if start < end {
                let mut m = u32::from(self.kernels.match16_u8(self.tags(grp)?, t))
                    & lane_mask(start - base, end - base);
                while m != 0 {
                    let i = base + m.trailing_zeros() as usize;
                    // A tag match is very likely the key: start fetching
                    // its value before the key compare (slice 024).
                    self.prefetch_value(i);
                    if self.key_equals(i, nd)? {
                        return Ok(Some(i));
                    }
                    m &= m - 1;
                }
            }
            if le < 16 || grp + 1 >= self.layout.g {
                return Ok(None);
            }
            grp += 1;
            lt = 0;
            le = self.kernels.rank16_i32(self.heads(grp)?, nd.head).1;
        }
    }

    /// Index of the newest version of `key` with `seq <= snapshot`.
    pub(crate) fn find_visible(
        &self,
        key: &[u8],
        hash: u64,
        snapshot: Seq,
    ) -> Result<Option<usize>> {
        let Ok(nd) = self.needle(key) else {
            return Ok(None);
        };
        let nd = &nd;
        let Some(first) = self.find_key(nd, hash)? else {
            return Ok(None);
        };
        if self.layout.flags & FLAG_UNIQUE_KEYS != 0 {
            // One version only; with seq_max <= snapshot it is visible
            // without reading the seq column.
            if self.layout.seq_max <= snapshot || self.seq(first)? <= snapshot {
                return Ok(Some(first));
            }
            // A miss is the only answer a forged flag can make wrong, so
            // check it here (review round 2): the next entry must not
            // carry the same key.
            if first + 1 < self.layout.n && self.key_equals(first + 1, nd)? {
                return Err(corrupt("UNIQUE_KEYS set on a repeated key"));
            }
            return Ok(None);
        }
        let mut i = first;
        loop {
            if self.seq(i)? <= snapshot {
                return Ok(Some(i));
            }
            i += 1;
            if i >= self.layout.n {
                return Ok(None);
            }
            if self.kind_byte(i) & SAME_KEY == 0 {
                // The run ended; on this miss path, confirm that the next
                // entry really is a different key (review round 2).
                if self.key_equals(i, nd)? {
                    return Err(corrupt("SAME_KEY missing on a repeated key"));
                }
                return Ok(None);
            }
            // The SAME_KEY bit is cross-checked on the path that uses it
            // (review item 13): a walked entry must carry the same key.
            if !self.key_equals(i, nd)? {
                return Err(corrupt("SAME_KEY set on a different key"));
            }
        }
    }

    /// As [`BlockReader::get`], with the caller's `key_hash(key)`.
    pub(crate) fn get_hashed(
        &self,
        key: &[u8],
        hash: u64,
        snapshot: Seq,
    ) -> Result<Option<(Seq, Kind, Vec<u8>)>> {
        match self.find_visible(key, hash, snapshot)? {
            None => Ok(None),
            Some(i) => Ok(Some((self.seq(i)?, self.kind(i)?, self.value(i)?.to_vec()))),
        }
    }

    /// The newest version of `key` in this block with `seq <= snapshot`.
    pub fn get(&self, key: &[u8], snapshot: Seq) -> Result<Option<(Seq, Kind, Vec<u8>)>> {
        self.get_hashed(key, key_hash(key), snapshot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::SimRng;

    /// The cut rule relies on `size_with` and `estimated_size` being exact.
    #[test]
    fn size_tracking_is_exact() {
        for seed in 0..64u64 {
            let mut rng = SimRng::new(seed);
            let mut keys: Vec<Vec<u8>> = (0..1 + rng.below(300))
                .map(|_| {
                    let mut k = if rng.chance(1, 2) {
                        b"shared/prefix/".to_vec()
                    } else {
                        Vec::new()
                    };
                    let len = rng.below(12) as usize;
                    k.extend((0..len).map(|_| [0u8, 0x61, 0x62, 0xFF][rng.below(4) as usize]));
                    k
                })
                .collect();
            keys.sort();
            keys.dedup();
            keys.truncate(BLOCK_MAX_ENTRIES);
            let mut b = BlockBuilder::new();
            for (i, k) in keys.iter().enumerate() {
                let bits = 8 * (1 + rng.below(6));
                let seq = 1 + rng.below(1 << bits);
                let v = vec![7u8; rng.below(40) as usize];
                let predicted = b.size_with(k, seq, v.len());
                b.add(k, seq, Kind::Value, &v);
                assert_eq!(b.estimated_size(), predicted, "seed {seed} entry {i}");
            }
            let est = b.estimated_size();
            let bytes = b.finish();
            assert_eq!(bytes.len(), est, "seed {seed}");
            assert!(BlockLayout::parse(&bytes).is_ok(), "seed {seed}");
        }
    }

    #[test]
    fn heap_acc_shift_matches_recount() {
        let rests = [0usize, 1, 2, 3, 4, 5, 9];
        for d in 0..7 {
            let mut a = HeapAcc::default();
            let mut b = HeapAcc::default();
            for &r in &rests {
                a.push(r);
                b.push(r + d);
            }
            let s = a.shifted(d);
            assert_eq!(
                (s.short, s.long_n, s.long_sum),
                (b.short, b.long_n, b.long_sum)
            );
        }
    }
}
