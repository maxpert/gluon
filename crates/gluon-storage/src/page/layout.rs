//! Byte positions of a key page (design 04 §1.3, design 03 §1.2 and §1.3),
//! shared by the builder and the parser so that both derive the section
//! offsets the same way.

use gluon_simd::Kernels;

use crate::coding::xxh3;
use crate::error::{Error, Unknown};
use crate::key::HEAD_PAD;

use super::{PAGE_SIZE, PAYLOAD_END, PageBuf};

pub(super) const LAYOUT_GB2: u8 = 0x02;
pub(super) const KIND_KEY_PAGE: u8 = 0;

pub(super) const FLAG_UNIQUE_KEYS: u16 = 1 << 0;
pub(super) const FLAG_ALL_PLAIN: u16 = 1 << 1;
pub(super) const FLAG_CONT_PREV: u16 = 1 << 2;
pub(super) const FLAG_CONT_NEXT: u16 = 1 << 3;
pub(super) const FLAG_HAS_TOMBSTONE: u16 = 1 << 4;
pub(super) const FLAG_HAS_LARGE: u16 = 1 << 5;
pub(super) const FLAG_HAS_RUN: u16 = 1 << 6;
/// Design 06 §I.2.3 (slice IL1): the key page belongs to an ILV table. It
/// carries the 8-byte ILV head after `rend` (with `HAS_RUN`), `rhash` has
/// one entry per covered page, and `run_pages` counts the key page's own
/// pages. Set exactly when the table's footer has `ILV_TABLE` (rule I1);
/// never on an index page.
pub(super) const FLAG_ILV: u16 = 1 << 7;
/// Slice 060 (§3): the key page has no `vend` column (`vheap_len` = 0,
/// every `vend` is 0).
pub(super) const FLAG_NO_VEND: u16 = 1 << 8;
/// The flag bits an index page may carry (bits 0-6).
pub(super) const FLAGS_KNOWN: u16 = 0x7F;
/// The flag bits a key page may carry (bits 0-6, 7 for IL1 and 8 for slice
/// 060); bit 9 and up are unknown.
pub(super) const FLAGS_KNOWN_KEY: u16 = FLAGS_KNOWN | FLAG_ILV | FLAG_NO_VEND;

/// The newest codec byte any page carries (design 06 §3.1).
pub(super) const CODEC_NEWEST: u8 = 1;

/// Slice FMT-A: whether a key or index page whose trailer verifies was
/// written by a newer build: a layout byte, codec or flag no format version
/// has used. A known value where it does not belong (`FLAG_ILV` on an index
/// page, a codec the footer does not name) is damage, not this.
///
/// Run once per page-in, in the parse that hashes the whole page: never on
/// a page the cache holds, and never per lookup.
#[inline(always)]
pub(crate) fn is_newer(b: &PageBuf) -> bool {
    b[H_LAYOUT] != LAYOUT_GB2
        || b[T_CODEC] > CODEC_NEWEST
        || rd16(b, H_FLAGS) & !FLAGS_KNOWN_KEY != 0
}

/// The refusal of a page [`is_newer`] found. It names no file: whoever read
/// the page does ([`Error::in_file`]).
#[cold]
#[inline(never)]
pub(crate) fn newer_error(b: &PageBuf) -> Error {
    let (what, found, supported) = if b[H_LAYOUT] != LAYOUT_GB2 {
        ("page layout", b[H_LAYOUT].into(), LAYOUT_GB2.into())
    } else if b[T_CODEC] > CODEC_NEWEST {
        ("page codec", b[T_CODEC].into(), CODEC_NEWEST.into())
    } else {
        let flags = rd16(b, H_FLAGS);
        ("page flags", flags.into(), FLAGS_KNOWN_KEY.into())
    };
    Unknown {
        what,
        found,
        supported,
    }
    .error()
}

/// Design 06 §I.2.3: bytes of the ILV head at `rend_off + 4n` (`base` u32,
/// `head` u16, a reserved u16 that is 0).
pub(super) const ILV_HEAD_LEN: usize = 8;
/// Design 06 §I.2.2 (`ILV_BACK_MAX`): the format bound on `p − base` when
/// `head > 0`.
pub(super) const ILV_BACK_MAX: u32 = 16;

/// `kinds` byte: bits 0-2 the value kind, bits 3-5 `4 − valid head bytes`,
/// bit 6 zero, bit 7 `SAME_KEY`.
pub(super) const KINDS_CODE: u8 = 0x07;
pub(super) const KINDS_BIT6: u8 = 0x40;
pub(super) const SAME_KEY: u8 = 0x80;

/// Header fields.
pub(super) const H_LAYOUT: usize = 0x00;
pub(super) const H_KIND: usize = 0x01;
pub(super) const H_FLAGS: usize = 0x02;
pub(super) const H_N: usize = 0x04;
pub(super) const H_CP_LEN: usize = 0x06;
pub(super) const H_SEQ_W: usize = 0x08;
pub(super) const H_ILEVEL: usize = 0x09;
pub(super) const H_SEQ_OFF: usize = 0x0A;
pub(super) const H_VEND_OFF: usize = 0x0C;
pub(super) const H_KHEAP_OFF: usize = 0x0E;
pub(super) const H_KHEAP_LEN: usize = 0x10;
pub(super) const H_VHEAP_OFF: usize = 0x12;
pub(super) const H_VHEAP_LEN: usize = 0x14;
pub(super) const H_RUN_PAGES: usize = 0x16;
pub(super) const H_SEQ_BASE: usize = 0x18;
pub(super) const H_SEQ_MAX: usize = 0x20;
pub(super) const H_AUX: usize = 0x28;
pub(super) const H_REND_OFF: usize = 0x2C;
pub(super) const H_RHASH_OFF: usize = 0x2E;
pub(super) const H_PREFIX16: usize = 0x30;

pub(super) const HINTS_OFF: usize = 0x40;
pub(super) const GROUPS_OFF: usize = 0x80;
pub(super) const GROUP_SIZE: usize = 128;
/// Group-relative offsets of the tag, key-end and kinds lanes.
pub(super) const G_TAGS: usize = 0x40;
pub(super) const G_KEND: usize = 0x50;
pub(super) const G_KINDS: usize = 0x70;

/// Trailer fields (design 03 §1.2).
pub(super) const T_OBJECT_ID: usize = 0xFE8;
pub(super) const T_PAGE_NO: usize = 0xFF0;
pub(super) const T_PAGE_TYPE: usize = 0xFF4;
pub(super) const T_CODEC: usize = 0xFF5;
pub(super) const T_RESERVED: usize = 0xFF6;
pub(super) const T_CHECKSUM: usize = 0xFF8;

/// Bytes of a large reference in the value heap (§1.5).
pub(super) const LARGE_REF_LEN: usize = 16;

/// Stored bytes of an unused head lane or hint: `HEAD_PAD` little-endian.
pub(super) const HEAD_PAD_BYTES: [u8; 4] = HEAD_PAD.to_le_bytes();

pub(super) fn align8(x: usize) -> usize {
    x.div_ceil(8) * 8
}

/// Smallest allowed width (0, 1, 2, 4 or 8 bytes) that holds `span`.
pub(super) fn seq_width(span: u64) -> usize {
    match span {
        0 => 0,
        1..=0xFF => 1,
        0x100..=0xFFFF => 2,
        0x1_0000..=0xFFFF_FFFF => 4,
        _ => 8,
    }
}

/// The stored head of `rest` (design 01 §6.1) as page bytes: the first
/// `min(4, len)` bytes, zero padded, big-endian, top bit flipped, stored
/// little-endian.
pub(super) fn stored_head(rest: &[u8]) -> [u8; 4] {
    crate::key::head(rest).to_le_bytes()
}

/// The inverse of [`stored_head`]: the four head bytes as key bytes.
pub(super) fn head_key_bytes(stored: [u8; 4]) -> [u8; 4] {
    (u32::from_le_bytes(stored) ^ 0x8000_0000).to_be_bytes()
}

pub(super) fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Bytes of `key`'s suffix in the key heap under prefix length `cp`: what
/// follows the prefix and the (up to) 4 head bytes. `cp ≤ key.len()`.
pub(super) fn suffix_len(key: &[u8], cp: usize) -> usize {
    (key.len() - cp).saturating_sub(4)
}

/// Section offsets of a key page, all derived from seven values, so a page
/// has exactly one valid layout (§1.3: each section at the next multiple
/// of 8 after the previous one, in the order seq, `vend`, `rend`, key heap,
/// value heap, `rhash`).
///
/// Slice 060 (§3): without a `vend` column (`has_vend` false, a `NO_VEND`
/// page), `vend_off` is 0 and `vend_end` is `seq_end`, so the next section
/// starts at the next multiple of 8 after the seq column (or the groups).
///
/// IL1 (design 06 §I.2.3): on an ILV page with a run, the 8-byte head
/// follows `rend` inside its section, and `rhash` has `covered` entries
/// ([`Sections::derive_ilv`]).
///
/// Inputs are bounded by the callers (`n ≤ 256`, lengths ≤ 65,535,
/// `run_pages` and `rhash_count` ≤ 65,535), so no sum overflows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Sections {
    pub seq_off: usize,
    pub seq_end: usize,
    pub vend_off: usize,
    pub vend_end: usize,
    /// 0 without a run.
    pub rend_off: usize,
    pub rend_end: usize,
    pub kheap_off: usize,
    pub kheap_end: usize,
    pub vheap_off: usize,
    pub vheap_end: usize,
    /// 0 without a run.
    pub rhash_off: usize,
    /// End of the last section.
    pub end: usize,
}

impl Sections {
    /// The sections of a runs table's key page (and of an ILV table's key
    /// page without a run): no ILV head, and `rhash` has `run_pages`
    /// entries.
    pub(super) fn derive(
        n: usize,
        seq_w: usize,
        has_vend: bool,
        has_run: bool,
        kheap_len: usize,
        vheap_len: usize,
        run_pages: usize,
    ) -> Sections {
        let groups_end = GROUPS_OFF + GROUP_SIZE * n.div_ceil(16);
        let (seq_off, seq_end) = if seq_w == 0 {
            (0, groups_end)
        } else {
            (groups_end, groups_end + n * seq_w)
        };
        let (vend_off, vend_end) = if has_vend {
            let v = align8(seq_end);
            (v, v + 2 * n)
        } else {
            (0, seq_end)
        };
        let (rend_off, rend_end) = if has_run {
            let r = align8(vend_end);
            (r, r + 4 * n)
        } else {
            (0, vend_end)
        };
        let kheap_off = align8(rend_end);
        let kheap_end = kheap_off + kheap_len;
        let vheap_off = align8(kheap_end);
        let vheap_end = vheap_off + vheap_len;
        let (rhash_off, end) = if has_run {
            let r = align8(vheap_end);
            (r, r + 8 * run_pages)
        } else {
            (0, vheap_end)
        };
        Sections {
            seq_off,
            seq_end,
            vend_off,
            vend_end,
            rend_off,
            rend_end,
            kheap_off,
            kheap_end,
            vheap_off,
            vheap_end,
            rhash_off,
            end,
        }
    }

    /// Design 06 §I.2.3 (rule I3): the sections of an ILV page with a run:
    /// as [`Sections::derive`] with a run and `rhash_count` entries in
    /// `rhash` (`covered`), with the 8-byte ILV head counted in the `rend`
    /// section, whose end is then `rend_off + 4n + 8`. The head is a
    /// multiple of 8 bytes, so every later section moves by exactly 8.
    ///
    /// The section offsets up to and including the head do not depend on
    /// `rhash_count`, so a parser derives with 0 first, reads `rend[n-1]`
    /// and the head (in the payload when that layout [`Sections::fits`]),
    /// and derives again with `covered`. Only ILV pages call this: a runs
    /// table's page takes [`Sections::derive`] alone.
    pub(super) fn derive_ilv(
        n: usize,
        seq_w: usize,
        has_vend: bool,
        kheap_len: usize,
        vheap_len: usize,
        rhash_count: usize,
    ) -> Sections {
        let s = Sections::derive(n, seq_w, has_vend, true, kheap_len, vheap_len, rhash_count);
        Sections {
            rend_end: s.rend_end + ILV_HEAD_LEN,
            kheap_off: s.kheap_off + ILV_HEAD_LEN,
            kheap_end: s.kheap_end + ILV_HEAD_LEN,
            vheap_off: s.vheap_off + ILV_HEAD_LEN,
            vheap_end: s.vheap_end + ILV_HEAD_LEN,
            rhash_off: s.rhash_off + ILV_HEAD_LEN,
            end: s.end + ILV_HEAD_LEN,
            ..s
        }
    }

    /// Whether the sections fit the payload (close rule 1, §1.4).
    pub(super) fn fits(&self) -> bool {
        self.end <= PAYLOAD_END
    }

    /// The byte ranges after the groups that hold no section: they must be
    /// zero. Each range is `start..end` with `start ≤ end ≤ PAYLOAD_END`
    /// when [`Sections::fits`].
    pub(super) fn gaps(&self) -> [(usize, usize); 6] {
        let rhash_start = if self.rhash_off == 0 {
            self.vheap_end
        } else {
            self.rhash_off
        };
        let rend_start = if self.rend_off == 0 {
            self.vend_end
        } else {
            self.rend_off
        };
        // Without a `vend` column (slice 060) its range is empty at
        // `seq_end`; the padding after the seq column is the next gap.
        let vend_start = if self.vend_off == 0 {
            self.seq_end
        } else {
            self.vend_off
        };
        [
            (self.seq_end, vend_start),
            (self.vend_end, rend_start),
            (self.rend_end, self.kheap_off),
            (self.kheap_end, self.vheap_off),
            (self.vheap_end, rhash_start),
            (self.end, PAYLOAD_END),
        ]
    }
}

/// `u16` at `at` of a page (`at + 2 ≤ PAGE_SIZE`).
pub(super) fn rd16(b: &PageBuf, at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

pub(super) fn rd32(b: &PageBuf, at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

pub(super) fn rd64(b: &PageBuf, at: usize) -> u64 {
    let mut d = [0u8; 8];
    d.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(d)
}

pub(super) fn wr16(b: &mut PageBuf, at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

pub(super) fn wr32(b: &mut PageBuf, at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

pub(super) fn wr64(b: &mut PageBuf, at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

/// Writes the common trailer and the object-seeded checksum
/// (design 03 §1.2), the checksum by K1 at 4,088 bytes.
pub(super) fn seal(
    b: &mut PageBuf,
    object_id: u64,
    page_no: u32,
    page_type: u8,
    seed: u64,
    kernels: &Kernels,
) {
    seal_with(b, object_id, page_no, page_type, seed, kernels, 0, 0);
}

/// [`seal`] with the trailer `codec` and `dict` of a key page (slice CB,
/// design 06 §3.1): 0 and 0 on every other page.
#[allow(clippy::too_many_arguments)]
pub(super) fn seal_with(
    b: &mut PageBuf,
    object_id: u64,
    page_no: u32,
    page_type: u8,
    seed: u64,
    kernels: &Kernels,
    codec: u8,
    dict: u16,
) {
    wr64(b, T_OBJECT_ID, object_id);
    wr32(b, T_PAGE_NO, page_no);
    b[T_PAGE_TYPE] = page_type;
    b[T_CODEC] = codec;
    wr16(b, T_RESERVED, dict);
    let sum = match b.first_chunk::<T_CHECKSUM>() {
        Some(sealed) => kernels.xxh3_4088(sealed, seed),
        None => xxh3(&b[..T_CHECKSUM], seed),
    };
    wr64(b, T_CHECKSUM, sum);
}

pub(super) fn all_zero(b: &[u8]) -> bool {
    b.iter().all(|&x| x == 0)
}

const _: () = assert!(PAGE_SIZE == T_CHECKSUM + 8);
