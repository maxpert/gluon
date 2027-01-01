//! Byte positions of a `GB2` page, shared by the builder and the reader so that
//! both derive the section offsets the same way.

use crate::coding::get_u16;
use crate::error::{Error, Unknown};
use crate::key::HEAD_PAD;

use super::{CODEC_SIMDLZ, PAGE_SIZE, PAYLOAD_END, PageBuf, unknown_codec};
pub(crate) use crate::table_base::pages::{
    T_CHECKSUM, T_CODEC, T_OBJECT_ID, T_PAGE_NO, T_PAGE_TYPE, T_RESERVED,
};

pub(super) const LAYOUT_GB2: u8 = 0x02;

pub(super) const FLAG_CONT_PREV: u16 = 1 << 2;
pub(super) const FLAG_CONT_NEXT: u16 = 1 << 3;
/// The flag bits an index page has. Bits 0, 1 and 4-8 are reserved: a page that has
/// one is damaged, not newer.
pub(super) const FLAGS_KNOWN: u16 = FLAG_CONT_PREV | FLAG_CONT_NEXT;
/// The flag bits that are not a newer version's.
const FLAGS_GIVEN: u16 = 0x1FF;

/// Whether an index page whose trailer verifies was written by another
/// version: a layout byte, codec or flag this build does not know. A known value
/// where it does not belong is damage, not this.
///
/// Run once per page-in, in the check that hashes the whole page: never on
/// a page the cache holds, and never per lookup.
#[inline(always)]
pub(crate) fn is_newer(b: &PageBuf) -> bool {
    b[H_LAYOUT] != LAYOUT_GB2
        || unknown_codec(b[T_CODEC])
        || get_u16(b, H_FLAGS) & !FLAGS_GIVEN != 0
}

/// The refusal of a page [`is_newer`] found. It names no file: whoever read
/// the page does ([`Error::in_file`]).
#[cold]
#[inline(never)]
pub(crate) fn newer_error(b: &PageBuf) -> Error {
    let (what, found, supported) = if b[H_LAYOUT] != LAYOUT_GB2 {
        ("page layout", b[H_LAYOUT].into(), LAYOUT_GB2.into())
    } else if unknown_codec(b[T_CODEC]) {
        ("page codec", b[T_CODEC].into(), CODEC_SIMDLZ.into())
    } else {
        let flags = get_u16(b, H_FLAGS);
        ("page flags", flags.into(), FLAGS_GIVEN.into())
    };
    Unknown {
        what,
        found,
        supported,
    }
    .error()
}

/// `kinds` byte: bits 0-2 and 6 zero, bits 3-5 `4 − valid head bytes`, bit 7
/// `SAME_KEY`.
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
pub(super) const H_RESERVED_16: usize = 0x16;
pub(super) const H_SEQ_BASE: usize = 0x18;
pub(super) const H_SEQ_MAX: usize = 0x20;
pub(super) const H_AUX: usize = 0x28;
pub(super) const H_RESERVED_2C: usize = 0x2C;
pub(super) const H_PREFIX16: usize = 0x30;

pub(super) const HINTS_OFF: usize = 0x40;
pub(super) const GROUPS_OFF: usize = 0x80;
pub(super) const GROUP_SIZE: usize = 128;
/// Group-relative offsets of the 16 reserved bytes, which are 0, and of the key-end
/// and kinds lanes.
pub(super) const G_RESERVED: usize = 0x40;
pub(super) const G_KEND: usize = 0x50;
pub(super) const G_KINDS: usize = 0x70;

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

/// A stored head (the first `min(4, len)` bytes of the
/// rest of the key, zero padded, big-endian, top bit flipped, stored
/// little-endian) as key bytes.
pub(super) fn head_key_bytes(stored: [u8; 4]) -> [u8; 4] {
    (u32::from_le_bytes(stored) ^ 0x8000_0000).to_be_bytes()
}

/// Bytes of `key`'s suffix in the key heap under prefix length `cp`: what
/// follows the prefix and the (up to) 4 head bytes. `cp ≤ key.len()`.
pub(super) fn suffix_len(key: &[u8], cp: usize) -> usize {
    (key.len() - cp).saturating_sub(4)
}

/// Section offsets of a page, all derived from four values, so a page has
/// exactly one valid layout (each section at the next multiple of 8 after the
/// previous one, in the order seq, `vend`, key heap, value heap).
///
/// Inputs are bounded by the callers (`n ≤ 256`, lengths ≤ 65,535), so no sum
/// overflows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Sections {
    /// 0 without a seq column.
    pub seq_off: usize,
    pub seq_end: usize,
    pub vend_off: usize,
    pub vend_end: usize,
    pub kheap_off: usize,
    pub kheap_end: usize,
    pub vheap_off: usize,
    pub vheap_end: usize,
    /// End of the last section.
    pub end: usize,
}

impl Sections {
    pub(super) fn derive(n: usize, seq_w: usize, kheap_len: usize, vheap_len: usize) -> Sections {
        let groups_end = GROUPS_OFF + GROUP_SIZE * n.div_ceil(16);
        let (seq_off, seq_end) = if seq_w == 0 {
            (0, groups_end)
        } else {
            (groups_end, groups_end + n * seq_w)
        };
        let vend_off = align8(seq_end);
        let vend_end = vend_off + 2 * n;
        let kheap_off = align8(vend_end);
        let kheap_end = kheap_off + kheap_len;
        let vheap_off = align8(kheap_end);
        let vheap_end = vheap_off + vheap_len;
        Sections {
            seq_off,
            seq_end,
            vend_off,
            vend_end,
            kheap_off,
            kheap_end,
            vheap_off,
            vheap_end,
            end: vheap_end,
        }
    }

    /// Whether the sections fit the payload (close rule 1).
    pub(super) fn fits(&self) -> bool {
        self.end <= PAYLOAD_END
    }

    /// The byte ranges after the groups that hold no section: they must be
    /// zero. Each range is `start..end` with `start ≤ end ≤ PAYLOAD_END`
    /// when [`Sections::fits`].
    pub(super) fn gaps(&self) -> [(usize, usize); 4] {
        [
            (self.seq_end, self.vend_off),
            (self.vend_end, self.kheap_off),
            (self.kheap_end, self.vheap_off),
            (self.vheap_end, PAYLOAD_END),
        ]
    }
}

const _: () = assert!(PAGE_SIZE == T_CHECKSUM + 8);
