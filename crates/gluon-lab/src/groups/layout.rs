//! Byte positions of a key page (design 04 §1.3, design 03 §1.2 and §1.3),
//! shared by the builder and the parser so that both derive the section
//! offsets the same way.

use gluon_storage::key::HEAD_PAD;

use super::{PAGE_SIZE, PAYLOAD_END};

pub(crate) const LAYOUT_GB2: u8 = 0x02;
pub(crate) const KIND_KEY_PAGE: u8 = 0;

pub(crate) const FLAG_UNIQUE_KEYS: u16 = 1 << 0;
pub(crate) const FLAG_ALL_PLAIN: u16 = 1 << 1;
pub(crate) const FLAG_CONT_PREV: u16 = 1 << 2;
pub(crate) const FLAG_CONT_NEXT: u16 = 1 << 3;
pub(crate) const FLAG_HAS_TOMBSTONE: u16 = 1 << 4;
pub(crate) const FLAG_HAS_LARGE: u16 = 1 << 5;
pub(crate) const FLAG_HAS_RUN: u16 = 1 << 6;
pub(crate) const FLAGS_KNOWN: u16 = 0x7F;

/// `kinds` byte: bits 0-2 the value kind, bits 3-5 `4 − valid head bytes`,
/// bit 6 zero, bit 7 `SAME_KEY`.
pub(crate) const KINDS_CODE: u8 = 0x07;
pub(crate) const KINDS_BIT6: u8 = 0x40;
pub(crate) const SAME_KEY: u8 = 0x80;

/// Header fields.
pub(crate) const H_LAYOUT: usize = 0x00;
pub(crate) const H_KIND: usize = 0x01;
pub(crate) const H_FLAGS: usize = 0x02;
pub(crate) const H_N: usize = 0x04;
pub(crate) const H_CP_LEN: usize = 0x06;
pub(crate) const H_SEQ_W: usize = 0x08;
pub(crate) const H_ILEVEL: usize = 0x09;
pub(crate) const H_SEQ_OFF: usize = 0x0A;
pub(crate) const H_VEND_OFF: usize = 0x0C;
pub(crate) const H_KHEAP_OFF: usize = 0x0E;
pub(crate) const H_KHEAP_LEN: usize = 0x10;
pub(crate) const H_VHEAP_OFF: usize = 0x12;
pub(crate) const H_VHEAP_LEN: usize = 0x14;
pub(crate) const H_RUN_PAGES: usize = 0x16;
pub(crate) const H_SEQ_BASE: usize = 0x18;
pub(crate) const H_SEQ_MAX: usize = 0x20;
pub(crate) const H_AUX: usize = 0x28;
pub(crate) const H_REND_OFF: usize = 0x2C;
pub(crate) const H_RHASH_OFF: usize = 0x2E;
pub(crate) const H_PREFIX16: usize = 0x30;

pub(crate) const HINTS_OFF: usize = 0x40;
pub(crate) const GROUPS_OFF: usize = 0x80;
pub(crate) const GROUP_SIZE: usize = 128;
/// Group-relative offsets of the tag, key-end and kinds lanes.
pub(crate) const G_TAGS: usize = 0x40;
pub(crate) const G_KEND: usize = 0x50;
pub(crate) const G_KINDS: usize = 0x70;

/// Trailer fields (design 03 §1.2).
pub(crate) const T_OBJECT_ID: usize = 0xFE8;
pub(crate) const T_PAGE_NO: usize = 0xFF0;
pub(crate) const T_PAGE_TYPE: usize = 0xFF4;
pub(crate) const T_CODEC: usize = 0xFF5;
pub(crate) const T_RESERVED: usize = 0xFF6;
pub(crate) const T_CHECKSUM: usize = 0xFF8;

/// Most entries in one key page.
pub(crate) const MAX_ENTRIES: usize = 256;
/// Longest key (design 03 §1.3, binding).
pub(crate) const MAX_KEY_LEN: usize = 1024;
/// Bytes of a large reference in the value heap (§1.5).
pub(crate) const LARGE_REF_LEN: usize = 16;

/// Stored bytes of an unused head lane or hint: `HEAD_PAD` little-endian.
pub(crate) const HEAD_PAD_BYTES: [u8; 4] = HEAD_PAD.to_le_bytes();

pub(crate) fn align8(x: usize) -> usize {
    x.div_ceil(8) * 8
}

/// Smallest allowed width (0, 1, 2, 4 or 8 bytes) that holds `span`.
pub(crate) fn seq_width(span: u64) -> usize {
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
pub(crate) fn stored_head(rest: &[u8]) -> [u8; 4] {
    let mut b = [0u8; 4];
    let valid = rest.len().min(4);
    b[..valid].copy_from_slice(&rest[..valid]);
    ((u32::from_be_bytes(b) ^ 0x8000_0000) as i32).to_le_bytes()
}

/// The inverse of [`stored_head`]: the four head bytes as key bytes.
pub(crate) fn head_key_bytes(stored: [u8; 4]) -> [u8; 4] {
    (u32::from_le_bytes(stored) ^ 0x8000_0000).to_be_bytes()
}

pub(crate) fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Section offsets of a key page, all derived from six values, so a page
/// has exactly one valid layout (§1.3: each section at the next multiple
/// of 8 after the previous one, in the order seq, `vend`, `rend`, key heap,
/// value heap, `rhash`).
///
/// Inputs are bounded by the callers (`n ≤ 256`, lengths ≤ 65,535,
/// `run_pages ≤ 64`), so no sum overflows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sections {
    /// End of the last group (`0x80 + 128 × ceil(n / 16)`).
    pub groups_end: usize,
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
    pub(crate) fn derive(
        n: usize,
        seq_w: usize,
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
        let vend_off = align8(seq_end);
        let vend_end = vend_off + 2 * n;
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
            groups_end,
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

    /// Whether the sections fit the payload.
    pub(crate) fn fits(&self) -> bool {
        self.end <= PAYLOAD_END
    }

    /// The byte ranges after the groups that hold no section: they must be
    /// zero. Each range is `start..end` with `start ≤ end ≤ PAYLOAD_END`
    /// when [`Sections::fits`].
    pub(crate) fn gaps(&self) -> [(usize, usize); 6] {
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
        [
            (self.seq_end, self.vend_off),
            (self.vend_end, rend_start),
            (self.rend_end, self.kheap_off),
            (self.kheap_end, self.vheap_off),
            (self.vheap_end, rhash_start),
            (self.end, PAYLOAD_END),
        ]
    }
}

/// `u16` at `at` of a page (`at + 2 ≤ PAGE_SIZE`).
pub(crate) fn rd16(b: &[u8; PAGE_SIZE], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

pub(crate) fn rd32(b: &[u8; PAGE_SIZE], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

pub(crate) fn rd64(b: &[u8; PAGE_SIZE], at: usize) -> u64 {
    let mut d = [0u8; 8];
    d.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(d)
}

pub(crate) fn wr16(b: &mut [u8; PAGE_SIZE], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

pub(crate) fn wr32(b: &mut [u8; PAGE_SIZE], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

pub(crate) fn wr64(b: &mut [u8; PAGE_SIZE], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

/// Writes the common trailer and the object-seeded checksum.
pub(crate) fn seal(
    b: &mut [u8; PAGE_SIZE],
    object_id: u64,
    page_no: u32,
    page_type: u8,
    seed: u64,
) {
    wr64(b, T_OBJECT_ID, object_id);
    wr32(b, T_PAGE_NO, page_no);
    b[T_PAGE_TYPE] = page_type;
    b[T_CODEC] = 0;
    wr16(b, T_RESERVED, 0);
    let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&b[..T_CHECKSUM], seed);
    wr64(b, T_CHECKSUM, sum);
}
