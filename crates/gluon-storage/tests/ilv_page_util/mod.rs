//! Slice IL1 (design 06 revision 7, §I.2.3): shared support for
//! `tests/ilv_page_format.rs` and `tests/ilv_page_hostile.rs`.
//!
//! **An independent encoder.** [`encode`] writes one key page from a
//! [`PageSpec`], from the spec alone: design 04 §1.3 (the `GB2` key page),
//! slice 060 (`NO_VEND`) and design 06 §I.2.3 (`FLAG_ILV`, the 8-byte head
//! at `rend_off + 4n`, `rhash` sized by `covered`, `run_pages` = own
//! pages). It calls no engine code but the identity of the hash
//! (`xxhash-rust`), so the goldens it writes are not the code under test's.
//! It also lays out the value stream around the page (the carried page's
//! bytes before `head`, the values, the zero pad) so every `rhash` entry is
//! the XXH3-64 of a real covered page.
//!
//! Every knob that breaks a rule ([`PageSpec::run_pages`],
//! [`PageSpec::rhash_count`], [`PageSpec::head_in_layout`],
//! [`PageSpec::extra_flags`], `head`, `base`, `reserved`) breaks only that
//! rule: the encoder derives every other field from the result, so each
//! hostile page fails one clause.
//!
//! **The API under test** (`gluon_storage::page`): `parse_key_page` (G1's
//! parser), `validate_key_page` and `KeyPageView::parse_with_kernels` at
//! every SIMD level (G2's), `KeyPageView::trusted`, and IL1's accessors
//! `ilv()`, `covered_page(j)`, `covered_hash(j)` on `KeyPage` and
//! `KeyPageView`, with `TableContext::ilv` (rule I1).

#![allow(dead_code, unused_imports)]

/// Slice FMT-A: which of the two refusals a sealed page gets.
#[path = "../fmta_util/mod.rs"]
pub mod fmta_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

pub use gluon_simd::{Kernels, SimdLevel};
pub use gluon_storage::Error;
pub use gluon_storage::fs::SimRng;
pub use gluon_storage::page::{
    Cutoffs, IlvRange, KeyPage, KeyPageView, ObjectIdentity, PageBuf, PageEntry, TableContext,
    ValueKind, ValueLoc, parse_key_page, testing, validate_key_page,
};

// ───────────────────────────── constants ─────────────────────────────

pub const PAGE: usize = 4096;
pub const PAYLOAD_END: usize = 0xFE8;
/// `SEED_FILE` and `SEED_TABLE` of `coding.rs`, from their spec bytes.
pub const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");
pub const SEED_TABLE: u64 = u64::from_le_bytes(*b"GLNTABLE");

pub const UNIQUE_KEYS: u16 = 1 << 0;
pub const ALL_PLAIN: u16 = 1 << 1;
pub const CONT_PREV: u16 = 1 << 2;
pub const CONT_NEXT: u16 = 1 << 3;
pub const HAS_TOMBSTONE: u16 = 1 << 4;
pub const HAS_LARGE: u16 = 1 << 5;
pub const HAS_RUN: u16 = 1 << 6;
/// Design 06 §I.2.3: header flag bit 7.
pub const FLAG_ILV: u16 = 1 << 7;
/// Slice 060: header flag bit 8.
pub const NO_VEND: u16 = 1 << 8;
pub const SAME_KEY: u8 = 0x80;
pub const PAD_HEAD: [u8; 4] = [0xFF, 0xFF, 0xFF, 0x7F];

/// `page_type` of a key page and of an index page (design 03 §1.2).
pub const PAGE_TYPE_DATA: u8 = 1;
pub const PAGE_TYPE_INDEX: u8 = 2;

/// The longest `rend` step and the most covered pages (§I.2.3, D04).
pub const RUN_VALUE_MAX: usize = 65_536;
pub const MAX_COVERED: usize = 64;
/// The format bound on `p − base` (`ILV_BACK_MAX`, §I.2.2).
pub const BACK_MAX: u32 = 16;

/// `(C, O)` of every IL1 table unless a test says otherwise.
pub const C: usize = 512;
pub const O: usize = 0;

/// The object of every IL1 page.
pub const ID: ObjectIdentity = ObjectIdentity {
    store_uuid: *b"gluon-il1-uuid-!",
    origin_shard: 11,
    object_id: 0x0000_0000_0011_0001,
    nonce: 0x0A0B_0C0D_0E0F_1011,
};

// ───────────────────────────── bytes ─────────────────────────────

pub fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

/// The object seed (design 03 §1.2), from the spec.
pub fn seed_of(id: &ObjectIdentity) -> u64 {
    let mut b = Vec::with_capacity(36);
    b.extend_from_slice(&id.store_uuid);
    b.extend_from_slice(&id.origin_shard.to_le_bytes());
    b.extend_from_slice(&id.object_id.to_le_bytes());
    b.extend_from_slice(&id.nonce.to_le_bytes());
    xxh3(&b, SEED_FILE)
}

/// `key::tag(key_hash(key))`, from the spec (§I.2.4 gives the formula).
pub fn tag_of(key: &[u8]) -> u8 {
    (xxh3(key, SEED_TABLE).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8
}

/// Design 01 §6.1: the stored head of `rest`.
pub fn stored_head(rest: &[u8]) -> [u8; 4] {
    let mut b = [0u8; 4];
    let valid = rest.len().min(4);
    b[..valid].copy_from_slice(&rest[..valid]);
    ((u32::from_be_bytes(b) ^ 0x8000_0000) as i32).to_le_bytes()
}

pub fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

pub fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

pub fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

pub fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

pub fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

pub fn align8(x: usize) -> usize {
    x.div_ceil(8) * 8
}

pub fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

pub fn seq_width(span: u64) -> usize {
    match span {
        0 => 0,
        1..=0xFF => 1,
        0x100..=0xFFFF => 2,
        0x1_0000..=0xFFFF_FFFF => 4,
        _ => 8,
    }
}

/// Rewrites the trailer checksum under the object seed.
pub fn reseal(b: &mut PageBuf) {
    let sum = xxh3(&b[..0xFF8], seed_of(&ID));
    put64(b, 0xFF8, sum);
}

/// splitmix64: the only randomness of the fixed inputs.
pub struct Mix(pub u64);

impl Mix {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// `len` bytes, none of them zero (so a value page's bytes are never
    /// mistaken for padding).
    pub fn bytes(&mut self, len: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(len + 8);
        while v.len() < len {
            v.extend(self.next().to_le_bytes().iter().map(|&x| x | 1));
        }
        v.truncate(len);
        v
    }
}

// ───────────────────────────── entries ─────────────────────────────

/// An entry's value as the page stores it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum V {
    /// Kind 0: in the value heap.
    Inline(Vec<u8>),
    /// Kind 1.
    Tomb,
    /// Kind 4: in the value stream.
    Run(Vec<u8>),
    /// Kind 3: a 16-byte reference in the value heap.
    Large {
        first_page: u32,
        len: u32,
        check: u64,
    },
}

impl V {
    pub fn code(&self) -> u8 {
        match self {
            V::Inline(_) => 0,
            V::Tomb => 1,
            V::Large { .. } => 3,
            V::Run(_) => 4,
        }
    }

    pub fn kind(&self) -> ValueKind {
        match self {
            V::Inline(_) => ValueKind::Inline,
            V::Tomb => ValueKind::Tombstone,
            V::Large { .. } => ValueKind::Large,
            V::Run(_) => ValueKind::Run,
        }
    }

    fn heap_bytes(&self) -> Vec<u8> {
        match self {
            V::Inline(v) => v.clone(),
            V::Large {
                first_page,
                len,
                check,
            } => {
                let mut b = Vec::with_capacity(16);
                b.extend_from_slice(&first_page.to_le_bytes());
                b.extend_from_slice(&len.to_le_bytes());
                b.extend_from_slice(&check.to_le_bytes());
                b
            }
            V::Tomb | V::Run(_) => Vec::new(),
        }
    }

    pub fn run_len(&self) -> usize {
        match self {
            V::Run(v) => v.len(),
            _ => 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Ent {
    pub key: Vec<u8>,
    pub seq: u64,
    pub same_key: bool,
    pub v: V,
}

pub fn ent(key: &[u8], seq: u64, v: V) -> Ent {
    Ent {
        key: key.to_vec(),
        seq,
        same_key: false,
        v,
    }
}

// ───────────────────────────── the page spec ─────────────────────────────

/// One key page (or, with `index`, one index page) to encode.
#[derive(Debug, Clone)]
pub struct PageSpec {
    /// `p`, the page's logical page number.
    pub page_no: u32,
    /// In internal order.
    pub entries: Vec<Ent>,
    /// `NO_VEND` (no `vend` column) when the value heap is empty.
    pub lean: bool,
    /// `FLAG_ILV` and the ILV layout (§I.2.3). Off: a runs table's page
    /// (design 04 §1.3, byte-identical to today's).
    pub ilv: bool,
    /// The head's `base`, `head` and reserved word (ILV with a run only).
    pub base: u32,
    pub head: u16,
    pub reserved: u16,
    pub cont_next: bool,
    /// Hostile: the header's `run_pages` (default: the rule's value).
    pub run_pages: Option<u16>,
    /// Hostile: the `rhash` entries written and laid out (default: the
    /// rule's count, `covered` on ILV, the run's pages otherwise).
    pub rhash_count: Option<usize>,
    /// Hostile: whether the layout reserves the 8-byte head (default: ILV
    /// with a run). The head's bytes are written only when it does.
    pub head_in_layout: Option<bool>,
    /// Hostile: flag bits or-ed into the header after the derived ones.
    pub extra_flags: u16,
    /// An index page at `(level, aux)` instead of a key page (kind 1,
    /// `page_type` 2).
    pub index: Option<(u8, u32)>,
}

impl PageSpec {
    pub fn new(page_no: u32, entries: Vec<Ent>) -> PageSpec {
        PageSpec {
            page_no,
            entries,
            lean: false,
            ilv: true,
            base: page_no + 1,
            head: 0,
            reserved: 0,
            cont_next: false,
            run_pages: None,
            rhash_count: None,
            head_in_layout: None,
            extra_flags: 0,
            index: None,
        }
    }

    /// The range starts at `head` of the page `back` pages before `p`
    /// (`back` = 0: `head` = 0 and `base` = `p + 1`).
    pub fn at(mut self, back: u32, head: u16) -> PageSpec {
        if back == 0 {
            self.base = self.page_no + 1;
        } else {
            self.base = self.page_no.wrapping_sub(back);
        }
        self.head = head;
        self
    }

    pub fn has_run(&self) -> bool {
        self.entries.iter().any(|e| matches!(e.v, V::Run(_)))
    }

    /// `rend[n-1]`.
    pub fn run_len(&self) -> usize {
        self.entries.iter().map(|e| e.v.run_len()).sum()
    }

    /// `covered` = `ceil((head + rend[n-1]) / 4,096)` on an ILV page with
    /// a run (§I.2.3); 0 otherwise.
    pub fn covered(&self) -> usize {
        if self.ilv && self.has_run() {
            (usize::from(self.head) + self.run_len()).div_ceil(PAGE)
        } else {
            0
        }
    }

    /// The header's `run_pages` under the rules: own pages, `covered −
    /// (head > 0 ? 1 : 0)`, on an ILV page (§I.2.3, I2); `ceil(rend[n-1] /
    /// 4,096)` on a runs page (D04 §1.3).
    pub fn rule_run_pages(&self) -> usize {
        if !self.has_run() {
            0
        } else if self.ilv {
            self.covered() - usize::from(self.head > 0)
        } else {
            self.run_len().div_ceil(PAGE)
        }
    }

    pub fn rule_rhash_count(&self) -> usize {
        if !self.has_run() {
            0
        } else if self.ilv {
            self.covered()
        } else {
            self.run_len().div_ceil(PAGE)
        }
    }

    /// The page map (§I.2.3, I4): covered page `j`'s logical page.
    pub fn covered_page(&self, j: usize) -> u32 {
        if j == 0 {
            self.base
        } else if self.head > 0 {
            self.page_no.wrapping_add(j as u32)
        } else {
            self.base.wrapping_add(j as u32)
        }
    }

    /// The last page the group reaches: `p + run_pages`, so a
    /// `group_pages` above it holds every covered page.
    pub fn last_page(&self) -> u32 {
        self.page_no + self.rule_run_pages() as u32
    }
}

/// Section offsets of a page (D04 §1.3 with slice 060's `NO_VEND` and
/// §I.2.3's head), derived as the spec says: each section at the next
/// multiple of 8 after the previous one, in the order seq, `vend`, `rend`
/// (+ head), key heap, value heap, `rhash`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Offs {
    pub n: usize,
    pub cp: usize,
    pub seq_w: usize,
    pub seq_base: u64,
    pub seq_max: u64,
    pub seq_off: usize,
    pub vend_off: usize,
    pub rend_off: usize,
    /// Where the head is (`rend_off + 4n`), 0 without one.
    pub head_off: usize,
    pub kheap_off: usize,
    pub kheap_len: usize,
    pub vheap_off: usize,
    pub vheap_len: usize,
    pub rhash_off: usize,
    pub rhash_count: usize,
    pub run_pages: usize,
    pub end: usize,
    pub no_vend: bool,
}

pub fn layout(s: &PageSpec) -> Offs {
    let es = &s.entries;
    let n = es.len();
    assert!(n >= 1, "spec bug: an empty page");
    let cp = common_prefix(&es[0].key, &es[n - 1].key);
    let kheap_len = cp
        + es.iter()
            .map(|e| (e.key.len() - cp).saturating_sub(4))
            .sum::<usize>();
    let vheap_len: usize = es.iter().map(|e| e.v.heap_bytes().len()).sum();
    let has_run = s.has_run();
    let seq_base = es.iter().map(|e| e.seq).min().unwrap();
    let seq_max = es.iter().map(|e| e.seq).max().unwrap();
    let seq_w = seq_width(seq_max - seq_base);
    let groups_end = 0x80 + 128 * n.div_ceil(16);
    let (seq_off, mut x) = if seq_w == 0 {
        (0, groups_end)
    } else {
        (groups_end, groups_end + n * seq_w)
    };
    let no_vend = s.lean && vheap_len == 0;
    let vend_off = if no_vend {
        0
    } else {
        let v = align8(x);
        x = v + 2 * n;
        v
    };
    let head_in = s.head_in_layout.unwrap_or(s.ilv && has_run);
    let (rend_off, head_off) = if has_run {
        let r = align8(x);
        x = r + 4 * n;
        let h = if head_in {
            x += 8;
            r + 4 * n
        } else {
            0
        };
        (r, h)
    } else {
        (0, 0)
    };
    let kheap_off = align8(x);
    x = kheap_off + kheap_len;
    let vheap_off = align8(x);
    x = vheap_off + vheap_len;
    let rhash_count = s.rhash_count.unwrap_or(s.rule_rhash_count());
    let rhash_off = if has_run {
        let r = align8(x);
        x = r + 8 * rhash_count;
        r
    } else {
        0
    };
    Offs {
        n,
        cp,
        seq_w,
        seq_base,
        seq_max,
        seq_off,
        vend_off,
        rend_off,
        head_off,
        kheap_off,
        kheap_len,
        vheap_off,
        vheap_len,
        rhash_off,
        rhash_count,
        run_pages: s.run_pages.map_or(s.rule_run_pages(), usize::from),
        end: x,
        no_vend,
    }
}

/// An encoded page and the value pages its range covers.
#[derive(Debug, Clone)]
pub struct Encoded {
    pub page: PageBuf,
    pub offs: Offs,
    pub flags: u16,
    /// `(logical page, bytes)` of each covered page, in range order (ILV),
    /// or of each run page (a runs page, at `p + 1 + j`).
    pub value_pages: Vec<(u32, PageBuf)>,
}

/// The value pages of `s`'s range: on ILV, the stream from the carried
/// page's first byte (`head` bytes of an earlier range, then the values,
/// then zeros); on a runs page, the run from byte 0, zero padded.
pub fn value_pages(s: &PageSpec) -> Vec<(u32, PageBuf)> {
    if !s.has_run() {
        return Vec::new();
    }
    let head = if s.ilv { usize::from(s.head) } else { 0 };
    let mut stream = Mix(0x11_0000 ^ u64::from(s.page_no) ^ (u64::from(s.base) << 20)).bytes(head);
    for e in &s.entries {
        if let V::Run(v) = &e.v {
            stream.extend_from_slice(v);
        }
    }
    let pages = stream.len().div_ceil(PAGE);
    stream.resize(pages * PAGE, 0);
    stream
        .chunks(PAGE)
        .enumerate()
        .map(|(j, ch)| {
            let no = if s.ilv {
                s.covered_page(j)
            } else {
                s.page_no.wrapping_add(1 + j as u32)
            };
            (no, ch.try_into().unwrap())
        })
        .collect()
}

/// Encodes `s` (see the module doc).
pub fn encode(s: &PageSpec) -> Encoded {
    let l = layout(s);
    assert!(
        l.end <= PAYLOAD_END,
        "spec bug: the page ends at {:#x}",
        l.end
    );
    let es = &s.entries;
    let mut b = [0u8; PAGE];
    let n = l.n;
    let g = n.div_ceil(16);
    let has_run = s.has_run();
    let mut flags = 0u16;
    if es[1..].iter().all(|e| !e.same_key) {
        flags |= UNIQUE_KEYS;
    }
    if es
        .iter()
        .all(|e| matches!(e.v, V::Inline(_)) && e.key.len() - l.cp >= 4)
    {
        flags |= ALL_PLAIN;
    }
    if es[0].same_key {
        flags |= CONT_PREV;
    }
    if s.cont_next {
        flags |= CONT_NEXT;
    }
    if es.iter().any(|e| e.v == V::Tomb) {
        flags |= HAS_TOMBSTONE;
    }
    if es.iter().any(|e| matches!(e.v, V::Large { .. })) {
        flags |= HAS_LARGE;
    }
    if has_run {
        flags |= HAS_RUN;
    }
    if s.ilv {
        flags |= FLAG_ILV;
    }
    if l.no_vend {
        flags |= NO_VEND;
    }
    flags |= s.extra_flags;
    b[0x00] = 0x02;
    b[0x01] = if s.index.is_some() { 1 } else { 0 };
    put16(&mut b, 0x02, flags);
    put16(&mut b, 0x04, n as u16);
    put16(&mut b, 0x06, l.cp as u16);
    b[0x08] = l.seq_w as u8;
    b[0x09] = s.index.map_or(0, |(level, _)| level);
    put16(&mut b, 0x0A, l.seq_off as u16);
    put16(&mut b, 0x0C, l.vend_off as u16);
    put16(&mut b, 0x0E, l.kheap_off as u16);
    put16(&mut b, 0x10, l.kheap_len as u16);
    put16(&mut b, 0x12, l.vheap_off as u16);
    put16(&mut b, 0x14, l.vheap_len as u16);
    put16(&mut b, 0x16, l.run_pages as u16);
    put64(&mut b, 0x18, l.seq_base);
    put64(&mut b, 0x20, l.seq_max);
    put32(&mut b, 0x28, s.index.map_or(0, |(_, aux)| aux));
    put16(&mut b, 0x2C, l.rend_off as u16);
    put16(&mut b, 0x2E, l.rhash_off as u16);
    let p16 = l.cp.min(16);
    b[0x30..0x30 + p16].copy_from_slice(&es[0].key[..p16]);
    for j in 0..16 {
        let at = 0x40 + 4 * j;
        if j < g {
            let last = (16 * j + 15).min(n - 1);
            b[at..at + 4].copy_from_slice(&stored_head(&es[last].key[l.cp..]));
        } else {
            b[at..at + 4].copy_from_slice(&PAD_HEAD);
        }
    }
    for lane in n..16 * g {
        let go = 0x80 + 128 * (lane / 16);
        let li = lane % 16;
        b[go + 4 * li..go + 4 * li + 4].copy_from_slice(&PAD_HEAD);
        put16(&mut b, go + 0x50 + 2 * li, l.kheap_len as u16);
    }
    b[l.kheap_off..l.kheap_off + l.cp].copy_from_slice(&es[0].key[..l.cp]);
    let (mut kpos, mut vpos, mut rpos) = (l.cp, 0usize, 0usize);
    for (i, e) in es.iter().enumerate() {
        let rest = &e.key[l.cp..];
        let valid = rest.len().min(4);
        let go = 0x80 + 128 * (i / 16);
        let li = i % 16;
        b[go + 4 * li..go + 4 * li + 4].copy_from_slice(&stored_head(rest));
        b[go + 0x40 + li] = tag_of(&e.key);
        let suffix = &rest[valid..];
        b[l.kheap_off + kpos..l.kheap_off + kpos + suffix.len()].copy_from_slice(suffix);
        kpos += suffix.len();
        put16(&mut b, go + 0x50 + 2 * li, kpos as u16);
        b[go + 0x70 + li] =
            e.v.code() | (((4 - valid) as u8) << 3) | if e.same_key { SAME_KEY } else { 0 };
        if l.seq_w > 0 {
            let d = (e.seq - l.seq_base).to_le_bytes();
            let at = l.seq_off + i * l.seq_w;
            b[at..at + l.seq_w].copy_from_slice(&d[..l.seq_w]);
        }
        let vb = e.v.heap_bytes();
        b[l.vheap_off + vpos..l.vheap_off + vpos + vb.len()].copy_from_slice(&vb);
        vpos += vb.len();
        if !l.no_vend {
            put16(&mut b, l.vend_off + 2 * i, vpos as u16);
        }
        rpos += e.v.run_len();
        if has_run {
            put32(&mut b, l.rend_off + 4 * i, rpos as u32);
        }
    }
    assert_eq!(kpos, l.kheap_len);
    assert_eq!(vpos, l.vheap_len);
    if l.head_off != 0 {
        put32(&mut b, l.head_off, s.base);
        put16(&mut b, l.head_off + 4, s.head);
        put16(&mut b, l.head_off + 6, s.reserved);
    }
    let vp = value_pages(s);
    for j in 0..l.rhash_count {
        // Past the range (a hostile count), the entry hashes a page of
        // zeros: non-zero bytes either way.
        let h = vp.get(j).map_or_else(
            || xxh3(&[0u8; PAGE], SEED_FILE),
            |(_, pg)| xxh3(pg, SEED_FILE),
        );
        put64(&mut b, l.rhash_off + 8 * j, h);
    }
    put64(&mut b, 0xFE8, ID.object_id);
    put32(&mut b, 0xFF0, s.page_no);
    b[0xFF4] = if s.index.is_some() {
        PAGE_TYPE_INDEX
    } else {
        PAGE_TYPE_DATA
    };
    reseal(&mut b);
    Encoded {
        page: b,
        offs: l,
        flags,
        value_pages: vp,
    }
}

// ───────────────────────────── contexts ─────────────────────────────

/// The context of a table whose footer has `ILV_TABLE` exactly when `ilv`,
/// with `group_pages` pages in its group region.
pub fn ctx(ilv: bool, group_pages: u32) -> TableContext {
    TableContext {
        object_id: ID.object_id,
        seed: seed_of(&ID),
        cutoffs: Cutoffs::new(C, O).unwrap(),
        group_pages,
        large_pages: LARGE_PAGES,
        ilv,
        codec: gluon_storage::page::CodecContext::NONE,
    }
}

/// Large region pages of every IL1 context: room for [`large_entry`]'s
/// extent (one directory page and 17 pages of 65,537 bytes).
pub const LARGE_PAGES: u32 = 18;

/// A large entry whose reference fits [`LARGE_PAGES`].
pub fn large_entry(key: &[u8], seq: u64) -> Ent {
    ent(
        key,
        seq,
        V::Large {
            first_page: 0,
            len: 65_537,
            check: 0x5EED_0F11_1A26_E000,
        },
    )
}

// ───────────────────────────── verdicts ─────────────────────────────

/// Every level this CPU supports, scalar first.
pub fn levels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).unwrap_or_else(|e| panic!("level {l}: {e}")))
        .collect()
}

/// Runs `f`, turning a panic into its message.
pub fn no_panic<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|e| {
        if let Some(s) = e.downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = e.downcast_ref::<String>() {
            s.clone()
        } else {
            "a panic".to_string()
        }
    })
}

/// Every parser's verdict on `page` at `page_no`: `parse_key_page`, and at
/// every level `validate_key_page` and `KeyPageView::parse_with_kernels`.
/// They must agree, a rejection must be `Corruption` (for a
/// newer build's page `UnsupportedVersion`, slice FMT-A), and none may panic.
/// Returns whether the page is accepted and the first rejection.
pub fn judge(page: &PageBuf, page_no: u32, ctx: &TableContext, what: &str) -> (bool, String) {
    let mut verdicts: Vec<(String, Result<(), Error>)> = Vec::new();
    let r = no_panic(|| parse_key_page(page, page_no, ctx).map(|_| ()))
        .unwrap_or_else(|p| panic!("{what}: parse_key_page panicked: {p}"));
    verdicts.push(("parse_key_page".into(), r));
    for k in levels() {
        let lv = k.level();
        let r = no_panic(|| validate_key_page(page, page_no, ctx, k))
            .unwrap_or_else(|p| panic!("{what}: validate_key_page at {lv} panicked: {p}"));
        verdicts.push((format!("validate_key_page at {lv}"), r));
        let r = no_panic(|| KeyPageView::parse_with_kernels(page, page_no, ctx, k).map(|_| ()))
            .unwrap_or_else(|p| panic!("{what}: KeyPageView at {lv} panicked: {p}"));
        verdicts.push((format!("KeyPageView at {lv}"), r));
    }
    let newer = fmta_util::newer_page(page, page_no, ctx.object_id, ctx.seed, 1);
    for (who, r) in &verdicts {
        if let Err(e) = r {
            fmta_util::check_refusal(e, newer, &format!("{what}: {who}"));
        }
    }
    let ok0 = verdicts[0].1.is_ok();
    for (who, r) in &verdicts {
        assert_eq!(
            r.is_ok(),
            ok0,
            "{what}: {who} ({r:?}) disagrees with parse_key_page ({:?})",
            verdicts[0].1
        );
    }
    let first = verdicts
        .iter()
        .find_map(|(who, r)| r.as_ref().err().map(|e| format!("{who}: {e}")))
        .unwrap_or_default();
    (ok0, first)
}

/// `page` is accepted by every parser at every level.
#[track_caller]
pub fn accept(page: &PageBuf, page_no: u32, ctx: &TableContext, what: &str) {
    let (ok, why) = judge(page, page_no, ctx, what);
    assert!(ok, "{what}: a valid page is rejected: {why}");
}

/// `page` is rejected, with the error [`judge`] wants, by every parser at every level.
#[track_caller]
pub fn reject(page: &PageBuf, page_no: u32, ctx: &TableContext, what: &str) {
    let (ok, _) = judge(page, page_no, ctx, what);
    assert!(!ok, "{what}: a hostile page is accepted");
}

/// An index page's verdict at `level` (G2's verifier, the role of an index
/// page, at every level): it must agree across levels and never panic.
pub fn judge_index(
    page: &PageBuf,
    page_no: u32,
    level: u8,
    ctx: &TableContext,
    what: &str,
) -> bool {
    let mut first: Option<bool> = None;
    for k in levels() {
        let lv = k.level();
        let r = no_panic(|| testing::test_check(page, page_no, ctx, Some(level), k, false))
            .unwrap_or_else(|p| panic!("{what}: index check at {lv} panicked: {p}"));
        if let Err(e) = &r {
            let newer = fmta_util::newer_page(page, page_no, ctx.object_id, ctx.seed, 2);
            fmta_util::check_refusal(e, newer, &format!("{what}: index check at {lv}"));
        }
        match first {
            None => first = Some(r.is_ok()),
            Some(f) => assert_eq!(f, r.is_ok(), "{what}: levels disagree at {lv}: {r:?}"),
        }
    }
    first.unwrap_or(false)
}

// ───────────────────────────── a full page ─────────────────────────────

/// `base` (with no entries) filled with three run values and inline
/// fillers until the layout, with `rhash_count` entries (default: the
/// rule's), ends exactly at `0xFE8`.
pub fn fill_to_end(mut s: PageSpec, rhash_count: Option<usize>) -> PageSpec {
    let mut g = Mix(0xF111);
    for (i, len) in [5000usize, 3000, 513].into_iter().enumerate() {
        s.entries.push(ent(
            format!("ilv/full/{i:03}").as_bytes(),
            50 + i as u64,
            V::Run(g.bytes(len)),
        ));
    }
    s.rhash_count = rhash_count;
    let mut k = 0usize;
    let filler = |k: usize, len: usize, g: &mut Mix| {
        ent(
            format!("ilv/full/z{k:03}").as_bytes(),
            60 + k as u64,
            V::Inline(g.bytes(len)),
        )
    };
    loop {
        for len in 0..=C {
            let mut t = s.clone();
            t.entries.push(filler(k, len, &mut Mix(len as u64)));
            if layout(&t).end == PAYLOAD_END {
                return t;
            }
        }
        s.entries.push(filler(k, C, &mut g));
        k += 1;
        assert!(layout(&s).end < PAYLOAD_END, "test bug: overshot the page");
    }
}
