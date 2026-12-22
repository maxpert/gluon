//! Slice CB (C4, C5; design 06 §3.1-§3.3 with the §I.8 amendments): shared
//! support for `tests/compress_fmt_golden.rs`, `tests/compress_fmt_hostile.rs`
//! and `tests/compress_table_golden.rs`.
//!
//! # The interface under test (this red commit)
//!
//! ```text
//! gluon_storage::page
//!   ValueKind::PackedValue = 2, ValueKind::PackedRun = 5
//!   CodecContext { codec_mask: u8, dict_count: u8, dict_ids: [u64; 8] }, CodecContext::NONE
//!   TableContext { .., codec: CodecContext }
//!   KeyPage::codec() -> u8, KeyPage::dict() -> u16                 trailer 0xFF5, 0xFF6
//!   KeyPageView::codec() -> u8, KeyPageView::dict() -> u16
//!   GroupBuilder::set_dict(slot: u16, dict_id: u64) -> Result<()>  before the first add
//!   GroupBuilder::add_packed(key, seq, stored: &[u8]) -> Result<()>  placed by stored length
//!   canary::Canary::SkipAuxCheck                                   (cfg gluon_canary)
//! gluon_storage::table2
//!   Footer { .., codec: FooterCodec }
//!   FooterCodec { dict_first, dict_pages, codec_mask, packed_raw_bytes, dicts: Vec<DictEntry> }
//!   DictEntry { dict_id: u64, first: u32, len: u32 }
//!   Table2Builder::set_dictionary(&[u8]) -> Result<()>, Table2Builder::add_packed(key, seq, stored)
//!   Table2::load_dict(slot: u16) -> Result<compress::TableDict>    F14 at load
//!   Table2::context().codec                                        from the footer
//! ```
//!
//! # The independent encoder
//!
//! [`encode`] writes one key page from a [`PageSpec`] from the spec alone:
//! design 04 §1.3 (the `GB2` key page), slice 060 (`NO_VEND`), design 06
//! §I.2.3 (`FLAG_ILV`, the 8-byte head, `rhash` by covered pages) and
//! design 06 §3.1 (kinds 2 and 5, trailer `codec` at `0xFF5` and `dict` at
//! `0xFF6`, header `aux` at `0x28`). It is IL1's encoder
//! (`tests/ilv_page_util`) with the two packed kinds added: a kind 2
//! entry's stored bytes sit in the value heap like a kind 0 value's, a kind
//! 5 entry's in the run (or the stream) like a kind 4 value's; `ALL_PLAIN`
//! needs every entry to be kind 0 with 4 head bytes, `HAS_RUN` some kind 4
//! or 5. By default the trailer codec is 1 exactly when some entry is
//! packed (F2), `dict` is the spec's slot and `aux` the low 32 bits of
//! the slot's `dict_id` (0 with slot 0) (F4); each knob can be forced for
//! a hostile page.
//!
//! Packed values are real: `varint raw_len` then one simdlz block v1,
//! written with simdlz directly ([`pack`]) and the fixed dictionary
//! [`dict_bytes`]. The encoder is deterministic per pinned simdlz revision
//! (design 06 §3.5), so goldens that hold packed bytes are tied to
//! `vendor/simdlz/REVISION` (`32f2336`).

#![allow(dead_code, unused_imports)]

pub use crate::ilv_page_util::fmta_util;
pub use crate::ilv_page_util::{
    BACK_MAX, ID, Mix, PAD_HEAD, PAGE, PAYLOAD_END, SEED_FILE, SEED_TABLE, align8, common_prefix,
    le16, le32, levels, no_panic, put16, put32, put64, reseal, seed_of, seq_width, stored_head,
    tag_of, xxh3,
};
pub use gluon_simd::{Kernels, SimdLevel};
pub use gluon_storage::Error;
pub use gluon_storage::compress::{TableDict, ValueDecoder};
pub use gluon_storage::fs::SimRng;
pub use gluon_storage::page::{
    BuilderConfig, CodecContext, Cutoffs, GroupBuilder, IlvRange, KeyPage, KeyPageView,
    ObjectIdentity, PageBuf, PageEntry, TableContext, ValueKind, ValueLayout, ValueLoc,
    parse_key_page, validate_key_page,
};

pub const UNIQUE_KEYS: u16 = 1 << 0;
pub const ALL_PLAIN: u16 = 1 << 1;
pub const CONT_PREV: u16 = 1 << 2;
pub const CONT_NEXT: u16 = 1 << 3;
pub const HAS_TOMBSTONE: u16 = 1 << 4;
pub const HAS_LARGE: u16 = 1 << 5;
pub const HAS_RUN: u16 = 1 << 6;
pub const FLAG_ILV: u16 = 1 << 7;
pub const NO_VEND: u16 = 1 << 8;
pub const SAME_KEY: u8 = 0x80;

/// Header `aux`, trailer `codec` and `dict` (design 06 §3.1).
pub const H_AUX: usize = 0x28;
pub const T_CODEC: usize = 0xFF5;
pub const T_DICT: usize = 0xFF6;

/// Large region pages of every context here (room for one 65,537 B
/// extent: a directory page and 17 pages).
pub const LARGE_PAGES: u32 = 18;

// ───────────────────────────── packed values ─────────────────────────────

/// Canonical LEB128.
pub fn leb(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return out;
        }
        out.push(b | 0x80);
    }
}

const WORDS: [&str; 16] = [
    "page", "table", "group", "value", "stream", "packed", "codec", "dict", "golden", "slot",
    "trailer", "footer", "region", "filter", "index", "kernel",
];

/// Compressible JSON-like text of exactly `n` bytes, from `g`.
pub fn text(g: &mut Mix, n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n + 80);
    while v.len() < n {
        let r = g.next();
        let rec = format!(
            "{{\"id\":{},\"k\":\"{} {}\",\"t\":[\"{}\"],\"ok\":{}}}\n",
            r % 100_000,
            WORDS[(r >> 20) as usize % 16],
            WORDS[(r >> 28) as usize % 16],
            WORDS[(r >> 36) as usize % 16],
            (r >> 44) & 1 == 1
        );
        v.extend_from_slice(rec.as_bytes());
    }
    v.truncate(n);
    v
}

/// The fixed dictionary of every slot-1 case: 4,000 B of [`text`] (not a
/// multiple of 4,096, so the region has a zero tail).
pub fn dict_bytes() -> Vec<u8> {
    text(&mut Mix(0xCB_D1C7), 4000)
}

/// `dict_id` = XXH3-64(bytes, `SEED_FILE`) (F14).
pub fn dict_id_of(bytes: &[u8]) -> u64 {
    xxh3(bytes, SEED_FILE)
}

/// A packed value's stored bytes (design 06 §3.1): `varint raw_len` then
/// one simdlz block v1 of `raw`, with `dict`'s encoder index or none.
/// Panics (a test bug) unless the result is smaller than `raw`.
pub fn pack(raw: &[u8], dict: Option<&[u8]>) -> Vec<u8> {
    let out = try_pack(raw, dict);
    assert!(
        out.len() < raw.len(),
        "test bug: a packed value of {} B stores {} B",
        raw.len(),
        out.len()
    );
    out
}

/// [`pack`] without the size check.
pub fn try_pack(raw: &[u8], dict: Option<&[u8]>) -> Vec<u8> {
    let enc = dict.map(|d| simdlz::EncoderDict::new(d).expect("test dictionary"));
    let mut out = leb(raw.len() as u64);
    simdlz::Compressor::new()
        .compress_block_append(raw, enc.as_ref(), &mut out)
        .expect("simdlz encode");
    out
}

/// `n` bytes of one short phrase repeated (packs to a few dozen bytes).
pub fn repetitive(n: usize) -> Vec<u8> {
    b"gluon packs this phrase; "
        .iter()
        .copied()
        .cycle()
        .take(n)
        .collect()
}

/// A raw value of `raw_len` bytes from `g` whose packed form (with `dict`)
/// stores between `lo` and `hi` bytes; searched deterministically by
/// mixing [`text`] with noise. Panics (a test bug) if none is found.
pub fn packed_in(
    g: &mut Mix,
    raw_len: usize,
    lo: usize,
    hi: usize,
    dict: Option<&[u8]>,
) -> (Vec<u8>, Vec<u8>) {
    for noise_pct in (0..=95).step_by(5) {
        let mut raw = text(g, raw_len);
        let noisy = raw_len * noise_pct / 100;
        let nb = g.bytes(noisy);
        raw[..noisy].copy_from_slice(&nb);
        let st = try_pack(&raw, dict);
        if (lo..=hi).contains(&st.len()) && st.len() < raw.len() {
            return (raw, st);
        }
    }
    panic!("test bug: no {raw_len} B value packs into {lo}..={hi} B");
}

// ───────────────────────────── entries ─────────────────────────────

/// An entry's value as the page stores it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum V {
    /// Kind 0: in the value heap.
    Inline(Vec<u8>),
    /// Kind 1.
    Tomb,
    /// Kind 2: stored (packed) bytes in the value heap.
    Packed(Vec<u8>),
    /// Kind 3: a 16-byte reference in the value heap.
    Large {
        first_page: u32,
        len: u32,
        check: u64,
    },
    /// Kind 4: raw bytes in the run (or the stream).
    Run(Vec<u8>),
    /// Kind 5: stored (packed) bytes in the run (or the stream).
    PackedRun(Vec<u8>),
}

impl V {
    pub fn code(&self) -> u8 {
        match self {
            V::Inline(_) => 0,
            V::Tomb => 1,
            V::Packed(_) => 2,
            V::Large { .. } => 3,
            V::Run(_) => 4,
            V::PackedRun(_) => 5,
        }
    }

    pub fn kind(&self) -> ValueKind {
        match self {
            V::Inline(_) => ValueKind::Inline,
            V::Tomb => ValueKind::Tombstone,
            V::Packed(_) => ValueKind::PackedValue,
            V::Large { .. } => ValueKind::Large,
            V::Run(_) => ValueKind::Run,
            V::PackedRun(_) => ValueKind::PackedRun,
        }
    }

    pub fn is_packed(&self) -> bool {
        matches!(self, V::Packed(_) | V::PackedRun(_))
    }

    pub fn heap_bytes(&self) -> Vec<u8> {
        match self {
            V::Inline(v) | V::Packed(v) => v.clone(),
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
            V::Tomb | V::Run(_) | V::PackedRun(_) => Vec::new(),
        }
    }

    pub fn run_bytes(&self) -> &[u8] {
        match self {
            V::Run(v) | V::PackedRun(v) => v,
            _ => &[],
        }
    }

    /// Stored bytes, wherever they are (the large reference for kind 3).
    pub fn stored(&self) -> Vec<u8> {
        match self {
            V::Run(v) | V::PackedRun(v) => v.clone(),
            other => other.heap_bytes(),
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

/// One key page to encode.
#[derive(Debug, Clone)]
pub struct PageSpec {
    pub page_no: u32,
    pub entries: Vec<Ent>,
    /// `NO_VEND` when the value heap is empty.
    pub lean: bool,
    /// `FLAG_ILV` and the ILV layout (design 06 §I.2.3).
    pub ilv: bool,
    pub base: u32,
    pub head: u16,
    /// The trailer `dict` slot the packed values were encoded with, and
    /// that slot's `dict_id` (`aux` = its low 32 bits).
    pub dict: u16,
    pub dict_id: u64,
    /// Hostile knobs: the trailer codec, `dict` and the header `aux` as
    /// written (default: the rule's), flag bits set and cleared after the
    /// derived ones.
    pub codec_force: Option<u8>,
    pub dict_force: Option<u16>,
    pub aux_force: Option<u32>,
    pub flags_set: u16,
    pub flags_clear: u16,
}

impl PageSpec {
    /// A runs table's key page at `page_no`.
    pub fn runs(page_no: u32, entries: Vec<Ent>) -> PageSpec {
        PageSpec {
            page_no,
            entries,
            lean: false,
            ilv: false,
            base: page_no + 1,
            head: 0,
            dict: 0,
            dict_id: 0,
            codec_force: None,
            dict_force: None,
            aux_force: None,
            flags_set: 0,
            flags_clear: 0,
        }
    }

    /// An ILV table's key page at `page_no` whose range starts at `head`
    /// of the page `back` pages before it (`back` 0: `head` 0, `base = p +
    /// 1`).
    pub fn ilv(page_no: u32, entries: Vec<Ent>, back: u32, head: u16) -> PageSpec {
        let mut s = PageSpec::runs(page_no, entries);
        s.ilv = true;
        s.base = if back == 0 {
            page_no + 1
        } else {
            page_no - back
        };
        s.head = head;
        s
    }

    pub fn with_dict(mut self, slot: u16, dict_id: u64) -> PageSpec {
        self.dict = slot;
        self.dict_id = dict_id;
        self
    }

    pub fn has_run(&self) -> bool {
        self.entries
            .iter()
            .any(|e| matches!(e.v, V::Run(_) | V::PackedRun(_)))
    }

    pub fn any_packed(&self) -> bool {
        self.entries.iter().any(|e| e.v.is_packed())
    }

    pub fn run_len(&self) -> usize {
        self.entries.iter().map(|e| e.v.run_bytes().len()).sum()
    }

    pub fn covered(&self) -> usize {
        if self.ilv && self.has_run() {
            (usize::from(self.head) + self.run_len()).div_ceil(PAGE)
        } else {
            0
        }
    }

    pub fn rule_run_pages(&self) -> usize {
        if !self.has_run() {
            0
        } else if self.ilv {
            self.covered() - usize::from(self.head > 0)
        } else {
            self.run_len().div_ceil(PAGE)
        }
    }

    pub fn rhash_count(&self) -> usize {
        if !self.has_run() {
            0
        } else if self.ilv {
            self.covered()
        } else {
            self.run_len().div_ceil(PAGE)
        }
    }

    pub fn covered_page(&self, j: usize) -> u32 {
        if j == 0 {
            self.base
        } else if self.head > 0 {
            self.page_no + j as u32
        } else {
            self.base + j as u32
        }
    }

    /// The trailer codec as written.
    pub fn codec(&self) -> u8 {
        self.codec_force
            .unwrap_or(if self.any_packed() { 1 } else { 0 })
    }

    pub fn dict_written(&self) -> u16 {
        self.dict_force
            .unwrap_or(if self.any_packed() { self.dict } else { 0 })
    }

    pub fn aux(&self) -> u32 {
        self.aux_force
            .unwrap_or(if self.any_packed() && self.dict > 0 {
                self.dict_id as u32
            } else {
                0
            })
    }

    /// `p + run_pages`: a `group_pages` above it holds the group.
    pub fn last_page(&self) -> u32 {
        self.page_no + self.rule_run_pages() as u32
    }
}

/// Section offsets (D04 §1.3, slice 060, §I.2.3).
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
    let (rend_off, head_off) = if has_run {
        let r = align8(x);
        x = r + 4 * n;
        let h = if s.ilv {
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
    let rhash_count = s.rhash_count();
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
        run_pages: s.rule_run_pages(),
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
    /// `(logical page, bytes)` of each covered page (ILV) or run page.
    pub value_pages: Vec<(u32, PageBuf)>,
}

/// The value pages of `s`'s range: on ILV, the carried page's first `head`
/// bytes (an earlier range's, from a fixed generator), then the values,
/// then zeros; on a runs page, the run from byte 0, zero padded.
pub fn value_pages(s: &PageSpec) -> Vec<(u32, PageBuf)> {
    if !s.has_run() {
        return Vec::new();
    }
    let head = if s.ilv { usize::from(s.head) } else { 0 };
    let mut stream = Mix(0xCB_0000 ^ u64::from(s.page_no) ^ (u64::from(s.base) << 20)).bytes(head);
    for e in &s.entries {
        stream.extend_from_slice(e.v.run_bytes());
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
                s.page_no + 1 + j as u32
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
    flags = (flags | s.flags_set) & !s.flags_clear;
    b[0x00] = 0x02;
    b[0x01] = 0;
    put16(&mut b, 0x02, flags);
    put16(&mut b, 0x04, n as u16);
    put16(&mut b, 0x06, l.cp as u16);
    b[0x08] = l.seq_w as u8;
    put16(&mut b, 0x0A, l.seq_off as u16);
    put16(&mut b, 0x0C, l.vend_off as u16);
    put16(&mut b, 0x0E, l.kheap_off as u16);
    put16(&mut b, 0x10, l.kheap_len as u16);
    put16(&mut b, 0x12, l.vheap_off as u16);
    put16(&mut b, 0x14, l.vheap_len as u16);
    put16(&mut b, 0x16, l.run_pages as u16);
    put64(&mut b, 0x18, l.seq_base);
    put64(&mut b, 0x20, l.seq_max);
    put32(&mut b, H_AUX, s.aux());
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
        rpos += e.v.run_bytes().len();
        if has_run {
            put32(&mut b, l.rend_off + 4 * i, rpos as u32);
        }
    }
    assert_eq!(kpos, l.kheap_len);
    assert_eq!(vpos, l.vheap_len);
    if l.head_off != 0 {
        put32(&mut b, l.head_off, s.base);
        put16(&mut b, l.head_off + 4, s.head);
    }
    let vp = value_pages(s);
    for (j, (_, pg)) in vp.iter().enumerate().take(l.rhash_count) {
        put64(&mut b, l.rhash_off + 8 * j, xxh3(pg, SEED_FILE));
    }
    put64(&mut b, 0xFE8, ID.object_id);
    put32(&mut b, 0xFF0, s.page_no);
    b[0xFF4] = 1;
    b[T_CODEC] = s.codec();
    put16(&mut b, T_DICT, s.dict_written());
    reseal(&mut b);
    Encoded {
        page: b,
        offs: l,
        flags,
        value_pages: vp,
    }
}

// ───────────────────────────── contexts ─────────────────────────────

/// The codec context of a table whose footer has `codec_mask` bit 1 and
/// one directory entry (slot 1) with `dict_id`.
pub fn codec_one(dict_id: u64) -> CodecContext {
    let mut ids = [0u64; 8];
    ids[0] = dict_id;
    CodecContext {
        codec_mask: 0b10,
        dict_count: 1,
        dict_ids: ids,
    }
}

/// The codec context of a table with `codec_mask` bit 1 and no dictionary.
pub fn codec_nodict() -> CodecContext {
    CodecContext {
        codec_mask: 0b10,
        dict_count: 0,
        dict_ids: [0; 8],
    }
}

/// A context for [`ID`]'s table at `(c, o)`.
pub fn ctx(ilv: bool, group_pages: u32, c: usize, o: usize, codec: CodecContext) -> TableContext {
    TableContext {
        object_id: ID.object_id,
        seed: seed_of(&ID),
        cutoffs: Cutoffs::new(c, o).unwrap(),
        group_pages,
        large_pages: LARGE_PAGES,
        ilv,
        codec,
    }
}

// ───────────────────────────── verdicts ─────────────────────────────

/// Every parser's verdict on `page`: `parse_key_page`, and at every level
/// `validate_key_page` and `KeyPageView::parse_with_kernels`. They must
/// agree, a rejection must be `Corruption` (for a newer build's page
/// `UnsupportedVersion`, slice FMT-A), and none may panic. Returns
/// whether the page is accepted and the first rejection.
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

/// The stored bytes of entry `i` of a parsed page: from the page for an
/// inline location, from `value_pages` (the run, or the covered pages
/// from `head`) for a run location.
pub fn stored_of(
    page: &PageBuf,
    loc: &ValueLoc,
    s: &PageSpec,
    value_pages: &[(u32, PageBuf)],
) -> Vec<u8> {
    match *loc {
        ValueLoc::None => Vec::new(),
        ValueLoc::Inline { start, end } => page[start..end].to_vec(),
        ValueLoc::Run { start, end } => {
            let all: Vec<u8> = value_pages
                .iter()
                .flat_map(|(_, p)| p.iter().copied())
                .collect();
            let off = if s.ilv { usize::from(s.head) } else { 0 };
            all[off + start as usize..off + end as usize].to_vec()
        }
        ValueLoc::Large(_) => Vec::new(),
    }
}
