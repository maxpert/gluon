//! Slice IL2 (design 06 revision 7, §I.2.4 and §I.2.5): shared support for
//! `tests/ilv_footer.rs`, `tests/ilv_map_format.rs`,
//! `tests/ilv_map_hostile.rs`, `tests/ilv_verify.rs` and
//! `tests/ilv_repair.rs`.
//!
//! # The interface under test (this red commit)
//!
//! ```text
//! gluon_storage::table2
//!   Footer { .., ilv_map_pages: u32 }      the u32 at 0xF4; ILV_TABLE (flag bit 1) <=> > 0 (P2)
//!   PAGE_TYPE_ILV_MAP = 10, ILV_MAP_USED_MAX = 4,064
//!   IlvRecord { NoValue, Unlisted, Listed { d, pairs: Vec<(tag, x)> } }
//!     .encode_into(&mut Vec<u8>) -> Result<()>     InvalidArgument: 0 or > 254 pairs
//!     IlvRecord::decode(&[u8]) -> Result<(IlvRecord, usize)>   Corruption: empty, cut short
//!   encode_ilv_map(records, first_page, &identity) -> Result<Vec<PageBuf>>   greedy, sealed
//!   decode_ilv_map(&pages, first_page, &identity, key_pages) -> Result<Vec<u32>>   M1-M4
//!   Table2::context().ilv          from the footer's ILV_TABLE (rule I1 of IL1)
//!   Table2::ilv_map_offset(ordinal) -> Option<u32>   level 0's offsets column (§I.2.5)
//!   Table2::open: M1-M6 on the map pages of a Full load (Q37)
//! ```
//!
//! # The independent encoder
//!
//! Everything here is written from the spec: the record bytes and their
//! greedy packing (§I.2.4), the map page (`used`, a zero word, the records,
//! zeros to `0xFE8`, the common trailer with `page_type` 10), the record a
//! key page gets (`d`, tags in first-seen order, `x` bit 7 "starts in the
//! carried page", bits 0-6 the farthest own page a value **ends on**, with
//! "ends on" = `(end − 1) / 4,096`), and the value stream of §I.2.1-§I.2.2
//! (each key page's range continues the partial page unless the eager
//! `max_back` close padded it). The key pages are IL1's encoder's
//! (`tests/ilv_page_util`), their `rhash` entries replaced by the hashes of
//! the real stream pages; the filter, index and footer are slice 038's
//! reference writer's (`tests/g3a_util/reference.rs`) with the ILV fields
//! written here. No engine code runs but the hash crate.
//!
//! With [`TableSpec::range_dels`] set, the assembler also writes a
//! range-tombstone section (design 05 §2.2: stream records of varint
//! lengths, the bounds and `u64` sequences, 4,064 B a page, `page_type` 9)
//! between the filter and the map, `HAS_RANGE_DELS` and the footer's
//! `rd_*` fields, so `index_first = filter_first + ppp + rd_pages +
//! ilv_map_pages` (§I.2.4, P3).
//!
//! Every table is IL1's object ([`ID`]): IL1's encoder seals key pages
//! under it. [`Built::with_identity`] reseals a table as another object
//! (a store's, for a table placed by a manifest edit).
//!
//! # Twins
//!
//! [`ilv_twin`] turns a runs table that the engine's builder wrote (inline
//! values only, two filter pages or more) into an ILV table of the **same
//! page count and identity**: every key page gets `FLAG_ILV` (no other
//! byte changes: a page without `HAS_RUN` has no head and no `rhash`, I2),
//! the filter is rewritten one page shorter, and that page becomes a map
//! page of `key_pages` records `0x00`. Index pages do not move. So a
//! store's manifest still describes the file, and the twin's metadata
//! differs from the original's only by level 0's offsets column.
//!
//! Seeds: `GLUON_ILV2_SEED` replays one seed; otherwise
//! `0..GLUON_ILV2_SEEDS` (default per test). Every failure names its seed.

#![allow(dead_code, unused_imports)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::g3a_util::reference as gref;
use crate::ilv_page_util as il1;

pub use crate::ilv_page_util::{
    Ent, ID, Mix, PAGE, PAYLOAD_END, PageSpec, SEED_FILE, SEED_TABLE, V, ent, le16, le32, levels,
    no_panic, put16, put32, put64, tag_of, xxh3,
};
pub use gluon_simd::Kernels;
pub use gluon_storage::Error;
pub use gluon_storage::fs::{Fs, ReadableFile, SimFs, SimRng, WritableFile};
pub use gluon_storage::page::{BuilderConfig, GroupRef, ObjectIdentity, PageBuf};
pub use gluon_storage::table2::{
    Footer, FooterRd, ILV_MAP_USED_MAX, IlvRecord, PAGE_TYPE_FILTER, PAGE_TYPE_FOOTER,
    PAGE_TYPE_ILV_MAP, Table2, decode_ilv_map, encode_ilv_map, parse_footer,
};

// ───────────────────────────── constants ─────────────────────────────

/// Footer flag bit 0 (design 05) and bit 1 (§I.2.5).
pub const FLAG_HAS_RANGE_DELS: u32 = 1;
pub const FLAG_ILV_TABLE: u32 = 2;
/// Footer offsets (D03 §1.5, D04 §1.6, §I.2.5).
pub const F_FLAGS: usize = 0x0C;
pub const F_KEY_PAGES: usize = 0x34;
pub const F_GROUP_PAGES: usize = 0x38;
pub const F_LARGE_FIRST: usize = 0x3C;
pub const F_FILTER_FIRST: usize = 0x50;
pub const F_FILTER_PPP: usize = 0x54;
pub const F_FILTER_BLOCKS: usize = 0x58;
pub const F_FILTER_PLANES: usize = 0x60;
pub const F_INDEX_FIRST: usize = 0x64;
pub const F_INDEX_PAGES: usize = 0x68;
pub const F_INDEX_ROOT: usize = 0x6C;
pub const F_ENTRIES: usize = 0x70;
pub const F_RUN_BYTES: usize = 0xB0;
pub const F_INLINE_MAX: usize = 0xC0;
pub const F_RD_PAGES: usize = 0xC4;
pub const F_ILV_MAP_PAGES: usize = 0xF4;
/// A map page: `used` at 0, a zero `u32` at 4, records from 8.
pub const MAP_USED: usize = 0x000;
pub const MAP_ZERO: usize = 0x004;
pub const MAP_DATA: usize = 0x008;
pub const MAP_MAX: usize = 4064;
/// Trailer offsets (design 03 §1.2).
pub const T_OBJECT_ID: usize = 0xFE8;
pub const T_PAGE_NO: usize = 0xFF0;
pub const T_PAGE_TYPE: usize = 0xFF4;
pub const T_CODEC: usize = 0xFF5;
pub const T_RESERVED: usize = 0xFF6;
pub const T_CHECKSUM: usize = 0xFF8;
/// `page_type` of a map page, from the spec (§I.2.4).
pub const MAP_TYPE: u8 = 10;
/// A range-tombstone section page (design 05 §2.2, slice 049a): `used` at
/// 0, a zero `u32` at 4, stream bytes from 8; 4,064 B a page.
pub const RD_TYPE: u8 = 9;
pub const RD_USED_MAX: usize = 4064;
/// Filter density of every assembled table.
pub const MILLIBITS: u32 = 11_000;
/// Slots per filter page with one plane (design 03 §5.3).
pub const SLOTS: u32 = 126;

// ───────────────────────────── seeds ─────────────────────────────

/// `GLUON_ILV2_SEED` replays one seed; otherwise `0..GLUON_ILV2_SEEDS`
/// (default `default`).
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_ILV2_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_ILV2_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

// ───────────────────────────── bytes ─────────────────────────────

pub fn le64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// The seed of `id` (design 03 §1.2), from the spec.
pub fn seed(id: &ObjectIdentity) -> u64 {
    il1::seed_of(id)
}

/// Writes the common trailer of `b` and seals it under `id`.
pub fn seal(b: &mut PageBuf, id: &ObjectIdentity, page_no: u32, page_type: u8) {
    put64(b, T_OBJECT_ID, id.object_id);
    put32(b, T_PAGE_NO, page_no);
    b[T_PAGE_TYPE] = page_type;
    b[T_CODEC] = 0;
    put16(b, T_RESERVED, 0);
    reseal(b, id);
}

/// Rewrites `b`'s checksum under `id`'s seed, leaving the rest.
pub fn reseal(b: &mut PageBuf, id: &ObjectIdentity) {
    let sum = xxh3(&b[..T_CHECKSUM], seed(id));
    put64(b, T_CHECKSUM, sum);
}

/// Whether `b`'s checksum verifies under `id`.
pub fn sealed_ok(b: &PageBuf, id: &ObjectIdentity) -> bool {
    xxh3(&b[..T_CHECKSUM], seed(id)) == le64(b, T_CHECKSUM)
}

// ───────────────────────────── records ─────────────────────────────

/// A get-map record, the test's own (§I.2.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rec {
    /// `n = 0x00`.
    Zero,
    /// `n = 0xFF`.
    Unlisted,
    /// `n = pairs.len()` in `1..=254`, then `d`, then the pairs.
    Listed { d: u8, pairs: Vec<(u8, u8)> },
}

impl Rec {
    /// The record's bytes. Panics (a test bug) on 0 or more than 254 pairs.
    pub fn bytes(&self) -> Vec<u8> {
        match self {
            Rec::Zero => vec![0x00],
            Rec::Unlisted => vec![0xFF],
            Rec::Listed { d, pairs } => {
                assert!(
                    (1..=254).contains(&pairs.len()),
                    "test bug: {} pairs",
                    pairs.len()
                );
                let mut v = Vec::with_capacity(2 + 2 * pairs.len());
                v.push(pairs.len() as u8);
                v.push(*d);
                for &(t, x) in pairs {
                    v.push(t);
                    v.push(x);
                }
                v
            }
        }
    }

    /// The engine's record for the same bytes.
    pub fn engine(&self) -> IlvRecord {
        match self {
            Rec::Zero => IlvRecord::NoValue,
            Rec::Unlisted => IlvRecord::Unlisted,
            Rec::Listed { d, pairs } => IlvRecord::Listed {
                d: *d,
                pairs: pairs.clone(),
            },
        }
    }
}

/// The length of the record at the start of `b`, or `None` when `b` is
/// empty or the record is cut short (M3).
pub fn rec_len(b: &[u8]) -> Option<usize> {
    let n = *b.first()?;
    let len = match n {
        0x00 | 0xFF => 1,
        n => 2 + 2 * usize::from(n),
    };
    (len <= b.len()).then_some(len)
}

/// `pairs` tags `0, step, 2 step, ...` (distinct while `n × step <= 256`
/// with `step` odd), each with `x`.
pub fn pairs(n: usize, x: u8) -> Vec<(u8, u8)> {
    (0..n).map(|i| ((i * 37 % 256) as u8, x)).collect()
}

// ───────────────────────────── map pages ─────────────────────────────

/// Records packed into map pages by the greedy rule, unsealed.
#[derive(Debug, Clone)]
pub struct Packed {
    /// Payloads: `used`, 0, the records, zeros; the trailer zero.
    pub pages: Vec<PageBuf>,
    /// Each record's offset relative to the section start.
    pub offsets: Vec<u32>,
}

/// Packs `records` greedily (§I.2.4): a record goes into the current page
/// when it fits in its 4,064 bytes, else into a new page.
pub fn pack(records: &[Vec<u8>]) -> Packed {
    let mut bufs: Vec<Vec<u8>> = Vec::new();
    let mut offsets = Vec::with_capacity(records.len());
    for r in records {
        assert!(r.len() <= MAP_MAX, "test bug: a record of {} B", r.len());
        if bufs.last().is_none_or(|b| b.len() + r.len() > MAP_MAX) {
            bufs.push(Vec::new());
        }
        let i = bufs.len() - 1;
        let at = bufs[i].len();
        offsets.push((i * PAGE + MAP_DATA + at) as u32);
        bufs[i].extend_from_slice(r);
    }
    let pages = bufs.iter().map(|d| map_payload(d)).collect();
    Packed { pages, offsets }
}

/// One map page's payload holding `data` as its records.
pub fn map_payload(data: &[u8]) -> PageBuf {
    let mut b = [0u8; PAGE];
    put32(&mut b, MAP_USED, data.len() as u32);
    put32(&mut b, MAP_ZERO, 0);
    b[MAP_DATA..MAP_DATA + data.len()].copy_from_slice(data);
    b
}

/// Seals each payload as map page `first + i` under `id`.
pub fn seal_map(payloads: &[PageBuf], first: u32, id: &ObjectIdentity) -> Vec<PageBuf> {
    payloads
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let mut b = *p;
            seal(&mut b, id, first + i as u32, MAP_TYPE);
            b
        })
        .collect()
}

/// The reference check of a map section, M1-M4 (§I.2.4): the offsets, or
/// the first failing rule.
pub fn ref_decode(
    pages: &[PageBuf],
    first: u32,
    id: &ObjectIdentity,
    key_pages: u32,
) -> Result<Vec<u32>, String> {
    let mut offsets = Vec::new();
    for (i, b) in pages.iter().enumerate() {
        let no = first + i as u32;
        // M1.
        if !sealed_ok(b, id) {
            return Err(format!("M1: map page {no}: checksum"));
        }
        if le64(b, T_OBJECT_ID) != id.object_id
            || le32(b, T_PAGE_NO) != no
            || b[T_PAGE_TYPE] != MAP_TYPE
            || b[T_CODEC] != 0
            || le16(b, T_RESERVED) != 0
        {
            return Err(format!("M1: map page {no}: trailer"));
        }
        // M2.
        let used = le32(b, MAP_USED) as usize;
        if !(1..=MAP_MAX).contains(&used) || le32(b, MAP_ZERO) != 0 {
            return Err(format!("M2: map page {no}: used {used} or the zero word"));
        }
        if b[MAP_DATA + used..PAYLOAD_END].iter().any(|&x| x != 0) {
            return Err(format!(
                "M2: map page {no}: a non-zero byte after the records"
            ));
        }
        // M3.
        let data = &b[MAP_DATA..MAP_DATA + used];
        let mut at = 0;
        while at < used {
            let len = rec_len(&data[at..]).ok_or(format!("M3: map page {no}: a cut record"))?;
            offsets.push((i * PAGE + MAP_DATA + at) as u32);
            at += len;
        }
    }
    // M4.
    if offsets.len() != key_pages as usize {
        return Err(format!(
            "M4: {} records for {key_pages} key pages",
            offsets.len()
        ));
    }
    Ok(offsets)
}

// ───────────────────────────── the stream ─────────────────────────────

/// The record of key page `s` (§I.2.4), from its entries and head.
pub fn record_of(s: &PageSpec) -> Rec {
    if !s.has_run() {
        return Rec::Zero;
    }
    let head = usize::from(s.head);
    // Covered page `j` as an own page: with a carried page, `j` (0 is the
    // carried page itself); without, `j + 1`.
    let own = |j: usize| if head > 0 { j } else { j + 1 };
    let mut at = head;
    let mut pairs: Vec<(u8, u8)> = Vec::new();
    for e in &s.entries {
        let V::Run(v) = &e.v else { continue };
        let (start, end) = (at, at + v.len());
        at = end;
        let carried = head > 0 && start / PAGE == 0;
        let last = own((end - 1) / PAGE) as u8;
        let t = tag_of(&e.key);
        match pairs.iter_mut().find(|p| p.0 == t) {
            Some(p) => {
                let bit = (p.1 & 0x80) | if carried { 0x80 } else { 0 };
                p.1 = bit | (p.1 & 0x7F).max(last);
            }
            None => pairs.push((t, if carried { 0x80 } else { 0 } | last)),
        }
    }
    if pairs.len() > 254 {
        return Rec::Unlisted;
    }
    let d = if head > 0 {
        (s.page_no - s.base) as u8
    } else {
        0
    };
    Rec::Listed { d, pairs }
}

/// The group region of key pages holding `pages` (entries in internal
/// order), laid out as §I.2.1-§I.2.2 say with the eager `max_back` close:
/// the key page specs (with `base` and `head`) and every value page's
/// final bytes by logical page.
pub fn place(pages: &[Vec<Ent>], max_back: u32) -> (Vec<PageSpec>, BTreeMap<u32, PageBuf>, u32) {
    let mut specs = Vec::with_capacity(pages.len());
    let mut vals: BTreeMap<u32, PageBuf> = BTreeMap::new();
    let mut partial: Option<(u32, PageBuf, usize)> = None;
    let mut q = 0u32;
    let close =
        |partial: &mut Option<(u32, PageBuf, usize)>, vals: &mut BTreeMap<u32, PageBuf>, q: u32| {
            if partial.as_ref().is_some_and(|(c, _, _)| q - c > max_back) {
                let (c, b, _) = partial.take().unwrap();
                vals.insert(c, b);
            }
        };
    for es in pages {
        // The eager close, as a key page opens.
        close(&mut partial, &mut vals, q);
        let p = q;
        let mut s = PageSpec::new(p, es.clone());
        if s.has_run() {
            match &partial {
                Some((c, _, used)) => {
                    s.base = *c;
                    s.head = *used as u16;
                }
                None => {
                    s.base = p + 1;
                    s.head = 0;
                }
            }
            let mut next = p + 1;
            for e in es {
                let V::Run(v) = &e.v else { continue };
                let mut rest = &v[..];
                while !rest.is_empty() {
                    if partial.is_none() {
                        partial = Some((next, [0u8; PAGE], 0));
                        next += 1;
                    }
                    let (_, buf, used) = partial.as_mut().unwrap();
                    let n = (PAGE - *used).min(rest.len());
                    buf[*used..*used + n].copy_from_slice(&rest[..n]);
                    *used += n;
                    rest = &rest[n..];
                    if *used == PAGE {
                        let (c, b, _) = partial.take().unwrap();
                        vals.insert(c, b);
                    }
                }
            }
            q = next;
        } else {
            q = p + 1;
        }
        assert_eq!(
            (q - p - 1) as usize,
            s.rule_run_pages(),
            "test bug: key page {p}'s own pages"
        );
        specs.push(s);
        // The eager close, as the key page closes.
        close(&mut partial, &mut vals, q);
    }
    if let Some((c, b, _)) = partial.take() {
        vals.insert(c, b);
    }
    (specs, vals, q)
}

/// The filter's blocks (design 03 §5.3) over `keys`, with `n_blocks`
/// blocks.
pub fn filter_blocks(keys: &BTreeSet<Vec<u8>>, n_blocks: u32) -> Vec<[u32; 8]> {
    let mut blocks = vec![[0u32; 8]; n_blocks as usize];
    for k in keys {
        let h = xxh3(k, SEED_TABLE);
        let b = (((h >> 32) * u64::from(n_blocks)) >> 32) as usize;
        for (i, salt) in gref::SALT.iter().enumerate() {
            blocks[b][i] |= 1u32 << ((h as u32).wrapping_mul(*salt) >> 27);
        }
    }
    blocks
}

/// `max(1, ceil(keys × millibits / 256,000))`.
pub fn default_blocks(keys: usize) -> u32 {
    ((keys as u64 * u64::from(MILLIBITS)).div_ceil(256_000)).max(1) as u32
}

// ───────────────────────────── range tombstones ─────────────────────────────

/// A range-tombstone fragment, the test's own: `[start, end)` (`None`:
/// unbounded above) with its sequences, descending.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdFrag {
    pub start: Vec<u8>,
    pub end: Option<Vec<u8>>,
    pub seqs: Vec<u64>,
}

pub fn rd_frag(start: &[u8], end: Option<&[u8]>, seqs: &[u64]) -> RdFrag {
    RdFrag {
        start: start.to_vec(),
        end: end.map(<[u8]>::to_vec),
        seqs: seqs.to_vec(),
    }
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// The section's stream (design 05 §2.2): per fragment, varint
/// `start_len`, varint `end_len` (0: unbounded), varint `n_seqs`, the
/// start, the end, the sequences as `u64` LE.
pub fn rd_stream(frags: &[RdFrag]) -> Vec<u8> {
    let mut r = Vec::new();
    for f in frags {
        put_varint(&mut r, f.start.len() as u64);
        put_varint(&mut r, f.end.as_ref().map_or(0, |e| e.len() as u64));
        put_varint(&mut r, f.seqs.len() as u64);
        r.extend_from_slice(&f.start);
        if let Some(e) = &f.end {
            r.extend_from_slice(e);
        }
        for s in &f.seqs {
            r.extend_from_slice(&s.to_le_bytes());
        }
    }
    r
}

/// The section pages of `frags`, sealed at logical pages `first..` under
/// `id`: 4,064 stream bytes a page, the last 1..=4,064.
pub fn rd_pages(frags: &[RdFrag], first: u32, id: &ObjectIdentity) -> Vec<PageBuf> {
    rd_stream(frags)
        .chunks(RD_USED_MAX)
        .enumerate()
        .map(|(i, part)| {
            let mut b = [0u8; PAGE];
            put32(&mut b, 0, part.len() as u32);
            b[8..8 + part.len()].copy_from_slice(part);
            seal(&mut b, id, first + i as u32, RD_TYPE);
            b
        })
        .collect()
}

/// The footer's `rd_*` fields for `frags` in a section of `pages` pages.
pub fn rd_footer(frags: &[RdFrag], pages: u32) -> FooterRd {
    let seqs = frags.iter().flat_map(|f| f.seqs.iter().copied());
    FooterRd {
        pages,
        fragments: frags.len() as u32,
        seqs: frags.iter().map(|f| f.seqs.len() as u32).sum(),
        min_seq: seqs.clone().min().unwrap_or(0),
        max_seq: seqs.max().unwrap_or(0),
        key_bytes: frags
            .iter()
            .map(|f| (f.start.len() + f.end.as_ref().map_or(0, Vec::len)) as u64)
            .sum(),
    }
}

/// The fragments of an engine list, as the test's own.
pub fn frags_of_list(l: &gluon_storage::range_del::FragList) -> Vec<RdFrag> {
    (0..l.len())
        .map(|i| RdFrag {
            start: l.start(i).to_vec(),
            end: l.end(i).map(<[u8]>::to_vec),
            seqs: l.seqs(i).to_vec(),
        })
        .collect()
}

// ───────────────────────────── whole tables ─────────────────────────────

/// What to assemble.
#[derive(Debug, Clone)]
pub struct TableSpec {
    /// Each key page's entries, in internal order.
    pub key_pages: Vec<Vec<Ent>>,
    pub max_back: u32,
    pub inline_max: u16,
    pub old_inline_max: u16,
    /// Filter blocks (default: [`default_blocks`]).
    pub filter_blocks: Option<u32>,
    /// The records' bytes, in place of the ones computed from the key
    /// pages (a hostile map).
    pub records: Option<Vec<Vec<u8>>>,
    /// The map section's payloads, in place of the greedy packing of the
    /// records (a hostile map); sealed by the assembler.
    pub map_payloads: Option<Vec<PageBuf>>,
    /// Range tombstones (canonical: sorted, disjoint, sequences
    /// descending): when non-empty, a section between the filter and the
    /// map, `HAS_RANGE_DELS` and the footer's `rd_*` fields (§I.2.4's
    /// `[ filter ][ range-delete section ][ get map ][ index ]`).
    pub range_dels: Vec<RdFrag>,
}

impl TableSpec {
    pub fn new(key_pages: Vec<Vec<Ent>>) -> TableSpec {
        TableSpec {
            key_pages,
            max_back: 4,
            inline_max: il1::C as u16,
            old_inline_max: il1::O as u16,
            filter_blocks: None,
            records: None,
            map_payloads: None,
            range_dels: Vec::new(),
        }
    }
}

/// An assembled ILV table.
#[derive(Debug, Clone)]
pub struct Built {
    pub spec: TableSpec,
    pub pages: Vec<PageBuf>,
    pub footer: Footer,
    /// The footer's payload before sealing.
    pub footer_raw: PageBuf,
    pub key_specs: Vec<PageSpec>,
    /// The canonical records (from the key pages).
    pub records: Vec<Rec>,
    /// The records' offsets as written (relative to the section's start).
    pub offsets: Vec<u32>,
    pub map_first: u32,
    pub map_pages: u32,
    pub value_pages: BTreeMap<u32, PageBuf>,
    /// The range-tombstone section's first page: the section is
    /// `rd_first..map_first` (empty without range tombstones).
    pub rd_first: u32,
}

impl Built {
    pub fn n_pages(&self) -> u32 {
        self.pages.len() as u32
    }

    pub fn footer_page(&self) -> u32 {
        self.n_pages() - 1
    }

    pub fn reseal(&mut self, p: u32) {
        reseal(&mut self.pages[p as usize], &ID);
    }

    /// The table's pages as object `id`: every sealed page (all but the
    /// value pages, which have no trailer) with `id`'s `object_id` in its
    /// trailer and resealed under `id`'s seed, and the footer's identity
    /// fields (`0x10` object, `0x18` nonce, `0x20` uuid, `0x30` shard)
    /// set. Nothing else depends on the identity (the filter and `rhash`
    /// use the fixed seeds).
    pub fn with_identity(&self, id: &ObjectIdentity) -> Vec<PageBuf> {
        let fp = self.footer_page() as usize;
        let mut out = self.pages.clone();
        for (p, b) in out.iter_mut().enumerate() {
            if self.value_pages.contains_key(&(p as u32)) {
                continue;
            }
            if p == fp {
                put64(b, 0x10, id.object_id);
                put64(b, 0x18, id.nonce);
                b[0x20..0x30].copy_from_slice(&id.store_uuid);
                put32(b, 0x30, id.origin_shard);
            }
            put64(b, T_OBJECT_ID, id.object_id);
            reseal(b, id);
        }
        out
    }

    /// Key pages whose `rhash` covers logical page `v`.
    pub fn covering(&self, v: u32) -> Vec<u32> {
        self.key_specs
            .iter()
            .filter(|s| (0..s.covered()).any(|j| s.covered_page(j) == v))
            .map(|s| s.page_no)
            .collect()
    }
}

/// The footer of an assembled table, unsealed: slice 038's reference
/// footer with `ILV_TABLE` and `ilv_map_pages` (§I.2.5).
pub fn footer_payload(f: &Footer) -> PageBuf {
    let mut b = gref::encode_footer_raw(f);
    if f.ilv_map_pages > 0 {
        let flags = le32(&b, F_FLAGS) | FLAG_ILV_TABLE;
        put32(&mut b, F_FLAGS, flags);
        put32(&mut b, F_ILV_MAP_PAGES, f.ilv_map_pages);
    }
    b
}

/// Seals a footer payload as page `page_no` of [`ID`].
pub fn seal_footer(raw: &PageBuf, page_no: u32) -> PageBuf {
    let mut b = *raw;
    seal(&mut b, &ID, page_no, PAGE_TYPE_FOOTER);
    b
}

/// Assembles `spec` (see the module doc).
pub fn assemble(spec: &TableSpec) -> Built {
    let id = ID;
    let (mut key_specs, vals, group_pages) = place(&spec.key_pages, spec.max_back);
    let mut pages: Vec<Option<PageBuf>> = vec![None; group_pages as usize];
    let mut refs = Vec::with_capacity(key_specs.len());
    for s in &mut key_specs {
        let enc = il1::encode(s);
        let mut b = enc.page;
        // `rhash` from the real stream pages.
        for j in 0..enc.offs.rhash_count {
            let pg = s.covered_page(j);
            let v = vals
                .get(&pg)
                .unwrap_or_else(|| panic!("test bug: covered page {pg} not placed"));
            put64(&mut b, enc.offs.rhash_off + 8 * j, xxh3(v, SEED_FILE));
        }
        il1::reseal(&mut b);
        let last = s.entries.last().expect("a key page has entries");
        refs.push(GroupRef {
            page: s.page_no,
            run: enc.offs.run_pages as u8,
            front: enc.offs.vheap_off.div_ceil(64) as u8,
            last_key: last.key.clone(),
            last_seq: last.seq,
        });
        pages[s.page_no as usize] = Some(b);
    }
    for (&no, b) in &vals {
        assert!(
            pages[no as usize].is_none(),
            "test bug: page {no} is a key page and a value page"
        );
        pages[no as usize] = Some(*b);
    }
    let mut pages: Vec<PageBuf> = pages
        .into_iter()
        .enumerate()
        .map(|(i, p)| p.unwrap_or_else(|| panic!("test bug: group page {i} not placed")))
        .collect();

    // The filter.
    let entries: Vec<&Ent> = spec.key_pages.iter().flatten().collect();
    let keys: BTreeSet<Vec<u8>> = entries.iter().map(|e| e.key.clone()).collect();
    let nb = spec
        .filter_blocks
        .unwrap_or_else(|| default_blocks(keys.len()));
    let blocks = filter_blocks(&keys, nb);
    let filter_first = group_pages;
    let fp = gref::encode_filter(&blocks, 1, filter_first, &id);
    let ppp = fp.len() as u32;
    pages.extend(fp);

    // The range-tombstone section, between the filter and the map.
    let rd_first = filter_first + ppp;
    let rd = (!spec.range_dels.is_empty()).then(|| {
        let sp = rd_pages(&spec.range_dels, rd_first, &id);
        let f = rd_footer(&spec.range_dels, sp.len() as u32);
        pages.extend(sp);
        f
    });

    // The map.
    let records: Vec<Rec> = key_specs.iter().map(record_of).collect();
    let rec_bytes: Vec<Vec<u8>> = match &spec.records {
        Some(r) => r.clone(),
        None => records.iter().map(Rec::bytes).collect(),
    };
    let packed = pack(&rec_bytes);
    let payloads = spec.map_payloads.clone().unwrap_or(packed.pages.clone());
    let map_first = pages.len() as u32;
    let map_pages = payloads.len() as u32;
    pages.extend(seal_map(&payloads, map_first, &id));

    // The index.
    let index_first = pages.len() as u32;
    let levels = gref::ref_index(&refs, &BuilderConfig::default(), index_first);
    for lv in &levels {
        for p in lv {
            assert_eq!(p.page_no as usize, pages.len(), "test bug: index order");
            pages.push(gref::encode_index_page(p, &id));
        }
    }
    let index_pages = pages.len() as u32 - index_first;

    // The footer.
    let smallest = entries[0].key.clone();
    let largest = entries[entries.len() - 1].key.clone();
    let vlen = |e: &Ent| match &e.v {
        V::Inline(v) | V::Run(v) => v.len() as u64,
        V::Tomb => 0,
        V::Large { len, .. } => u64::from(*len),
    };
    let footer = Footer {
        object_id: id.object_id,
        nonce: id.nonce,
        store_uuid: id.store_uuid,
        origin_shard: id.origin_shard,
        key_pages: key_specs.len() as u32,
        group_pages,
        large_first: group_pages,
        large_pages: 0,
        filter_first,
        filter_pages_per_plane: ppp,
        filter_blocks: nb,
        filter_millibits_per_key: MILLIBITS,
        filter_planes: 1,
        index_levels: levels.len() as u8,
        index_first,
        index_pages,
        index_root: index_first + index_pages - 1,
        entries: entries.len() as u64,
        distinct_keys: keys.len() as u64,
        tombstones: entries.iter().filter(|e| e.v == V::Tomb).count() as u64,
        min_seq: entries.iter().map(|e| e.seq).min().unwrap(),
        max_seq: entries.iter().map(|e| e.seq).max().unwrap(),
        raw_key_bytes: entries.iter().map(|e| e.key.len() as u64).sum(),
        raw_value_bytes: entries.iter().map(|e| vlen(e)).sum(),
        tcp_len: il1::common_prefix(&smallest, &largest) as u16,
        run_value_bytes: entries.iter().map(|e| e.v.run_len() as u64).sum(),
        large_value_bytes: 0,
        inline_max: spec.inline_max,
        old_inline_max: spec.old_inline_max,
        smallest,
        largest,
        rd,
        ilv_map_pages: map_pages,
        codec: Default::default(),
    };
    let footer_raw = footer_payload(&footer);
    let fno = pages.len() as u32;
    pages.push(seal_footer(&footer_raw, fno));
    Built {
        spec: spec.clone(),
        pages,
        footer,
        footer_raw,
        key_specs,
        records,
        offsets: packed.offsets,
        map_first,
        map_pages,
        value_pages: vals,
        rd_first,
    }
}

// ───────────────────────────── fixtures ─────────────────────────────

fn run(key: &str, seq: u64, len: usize, g: &mut Mix) -> Ent {
    ent(key.as_bytes(), seq, V::Run(g.bytes(len)))
}

fn inline(key: &str, seq: u64, len: usize, g: &mut Mix) -> Ent {
    ent(key.as_bytes(), seq, V::Inline(g.bytes(len)))
}

/// The golden table's key pages (the slice's "4 key pages, a carried page
/// two back, a shared page"), `(C, O)` = (512, 0), `max_back` 4:
///
/// ```text
/// page  0  K0  inline 100 B, run 5,000 B          range pages 1, 2 (head 0); record d 0, x 2
/// page  1  v
/// page  2  v*  shared: K0's tail, K2's whole range, K3's first 192 B
/// page  3  K1  inline 300 B, a tombstone          no range; record 0x00
/// page  4  K2  run 3,000 B, inline 50 B           carried page 2, two back (d 2); x 0x80
/// page  5  K3  run 700 B, run 1,000 B, inline     carried page 2 (d 3), own page 6; x 0x81, 0x01
/// page  6  v   padded
/// ```
pub fn golden_spec() -> TableSpec {
    let mut g = Mix(0x0112_0001);
    let k0 = vec![
        inline("ilv2/a00", 1000, 100, &mut g),
        run("ilv2/a01", 1001, 5000, &mut g),
    ];
    let k1 = vec![
        inline("ilv2/b00", 1002, 300, &mut g),
        ent(b"ilv2/b01", 1003, V::Tomb),
    ];
    let k2 = vec![
        run("ilv2/c00", 1004, 3000, &mut g),
        inline("ilv2/c01", 1005, 50, &mut g),
    ];
    let k3 = vec![
        run("ilv2/d00", 1006, 700, &mut g),
        run("ilv2/d01", 1007, 1000, &mut g),
        inline("ilv2/d02", 1008, 10, &mut g),
    ];
    TableSpec::new(vec![k0, k1, k2, k3])
}

/// The golden table, with its shape asserted.
pub fn golden() -> Built {
    let t = assemble(&golden_spec());
    let ks = &t.key_specs;
    assert_eq!(t.footer.group_pages, 7, "fixture: group pages");
    assert_eq!(
        ks.iter().map(|s| s.page_no).collect::<Vec<_>>(),
        vec![0, 3, 4, 5],
        "fixture: key pages"
    );
    assert_eq!(
        (ks[2].page_no - ks[2].base, ks[2].head > 0),
        (2, true),
        "fixture: K2 carried two back"
    );
    assert_eq!(
        t.covering(2),
        vec![0, 4, 5],
        "fixture: page 2 is shared by K0, K2, K3"
    );
    assert_eq!(t.map_pages, 1, "fixture: one map page");
    match &t.records[3] {
        Rec::Listed { d: 3, pairs } => assert_eq!(pairs.len(), 2, "fixture: K3's tags collide"),
        r => panic!("fixture: K3's record {r:?}"),
    }
    t
}

/// Range tombstones for an ILV table (keys above the golden table's
/// `ilv2/..`): one section page, `[k0050, k0060) {5000, 4000}` and
/// `[k0150, inf) {5100}`; or (`big`) a section of three pages, five
/// fragments of 1,000-byte bounds `["s{i}" a.., "s{i}" b..) {6000 + i}`.
pub fn rd_frags(big: bool) -> Vec<RdFrag> {
    if !big {
        return vec![
            rd_frag(b"k0050", Some(b"k0060"), &[5000, 4000]),
            rd_frag(b"k0150", None, &[5100]),
        ];
    }
    (0..5u64)
        .map(|i| {
            let mut s = format!("s{i}").into_bytes();
            let mut e = s.clone();
            s.resize(1000, b'a');
            e.resize(1000, b'b');
            rd_frag(&s, Some(&e), &[6000 + i])
        })
        .collect()
}

/// `spec` with the range tombstones `frags`, assembled, its shape
/// asserted: the section lies between the filter and the map.
pub fn with_rd(mut spec: TableSpec, frags: Vec<RdFrag>) -> Built {
    spec.range_dels = frags;
    let t = assemble(&spec);
    let f = &t.footer;
    let rd = f.rd.expect("fixture: the footer's rd fields");
    assert_eq!(
        t.rd_first,
        f.filter_first + f.filter_pages_per_plane,
        "fixture: the section follows the filter"
    );
    assert_eq!(
        t.rd_first + rd.pages,
        t.map_first,
        "fixture: the map follows the section"
    );
    assert_eq!(
        t.map_first + t.map_pages,
        f.index_first,
        "fixture: the index follows the map"
    );
    assert_eq!(
        le32(&t.footer_raw, F_FLAGS),
        FLAG_HAS_RANGE_DELS | FLAG_ILV_TABLE,
        "fixture: both footer flags"
    );
    t
}

/// The manifest record (tag 8) of `t` as object `id` (its pages from
/// [`Built::with_identity`]): design 05 §2.4's extended bounds over the
/// point bounds and the fragments, the `rd` fields from the footer's.
pub fn ilv_meta(t: &Built, id: &ObjectIdentity) -> gluon_storage::manifest::TableMeta {
    use gluon_storage::manifest::{TableMeta, TableRd};
    let f = &t.footer;
    let frags = &t.spec.range_dels;
    let rd = f.rd.as_ref().map(|r| {
        let first = &frags[0];
        let last = &frags[frags.len() - 1];
        let smallest = f.smallest.clone().min(first.start.clone());
        let (largest, flags) = match &last.end {
            None => (Vec::new(), 2),
            Some(e) if *e > f.largest => (e.clone(), 1),
            Some(_) => (f.largest.clone(), 0),
        };
        (
            smallest,
            largest,
            TableRd {
                bound_flags: flags,
                fragments: r.fragments,
                min_seq: r.min_seq,
                max_seq: r.max_seq,
                covered: 0,
            },
        )
    });
    let (smallest, largest, rd) = match rd {
        Some((s, l, r)) => (s, l, Some(r)),
        None => (f.smallest.clone(), f.largest.clone(), None),
    };
    TableMeta {
        number: id.object_id,
        size: u64::from(t.n_pages()) * PAGE as u64,
        smallest,
        largest,
        min_seq: f.min_seq,
        max_seq: f.max_seq,
        entries: f.entries,
        nonce: id.nonce,
        store_uuid: id.store_uuid,
        origin_shard: id.origin_shard,
        rd,
    }
}

/// The records of the golden table, as `Rec`s (to plant faults in).
pub fn golden_records() -> Vec<Rec> {
    golden().records
}

/// `n` keys under `prefix` with pairwise distinct tags, ascending.
pub fn distinct_tag_keys(prefix: &str, n: usize) -> Vec<Vec<u8>> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(n);
    let mut i = 0u32;
    while out.len() < n {
        let k = format!("{prefix}{i:05}").into_bytes();
        if seen.insert(tag_of(&k)) {
            out.push(k);
        }
        i += 1;
        assert!(i < 100_000, "test bug: tags");
    }
    out
}

/// A table whose map takes two pages, `(C, O)` = (0, 0): ten key pages of
/// 254 one-byte values with distinct tags (510-byte records: seven fill
/// page 0 to 3,570 B and the eighth does not fit), a key page of 255
/// distinct tags (`0xFF`) and a key page of tombstones (`0x00`).
pub fn two_map_pages_spec() -> TableSpec {
    let mut seq = 1u64;
    let mut g = Mix(0x0112_0002);
    let mut kps = Vec::new();
    for pg in 0..12u32 {
        let prefix = format!("m/{pg:02}/");
        let es: Vec<Ent> = match pg {
            0..=9 => distinct_tag_keys(&prefix, 254)
                .into_iter()
                .map(|k| {
                    seq += 1;
                    ent(&k, seq, V::Run(g.bytes(1)))
                })
                .collect(),
            10 => distinct_tag_keys(&prefix, 255)
                .into_iter()
                .map(|k| {
                    seq += 1;
                    ent(&k, seq, V::Run(g.bytes(1)))
                })
                .collect(),
            _ => (0..20u32)
                .map(|i| {
                    seq += 1;
                    ent(format!("{prefix}{i:05}").as_bytes(), seq, V::Tomb)
                })
                .collect(),
        };
        kps.push(es);
    }
    let mut s = TableSpec::new(kps);
    s.inline_max = 0;
    s.old_inline_max = 0;
    s
}

pub fn two_map_pages() -> Built {
    let t = assemble(&two_map_pages_spec());
    assert_eq!(t.map_pages, 2, "fixture: two map pages");
    assert_eq!(t.records[10], Rec::Unlisted, "fixture: 0xFF");
    assert_eq!(t.records[11], Rec::Zero, "fixture: 0x00");
    assert_eq!(
        t.offsets[7],
        (PAGE + MAP_DATA) as u32,
        "fixture: the eighth record spills"
    );
    t
}

// ───────────────────────────── opening ─────────────────────────────

/// The store directory of [`fs_with`].
pub const DIR: &str = "db";

/// A fresh `SimFs` holding `pages` as [`ID`]'s table file.
pub fn fs_with(pages: &[PageBuf]) -> (Arc<dyn Fs>, PathBuf) {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new(DIR)).expect("mkdir");
    let path = Path::new(DIR).join(format!("{:016x}.gtb", ID.object_id));
    let mut f = fs.create(&path).expect("create");
    f.append(pages.as_flattened()).expect("append");
    f.sync().expect("sync");
    fs.sync_dir(Path::new(DIR)).expect("sync_dir");
    (fs, path)
}

/// `Table2::open_with_kernels` of `pages` as [`ID`]'s table, a panic
/// reported as one.
pub fn open_at(pages: &[PageBuf], k: &'static Kernels) -> Result<Table2, Error> {
    let (fs, path) = fs_with(pages);
    no_panic(|| Table2::open_with_kernels(&fs, &path, pages.len() as u32, ID, k))
        .unwrap_or_else(|p| panic!("Table2::open panicked: {p}"))
}

/// Opens `pages` at every level; panics naming `what` on an error.
pub fn open_ok(pages: &[PageBuf], what: &str) -> Table2 {
    let mut first = None;
    for k in levels() {
        let t =
            open_at(pages, k).unwrap_or_else(|e| panic!("{what}: level {}: open: {e}", k.level()));
        first.get_or_insert(t);
    }
    first.expect("the scalar level")
}

/// `pages` fails to open with `Corruption` at every level, never a panic.
#[track_caller]
pub fn open_corrupt(pages: &[PageBuf], what: &str) {
    for k in levels() {
        match open_at(pages, k) {
            Err(Error::Corruption(_)) => {}
            Err(e) => panic!("{what}: level {}: not Corruption: {e}", k.level()),
            Ok(_) => panic!("{what}: level {}: the hostile table opened", k.level()),
        }
    }
}

/// `parse_footer` of `page` for an object of `pages` pages, a panic
/// reported as one.
pub fn parse(page: &PageBuf, pages: u32) -> Result<Footer, Error> {
    no_panic(|| parse_footer(page, pages, &ID))
        .unwrap_or_else(|p| panic!("parse_footer panicked: {p}"))
}

// ───────────────────────────── twins ─────────────────────────────

/// See the module doc. `keys` are the table's distinct user keys. Panics
/// (a fixture bug) unless the table is a runs table of inline values with
/// one plane of two filter pages or more, no range tombstones and no
/// large region.
pub fn ilv_twin(runs: &[PageBuf], keys: &BTreeSet<Vec<u8>>) -> Vec<PageBuf> {
    let n = runs.len();
    let f = &runs[n - 1];
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&f[0x20..0x30]);
    let id = ObjectIdentity {
        store_uuid: uuid,
        origin_shard: le32(f, 0x30),
        object_id: le64(f, 0x10),
        nonce: le64(f, 0x18),
    };
    let key_pages = le32(f, F_KEY_PAGES);
    let ppp = le32(f, F_FILTER_PPP);
    let filter_first = le32(f, F_FILTER_FIRST);
    assert_eq!(le32(f, F_FLAGS), 0, "fixture: flags");
    assert_eq!(le32(f, F_GROUP_PAGES), key_pages, "fixture: run pages");
    assert_eq!(le32(f, 0x40), 0, "fixture: large pages");
    assert_eq!(f[F_FILTER_PLANES], 1, "fixture: planes");
    assert!(ppp >= 2, "fixture: {ppp} filter pages");
    assert!(key_pages as usize <= MAP_MAX, "fixture: key pages");
    let mut out = runs.to_vec();
    for b in &mut out[..key_pages as usize] {
        let flags = le16(b, 0x02) | il1::FLAG_ILV;
        put16(b, 0x02, flags);
        reseal(b, &id);
    }
    let nb = SLOTS * (ppp - 1);
    let fp = gref::encode_filter(&filter_blocks(keys, nb), 1, filter_first, &id);
    assert_eq!(fp.len() as u32, ppp - 1);
    for (i, p) in fp.into_iter().enumerate() {
        out[filter_first as usize + i] = p;
    }
    let map_no = filter_first + ppp - 1;
    let payload = map_payload(&vec![0u8; key_pages as usize]);
    out[map_no as usize] = seal_map(&[payload], map_no, &id)[0];
    let fb = &mut out[n - 1];
    put32(fb, F_FILTER_PPP, ppp - 1);
    put32(fb, F_FILTER_BLOCKS, nb);
    put32(fb, F_FLAGS, FLAG_ILV_TABLE);
    put32(fb, F_ILV_MAP_PAGES, 1);
    reseal(fb, &id);
    out
}

/// The twin's map page: the page before the index.
pub fn twin_map_page(pages: &[PageBuf]) -> u32 {
    le32(&pages[pages.len() - 1], F_INDEX_FIRST) - 1
}

/// The pages of a table file's bytes.
pub fn to_pages(bytes: &[u8]) -> Vec<PageBuf> {
    assert_eq!(bytes.len() % PAGE, 0, "fixture: a table of whole pages");
    bytes.chunks(PAGE).map(|c| c.try_into().unwrap()).collect()
}

/// A page with one bit flipped in its payload, not resealed (M1's
/// checksum).
pub fn flipped(b: &PageBuf, at: usize) -> PageBuf {
    let mut c = *b;
    c[at] ^= 0x01;
    c
}

// ───────────────────────────── a store ─────────────────────────────

pub mod store {
    //! A closed store of two L0 tables, `A` (a runs table) and `B` (made
    //! the ILV twin of itself by [`Store::make_b_ilv`]), each of
    //! [`KEYS`] keys with 8-byte inline values, on a `SimFs`.

    use super::*;
    use gluon_storage::Options;
    use gluon_storage::db::{Background, Db};

    /// Keys per table: enough for two filter pages at 11 bits per key.
    pub const KEYS: u32 = 4000;

    pub fn key(t: char, i: u32) -> Vec<u8> {
        format!("{t}/ilv2/{i:06}").into_bytes()
    }

    pub fn value(t: char, i: u32) -> Vec<u8> {
        format!("v{t}{i:06}").into_bytes()
    }

    /// Options of every store here: inline background, no compaction, no
    /// entry cache, the static I/O path.
    pub fn options() -> Options {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 4 << 20;
        o.background = Background::Inline;
        o.adaptive_io = false;
        o.entry_cache_share = 0;
        o.l0_compaction_trigger = 1000;
        o.l0_stop_trigger = 1000;
        o
    }

    /// A table file of the store.
    #[derive(Debug, Clone)]
    pub struct File {
        pub number: u64,
        pub name: String,
        pub path: PathBuf,
        pub t: char,
        pub keys: BTreeSet<Vec<u8>>,
        pub pages: Vec<PageBuf>,
    }

    #[derive(Debug, Clone)]
    pub struct Store {
        pub sim: SimFs,
        pub a: File,
        pub b: File,
    }

    fn file_for(fs: &dyn Fs, name: &str, t: char) -> File {
        let path = Path::new(DIR).join(name);
        let f = fs.open(&path).expect("open table file");
        let mut bytes = vec![0u8; f.len() as usize];
        f.read_exact_at(0, &mut bytes).expect("read table file");
        let number = u64::from_str_radix(name.trim_end_matches(".gtb"), 16).expect("table name");
        File {
            number,
            name: name.to_string(),
            path,
            t,
            keys: (0..KEYS).map(|i| key(t, i)).collect(),
            pages: to_pages(&bytes),
        }
    }

    /// A closed store of one table in a level below L0 (`compact_all`),
    /// of `n` keys `c/..` with 8-byte inline values: not pinned by being
    /// in L0, so it can be demoted and promoted (slice 050's F2, F3).
    pub fn build_compacted(n: u32) -> (SimFs, File) {
        let sim = SimFs::new();
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        let db = Db::open(Arc::clone(&fs), Path::new(DIR), options()).expect("open");
        for i in 0..n {
            db.put(&key('c', i), &value('c', i)).expect("put");
        }
        db.flush().expect("flush");
        db.compact_all().expect("compact_all");
        db.close().expect("close");
        let names: Vec<String> = fs
            .list(Path::new(DIR))
            .expect("list")
            .into_iter()
            .filter(|n| n.ends_with(".gtb"))
            .collect();
        assert_eq!(names.len(), 1, "fixture: one table, got {names:?}");
        let mut f = file_for(&*fs, &names[0], 'c');
        f.keys = (0..n).map(|i| key('c', i)).collect();
        (sim, f)
    }

    /// Builds the store: table `A` (keys `a/..`) flushed, then `B` (keys
    /// `b/..`), closed.
    pub fn build() -> Store {
        let sim = SimFs::new();
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        let db = Db::open(Arc::clone(&fs), Path::new(DIR), options()).expect("open");
        for t in ['a', 'b'] {
            for i in 0..KEYS {
                db.put(&key(t, i), &value(t, i)).expect("put");
            }
            db.flush().expect("flush");
        }
        db.close().expect("close");
        let mut names: Vec<String> = fs
            .list(Path::new(DIR))
            .expect("list")
            .into_iter()
            .filter(|n| n.ends_with(".gtb"))
            .collect();
        names.sort();
        assert_eq!(names.len(), 2, "fixture: two tables, got {names:?}");
        let a = file_for(&*fs, &names[0], 'a');
        let b = file_for(&*fs, &names[1], 'b');
        for f in [&a, &b] {
            let foot = &f.pages[f.pages.len() - 1];
            assert_eq!(
                &foot[0x100..0x100 + le16(foot, 0xA8) as usize],
                key(f.t, 0).as_slice(),
                "fixture: table {} holds {}/..",
                f.name,
                f.t
            );
        }
        Store { sim, a, b }
    }

    /// Writes `pages` as `file`'s bytes (same name, synced).
    pub fn rewrite(fs: &dyn Fs, file: &File, pages: &[PageBuf]) {
        assert_eq!(pages.len(), file.pages.len(), "fixture: the page count");
        fs.remove(&file.path).expect("remove");
        let mut w = fs.create(&file.path).expect("create");
        w.append(pages.as_flattened()).expect("append");
        w.sync().expect("sync");
        fs.sync_dir(Path::new(DIR)).expect("sync_dir");
    }

    impl Store {
        /// `B` replaced by its ILV twin; returns the twin's pages.
        pub fn make_b_ilv(&self) -> Vec<PageBuf> {
            let twin = ilv_twin(&self.b.pages, &self.b.keys);
            rewrite(&self.sim, &self.b, &twin);
            twin
        }

        pub fn fs(&self) -> Arc<dyn Fs> {
            Arc::new(self.sim.clone())
        }
    }

    /// Every key of `t` reads its value through `db`.
    pub fn check_all(db: &Db, t: char, what: &str) {
        check_n(db, t, KEYS, what);
    }

    /// Keys `0..n` of `t` read their values through `db`.
    pub fn check_n(db: &Db, t: char, n: u32, what: &str) {
        for i in 0..n {
            let got = db
                .get(&key(t, i))
                .unwrap_or_else(|e| panic!("{what}: get {t}/{i}: {e}"));
            assert_eq!(got, Some(value(t, i)), "{what}: get {t}/{i}");
        }
    }
}

// ───────────────────────────── golden files ─────────────────────────────

/// `tests/golden/gtb2/<name>`.
pub fn golden_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/gtb2")
        .join(name)
}

/// `GLUON_BLESS=1` rewrites the golden files from the test's own encoder.
pub fn bless() -> bool {
    std::env::var("GLUON_BLESS").ok().as_deref() == Some("1")
}

/// The golden file `name` equals `want` (the independent encoder's), or
/// is rewritten under [`bless`].
#[track_caller]
pub fn check_golden(name: &str, want: &[u8]) {
    let path = golden_path(name);
    if bless() {
        std::fs::create_dir_all(path.parent().unwrap()).expect("golden dir");
        std::fs::write(&path, want).unwrap_or_else(|e| panic!("{name}: bless: {e}"));
        return;
    }
    let have = std::fs::read(&path).unwrap_or_else(|e| {
        panic!(
            "{name}: golden file {} is missing ({e}); GLUON_BLESS=1 writes it",
            path.display()
        )
    });
    assert_eq!(have.len(), want.len(), "{name}: golden length");
    if let Some(at) = have.iter().zip(want).position(|(a, b)| a != b) {
        panic!(
            "{name}: the test encoder's bytes differ from the golden file at byte {at} \
             (page {}, offset {:#05x})",
            at / PAGE,
            at % PAGE
        );
    }
}

/// A per-page XXH3-64 (seed 0) list of `pages`, one line per page.
pub fn hash_list(header: &str, pages: &[PageBuf], section: impl Fn(u32) -> String) -> String {
    let mut s = String::new();
    s.push_str("# gluon IL2 golden file (design 06 §I.2.4, §I.2.5). GLUON_BLESS=1 rewrites it\n");
    s.push_str("# from the test's own encoder; only a commit that names the format change may\n");
    s.push_str("# change it.\n");
    s.push_str(header);
    s.push('\n');
    for (p, b) in pages.iter().enumerate() {
        s.push_str(&format!(
            "{p:05} {} {:016x}\n",
            section(p as u32),
            xxh3(b, 0)
        ));
    }
    s
}

/// Names the section of page `p` of an assembled table.
pub fn section_name(t: &Built, p: u32) -> String {
    let f = &t.footer;
    if t.key_specs.iter().any(|s| s.page_no == p) {
        "key".into()
    } else if p < f.group_pages {
        "value".into()
    } else if p < t.rd_first {
        "filter".into()
    } else if p < t.map_first {
        "range-delete".into()
    } else if p < f.index_first {
        "map".into()
    } else if p < f.index_first + f.index_pages {
        "index".into()
    } else {
        "footer".into()
    }
}
