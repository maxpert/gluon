//! The reference encoder of the range-tombstone section (FORMAT.md section
//! 5.9), which shares no code with the crate's, and tables whose section and
//! footer fields a test chooses.
//!
//! ```text
//! [ frames ][ dictionary ][ filter ][ section: rd_pages ][ note ][ index ][ footer ]
//! rd_first = filter_first + planes × ppp;  index_first = rd_first + rd_pages + note_pages
//!
//! section page (type 9): 0x00 u32 used (4,064 but in the last page: 1..=4,064)
//!                        0x04 u32 0;  0x08 stream bytes, zero up to 0xFE8
//! stream record: varint start_len, varint end_len (0: unbounded),
//!                varint n_seqs, start, end, n_seqs × u64 (descending)
//! footer: 0x0C flags bit 0; 0xC4 u32 rd_pages, 0xC8 u32 rd_fragments,
//!         0xCC u32 rd_seqs, 0xD0 u64 rd_min_seq, 0xD8 u64 rd_max_seq,
//!         0xE0 u64 rd_key_bytes; 0xE8..0x100 zero
//! ```
//!
//! An entry-free table is the section and the footer: every field that
//! describes entries is zero, and `index_first = rd_pages`.

use std::ops::Range;

use gluon_storage::manifest::{TableMeta, TableRd};

use crate::rdel_util::oracle::Frag;
use crate::table_util::*;

/// Stream bytes per section page.
pub const USED_MAX: usize = 4064;
/// `page_type` of a section page.
pub const PAGE_TYPE_RD: u8 = 9;

/// Footer offsets of the `rd_*` fields.
pub const F_FLAGS: usize = 0x0C;
pub const F_FILTER_HASH: usize = 0x61;
pub const F_RD_PAGES: usize = 0xC4;
pub const F_RD_FRAGMENTS: usize = 0xC8;
pub const F_RD_SEQS: usize = 0xCC;
pub const F_RD_MIN_SEQ: usize = 0xD0;
pub const F_RD_MAX_SEQ: usize = 0xD8;
pub const F_RD_KEY_BYTES: usize = 0xE0;
pub const F_RD_END: usize = 0xE8;

pub fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// One stream record.
pub fn record(f: &Frag) -> Vec<u8> {
    let mut r = Vec::new();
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
    r
}

/// The stream of `frags`.
pub fn stream(frags: &[Frag]) -> Vec<u8> {
    frags.iter().flat_map(record).collect()
}

/// `ceil(len / 4,064)`.
pub fn pages_for(stream_len: usize) -> u32 {
    stream_len.div_ceil(USED_MAX) as u32
}

/// One section page holding `part` (not sealed): `used`, the reserved
/// word, the bytes, zeros.
pub fn page_raw(part: &[u8]) -> PageBuf {
    let mut b = [0u8; PAGE_SIZE];
    put32(&mut b, 0, part.len() as u32);
    b[8..8 + part.len()].copy_from_slice(part);
    b
}

/// The section pages of `stream`, sealed at logical pages `first..`.
pub fn section_pages(stream: &[u8], first: u32, id: &ObjectIdentity) -> Vec<PageBuf> {
    stream
        .chunks(USED_MAX)
        .enumerate()
        .map(|(i, part)| {
            let mut b = page_raw(part);
            seal_page(&mut b, id, first + i as u32, PAGE_TYPE_RD);
            b
        })
        .collect()
}

/// The footer's `rd` fields for `frags` in a section of `pages` pages.
pub fn footer_rd(frags: &[Frag], pages: u32) -> FooterRd {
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

/// The extended bounds (FORMAT.md section 3.3) of a table with point keys
/// `points` (`None`: entry-free) and fragments `frags` (non-empty).
pub fn extended(points: Option<(&[u8], &[u8])>, frags: &[Frag]) -> (Vec<u8>, Vec<u8>, u8) {
    let first = frags.first().expect("a flagged table has fragments");
    let last = frags.last().unwrap();
    let smallest = match points {
        Some((s, _)) if s < first.start.as_slice() => s.to_vec(),
        _ => first.start.clone(),
    };
    match (&last.end, points) {
        (None, _) => (smallest, Vec::new(), 2),
        (Some(e), None) => (smallest, e.clone(), 1),
        (Some(e), Some((_, p))) if e.as_slice() > p => (smallest, e.clone(), 1),
        (Some(_), Some((_, p))) => (smallest, p.to_vec(), 0),
    }
}

/// A table with a section, as the reference writes it.
#[derive(Debug, Clone)]
pub struct RdTable {
    pub id: ObjectIdentity,
    pub model: Model,
    pub frags: Vec<Frag>,
    pub pages: Vec<PageBuf>,
    pub footer: Footer,
    /// The section's logical pages.
    pub rd: Range<u32>,
}

impl RdTable {
    pub fn n_pages(&self) -> u32 {
        self.pages.len() as u32
    }

    pub fn footer_page(&self) -> u32 {
        self.n_pages() - 1
    }

    /// Writes the footer's `rd` fields again from `self.footer`.
    pub fn reencode_footer(&mut self) {
        let rd = self.footer.rd;
        self.poke_footer(|b| put_rd(b, rd.as_ref()));
    }

    /// Reseals page `p` after a byte change.
    pub fn reseal(&mut self, p: u32) {
        reseal(&mut self.pages[p as usize], seed_of(&self.id));
    }

    /// Changes the footer page's bytes in place, then reseals it.
    pub fn poke_footer(&mut self, f: impl FnOnce(&mut PageBuf)) {
        let fp = self.footer_page();
        f(&mut self.pages[fp as usize]);
        self.reseal(fp);
    }

    /// Changes section page `i` (0-based within the section) in place,
    /// then reseals it.
    pub fn poke_section(&mut self, i: u32, f: impl FnOnce(&mut PageBuf)) {
        let p = self.rd.start + i;
        assert!(
            p < self.rd.end,
            "test bug: section page {i} of {:?}",
            self.rd
        );
        f(&mut self.pages[p as usize]);
        self.reseal(p);
    }

    /// The extended bounds.
    pub fn extended(&self) -> (Vec<u8>, Vec<u8>, u8) {
        let pts = (self.footer.entries > 0).then_some((
            self.footer.smallest.as_slice(),
            self.footer.largest.as_slice(),
        ));
        extended(pts, &self.frags)
    }

    /// The manifest record of this table as table `number`: tag 8 with its
    /// extended bounds and `rd_*` values (`covered` 0), or tag 7 (`rd:
    /// None`, point bounds) when it has no section.
    pub fn meta(&self) -> TableMeta {
        let f = &self.footer;
        let (smallest, largest, rd) = match &f.rd {
            None => (f.smallest.clone(), f.largest.clone(), None),
            Some(r) => {
                let (s, l, flags) = self.extended();
                (
                    s,
                    l,
                    Some(TableRd {
                        bound_flags: flags,
                        fragments: r.fragments,
                        min_seq: r.min_seq,
                        max_seq: r.max_seq,
                        covered: 0,
                    }),
                )
            }
        };
        TableMeta {
            number: self.id.object_id,
            size: u64::from(self.n_pages()) * PAGE_SIZE as u64,
            smallest,
            largest,
            min_seq: f.min_seq,
            max_seq: f.max_seq,
            entries: f.entries,
            nonce: self.id.nonce,
            store_uuid: self.id.store_uuid,
            origin_shard: self.id.origin_shard,
            rd,
        }
    }
}

/// The footer's flag and its `rd` fields.
fn put_rd(b: &mut PageBuf, rd: Option<&FooterRd>) {
    b[F_FLAGS] = b[F_FLAGS] & !1 | u8::from(rd.is_some());
    b[F_RD_PAGES..F_RD_END].fill(0);
    if let Some(rd) = rd {
        put32(b, F_RD_PAGES, rd.pages);
        put32(b, F_RD_FRAGMENTS, rd.fragments);
        put32(b, F_RD_SEQS, rd.seqs);
        put64(b, F_RD_MIN_SEQ, rd.min_seq);
        put64(b, F_RD_MAX_SEQ, rd.max_seq);
        put64(b, F_RD_KEY_BYTES, rd.key_bytes);
    }
}

/// The table for `model` (may be empty) and `frags` (canonical;
/// empty: no section), for `id`.
pub fn rd_table(model: &Model, id: ObjectIdentity, frags: &[Frag]) -> RdTable {
    let s = stream(frags);
    let rd = (!frags.is_empty()).then(|| footer_rd(frags, pages_for(s.len())));
    rd_table_raw(model, id, frags, &s, rd)
}

/// As [`rd_table`], with the section's stream bytes and the footer's `rd`
/// fields given (a hostile table's): the section holds `ceil(stream /
/// 4,064)` pages whatever `rd.pages` says, and the tiling follows them.
/// `rd = None` with a non-empty stream writes the pages and a clear flag.
///
/// The builder writes the table with a list that takes as many pages; then the
/// section and the footer's fields are replaced.
pub fn rd_table_raw(
    model: &Model,
    id: ObjectIdentity,
    frags: &[Frag],
    stream: &[u8],
    rd: Option<FooterRd>,
) -> RdTable {
    let n = pages_for(stream.len());
    let filler = |n: u32| {
        // The record of `s` sequences and one start of one byte takes 8 s + 4 to 6 bytes.
        let s = (u64::from(n) - 1) * USED_MAX as u64 / 8 + 1;
        crate::rdel_fmt_util::fr(b"a", None, &(1..=s).rev().collect::<Vec<_>>())
    };
    let list: Vec<Frag> = (n > 0).then(|| filler(n)).into_iter().collect();
    let (mut pages, meta) = build_rd(model, &list, id, "fixture");
    let f = &meta.footer;
    let first = f.index_first - f.note_pages - n;
    assert_eq!(f.rd.map_or(0, |r| r.pages), n, "fixture: the section");
    for (i, p) in section_pages(stream, first, &id).into_iter().enumerate() {
        pages[first as usize + i] = p;
    }
    let mut t = RdTable {
        id,
        model: model.clone(),
        frags: frags.to_vec(),
        pages,
        footer: Footer { rd, ..f.clone() },
        rd: first..first + n,
    };
    t.reencode_footer();
    t
}

/// Builds `model` and `frags` with the crate's builder: `add` of
/// every entry, `range_dels` (when `frags` is non-empty), `finish`.
pub fn build_rd(
    model: &Model,
    frags: &[Frag],
    id: ObjectIdentity,
    ctx: &str,
) -> (Vec<PageBuf>, BuiltTable) {
    let mut b = TableBuilder::new(MemSink::default(), TableOptions::default(), id, None);
    for e in model.entries() {
        b.add(&e.key, e.seq, e.kind, &e.value)
            .unwrap_or_else(|err| panic!("{ctx}: add: {err}"));
    }
    if !frags.is_empty() {
        b.range_dels(std::sync::Arc::new(crate::rdel_util::build(frags)))
            .unwrap_or_else(|err| panic!("{ctx}: range_dels: {err}"));
    }
    let (sink, meta) = b
        .finish()
        .unwrap_or_else(|err| panic!("{ctx}: finish: {err}"));
    assert_eq!(
        sink.pages.len() as u64,
        u64::from(meta.pages),
        "{ctx}: the sink holds meta.pages pages"
    );
    (sink.pages, meta)
}

/// The records' end offsets in the stream of `frags` (for checks that a
/// record crosses a page boundary).
pub fn record_ends(frags: &[Frag]) -> Vec<usize> {
    let mut at = 0;
    frags
        .iter()
        .map(|f| {
            at += record(f).len();
            at
        })
        .collect()
}
