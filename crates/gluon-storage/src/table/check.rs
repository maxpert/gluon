//! `Db::verify` of a frame table: every byte of the file against the format, and
//! the parts of the file against each other. The part of [`verify_table`] that
//! does not know frames calls it once the last page verified.
//!
//! - **Footer:** [`Footer::parse`].
//! - **Dictionaries, filter:** their bytes and checksums.
//! - **Range tombstones, note, index:** each page's checksum, then what a reader
//!   of the table checks: [`decode_section`], [`Note::load`], [`Index::load`].
//! - **Frames,** each through the index: the checksum of its first page, the rules
//!   of its header and key block, its rows against its entry of the index, its end
//!   value against the note, its order against the frame before. Every value block
//!   and every piece is unpacked. Every byte up to the next frame is accounted for:
//!   what no frame names must be 0, and less than a page.
//! - **Sums:** the rows of the frames against the footer.
//!
//! If the index is damaged, the frames are found without it ([`Walk`]).
//!
//! [`verify_table`]: crate::table_base::verify::verify_table

use std::ops::Range;
use std::sync::Arc;

use gluon_simd::Kernels;

use crate::coding::{get_u64, xxh3};
use crate::compress::{MAX_RAW_LEN, TableDict, decoded_room};
use crate::error::{Error, Result};
use crate::frame::header;
use crate::frame::key_block::KeyBlock;
use crate::frame::value::{EndValue, LIST, SUM, is_cut, list_len, piece_seed, raw_of, read_list};
use crate::frame::{KEYS_RAW, PIECE};
use crate::fs::ReadableFile;
use crate::key::{Seq, key_hash};
use crate::page::{ObjectIdentity, PAGE_SIZE, PageBuf};
use crate::range_del::FragList;
use crate::table_base::pages::sealed_ok;
use crate::table_base::range_dels::decode_section;
use crate::table_base::verify::{
    CodecCheck, Stop, TableFacts, VerifyReader, VerifySink, io_stop, newer_page_stop, page_off,
    verify_filter,
};
use crate::verify::ProblemKind as P;

use super::Footer;
use super::index::{FrameAt, Index};
use super::note::Note;
use super::read_pages;
use super::salvage::{Gap, Region, Step, WALK_HELD, Walk, unpack};

const PAGE: u64 = PAGE_SIZE as u64;

/// What the check of one frame holds beside the pages it read: its page and keys,
/// an unpacked block or piece, and the lengths of the pieces.
const HELD: u64 = (PAGE_SIZE + KEYS_RAW + 2 * PIECE) as u64 + WALK_HELD as u64;

/// The pages of the frames, through the buffer of the verify.
struct Frames<'r, 'f> {
    rd: &'r mut VerifyReader<'f>,
    file: &'r dyn ReadableFile,
    /// The page behind the frames.
    end: u32,
}

impl Region for Frames<'_, '_> {
    fn bytes(&mut self, at: Range<u64>) -> Result<&[u8]> {
        let lost = || super::corrupt("bytes behind the frames");
        let first = u32::try_from(at.start / PAGE).map_err(|_| lost())?;
        let behind = u32::try_from(at.end.div_ceil(PAGE)).map_err(|_| lost())?;
        let need = behind.checked_sub(first).filter(|_| behind <= self.end);
        let need = need.ok_or_else(lost)?;
        self.rd.ensure(first, need, self.end)?;
        let pages = self.rd.pages(first, need as usize).ok_or_else(lost)?;
        let from = (at.start % PAGE) as usize;
        let len = (at.end - at.start) as usize;
        pages.as_flattened().get(from..from + len).ok_or_else(lost)
    }

    fn file(&self) -> &dyn ReadableFile {
        self.file
    }
}

/// What the rows of the frames sum to.
#[derive(Debug, Default)]
struct Sums {
    entries: u64,
    distinct: u64,
    tombstones: u64,
    /// The smallest and the largest sequence number, and whether a row lost its
    /// own to a compaction.
    seqs: Option<(Seq, Seq)>,
    zeroed: bool,
    key_bytes: u64,
    value_bytes: u64,
    end_values: u64,
    end_raw: u64,
    packed_raw: u64,
}

/// The check of the frames.
struct Check<'c> {
    f: &'c Footer,
    seed: u64,
    k: &'static Kernels,
    /// Slot `s` at `s`; `None`: damaged, and reported.
    dicts: &'c [Option<TableDict>],
    sums: Sums,
    /// The last row of the frame before, if that verified.
    prev: Option<(Vec<u8>, Seq)>,
    page: Box<PageBuf>,
    out: Vec<u8>,
    key: Vec<u8>,
    lens: Vec<u16>,
    /// Every frame verified.
    ok: bool,
}

/// Checks the table of `pages` pages whose last page `last` carries the magic of
/// a frame table and a right checksum.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_table(
    file: &Arc<dyn ReadableFile>,
    last: &PageBuf,
    pages: u32,
    id: &ObjectIdentity,
    k: &'static Kernels,
    rd: &mut VerifyReader<'_>,
    sink: &mut dyn VerifySink,
    facts: &mut TableFacts,
) -> std::result::Result<(), Stop> {
    let footer_no = pages.saturating_sub(1);
    let f = match Footer::parse(last, pages, id, k) {
        Ok(f) => f,
        Err(e @ Error::UnsupportedVersion { .. }) => {
            return Err(newer_page_stop(sink, e, id.object_id, footer_no));
        }
        Err(e) => {
            sink.problem(P::Structure, page_off(footer_no), e.to_string());
            return Err(Stop);
        }
    };
    let (f, seed) = (&f, f.seed());
    facts.footer = Some(f.clone());
    let codec = CodecCheck::load(f, rd, k, sink)?;
    let (dicts, dict_bytes) = match codec {
        Some(c) => (c.dicts, c.dict_bytes),
        // Key blocks may be packed in any table.
        None => (vec![Some(TableDict::none())], 0),
    };
    if f.entries > 0 {
        verify_filter(f, seed, k, rd, sink)?;
    }

    let mut held = 0;
    if let Some(section) = &f.rd {
        let first = f.index_first - f.note_pages - section.pages;
        let list = FragList::column_bytes(
            section.fragments.into(),
            section.seqs.into(),
            section.key_bytes,
        );
        sink.charge_meta(u64::from(section.pages) * PAGE + list);
        let what = "range tombstone page";
        if let Some(b) = sealed_pages(file, first, section.pages, seed, what, k, rd, sink)? {
            match decode_section(f, section, &b, first, seed, k) {
                Ok(l) => {
                    held = l.memory_bytes();
                    facts.frags = Some(Arc::new(l));
                }
                Err(e) => sink.problem(P::Structure, page_off(first), e.to_string()),
            }
        }
        sink.charge_meta(held);
    }
    if f.entries == 0 {
        return Ok(());
    }

    // The index keeps its pages; the note is unpacked from its own.
    let (first, n) = (f.index_first, f.index_pages);
    let index_bytes = Index::bytes_of(f);
    sink.charge_meta(held + index_bytes);
    let index = match sealed_pages(file, first, n, seed, "index page", k, rd, sink)? {
        Some(b) => match Index::load(f, b, seed, k) {
            Ok(i) => Some(i),
            Err(e @ Error::UnsupportedVersion { .. }) => {
                return Err(newer_page_stop(sink, e, id.object_id, first));
            }
            Err(e) => {
                sink.problem(P::Structure, page_off(first), e.to_string());
                None
            }
        },
        None => None,
    };
    held += index.as_ref().map_or(0, |i| i.memory_bytes() as u64);
    let mut note = Some(Note::default());
    if f.note_pages > 0 {
        let first = f.index_first - f.note_pages;
        sink.charge_meta(held + u64::from(f.note_pages) * PAGE + Note::bytes_of(f));
        note = None;
        let b = sealed_pages(file, first, f.note_pages, seed, "note page", k, rd, sink)?;
        // Without the index only its checksums are checked.
        if let (Some(b), Some(index)) = (b, &index) {
            match Note::load(f, &b, index, k) {
                Ok(n) => note = Some(n),
                Err(e) => sink.problem(P::Structure, page_off(first), e.to_string()),
            }
        }
        held += note.as_ref().map_or(0, |n| n.memory_bytes() as u64);
    }
    sink.charge_meta(held);
    sink.charge_codec(dict_bytes + HELD);

    let mut c = Check {
        f,
        seed,
        k,
        dicts: &dicts,
        sums: Sums::default(),
        prev: None,
        page: Box::new([0; PAGE_SIZE]),
        out: Vec::with_capacity(decoded_room(PIECE)),
        key: Vec::new(),
        lens: Vec::new(),
        ok: true,
    };
    let mut region = Frames {
        rd,
        file: &**file,
        end: f.frame_pages,
    };
    let checked = match &index {
        Some(index) => c.by_index(index, note.as_ref(), &mut region, sink, facts),
        None => c.by_walk(&mut region, sink, facts),
    };
    match checked {
        Ok(()) => {}
        Err((at, e @ Error::UnsupportedVersion { .. })) => {
            let no = u32::try_from(at / PAGE).unwrap_or(0);
            return Err(newer_page_stop(sink, e, id.object_id, no));
        }
        Err((at, e)) => return Err(io_stop(sink, &e, Some(at))),
    }
    if c.ok && index.is_some() {
        c.compare(footer_no, sink);
    }
    Ok(())
}

/// Pages `first..first + n`, read whole; `None` if one fails its checksum, which
/// is reported for each.
#[allow(clippy::too_many_arguments)]
fn sealed_pages(
    file: &Arc<dyn ReadableFile>,
    first: u32,
    n: u32,
    seed: u64,
    what: &str,
    k: &Kernels,
    rd: &mut VerifyReader<'_>,
    sink: &mut dyn VerifySink,
) -> std::result::Result<Option<Vec<PageBuf>>, Stop> {
    let b = read_pages(&**file, first, n).map_err(|e| io_stop(sink, &e, page_off(first)))?;
    rd.saw(first, n);
    let mut ok = true;
    for (no, b) in (first..).zip(&b) {
        if !sealed_ok(b, seed, k) {
            ok = false;
            let why = format!("{what} at {no}: checksum mismatch");
            sink.problem(P::Checksum, page_off(no), why);
        }
    }
    Ok(ok.then_some(b))
}

/// An error that ends the check, and the place it is about.
type At<T> = std::result::Result<T, (u64, Error)>;

impl Check<'_> {
    fn bad(&mut self, sink: &mut dyn VerifySink, kind: P, at: u64, why: impl std::fmt::Display) {
        self.ok = false;
        sink.problem(kind, Some(at), format!("the frame at byte {at}: {why}"));
    }

    /// Every frame the index names.
    fn by_index(
        &mut self,
        index: &Index,
        note: Option<&Note>,
        region: &mut Frames<'_, '_>,
        sink: &mut dyn VerifySink,
        facts: &mut TableFacts,
    ) -> At<()> {
        let mut keys = Vec::with_capacity(KEYS_RAW);
        for no in 0..self.f.frames {
            let Some(at) = index.nth(no as usize, self.k) else {
                return Err((0, super::corrupt("index: a frame out of place")));
            };
            let from = u64::from(at.page()) * PAGE;
            let b = region.bytes(from..from + PAGE).map_err(|e| (from, e))?;
            self.page.copy_from_slice(b);
            if !self.frame(&at, note, &mut keys, region, sink, facts)? {
                // Its rows are not known.
                self.prev = None;
                self.ok = false;
            }
        }
        Ok(())
    }

    /// The frame at `at`, whose first page is in `self.page`. `false`: its rows
    /// did not verify.
    fn frame(
        &mut self,
        at: &FrameAt<'_>,
        note: Option<&Note>,
        keys: &mut Vec<u8>,
        region: &mut Frames<'_, '_>,
        sink: &mut dyn VerifySink,
        facts: &mut TableFacts,
    ) -> At<bool> {
        let place = at.at;
        if !header::sum_ok(&self.page, place, self.seed, self.k) {
            self.bad(sink, P::Checksum, place, "checksum mismatch");
            return Ok(false);
        }
        let none = TableDict::none();
        let head = match header::open(&self.page, place, self.seed, &none, self.k, keys) {
            Ok(h) => h,
            Err(e @ Error::UnsupportedVersion { .. }) => return Err((place, e)),
            Err(e) => {
                self.bad(sink, P::Structure, place, e);
                return Ok(false);
            }
        };
        let kb = match KeyBlock::parse(keys, &head) {
            Ok(kb) => kb,
            Err(e) => {
                self.bad(sink, P::Structure, place, e);
                return Ok(false);
            }
        };
        let last = kb.rows() - 1;
        self.key.clear();
        kb.key_append(last, &mut self.key);
        if kb.rows() != usize::from(at.rows)
            || kb.blocks() != usize::from(at.blocks)
            || kb.row(last).seq != at.last_seq()
            || at.cmp_last(&self.key).is_ne()
        {
            self.bad(sink, P::Structure, place, "the index says something else");
        }
        if at.no == 0 && kb.cmp_key(0, &self.f.smallest).is_ne() {
            let why = "its first key is not the footer's smallest";
            self.bad(sink, P::Structure, place, why);
        }
        self.rows(&kb, place, sink, facts);

        // The end value, and the bytes up to the next frame.
        let mut used = u64::from(at.page()) * PAGE + PAGE;
        let limit = at.end.unwrap_or(u64::from(at.next_page) * PAGE);
        let mut list = 0;
        let noted = note.and_then(|n| n.find(at.no));
        if kb.end_value(&[]).is_none() {
            if noted.is_some() {
                let why = "the note has an end value that the frame does not have";
                self.bad(sink, P::Structure, place, why);
            }
        } else {
            let raw = kb.raw(last) as usize;
            let seed = |no| piece_seed(self.seed, key_hash(&self.key), kb.row(last).seq, no);
            let mut lens = std::mem::take(&mut self.lens);
            lens.clear();
            let mut why = None;
            if is_cut(raw) {
                list = list_len(raw) as u64;
                match limit.checked_sub(list).filter(|&l| l >= place) {
                    Some(from) => {
                        let b = region.bytes(from..limit).map_err(|e| (from, e))?;
                        why = read_list(b, raw, seed(LIST), &mut lens).err();
                    }
                    None => why = Some(super::corrupt("no room for the lengths of its pieces")),
                }
            }
            if let Some(e) = why {
                self.bad(sink, P::Checksum, place, e);
                // The note has the same lengths.
                lens.extend(noted.iter().flat_map(|v| v.lens));
            }
            let own = kb.end_value(&lens);
            if note.is_some() && own != noted {
                let why = "the note says something else about its end value";
                self.bad(sink, P::Structure, place, why);
            }
            let known = own.filter(|v| !v.lens.is_empty());
            if let Some(v) = known {
                used = v.end(at.page()) - list;
                if used + list > limit {
                    self.bad(sink, P::Structure, place, "its end value passes its end");
                } else {
                    let row = (key_hash(&self.key), kb.row(last).seq);
                    self.pieces(&v, at, row, region, sink, facts)?;
                }
            }
            let is_known = known.is_some();
            self.lens = lens;
            if !is_known {
                self.ok = false;
                self.prev = Some((self.key.clone(), kb.row(last).seq));
                return Ok(true);
            }
        }
        let limit = limit.saturating_sub(list);
        if used < limit {
            if limit - used >= PAGE {
                let why = format!("no frame names the pages from byte {used} to {limit}");
                self.bad(sink, P::Structure, place, why);
            } else {
                let b = region.bytes(used..limit).map_err(|e| (used, e))?;
                if b.iter().any(|&x| x != 0) {
                    let why = format!("a byte between {used} and {limit} is not 0");
                    self.bad(sink, P::Structure, place, why);
                }
            }
        }
        self.prev = Some((self.key.clone(), kb.row(last).seq));
        Ok(true)
    }

    /// The rows of a frame and its value blocks, without the end value.
    fn rows(
        &mut self,
        kb: &KeyBlock<'_>,
        place: u64,
        sink: &mut dyn VerifySink,
        facts: &mut TableFacts,
    ) {
        let min_value = sink.min_value_bytes();
        let codec = self.f.codec.codec_mask != 0;
        let mut same = false;
        if let Some((key, seq)) = &self.prev {
            let order = kb.cmp_key(0, key);
            same = order.is_eq();
            if order.is_lt() || (same && kb.row(0).seq >= *seq) {
                let why = "its rows do not follow those of the frame before";
                self.bad(sink, P::Order, place, why);
            }
        }
        let s = &mut self.sums;
        for i in 0..kb.rows() {
            let row = kb.row(i);
            s.entries += 1;
            s.distinct += u64::from(!(if i == 0 { same } else { row.same_key }));
            s.tombstones += u64::from(row.delete);
            let (lo, hi) = s.seqs.unwrap_or((row.seq, row.seq));
            s.seqs = Some((lo.min(row.seq), hi.max(row.seq)));
            s.zeroed |= row.seq == 0;
            s.key_bytes += kb.key_len(i) as u64;
            s.value_bytes += u64::from(row.raw);
            if row.end_value {
                s.end_values += 1;
                s.end_raw += u64::from(row.raw);
                facts.entry_counts.end_values += 1;
            } else if !row.delete {
                facts.entry_counts.block_values += 1;
            }
        }
        let slot = usize::from(kb.dict());
        let dict = match self.dicts.get(slot) {
            Some(d) => d.as_ref(),
            None => {
                self.bad(
                    sink,
                    P::Structure,
                    place,
                    "a dictionary the table does not have",
                );
                None
            }
        };
        let mut i = 0;
        while i < kb.rows() && !kb.row(i).end_value {
            let b = kb.block_of(i);
            i = b.rows.end.max(i + 1);
            if b.stored == 0 {
                continue;
            }
            let packed = b.stored < b.raw;
            let rows = b.rows.clone().filter(|&r| {
                let row = kb.row(r);
                !row.end_value && !row.delete && row.raw > 0
            });
            if packed {
                self.sums.packed_raw += b.raw as u64;
                facts.packed_values += rows.count() as u64;
                facts.entry_counts.packed_stored_bytes += b.stored as u64;
                if dict.is_none() {
                    // The damage of the dictionary was reported.
                    continue;
                }
            } else if codec {
                let most = min_value + 1..=MAX_RAW_LEN;
                let n = rows.filter(|&r| most.contains(&(kb.raw(r) as usize)));
                facts.entry_counts.raw_fallback_values += n.count() as u64;
            }
            self.out.clear();
            let stored = self.page.get(b.at..b.at + b.stored);
            if !stored.is_some_and(|s| unpack(s, b.raw, dict, &mut self.out)) {
                let why = format!("its value block {} does not unpack", b.no);
                self.bad(sink, P::Structure, place, why);
            }
        }
    }

    /// The pieces of the end value `v` of the frame at `at`.
    fn pieces(
        &mut self,
        v: &EndValue<'_>,
        at: &FrameAt<'_>,
        (hash, seq): (u64, Seq),
        region: &mut Frames<'_, '_>,
        sink: &mut dyn VerifySink,
        facts: &mut TableFacts,
    ) -> At<()> {
        let dict = self.dicts.get(usize::from(v.dict)).and_then(|d| d.as_ref());
        let mut any = false;
        for p in v.pieces(at.page()) {
            let len = raw_of(v.raw as usize, p.no as usize);
            let packed = usize::from(p.stored) < len;
            if packed {
                any = true;
                self.sums.packed_raw += len as u64;
                facts.entry_counts.packed_stored_bytes += u64::from(p.stored);
            }
            let stored = if p.sum {
                let b = region.bytes(p.start()..p.end());
                let (sum, stored) = b.map_err(|e| (p.start(), e))?.split_at(SUM);
                if xxh3(stored, piece_seed(self.seed, hash, seq, p.no)) != get_u64(sum, 0) {
                    self.ok = false;
                    let why = format!(
                        "the frame at byte {}: piece {} of its end value: checksum mismatch",
                        at.at, p.no
                    );
                    sink.problem(P::Checksum, Some(p.start()), why);
                    continue;
                }
                Some(stored)
            } else {
                let from = (p.at % PAGE) as usize;
                self.page.get(from..from + usize::from(p.stored))
            };
            if packed && dict.is_none() {
                continue;
            }
            self.out.clear();
            if !stored.is_some_and(|s| unpack(s, len, dict, &mut self.out)) {
                let why = format!("piece {} of its end value does not unpack", p.no);
                self.bad(sink, P::Structure, at.at, why);
            }
        }
        facts.packed_values += u64::from(any);
        Ok(())
    }

    /// Every frame that is found without the index.
    fn by_walk(
        &mut self,
        region: &mut Frames<'_, '_>,
        sink: &mut dyn VerifySink,
        facts: &mut TableFacts,
    ) -> At<()> {
        let f = self.f;
        let note = f.index_first - f.note_pages..f.index_first;
        let id = f.object_id;
        let mut walk = Walk::new(f.frame_pages, note, id, self.seed, self.k);
        loop {
            let before = walk.at();
            let step = walk.next(region).map_err(|e| (before, e))?;
            let (Step::Frame { gap } | Step::End { gap }) = step;
            // A `Maybe` is no damage: if it was one, the rows are fewer than the
            // footer says.
            if gap == Gap::Yes {
                let why = "what follows it up to the next frame that verifies is damaged";
                self.bad(sink, P::Checksum, before, why);
                self.prev = None;
            }
            if matches!(step, Step::End { .. }) {
                return Ok(());
            }
            let place = walk.at();
            *self.page = *walk.page();
            let kb = walk.keys().map_err(|e| (place, e))?;
            self.rows(&kb, place, sink, facts);
            let last = kb.rows() - 1;
            let mut key = Vec::new();
            kb.key_append(last, &mut key);
            self.prev = Some((key, kb.row(last).seq));
            if !kb.row(last).end_value {
                continue;
            }
            let dict = self.dicts.get(usize::from(kb.dict()));
            let dict = dict.and_then(|d| d.as_ref());
            let packed = walk.end_packed().map_err(|e| (place, e))?;
            if packed && dict.is_none() {
                continue;
            }
            let ok = walk.read_end(region, dict, None);
            if !ok.map_err(|e| (place, e))? {
                self.bad(sink, P::Checksum, place, "its end value is damaged");
            }
        }
    }

    /// The sums of the rows against the footer.
    fn compare(&self, footer_no: u32, sink: &mut dyn VerifySink) {
        let (s, f) = (&self.sums, self.f);
        let (min, max) = s.seqs.unwrap_or_default();
        // A row at 0 was written at a number that only the footer still counts.
        let max_ok = if s.zeroed {
            max <= f.max_seq
        } else {
            max == f.max_seq
        };
        let all = [
            ("rows", s.entries, f.entries),
            ("keys", s.distinct, f.distinct_keys),
            ("tombstones", s.tombstones, f.tombstones),
            ("smallest sequence number", min, f.min_seq),
            ("bytes of keys", s.key_bytes, f.raw_key_bytes),
            ("bytes of values", s.value_bytes, f.raw_value_bytes),
            ("end values", s.end_values, f.end_values),
            ("bytes of end values", s.end_raw, f.end_raw_bytes),
            ("packed bytes", s.packed_raw, f.codec.packed_raw_bytes),
        ];
        for (what, found, said) in all {
            if found != said {
                let why = format!("footer: {what}: it says {said}, the frames have {found}");
                sink.problem(P::Structure, page_off(footer_no), why);
            }
        }
        if !max_ok {
            let why = format!(
                "footer: largest sequence number: it says {}, the frames have {max}",
                f.max_seq
            );
            sink.problem(P::Structure, page_off(footer_no), why);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;
    use crate::key::Kind;
    use crate::table::{TableBuilder, TableOptions};
    use crate::table_base::pages::{PAGE_TYPE_FOOTER, put64, seal};
    use crate::table_base::sink::MemSink;
    use crate::table_base::verify::verify_table;

    const ID: ObjectIdentity = ObjectIdentity {
        store_uuid: *b"frame-checktests",
        origin_shard: 0,
        object_id: 6,
        nonce: 2,
    };

    #[derive(Debug)]
    struct Pages(Vec<PageBuf>);

    impl ReadableFile for Pages {
        fn read_exact_at(&self, at: u64, buf: &mut [u8]) -> io::Result<()> {
            let b = self
                .0
                .as_flattened()
                .get(at as usize..at as usize + buf.len());
            buf.copy_from_slice(b.ok_or(io::ErrorKind::UnexpectedEof)?);
            Ok(())
        }
        fn len(&self) -> u64 {
            self.0.len() as u64 * PAGE
        }
    }

    #[derive(Default)]
    struct Found(Vec<(P, String)>);

    impl VerifySink for Found {
        fn problem(&mut self, kind: P, _: Option<u64>, detail: String) {
            self.0.push((kind, detail));
        }
        fn read(&mut self, _: u64) {}
        fn charge_meta(&mut self, _: u64) {}
        fn dictionary(&mut self, _: Option<u64>, why: String, _: crate::verify::DictionaryFault) {
            self.0.push((P::Checksum, why));
        }
        fn charge_codec(&mut self, _: u64) {}
        fn min_value_bytes(&self) -> usize {
            128
        }
    }

    /// A table of 1,000 rows of 100 bytes with keys from `from` on, not packed.
    fn table(from: u32) -> Vec<PageBuf> {
        let options = TableOptions {
            codec: crate::compress::Codec::None,
            ..TableOptions::default()
        };
        let mut b = TableBuilder::new(MemSink::default(), options, ID, None);
        for i in from..from + 1_000 {
            let key = format!("key{i:06}");
            b.add(key.as_bytes(), 9, Kind::Value, &[i as u8; 100])
                .unwrap();
        }
        b.finish().unwrap().0.pages
    }

    fn check(pages: Vec<PageBuf>) -> Vec<(P, String)> {
        let n = pages.len() as u32;
        let file: Arc<dyn ReadableFile> = Arc::new(Pages(pages));
        let mut sink = Found::default();
        let k = gluon_simd::kernels();
        verify_table(&file, n, &ID, k, &mut None, &mut sink);
        sink.0
    }

    /// Damage under right checksums: only the parts of the file against each other
    /// show it.
    #[test]
    fn parts_that_do_not_fit_each_other() {
        let good = table(2_000);
        assert_eq!(check(good.clone()), []);

        // The second frame is another table's, whose rows are smaller.
        let mut b = good.clone();
        b[1] = table(0)[1];
        let found = check(b);
        let has = |kind, text: &str| found.iter().any(|p| p.0 == kind && p.1.contains(text));
        assert!(has(P::Order, "do not follow"), "{found:?}");
        assert!(
            has(P::Structure, "the index says something else"),
            "{found:?}"
        );

        // Each sum of the footer.
        let last = good.len() - 1;
        for (at, text) in [
            (crate::table_base::footer::F_RAW_KEY, "bytes of keys"),
            (crate::table_base::footer::F_RAW_VALUE, "bytes of values"),
            (
                crate::table_base::footer::F_MAX_SEQ,
                "largest sequence number",
            ),
            (crate::table_base::footer::F_TOMBSTONES, "tombstones"),
        ] {
            let mut b = good.clone();
            let n = get_u64(&b[last], at) + 1;
            put64(&mut b[last], at, n);
            let k = gluon_simd::kernels();
            seal(
                &mut b[last],
                ID.object_id,
                last as u32,
                PAGE_TYPE_FOOTER,
                ID.seed(),
                k,
            );
            let found = check(b);
            assert!(found.len() == 1 && found[0].1.contains(text), "{found:?}");
        }
    }
}
