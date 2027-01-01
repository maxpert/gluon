//! The frames of a table read without its index: what a repair reads, and what
//! the check of a table reads once its index is damaged.
//!
//! A frame carries its own checksum, seeded with its table and its place, so
//! any frame that verifies is one of this table and at this place. [`Walk`]
//! goes from frame to frame. Where the next one starts follows from the frame
//! before:
//!
//! - without an end value, or behind one that is not cut: in the same page, or
//!   at the start of the next one;
//! - behind a cut value: where its list of piece lengths ends. The list has a
//!   checksum too, so it is found without the index ([`find_list`]). If it is
//!   damaged, the note has the same lengths ([`NoteScan`]).
//!
//! Where that place holds no frame that verifies, the walk tries every place of
//! every page behind it.
//!
//! Every length is checked before it is used, and no buffer is larger than a
//! frame, a piece or a list may be.

use std::ops::Range;

use gluon_simd::Kernels;

use crate::coding::{get_u16, get_u64, xxh3};
use crate::compress::{TableDict, decoded_room, unpack_block_append};
use crate::error::{Error, Result};
use crate::frame::header::{self, Head};
use crate::frame::key_block::{KeyBlock, Shape};
use crate::frame::value::{
    EndValue, LIST, PieceAt, SUM, check_lens, is_cut, list_len, piece_seed, pieces_of, raw_of,
    read_list,
};
use crate::frame::{KEYS_RAW, PIECE, TAIL_MIN, UNIT};
use crate::fs::ReadableFile;
use crate::key::{MAX_VALUE_LEN, Seq, key_hash};
use crate::page::{MAX_DICTS, PAGE_SIZE, PageBuf};
use crate::table_base::pages::{
    PAGE_TYPE_FILTER, PAGE_TYPE_NOTE, PAGE_TYPE_RANGE_DEL, sealed_type, trailer_names,
};

use super::corrupt;
use super::note::{NoteScan, Record};

const PAGE: u64 = PAGE_SIZE as u64;

/// The most bytes [`Region::bytes`] is asked for at once.
pub(crate) const MOST: usize = 12 * PAGE_SIZE;

/// The most a [`Walk`] holds, besides what its [`Region`] does: the page and
/// keys of a frame, the last key, a piece, the lengths of the pieces, and a page
/// of the note.
pub(crate) const WALK_HELD: usize =
    2 * PAGE_SIZE + 2 * KEYS_RAW + 2 * PIECE + 3 * MAX_VALUE_LEN.div_ceil(PIECE) * size_of::<u16>();

// Any piece, and any list with room to look for it, is read in one go.
const _: () =
    assert!(PIECE + SUM <= MOST && 2 * MAX_VALUE_LEN.div_ceil(PIECE) + SUM + PAGE_SIZE <= MOST);

/// Reads of the pages of a table.
pub(crate) trait Region {
    /// The bytes `at` of the frames, at most [`MOST`]. The caller stays in front
    /// of the end of the frames.
    fn bytes(&mut self, at: Range<u64>) -> Result<&[u8]>;
    /// The file, for the pages of the note.
    fn file(&self) -> &dyn ReadableFile;
}

/// Whether the page at `page_no` of the table `(object_id, seed)` is one behind
/// its frames and dictionaries.
fn behind_frames(b: &PageBuf, no: u32, object_id: u64, seed: u64, k: &Kernels) -> bool {
    use crate::page::index::PAGE_TYPE_INDEX;
    let types = [
        PAGE_TYPE_FILTER,
        PAGE_TYPE_RANGE_DEL,
        PAGE_TYPE_NOTE,
        PAGE_TYPE_INDEX,
    ];
    types.iter().any(|&t| trailer_names(b, object_id, no, t))
        && sealed_type(b, seed, object_id, no, k).is_some()
}

/// Whether a header can start at `at` of page `b`: all it says is within its
/// limits. Only there is a checksum worth its time.
fn plausible(b: &PageBuf, at: usize) -> bool {
    let Some(h) = b.get(at..at + header::LEN) else {
        return false;
    };
    let (stored, raw) = (usize::from(get_u16(h, 8)), usize::from(get_u16(h, 10)));
    let (packed, raw) = (raw & 0x8000 != 0, raw & 0x7FFF);
    let fits = if packed { stored < raw } else { stored == raw };
    fits && stored > 0
        && raw <= KEYS_RAW
        && at + header::LEN + stored <= PAGE_SIZE
        && usize::from(h[12]) <= MAX_DICTS
        && h[14..16] == [0, 0]
}

/// The places of page `no` where a frame can start.
fn places(b: &PageBuf, no: u32) -> impl Iterator<Item = u64> + '_ {
    (0..PAGE_SIZE)
        .step_by(UNIT)
        .filter(|&at| plausible(b, at))
        .map(move |at| u64::from(no) * PAGE + at as u64)
}

/// Where the frames of the table `(object_id, seed)`, and the dictionaries, end
/// without a footer: at the first of its first `pages` pages that verifies as one of
/// another section, else behind the last.
pub(crate) fn frames_end(
    file: &dyn ReadableFile,
    pages: u32,
    object_id: u64,
    seed: u64,
    k: &Kernels,
) -> Result<u32> {
    let mut b = [0u8; PAGE_SIZE];
    for no in 0..pages {
        file.read_exact_at(u64::from(no) * PAGE, &mut b)?;
        if behind_frames(&b, no, object_id, seed, k) {
            return Ok(no);
        }
    }
    Ok(pages)
}

/// The seeds of an end value's checksums.
#[derive(Debug, Clone, Copy)]
struct Whose {
    seed: u64,
    hash: u64,
    seq: Seq,
}

impl Whose {
    fn of(&self, piece: u32) -> u64 {
        piece_seed(self.seed, self.hash, self.seq, piece)
    }
}

/// Finds the list of a cut value of `raw` bytes that starts at place `start` in
/// a page that ends at `page_end`, and replaces what `lens` holds with it.
/// Returns the place behind the list: the end of the frame. `None`: no place in
/// front of `end` holds a list that verifies.
///
/// The list ends on a unit, less than a page behind the last piece. So the sum
/// of its lengths says whether a place can be the one, and only there the
/// checksum is computed. The sum goes from place to place by the 8 lengths that
/// leave it and the 8 that come. Scalar: a repair takes a value from the disk,
/// not from here.
fn find_list(
    region: &mut dyn Region,
    (start, page_end, end): (u64, u64, u64),
    raw: usize,
    whose: Whose,
    lens: &mut Vec<u16>,
) -> Result<Option<u64>> {
    let (n, len) = (pieces_of(raw), list_len(raw) as u64);
    let unit = UNIT as u64;
    let seed = whose.of(LIST);
    let sums = (SUM * n) as u64;
    // A piece without a checksum takes at least a byte of the first page.
    let least_sums = SUM as u64 * (n as u64).saturating_sub(page_end.saturating_sub(start));
    let last = end.min(start + raw as u64 + sums + len + PAGE);
    let mut at = (start + n as u64 + len).next_multiple_of(unit);
    let mut found = Vec::new();
    while at <= last {
        // The lists that end at `at`, a unit behind it, and so on.
        let to = last.min(at - len + MOST as u64 - PAGE);
        let b = region.bytes(at - len..to)?;
        let all = b.as_chunks::<2>().0;
        let mut sum: u64 = all.iter().take(n).map(|l| u64::from(get_u16(l, 0))).sum();
        let mut from = 0;
        loop {
            let list = at - len;
            let behind = start + sum;
            if (behind + least_sums..behind + sums + PAGE).contains(&list) {
                let b = b.get(from..from + len as usize).unwrap_or_default();
                if read_list(b, raw, seed, &mut found).is_ok() {
                    std::mem::swap(lens, &mut found);
                    return Ok(Some(at));
                }
            }
            at += unit;
            if at > to {
                break;
            }
            let (out, new) = (from / 2, from / 2 + n);
            for i in 0..UNIT / 2 {
                let of = |i: usize| all.get(i).map_or(0, |l| u64::from(get_u16(l, 0)));
                sum = sum + of(new + i) - of(out + i);
            }
            from += UNIT;
        }
    }
    Ok(None)
}

/// Where the next frame starts.
#[derive(Debug, Clone, Copy)]
enum Next {
    /// Here, or it is damaged.
    At(u64),
    /// Behind an end value that ends here: on the next unit, or on the next page.
    Behind(u64),
    /// Nobody knows: somewhere from this page on.
    From(u32),
}

/// Whether frames are lost at a place between two others.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Gap {
    No,
    /// The rest of a page behind an end value is 0: no frame started there, or its
    /// first page reads as zeros. Only the number of rows can tell.
    Maybe,
    /// Something there is damaged.
    Yes,
}

/// What [`Walk::next`] came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Step {
    /// A frame. `gap`: between it and the one before.
    Frame { gap: Gap },
    /// The end. `gap`: behind the last frame.
    End { gap: Gap },
}

/// A walk over the frames of a table, from the first on. A frame that verifies
/// is taken if its rows also follow those of the one before.
#[derive(Debug)]
pub(crate) struct Walk {
    seed: u64,
    k: &'static Kernels,
    no_dict: TableDict,
    /// The end of the frames, or of the pages that may hold any.
    end: u64,
    note: NoteScan,
    next: Next,
    /// The place of the frame.
    at: u64,
    page: Box<PageBuf>,
    keys: Vec<u8>,
    shape: Option<Shape>,
    /// The last row before the frame.
    last: Vec<u8>,
    last_seq: Seq,
    any: bool,
    /// The lengths of the pieces of a cut end value; empty: they are lost.
    lens: Vec<u16>,
    /// An unpacked piece that nobody asked for.
    scratch: Vec<u8>,
}

impl Walk {
    /// `pages`: those that may hold frames. `note`: the pages of the note, if it
    /// is known where they lie.
    pub(crate) fn new(
        pages: u32,
        note: Range<u32>,
        object_id: u64,
        seed: u64,
        k: &'static Kernels,
    ) -> Walk {
        Walk {
            seed,
            k,
            no_dict: TableDict::none(),
            end: u64::from(pages) * PAGE,
            note: NoteScan::new(note, object_id, seed),
            next: Next::At(0),
            at: 0,
            page: Box::new([0; PAGE_SIZE]),
            keys: Vec::with_capacity(KEYS_RAW),
            shape: None,
            last: Vec::new(),
            last_seq: 0,
            any: false,
            lens: Vec::new(),
            scratch: Vec::new(),
        }
    }

    /// The place of the frame.
    pub(crate) fn at(&self) -> u64 {
        self.at
    }

    /// Its first page.
    pub(crate) fn page(&self) -> &PageBuf {
        &self.page
    }

    /// Its keys.
    pub(crate) fn keys(&self) -> Result<KeyBlock<'_>> {
        let shape = self.shape.ok_or_else(|| corrupt("no frame was read"))?;
        shape.over(&self.keys)
    }

    fn page_no(&self) -> u32 {
        // Below `end`, which came from a number of pages.
        (self.at / PAGE) as u32
    }

    /// Goes to the next frame. Errors: those of a read, and a frame that a newer
    /// build wrote.
    pub(crate) fn next(&mut self, region: &mut dyn Region) -> Result<Step> {
        if let Some(shape) = self.shape.take() {
            let kb = shape.over(&self.keys)?;
            let last = kb.rows() - 1;
            self.last.clear();
            kb.key_append(last, &mut self.last);
            self.last_seq = kb.row(last).seq;
            self.any = true;
        }
        let mut gap = Gap::No;
        let end = self.end;
        loop {
            match self.next {
                Next::At(at) if at >= end => return Ok(Step::End { gap }),
                Next::At(at) => {
                    if self.open(region, at)? {
                        break;
                    }
                    gap = Gap::Yes;
                    self.next = Next::From((at / PAGE) as u32 + 1);
                }
                Next::Behind(e) => {
                    let at = e.next_multiple_of(UNIT as u64);
                    let page = at / PAGE * PAGE;
                    if at == page || at >= end {
                        self.next = Next::At(at);
                        continue;
                    }
                    if self.open(region, at)? {
                        break;
                    }
                    // The rest of a page without a frame is 0. A page that is all
                    // 0 did not read. No frame starts in a rest below `TAIL_MIN`.
                    let b = region.bytes(page..page + PAGE)?;
                    let zero = |b: &[u8]| b.iter().all(|&x| x == 0);
                    let rest = &b[(at - page) as usize..];
                    if !zero(rest) || zero(b) {
                        gap = Gap::Yes;
                    } else if rest.len() >= TAIL_MIN {
                        gap = gap.max(Gap::Maybe);
                    }
                    self.next = Next::At(page + PAGE);
                }
                Next::From(no) => {
                    let from = u64::from(no) * PAGE;
                    if from >= end {
                        return Ok(Step::End { gap: Gap::Yes });
                    }
                    gap = Gap::Yes;
                    let mut b = [0; PAGE_SIZE];
                    b.copy_from_slice(region.bytes(from..from + PAGE)?);
                    let mut found = false;
                    for at in places(&b, no) {
                        if self.take(&b, at)? {
                            found = true;
                            break;
                        }
                    }
                    if found {
                        break;
                    }
                    self.next = Next::From(no + 1);
                }
            }
        }
        self.find_end(region)?;
        Ok(Step::Frame { gap })
    }

    fn open(&mut self, region: &mut dyn Region, at: u64) -> Result<bool> {
        let from = at / PAGE * PAGE;
        let mut b = [0; PAGE_SIZE];
        b.copy_from_slice(region.bytes(from..from + PAGE)?);
        self.take(&b, at)
    }

    /// Takes the frame at `at`, whose first page is `b`, if every rule holds.
    fn take(&mut self, b: &PageBuf, at: u64) -> Result<bool> {
        let r = header::open(b, at, self.seed, &self.no_dict, self.k, &mut self.keys);
        let shape = r.and_then(|h: Head| Ok(KeyBlock::parse(&self.keys, &h)?.shape()));
        let shape = match shape {
            Ok(s) => s,
            Err(Error::Corruption(_)) => return Ok(false),
            Err(e) => return Err(e),
        };
        if self.any {
            let kb = shape.over(&self.keys)?;
            let order = kb.cmp_key(0, &self.last);
            if order.is_lt() || (order.is_eq() && kb.row(0).seq >= self.last_seq) {
                return Ok(false);
            }
        }
        self.shape = Some(shape);
        self.at = at;
        *self.page = *b;
        Ok(true)
    }

    /// Whose the end value of the frame is, and what the frame says about it.
    fn end_row(&self) -> Result<Option<(Whose, Record)>> {
        let kb = self.keys()?;
        let Some(v) = kb.end_value(&[]) else {
            return Ok(None);
        };
        let last = kb.rows() - 1;
        let mut key = Vec::new();
        kb.key_append(last, &mut key);
        let whose = Whose {
            seed: self.seed,
            hash: key_hash(&key),
            seq: kb.row(last).seq,
        };
        Ok(Some((whose, Record::of(&v))))
    }

    /// Finds the pieces of the frame's end value, and so the next frame.
    fn find_end(&mut self, region: &mut dyn Region) -> Result<()> {
        self.lens.clear();
        let page = self.page_no();
        let start = u64::from(page) * PAGE;
        let Some((whose, v)) = self.end_row()? else {
            self.next = Next::At(start + PAGE);
            return Ok(());
        };
        let raw = v.raw as usize;
        if !is_cut(raw) {
            let end = self.end_value()?.map(|v| v.end(page));
            self.next = Next::Behind(end.unwrap_or(start + PAGE));
            return Ok(());
        }
        let places = (start + u64::from(v.at), start + PAGE, self.end);
        if let Some(end) = find_list(region, places, raw, whose, &mut self.lens)? {
            self.next = Next::At(end);
            return Ok(());
        }
        // The note, which has the lengths again.
        let mut lens = std::mem::take(&mut self.lens);
        let before = self.note.place();
        while self.note.next_like(region.file(), &v, &mut lens, self.k)? {
            let v = v.with(&lens);
            let end = v.end(page);
            // A piece with a checksum of its own names the row.
            let far = v.pieces(page).find(|p| p.sum && p.end() <= self.end);
            if check_lens(raw, &lens).is_ok()
                && let Some(p) = far
                && piece_of(region, &p, whose)?.is_some()
            {
                self.next = Next::Behind(end);
                self.lens = lens;
                return Ok(());
            }
        }
        self.note.go_back(before);
        self.next = Next::From(page + 1);
        Ok(())
    }

    /// The end value of the frame, if where it lies is known.
    fn end_value(&self) -> Result<Option<EndValue<'_>>> {
        let Some(v) = self.keys()?.end_value(&[]).map(|v| Record::of(&v)) else {
            return Ok(None);
        };
        let lens = match &self.shape {
            Some(s) if !is_cut(v.raw as usize) => s.end_len(),
            _ => &self.lens[..],
        };
        Ok((!lens.is_empty()).then(|| v.with(lens)))
    }

    /// Whether it is known where the pieces of the end value lie.
    pub(crate) fn end_known(&self) -> Result<bool> {
        Ok(self.end_value()?.is_some())
    }

    /// Whether a piece of the end value is packed with the frame's dictionary, or
    /// without one.
    pub(crate) fn end_packed(&self) -> Result<bool> {
        let raw = |v: &EndValue<'_>, no| raw_of(v.raw as usize, no);
        Ok(self.end_value()?.is_some_and(|v| {
            let mut lens = v.lens.iter().enumerate();
            lens.any(|(no, &l)| usize::from(l) < raw(&v, no))
        }))
    }

    /// Checks and unpacks every piece of the end value, one after the other, and
    /// appends them to `out` if there is one. `dict`: its dictionary, `None` if it
    /// is lost. `false`, with `out` as it was: a piece is damaged or lost.
    pub(crate) fn read_end(
        &mut self,
        region: &mut dyn Region,
        dict: Option<&TableDict>,
        mut out: Option<&mut Vec<u8>>,
    ) -> Result<bool> {
        let Some((whose, _)) = self.end_row()? else {
            return Ok(false);
        };
        let mut scratch = std::mem::take(&mut self.scratch);
        let base = out.as_ref().map_or(0, |o| o.len());
        let mut ok = false;
        if let Some(v) = self.end_value()? {
            ok = true;
            let (page, raw) = (self.page_no(), v.raw as usize);
            for p in v.pieces(page) {
                let stored = if !p.sum {
                    let from = (p.at - u64::from(page) * PAGE) as usize;
                    self.page.get(from..from + usize::from(p.stored))
                } else if p.end() <= self.end {
                    piece_of(region, &p, whose)?
                } else {
                    None
                };
                let Some(stored) = stored else {
                    ok = false;
                    break;
                };
                let to = match &mut out {
                    Some(out) => {
                        if p.no == 0 {
                            out.reserve_exact(decoded_room(raw));
                        }
                        &mut **out
                    }
                    None => {
                        scratch.clear();
                        &mut scratch
                    }
                };
                let len = raw_of(raw, p.no as usize);
                if !unpack(stored, len, dict, to) {
                    ok = false;
                    break;
                }
            }
        }
        if let (false, Some(out)) = (ok, out) {
            out.truncate(base);
        }
        self.scratch = scratch;
        Ok(ok)
    }

    /// Replaces what `out` holds with the unpacked bytes of the value block of row
    /// `i`. `false`: it does not unpack.
    pub(crate) fn block(
        &self,
        i: usize,
        dict: Option<&TableDict>,
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        out.clear();
        let b = self.keys()?.block_of(i);
        let stored = self.page.get(b.at..b.at + b.stored);
        Ok(stored.is_some_and(|s| unpack(s, b.raw, dict, out)))
    }
}

/// The stored bytes of piece `p`, which has a checksum, if that is right.
fn piece_of<'r>(region: &'r mut dyn Region, p: &PieceAt, whose: Whose) -> Result<Option<&'r [u8]>> {
    let (sum, stored) = region.bytes(p.start()..p.end())?.split_at(SUM);
    Ok((xxh3(stored, whose.of(p.no)) == get_u64(sum, 0)).then_some(stored))
}

/// Appends the `raw` bytes of a block or piece. `dict` is not needed for one that
/// is not packed.
pub(super) fn unpack(
    stored: &[u8],
    raw: usize,
    dict: Option<&TableDict>,
    out: &mut Vec<u8>,
) -> bool {
    if stored.len() == raw {
        out.extend_from_slice(stored);
        return true;
    }
    dict.is_some_and(|d| unpack_block_append(stored, raw, d, out).is_ok())
}
