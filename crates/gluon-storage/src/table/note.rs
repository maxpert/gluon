//! The note of a table: where the end value of a frame lies and how long its
//! pieces are, so that a reader finds one, or a part of it, without its frame.
//!
//! In the file it is one stream of records over pages of type 10, one record for
//! each frame that has an end value, in the order of the frames:
//!
//! ```text
//! varint     number of the frame less that of the record before; the first
//!            counts from -1, so it is never 0
//! u16        where the value starts in the frame's first page; bit 15: the row
//!            before it has the same key
//! u32        bytes of the value
//! u8         dictionary slot of the frame
//! u16 each   stored length of each piece
//! ```
//!
//! A page has `used` (u32), a zero u32, then `used` bytes of the stream. Every page
//! but the last is full. In memory the note is held whole, beside the index.

use gluon_simd::Kernels;

use crate::coding::{get_u32, put_varint};
use crate::error::Result;
use crate::frame::header;
use crate::frame::value::{EndValue, check_lens, is_cut, pieces_of};
use crate::frame::{MAX_ROWS, PIECE};
use crate::fs::ReadableFile;
use crate::key::MAX_VALUE_LEN;
use crate::page::{ObjectIdentity, PAGE_SIZE, PAYLOAD_END, PageBuf};
use crate::table_base::pages::{NOTE_USED_MAX, PAGE_TYPE_NOTE, check_trailer, put32, seal};

use super::Footer;
use super::corrupt;
use super::index::Index;

/// Bytes in front of the stream in a page.
const DATA: usize = 8;
/// Bytes of the stream in a full page.
pub(super) const PAGE_BYTES: usize = NOTE_USED_MAX;
const SAME_KEY: u16 = 1 << 15;

const _: () = assert!(DATA + PAGE_BYTES == PAYLOAD_END && MAX_ROWS < 256);

/// Appends the record of an end value; `frames`: those since the record before.
pub(crate) fn put_record(out: &mut Vec<u8>, frames: usize, v: &EndValue<'_>) {
    put_varint(out, frames as u64);
    let same = if v.same_key { SAME_KEY } else { 0 };
    out.extend_from_slice(&(v.at | same).to_le_bytes());
    out.extend_from_slice(&v.raw.to_le_bytes());
    out.push(v.dict);
    for l in v.lens {
        out.extend_from_slice(&l.to_le_bytes());
    }
}

/// The sealed pages of a part of the stream of records, the first at `first`:
/// `records` holds a multiple of [`PAGE_BYTES`], or the end of the stream. `None`:
/// the file would pass 2^32 pages.
pub(super) fn pages(
    records: &[u8],
    first: u32,
    id: &ObjectIdentity,
    k: &Kernels,
) -> Option<Vec<PageBuf>> {
    let seed = id.seed();
    let parts = records.chunks(PAGE_BYTES);
    let mut out = Vec::with_capacity(parts.len());
    for (i, part) in parts.enumerate() {
        let mut b = [0u8; PAGE_SIZE];
        put32(&mut b, 0, part.len() as u32);
        b[DATA..DATA + part.len()].copy_from_slice(part);
        let no = first.checked_add(u32::try_from(i).ok()?)?;
        seal(&mut b, id.object_id, no, PAGE_TYPE_NOTE, seed, k);
        out.push(b);
    }
    Some(out)
}

/// The stream of records over checked pages.
struct Records<'p> {
    pages: std::slice::Iter<'p, PageBuf>,
    part: &'p [u8],
}

impl Records<'_> {
    fn next(&mut self) -> Option<u8> {
        if self.part.is_empty() {
            let b = self.pages.next()?;
            self.part = b.get(DATA..DATA + get_u32(b, 0) as usize)?;
        }
        let (&x, rest) = self.part.split_first()?;
        self.part = rest;
        Some(x)
    }

    /// Scalar; a record is short, and may go on in the next page.
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0; N];
        for x in &mut b {
            *x = self
                .next()
                .ok_or_else(|| corrupt("note: it ends in a record"))?;
        }
        Ok(b)
    }

    /// The first field of the next record, below 2^32; `None` at the end.
    fn frames(&mut self) -> Result<Option<u32>> {
        let Some(mut b) = self.next() else {
            return Ok(None);
        };
        let mut x = 0u64;
        for shift in (0..35).step_by(7) {
            x |= u64::from(b & 0x7F) << shift;
            if b & 0x80 == 0 {
                // One form for each number.
                let short = b != 0 || shift == 0;
                return match u32::try_from(x) {
                    Ok(x) if short => Ok(Some(x)),
                    _ => break,
                };
            }
            [b] = self.take()?;
        }
        Err(corrupt("note: a number of frames"))
    }

    fn at_end(&self) -> bool {
        self.part.is_empty() && self.pages.len() == 0
    }
}

/// What a record of the note says about an end value besides its lengths, and its
/// frame too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Record {
    pub at: u16,
    pub raw: u32,
    pub same_key: bool,
    pub dict: u8,
}

impl Record {
    pub(super) fn of(v: &EndValue<'_>) -> Record {
        Record {
            at: v.at,
            raw: v.raw,
            same_key: v.same_key,
            dict: v.dict,
        }
    }

    /// The end value whose pieces have the stored lengths `lens`.
    pub(super) fn with<'l>(&self, lens: &'l [u16]) -> EndValue<'l> {
        EndValue {
            at: self.at,
            raw: self.raw,
            same_key: self.same_key,
            dict: self.dict,
            lens,
        }
    }
}

/// The records of a note read from the file one page at a time, for a salvage: it
/// knows neither the index nor the footer. It ends at the first damaged page,
/// because a record may go on behind it.
#[derive(Debug)]
pub(super) struct NoteScan {
    object_id: u64,
    seed: u64,
    /// The page read next or held, and the page behind the note.
    no: u32,
    end: u32,
    page: Option<Box<PageBuf>>,
    /// Bytes of its part of the stream that were read.
    off: usize,
}

impl NoteScan {
    pub(super) fn new(pages: std::ops::Range<u32>, object_id: u64, seed: u64) -> NoteScan {
        NoteScan {
            object_id,
            seed,
            no: pages.start,
            end: pages.end,
            page: None,
            off: 0,
        }
    }

    /// Where the scan is, for [`NoteScan::go_back`].
    pub(super) fn place(&self) -> (u32, usize) {
        (self.no, self.off)
    }

    pub(super) fn go_back(&mut self, (no, off): (u32, usize)) {
        (self.no, self.off, self.page) = (no, off, None);
    }

    fn byte(&mut self, file: &dyn ReadableFile, k: &Kernels) -> Result<Option<u8>> {
        while self.no < self.end {
            let page = match &mut self.page {
                Some(p) => p,
                None => {
                    let mut b = Box::new([0u8; PAGE_SIZE]);
                    file.read_exact_at(u64::from(self.no) * PAGE_SIZE as u64, &mut b[..])?;
                    let (id, no) = (self.object_id, self.no);
                    let ok = check_trailer(&b, self.seed, id, no, PAGE_TYPE_NOTE, "note", k);
                    if ok.is_err() || get_u32(&b[..], 0) as usize > PAGE_BYTES {
                        self.no = self.end;
                        break;
                    }
                    self.page.insert(b)
                }
            };
            if self.off < get_u32(&page[..], 0) as usize {
                self.off += 1;
                return Ok(page.get(DATA + self.off - 1).copied());
            }
            (self.no, self.off, self.page) = (self.no + 1, 0, None);
        }
        Ok(None)
    }

    /// Goes behind the next record that says `want`, and replaces what `lens`
    /// holds with its lengths. `false`: there is none up to the end, or up to
    /// damage.
    pub(super) fn next_like(
        &mut self,
        file: &dyn ReadableFile,
        want: &Record,
        lens: &mut Vec<u16>,
        k: &Kernels,
    ) -> Result<bool> {
        loop {
            // The number of the frame: frames in front of it may be lost, so it
            // says nothing here.
            let mut left = 5;
            loop {
                match self.byte(file, k)? {
                    Some(b) if b & 0x80 == 0 => break,
                    Some(_) if left > 1 => left -= 1,
                    _ => return Ok(false),
                }
            }
            let mut head = [0u8; 7];
            for x in &mut head {
                match self.byte(file, k)? {
                    Some(b) => *x = b,
                    None => return Ok(false),
                }
            }
            let [a, z, r0, r1, r2, r3, dict] = head;
            let at = u16::from_le_bytes([a, z]);
            let raw = u32::from_le_bytes([r0, r1, r2, r3]);
            if raw as usize > MAX_VALUE_LEN {
                return Ok(false);
            }
            lens.clear();
            for _ in 0..pieces_of(raw as usize) {
                match (self.byte(file, k)?, self.byte(file, k)?) {
                    (Some(a), Some(z)) => lens.push(u16::from_le_bytes([a, z])),
                    _ => return Ok(false),
                }
            }
            let found = Record {
                at: at & !SAME_KEY,
                raw,
                same_key: at & SAME_KEY != 0,
                dict,
            };
            if found == *want {
                return Ok(true);
            }
        }
    }
}

/// The note of an open table; empty for one without end values.
#[derive(Debug, Default)]
pub(super) struct Note {
    /// One bit for each frame: whether it has an end value.
    has: Box<[u64]>,
    /// For each 64 frames the end values of those before.
    before: Box<[u32]>,
    // For each end value: the first of its lengths, its place with the bit of the
    // same key, its bytes and its slot.
    first: Box<[u32]>,
    at: Box<[u16]>,
    raw: Box<[u32]>,
    dict: Box<[u8]>,
    /// The stored lengths of all pieces.
    lens: Box<[u16]>,
}

impl Note {
    /// Checks the note pages `pages` of the table with footer `f`, each record
    /// also against the frames in `index`.
    pub(super) fn load(
        f: &Footer,
        pages: &[PageBuf],
        index: &Index,
        k: &'static Kernels,
    ) -> Result<Note> {
        let (seed, id) = (f.seed(), f.object_id);
        let first_page = f.index_first - f.note_pages;
        for (i, b) in pages.iter().enumerate() {
            let no = first_page + i as u32;
            check_trailer(b, seed, id, no, PAGE_TYPE_NOTE, "note", k)?;
            let used = get_u32(b, 0) as usize;
            let last = i + 1 == pages.len();
            if used == 0 || used > PAGE_BYTES || (!last && used != PAGE_BYTES) {
                return Err(corrupt("note: the bytes used of a page"));
            }
            if get_u32(b, 4) != 0 || b[DATA + used..PAYLOAD_END].iter().any(|&x| x != 0) {
                return Err(corrupt("note: a byte that is not of a record"));
            }
        }

        let frames = f.frames;
        // A record takes at least 10 bytes, so the pages bound what is asked for
        // here and below.
        let room = pages.len() * PAGE_BYTES;
        if f.end_values > room as u64 / 10 {
            return Err(corrupt("note: fewer records than the footer says"));
        }
        let n = f.end_values as usize;
        let mut has = vec![0u64; (frames as usize).div_ceil(64)];
        let mut first = Vec::with_capacity(n);
        let mut at = Vec::with_capacity(n);
        let mut raw = Vec::with_capacity(n);
        let mut dict = Vec::with_capacity(n);
        let pieces = f.end_raw_bytes / PIECE as u64 + f.end_values;
        let mut lens: Vec<u16> = Vec::with_capacity(pieces.min(room as u64 / 2) as usize);
        let mut r = Records {
            pages: pages.iter(),
            part: &[],
        };
        let (mut next, mut all_raw) = (0u32, 0u64);
        while let Some(more) = r.frames()? {
            // The frame of this record is the one before the new `next`.
            let bad_frame = || corrupt("note: a frame that is not there");
            let no = more.checked_sub(1).ok_or_else(bad_frame)?;
            let no = next.checked_add(no).ok_or_else(bad_frame)?;
            single_pages(index, next, no)?;
            let frame = index.nth(no as usize, k).ok_or_else(bad_frame)?;
            next = no + 1;
            let place = u16::from_le_bytes(r.take()?);
            let len = u32::from_le_bytes(r.take()?);
            let [slot] = r.take()?;
            if first.len() == n || len == 0 || f.raw_value_bytes < len.into() {
                return Err(corrupt("note: an end value that the footer does not have"));
            }
            let from = lens.len();
            for _ in 0..pieces_of(len as usize) {
                lens.push(u16::from_le_bytes(r.take()?));
            }
            let v = EndValue {
                at: place & !SAME_KEY,
                raw: len,
                same_key: place & SAME_KEY != 0,
                dict: slot,
                lens: &lens[from..],
            };
            check_lens(len as usize, v.lens)?;
            let page = frame.page();
            let page_end = (u64::from(page) + 1) * PAGE_SIZE as u64;
            let starts = u64::from(page) * PAGE_SIZE as u64 + u64::from(v.at);
            let end = v.end(page);
            // Behind the header and at least one byte of its key block.
            if starts <= frame.at + header::LEN as u64
                || starts > page_end
                || frame.end.is_none_or(|e| end > e)
                || !(is_cut(len as usize) || end > page_end)
            {
                return Err(corrupt("note: an end value outside its frame"));
            }
            if v.same_key && frame.rows < 2 {
                return Err(corrupt("note: no row before an end value"));
            }
            if usize::from(slot) > f.codec.dicts.len() {
                return Err(corrupt("note: a dictionary that is not there"));
            }
            has[no as usize / 64] |= 1 << (no % 64);
            // Fits: the file has at most 2^32 pages of 2,032 lengths, and a table
            // whose lengths pass 2^32 has more than 2^46 bytes.
            first.push(u32::try_from(from).map_err(|_| corrupt("note: too many pieces"))?);
            at.push(place);
            raw.push(len);
            dict.push(slot);
            all_raw += u64::from(len);
        }
        single_pages(index, next, frames)?;
        if first.len() != n || all_raw != f.end_raw_bytes || !r.at_end() {
            return Err(corrupt("note: other end values than the footer says"));
        }
        let mut sum = 0;
        let before = has.iter().map(|w| {
            let before = sum;
            sum += w.count_ones();
            before
        });
        Ok(Note {
            before: before.collect(),
            has: has.into(),
            first: first.into(),
            at: at.into(),
            raw: raw.into(),
            dict: dict.into(),
            lens: lens.into(),
        })
    }

    /// The end value of frame `frame`, if it has one.
    pub(super) fn find(&self, frame: u32) -> Option<EndValue<'_>> {
        let (word, bit) = (frame as usize / 64, 1u64 << (frame % 64));
        let has = *self.has.get(word)?;
        if has & bit == 0 {
            return None;
        }
        let i = (self.before[word] + (has & (bit - 1)).count_ones()) as usize;
        let (raw, from) = (self.raw[i], self.first[i] as usize);
        Some(EndValue {
            at: self.at[i] & !SAME_KEY,
            raw,
            same_key: self.at[i] & SAME_KEY != 0,
            dict: self.dict[i],
            lens: &self.lens[from..from + pieces_of(raw as usize)],
        })
    }

    /// At most the bytes of the note of the table with footer `f`: for each 64
    /// frames 12, for each end value 11, for each piece 2.
    pub(super) fn bytes_of(f: &Footer) -> u64 {
        if f.end_values == 0 {
            return 0;
        }
        let pieces = f.end_raw_bytes / PIECE as u64 + f.end_values;
        12 * u64::from(f.frames).div_ceil(64) + 11 * f.end_values + 2 * pieces
    }

    pub(super) fn memory_bytes(&self) -> usize {
        size_of_val(&*self.has)
            + size_of_val(&*self.before)
            + size_of_val(&*self.first)
            + size_of_val(&*self.at)
            + size_of_val(&*self.raw)
            + size_of_val(&*self.dict)
            + size_of_val(&*self.lens)
    }
}

/// Checks that frames `from..to`, which have no end value, have one page each.
fn single_pages(index: &Index, from: u32, to: u32) -> Result<()> {
    let (Some(a), Some(b)) = (index.start(from as usize), index.start(to as usize)) else {
        return Err(corrupt("note: a frame that is not there"));
    };
    if b.checked_sub(a) != Some(to - from) {
        return Err(corrupt("note: no end value for a frame of several pages"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::sync::Arc;

    use super::*;
    use crate::key::Kind;
    use crate::table::{Table, TableBuilder, TableOptions};
    use crate::table_base::sink::MemSink;

    const ID: ObjectIdentity = ObjectIdentity {
        store_uuid: *b"frame-note-tests",
        origin_shard: 0,
        object_id: 4,
        nonce: 8,
    };

    #[derive(Debug)]
    struct Mem(Vec<PageBuf>);

    impl ReadableFile for Mem {
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
            let at = offset as usize;
            let b = self.0.as_flattened().get(at..at + buf.len());
            buf.copy_from_slice(b.ok_or(io::ErrorKind::UnexpectedEof)?);
            Ok(())
        }

        fn len(&self) -> u64 {
            (self.0.len() * PAGE_SIZE) as u64
        }
    }

    /// Bytes that do not pack.
    fn noise(len: usize) -> Vec<u8> {
        let mut x = 0x9E37_79B9u32;
        let next = |_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 11) as u8
        };
        (0..len).map(next).collect()
    }

    /// Rows with a value of 5,000 bytes, of 40,000 and of 10 in turns, whose last
    /// version of a key follows a newer one: a table with a note of two pages.
    fn table() -> (Arc<Mem>, Table) {
        let options = TableOptions::default();
        let mut b = TableBuilder::new(MemSink::default(), options, ID, None);
        let values = [noise(5_000), noise(40_000), noise(10)];
        for i in 0..900usize {
            let key = format!("key{:04}", i / 2);
            let seq = 1_000 - i as u64;
            b.add(key.as_bytes(), seq, Kind::Value, &values[i % 3])
                .unwrap();
        }
        let (sink, meta) = b.finish().unwrap();
        let pages = Arc::new(Mem(sink.pages));
        let t = Table::open(pages.clone(), meta.pages, &ID).unwrap();
        (pages, t)
    }

    fn note_pages<'p>(pages: &'p [PageBuf], f: &Footer) -> &'p [PageBuf] {
        let last = f.index_first as usize;
        &pages[last - f.note_pages as usize..last]
    }

    #[test]
    fn a_frame_finds_its_end_value() {
        let (pages, t) = table();
        let (f, k) = (&t.footer, gluon_simd::kernels());
        assert_eq!(f.note_pages, 2);
        let note = Note::load(f, note_pages(&pages.0, f), &t.index, k).unwrap();
        assert!(note.memory_bytes() as u64 <= Note::bytes_of(f));
        let (mut found, mut raw, mut same) = (0, 0, 0);
        for no in 0..f.frames {
            let at = t.index.nth(no as usize, k).unwrap();
            let Some(v) = note.find(no) else { continue };
            found += 1;
            raw += u64::from(v.raw);
            same += usize::from(v.same_key);
            assert!(matches!(v.raw, 5_000 | 40_000));
            assert_eq!(v.lens.len(), pieces_of(v.raw as usize));
            assert!(v.end(at.page()) <= at.end.unwrap());
        }
        assert_eq!((found, raw), (f.end_values, f.end_raw_bytes));
        assert!(same > 0);
        assert!(note.find(f.frames).is_none());
        assert!(note.find(u32::MAX).is_none());
        assert!(Note::default().find(0).is_none());
    }

    #[test]
    fn a_wrong_record_is_refused() {
        let (pages, t) = table();
        let (f, k) = (&t.footer, gluon_simd::kernels());
        let good = note_pages(&pages.0, f);
        let first = f.index_first - f.note_pages;
        let load = |page: usize, change: &dyn Fn(&mut PageBuf)| {
            let mut p = good.to_vec();
            change(&mut p[page]);
            let no = first + page as u32;
            seal(&mut p[page], ID.object_id, no, PAGE_TYPE_NOTE, f.seed(), k);
            Note::load(f, &p, &t.index, k).map(|_| ())
        };
        load(0, &|_| {}).unwrap();
        let used = get_u32(&good[1], 0) as usize;
        type Change<'a> = &'a dyn Fn(&mut PageBuf);
        let wrong: [(&str, usize, Change<'_>); 12] = [
            ("no frame", 0, &|p| p[DATA] = 0),
            ("a longer form of 1", 0, &|p| {
                p.copy_within(DATA..DATA + 100, DATA + 1);
                p[DATA] = 0x81;
                p[DATA + 1] = 0;
            }),
            ("a later frame", 0, &|p| p[DATA] += 1),
            ("a place in the header", 0, &|p| {
                p[DATA + 1..DATA + 3].copy_from_slice(&16u16.to_le_bytes());
            }),
            ("a place behind the page", 0, &|p| {
                p[DATA + 1..DATA + 3].copy_from_slice(&4097u16.to_le_bytes());
            }),
            ("the same key in the first row", 0, &|p| p[DATA + 2] |= 0x80),
            ("another length", 0, &|p| p[DATA + 3] ^= 1),
            ("a value without bytes", 0, &|p| {
                p[DATA + 3..DATA + 7].fill(0);
            }),
            ("a dictionary", 0, &|p| p[DATA + 7] = 1),
            ("a stored length above the unpacked one", 0, &|p| {
                p[DATA + 9] = 0xFF;
            }),
            ("a page that is not full", 0, &|p| {
                put32(p, 0, PAGE_BYTES as u32 - 1);
            }),
            ("a byte behind the last record", 1, &|p| p[DATA + used] = 1),
        ];
        for (what, page, change) in wrong {
            let got = load(page, change);
            assert!(
                matches!(got, Err(crate::error::Error::Corruption(_))),
                "{what}: {got:?}"
            );
        }
        // Without its last page the note ends in a record, or lacks some.
        assert!(Note::load(f, &good[..1], &t.index, k).is_err());
    }
}
