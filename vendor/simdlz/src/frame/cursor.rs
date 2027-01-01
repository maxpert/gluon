use core::fmt;
use core::ops::Range;
use std::io::{self, BufRead, ErrorKind, Read, Seek, SeekFrom};
use std::sync::Arc;

use super::decoder::decode_record;
use super::index::Place;
use super::seek::{skim, Piece, Shared};
use super::skip::Resume;
use super::source::{ReadAt, Window};
use super::{head_len, int, record_size, Header, Kind, Record, Records, CHECK, HEAD_MAX, WORD};
use crate::dec::PartRing;
use crate::{Decompressor, Error};

/// Where a reader is: before a record, in the part of a frame that ends at the next point.
#[derive(Clone)]
pub(super) struct Walk {
    /// The number of the frame.
    pub(super) frame: usize,
    pub(super) records: Records,
    /// Where the record starts in the source.
    pub(super) at: u64,
    /// The next point, or the end of the frame.
    pub(super) end: Place,
    /// It is the end of the frame.
    pub(super) last: bool,
}

/// Reads the content of a [`Seekable`](super::Seekable) at any position. Get one for each thread from
/// [`Seekable::cursor`](super::Seekable::cursor). It can move to another thread.
///
/// [`Cursor::read_at`] reads a range. A cursor is also a [`Read`], a [`BufRead`] and a [`Seek`], with a
/// position of its own, so it can take the place of a file that is not compressed:
///
/// ```
/// use std::io::{self, BufRead, Seek, SeekFrom};
/// use simdlz::frame::{self, FrameOptions, SeekOptions, Seekable};
///
/// let text = "one\ntwo\nthree\n";
/// let packed = frame::compress(text.as_bytes(), None, &FrameOptions::new().index(true))?;
///
/// let mut cursor = Seekable::open(&packed[..], &SeekOptions::new())?.cursor();
/// cursor.seek(SeekFrom::Start(4))?;
/// let mut line = String::new();
/// cursor.read_line(&mut line)?;
/// assert_eq!(line, "two\n");
/// # Ok::<(), io::Error>(())
/// ```
///
/// - To seek costs nothing: the next read does the work. It decompresses the block from its start up to the
///   last byte that is wanted, in parts of up to 64 KiB. Reading on from there decompresses only what follows,
///   and reading the last 64 KiB again costs a copy: see [`Seekable`](super::Seekable#what-a-read-costs).
/// - A part goes straight to your buffer if the buffer has room for all of it, and all that the part refers
///   to is there too, or if it is the first part of its block. Otherwise the cursor keeps the part for the
///   next read.
/// - After an error, another read can be tried at the same or at any other position.
///   [`Cursor::skip_damage`] goes to the next content that is good.
/// - The memory is one decompressed block, but at most 128 KiB of it. If the source is not in memory, it is
///   also one compressed part, or 32 KiB if that is more. With blocks of 64 KiB, that is 65 KiB or
///   129 KiB, and with longer ones 129 KiB or 193 KiB. It is allocated when first needed, and kept. The length
///   of the content makes no difference.
pub struct Cursor<S> {
    pub(super) shared: Arc<Shared<S>>,
    pub(super) blocks: Decompressor,
    pub(super) pos: u64,
    /// Where the bytes are in the content that the last `fill_buf` returned.
    filled: Range<u64>,
    pub(super) walk: Option<Walk>,
    /// The last record that did not go to the caller's buffer, and what the next one can refer to.
    pub(super) ring: PartRing,
    /// Where that record starts in the content, and its length. What `ring` has of the block before it can be
    /// read too. With a length of 0, that is all there is; (0, 0) is nothing.
    pub(super) kept: (u64, usize),
    /// A record that starts here in the content, in the middle of a block, can be decoded: `ring` has what is
    /// before it. This is where the last one ended, or `u64::MAX`.
    pub(super) ready: u64,
    pub(super) window: Window,
    pub(super) resume: Option<Resume>,
}

impl<S> Cursor<S> {
    pub(super) fn new(shared: Arc<Shared<S>>) -> Cursor<S> {
        Cursor {
            shared,
            blocks: Decompressor::new(),
            pos: 0,
            filled: 0..0,
            walk: None,
            ring: PartRing::new(),
            kept: (0, 0),
            ready: u64::MAX,
            window: Window::default(),
            resume: None,
        }
    }
    /// Returns the heap memory in use, in bytes. What the [`Seekable`](super::Seekable) has is not part
    /// of it.
    pub fn memory_bytes(&self) -> usize {
        self.blocks.memory_bytes() + self.ring.capacity() + self.window.capacity()
    }
}

impl<S: ReadAt> Cursor<S> {
    /// Fills `buf` with the content from `offset` on. Returns the length of `buf`, or less if the content
    /// ends before that. This does not move the position of the cursor.
    ///
    /// # Errors
    ///
    /// Those of [`decompress`](super::decompress) for blocks, and those of the source. After an error,
    /// what `buf` holds is unspecified.
    pub fn read_at(&mut self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        match self.read_some(offset, buf) {
            (n, None) => Ok(n),
            (_, Some(e)) => Err(e),
        }
    }
    /// Decompresses a piece to the start of `out`. This does not move the position of the cursor.
    ///
    /// # Errors
    ///
    /// - [`Error::OutputTooSmall`] if `out` is shorter than the piece.
    /// - [`Error::InvalidParams`] if the piece comes from another [`Seekable`](super::Seekable) and does
    ///   not fit this one.
    /// - Those of [`Cursor::read_at`].
    pub fn decompress_piece(&mut self, out: &mut [u8], piece: &Piece) -> io::Result<()> {
        let s = &*self.shared;
        let start = |i: usize| match s.points.get(i) {
            Some(p) => Some(p.content),
            None => (i == s.points.len()).then_some(s.content),
        };
        let Range { start: a, end: b } = piece.points;
        if a >= b || start(a) != Some(piece.content.start) || start(b) != Some(piece.content.end) {
            return Err(Error::InvalidParams.into());
        }
        let out = out.get_mut(..piece.content_len());
        let out = out.ok_or(Error::OutputTooSmall)?;
        (self.kept, self.ready) = ((0, 0), u64::MAX);
        let r = self.piece(a..b, out);
        self.walk = None;
        r
    }

    /// The kept bytes from `pos` on, or the first of them if they are in two places.
    pub(super) fn kept(&self, pos: u64) -> &[u8] {
        let (start, len) = self.kept;
        match (start + len as u64).checked_sub(pos) {
            Some(n) if n > 0 => self.ring.back(usize::try_from(n).unwrap_or(usize::MAX)),
            _ => &[],
        }
    }
    /// Fills `out` with the content from `pos` on, up to an error. Returns how much it has.
    fn read_some(&mut self, pos: u64, out: &mut [u8]) -> (usize, Option<io::Error>) {
        let left = self.shared.content.saturating_sub(pos);
        let n = left.min(out.len() as u64) as usize;
        let out = &mut out[..n];
        let (mut done, mut stale, mut error) = (0, false, None);
        while done < n {
            let pos = pos + done as u64;
            let kept = self.kept(pos);
            if kept.is_empty() {
                match self.load(pos, out, done, &mut stale) {
                    Ok(n) => done += n,
                    Err(e) => {
                        error = Some(e);
                        break;
                    }
                }
            } else {
                let k = kept.len().min(n - done);
                out[done..done + k].copy_from_slice(&kept[..k]);
                done += k;
            }
        }
        if let Some(w) = self.walk.as_ref().filter(|_| stale) {
            // Reading can go on in the block without `out`. An error has left the walk behind the last good
            // record, which is where `out` ends.
            let r = &w.records;
            self.ring.resume(&out[..done], r.block, r.block_size);
            self.kept = (self.shared.frames[w.frame].content + r.content, 0);
        }
        (done, error)
    }
    /// Decompresses the record at `pos`, which must be inside the content. `out[..at]` is the content before
    /// it that this read has. If `pos` is where the record starts and it fits behind that, it goes there, and
    /// this returns its length. Otherwise it is kept, and this returns 0.
    ///
    /// `stale`: the last record went to `out`, and the next one can go on in its block. So what that can refer
    /// to is in `out` only, up to `at`.
    ///
    /// After an error, the walk stays before the record that has it. So to try again costs no more than that
    /// record.
    pub(super) fn load(
        &mut self,
        pos: u64,
        out: &mut [u8],
        at: usize,
        stale: &mut bool,
    ) -> io::Result<usize> {
        let r = self.find(pos, out, at, stale);
        if r.is_err() {
            self.kept = (0, 0);
        }
        r
    }
    fn find(&mut self, pos: u64, out: &mut [u8], at: usize, stale: &mut bool) -> io::Result<usize> {
        let s = &*self.shared;
        let here = |w: &Walk| s.frames[w.frame].content + w.records.content;
        // The first point is at 0.
        let point = || s.walk(s.points.partition_point(|p| p.content <= pos).max(1) - 1);
        let mut anew = !matches!(&self.walk, Some(w) if here(w) <= pos && pos < w.end.content);
        if anew {
            self.walk = Some(point());
        }
        let Some(w) = &mut self.walk else {
            return Err(Error::InvalidState.into());
        };
        loop {
            let header = &s.frames[w.frame].header;
            let here = here(w);
            let skipped = pos - here >= header.block_size() as u64;
            let ahead = if skipped {
                skim(header, 32 * 1024)
            } else {
                most_window(header)
            };
            let r = s.head(&mut self.window, w, ahead)?;
            let (n, follows) = (r.raw_len, w.records.goes_on(&r));
            let wanted = pos - here < n as u64;
            // How much of the block can still follow this record. If the position can be there, this one is
            // needed for it.
            let rest = header.block_size() - r.start;
            if !wanted && !(follows && pos - here < rest as u64) {
                if s.step(&mut self.window, w, &r)? {
                    return Err(Error::Corrupt.into());
                }
                continue;
            }
            if r.start > 0 && self.ready != here {
                // The start of the block was skipped, or decoding it has failed.
                if anew {
                    return Err(Error::Corrupt.into());
                }
                anew = true;
                *w = point();
                continue;
            }
            let block = s.block(&mut self.window, w, &r)?;
            let dict = s.dict.as_ref().filter(|_| header.dict_id.is_some());
            // Records before `pos` are not for `out`.
            let to = if pos == here {
                (&mut *out, at)
            } else {
                (&mut [][..], 0)
            };
            let (ring, bs) = (&mut self.ring, header.block_size());
            self.ready = u64::MAX;
            let direct =
                decode_record(&self.blocks, block, &r, follows, bs, dict, to, *stale, ring)?;
            if direct {
                *stale = false;
            } else {
                (*stale, self.kept) = (false, (0, 0));
            }
            let ended = s.step(&mut self.window, w, &r)?;
            self.ready = here + n as u64;
            if direct {
                *stale = follows;
                if follows {
                    // The next record has to come from here, so that `out` ends where the walk is.
                    self.kept = (0, 0);
                }
                return Ok(n);
            }
            if wanted {
                self.kept = (here, n);
                return Ok(0);
            }
            if ended {
                return Err(Error::Corrupt.into());
            }
        }
    }
    /// Decompresses everything from the first of these points up to the one behind them.
    fn piece(&mut self, points: Range<usize>, out: &mut [u8]) -> io::Result<()> {
        let s = &*self.shared;
        let mut at = 0;
        for i in points {
            let mut w = s.walk(i);
            let header = &s.frames[w.frame].header;
            let dict = s.dict.as_ref().filter(|_| header.dict_id.is_some());
            loop {
                let r = s.head(&mut self.window, &w, most_window(header))?;
                let n = r.raw_len;
                if n == 0 || n > out.len() - at {
                    return Err(Error::Corrupt.into());
                }
                let (follows, bs) = (w.records.goes_on(&r), header.block_size());
                let block = s.block(&mut self.window, &mut w, &r)?;
                // All of the block before this record is in `out`.
                let (to, ring) = ((&mut *out, at), &mut self.ring);
                if !decode_record(&self.blocks, block, &r, follows, bs, dict, to, true, ring)? {
                    ring.give(&mut out[at..]);
                }
                at += n;
                if s.step(&mut self.window, &mut w, &r)? {
                    break;
                }
            }
        }
        if at != out.len() {
            return Err(Error::Corrupt.into());
        }
        Ok(())
    }
}

/// The longest record, with the check before it.
pub(super) fn most_window(header: &Header) -> usize {
    CHECK + HEAD_MAX + record_size(header.block_size()) + CHECK
}

impl<S: ReadAt> Shared<S> {
    /// Goes to a point.
    pub(super) fn walk(&self, i: usize) -> Walk {
        let p = self.points[i];
        let f = &self.frames[p.frame as usize];
        let next = self.points.get(i + 1).filter(|n| n.frame == p.frame);
        let mut records = Records::new(&f.header, f.h);
        records.content = p.content - f.content;
        Walk {
            frame: p.frame as usize,
            records,
            at: p.stored,
            end: next.map_or(f.end, |n| Place {
                content: n.content,
                stored: n.stored,
            }),
            last: next.is_none(),
        }
    }
    /// How many bytes before the record belong to it: the check of the record before.
    pub(super) fn before(w: &Walk) -> usize {
        if w.records.content > 0 {
            w.records.check_len()
        } else {
            0
        }
    }
    /// Reads the head of the next record. If the source has to be read, `ahead` is how much to read.
    #[inline]
    pub(super) fn head(&self, window: &mut Window, w: &Walk, ahead: usize) -> io::Result<Record> {
        let before = Self::before(w);
        let (from, end) = (w.at - before as u64, w.end.stored);
        let b = window.get(&self.source, from, before + WORD, end, ahead)?;
        let n = head_len(&b[before..])?;
        let b = window.get(&self.source, from, before + n, end, ahead)?;
        Ok(w.records.read(&b[before..], usize::MAX)?)
    }
    /// Reads and checks the record `r`, and returns its block.
    #[inline]
    fn block<'a>(
        &'a self,
        window: &'a mut Window,
        w: &mut Walk,
        r: &Record,
    ) -> io::Result<&'a [u8]> {
        let before = Self::before(w);
        let from = w.at - before as u64;
        let n = r.head + r.total;
        let all = before + n + w.records.check_len();
        let ahead = most_window(&self.frames[w.frame].header);
        let b = window.get(&self.source, from, all, w.end.stored, ahead)?;
        let (before, b) = b.split_at(before);
        if let Some(chain) = &mut w.records.chain {
            // As it is stored, or 0 if there is none. A reader that goes on has verified it with the
            // record before.
            chain.before = int(before) as u32;
        }
        let (record, check) = b.split_at(n);
        w.records.verify(record, check)?;
        Ok(&record[r.head..])
    }
    /// Goes behind the record `r`, or stays before it if this is an error. Returns whether the part ends
    /// there. Then its end must be exactly where the next point or the end of the frame is. So if all
    /// pieces were read, all points were right.
    #[inline]
    fn step(&self, window: &mut Window, w: &mut Walk, r: &Record) -> io::Result<bool> {
        let left = w.end.content - self.frames[w.frame].content - w.records.content;
        let stored = |r: &Record| (r.head + r.total + w.records.check_len()) as u64;
        let n = r.raw_len as u64;
        let mut at = w.at + stored(r);
        let mut last = r.kind == Kind::Last;
        if n < left && !last {
            w.at = at;
            w.records.pass(r);
            return Ok(false);
        }
        if n == left && w.last && !last {
            // Only an empty end can follow.
            let mut end = w.clone();
            end.at = at;
            end.records.pass(r);
            let r = self.head(window, &end, HEAD_MAX + CHECK)?;
            if r.raw_len > 0 {
                return Err(Error::Corrupt.into());
            }
            self.block(window, &mut end, &r)?;
            at += stored(&r);
            last = r.kind == Kind::Last;
        }
        if n != left || at != w.end.stored || last != w.last {
            return Err(Error::Corrupt.into());
        }
        w.at = at;
        w.records.pass(r);
        Ok(true)
    }
}

impl<S: ReadAt> Read for Cursor<S> {
    /// Reads until `buf` is full or the content ends. If a block has an error, this returns the content
    /// before it first, and the error with the next call.
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self.read_some(self.pos, buf) {
            (0, Some(e)) => Err(e),
            (n, _) => {
                self.pos += n as u64;
                Ok(n)
            }
        }
    }
}

impl<S: ReadAt> BufRead for Cursor<S> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        self.filled = 0..0;
        if self.pos < self.shared.content && self.kept(self.pos).is_empty() {
            self.load(self.pos, &mut [], 0, &mut false)?;
        }
        self.filled = self.pos..self.pos + self.kept(self.pos).len() as u64;
        Ok(self.kept(self.pos))
    }
    /// Takes at most what the last [`BufRead::fill_buf`] returned. A [`Cursor::read_at`] or
    /// [`Cursor::decompress_piece`] in between changes nothing about that.
    fn consume(&mut self, n: usize) {
        // Not `kept`: that can be another block by now.
        if self.filled.contains(&self.pos) {
            self.pos += (n as u64).min(self.filled.end - self.pos);
        }
    }
}

impl<S: ReadAt> Seek for Cursor<S> {
    /// Sets the position. It can be behind the end of the content, where there is nothing to read.
    ///
    /// # Errors
    ///
    /// `InvalidInput` if the position would be negative or more than `u64::MAX`.
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let to = match to {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::End(d) => self.shared.content.checked_add_signed(d),
            SeekFrom::Current(d) => self.pos.checked_add_signed(d),
        };
        self.pos = to.ok_or(ErrorKind::InvalidInput)?;
        Ok(self.pos)
    }
}

impl<S> fmt::Debug for Cursor<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cursor")
            .field("position", &self.pos)
            .field("content", &self.shared.content)
            .finish_non_exhaustive()
    }
}
