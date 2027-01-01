//! [`Cursor`] behind damage. The index says where a frame can go on, so nothing is searched for.
//!
//! Content behind damage counts only in two cases:
//!
//! - It starts at a point, where the index says which position it has.
//! - The records from there up to the next point follow each other without a break, and the last one
//!   ends exactly at that point, in the content and in the frame.
//!
//! Everything else is a part of the gap. What looks like good records can belong to a file that is
//! stored in this one, so records that end anywhere else prove nothing.
//!
//! A record that goes on in a block needs all of that block before it. So behind damage, reading can only go
//! on where a block starts.

use std::io;

use super::cursor::{most_window, Cursor, Walk};
use super::decoder::decode_record;
use super::seek::Shared;
use super::source::{ReadAt, Window};
use super::{int, Chain, Kind, Record, CHECK, WORD};
use crate::Error;

/// A part of the content that is missing, from [`Cursor::skip_damage`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gap {
    /// Where it starts in the content, over all frames.
    pub at: u64,
    /// How many bytes are missing. The next good content, or the end, is at `at + len`.
    ///
    /// Do not allocate this much for input that you do not trust: a few bytes can claim any length.
    pub len: u64,
}

/// Where the last call has left off. Without it, each call would go over the part from the point on again.
pub(super) struct Resume {
    /// The point that the part starts with.
    point: usize,
    /// Before a record that starts a block: the cursor may not have what is before any other one. It is the
    /// block of the last good record, or the next one if nothing can follow in that.
    walk: Walk,
    /// The records from there up to the next point are unbroken.
    proven: bool,
}

/// A record as it is stored.
struct Seen {
    r: Record,
    /// Its check is right.
    good: bool,
    /// What its check has to be for these bytes.
    check: u32,
}

/// None if the error is one of the data. An error of the source stays one.
fn if_good<T>(r: io::Result<T>) -> io::Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.get_ref().is_some_and(|e| e.is::<Error>()) => Ok(None),
        Err(e) => Err(e),
    }
}

impl Walk {
    /// Goes behind the record `r` of a frame with checks whose content starts at `start`. Returns false,
    /// and stays, if the index does not allow a record to end there.
    fn pass(&mut self, start: u64, r: &Record) -> bool {
        let (n, len) = (r.raw_len as u64, (r.head + r.total + CHECK) as u64);
        let content = (self.end.content - start - self.records.content).checked_sub(n);
        let stored = (self.end.stored - self.at).checked_sub(len);
        let last = r.kind == Kind::Last;
        let fits = match (content, stored) {
            (Some(0), Some(0)) => last == self.last,
            // Only an empty end can follow.
            (Some(0), Some(left)) => !last && self.last && left == (WORD + CHECK) as u64,
            (Some(_), Some(left)) => !last && left > 0,
            _ => false,
        };
        if fits {
            self.at += len;
            self.records.pass(r);
        }
        fits
    }
    fn at_end(&self) -> bool {
        self.at == self.end.stored
    }
}

impl<S: ReadAt> Shared<S> {
    /// Reads the record at `w` and compares its check. The 4 bytes before the record are the check of the
    /// one before. They can be damaged too: `other` is what they may have been. None if there is no record.
    fn see(&self, window: &mut Window, w: &Walk, other: Option<u32>) -> io::Result<Option<Seen>> {
        let f = &self.frames[w.frame];
        let ahead = most_window(&f.header);
        let Some(r) = if_good(self.head(window, w, ahead))? else {
            return Ok(None);
        };
        let before = Self::before(w);
        let n = before + r.head + r.total;
        let from = w.at - before as u64;
        let b = window.get(&self.source, from, n + CHECK, w.end.stored, ahead);
        let Some(b) = if_good(b)? else {
            return Ok(None);
        };
        let (record, check) = b.split_at(n);
        let (before, record) = record.split_at(before);
        let (before, stored) = (int(before) as u32, int(check) as u32);
        let mut chain = Chain::new(f.h);
        // A check is a sum, and the one before is a part of it.
        let sum = chain.next(record, w.records.content);
        let fits = |before: u32| sum.wrapping_add(before) == stored;
        Ok(Some(Seen {
            r,
            good: fits(before) || other.is_some_and(fits),
            check: sum.wrapping_add(before),
        }))
    }
    /// Whether good records follow each other from `w` on, and end exactly where the index says.
    fn unbroken(
        &self,
        window: &mut Window,
        mut w: Walk,
        mut other: Option<u32>,
    ) -> io::Result<bool> {
        let start = self.frames[w.frame].content;
        while !w.at_end() {
            match self.see(window, &w, other.take())? {
                Some(seen) if seen.good && w.pass(start, &seen.r) => {}
                _ => return Ok(false),
            }
        }
        Ok(true)
    }
}

impl<S: ReadAt> Cursor<S> {
    /// Goes on behind damage: moves the position to the next content that is proven to be good, and returns
    /// what is missing. Call it after an error at the position of the cursor, and then read on.
    ///
    /// ```
    /// use std::io::{self, Read};
    /// use simdlz::frame::{self, FrameOptions, SeekOptions, Seekable};
    ///
    /// let data: Vec<u8> = (0..100_000u32).flat_map(|i| i.to_le_bytes()).collect();
    /// let options = FrameOptions::new().block_size(4096)?.index(true);
    /// let mut packed = frame::compress(&data, None, &options)?;
    /// let middle = packed.len() / 2;
    /// packed[middle] ^= 1;
    ///
    /// let mut cursor = Seekable::open(&packed[..], &SeekOptions::new())?.cursor();
    /// let mut good = Vec::new();
    /// while let Err(e) = cursor.read_to_end(&mut good) {
    ///     let Some(gap) = cursor.skip_damage()? else {
    ///         return Err(e); // Not damage, but the source.
    ///     };
    ///     assert_eq!((gap.at, gap.len), (good.len() as u64, 4096)); // One block.
    ///     good.resize(good.len() + gap.len as usize, 0);
    /// }
    /// assert_eq!(good.len(), data.len());
    /// # Ok::<(), io::Error>(())
    /// ```
    ///
    /// # What it needs
    ///
    /// - **An [index](super::FrameOptions::index)**, and a cursor from
    ///   [`Seekable::open`](super::Seekable::open). There is no other way to go on: without an index,
    ///   nothing proves where the content behind the damage belongs.
    /// - A file that can still be opened. The index, the headers, the heads of all trailers and the check at
    ///   the end of the last block have to be undamaged, and no byte may be missing or added.
    /// - [Checks](super::FrameOptions::checksum), which are the default.
    ///
    /// # What it costs
    ///
    /// - **Damage costs the rest of its block**, from the damaged part of 64 KiB on. Reading goes on at the
    ///   next block if the lengths, the check of the damaged part and the check before it are right, and
    ///   nothing else is damaged up to the next point of the index. So smaller blocks lose less.
    /// - **Other damage can cost the content up to the next point.** That is so if the lengths are damaged, or
    ///   if there is more damage before that point. It is also so if a block and its own check are damaged,
    ///   for example by one overwritten sector across the end of the block. Then nothing proves the next
    ///   block.
    /// - **It can cost the first block behind that point too**, if the check right before the point is
    ///   damaged. That block depends on it. If each block has a point, a block that is damaged together with
    ///   its check costs two blocks.
    /// - There is a point for each block, or for every 64 KiB of content if blocks are smaller. In very long
    ///   frames they are further apart: see [`Writer::split_frames`](super::Writer::split_frames). With
    ///   [`SeekOptions::max_points`](super::SeekOptions::max_points), fewer are kept.
    /// - It reads the part between two points at most three times. So the time to read a file from its start
    ///   to its end is linear in its length, whatever is damaged.
    /// - It needs no more memory than reading does.
    ///
    /// # What it cannot do
    ///
    /// - It repairs nothing. The content of a damaged block is lost.
    /// - In a frame without checks, damage may not be noticed. If the gap goes up to such a frame, reading
    ///   goes on there, unchecked.
    /// - Blocks of another frame with the same options, from exactly the same positions in that frame, are
    ///   taken for good. The [module documentation](super#what-the-checks-find) lists what else the checks do
    ///   not find.
    ///
    /// [`Cursor::read_at`] and [`Cursor::decompress_piece`] never skip anything.
    ///
    /// # Errors
    ///
    /// - [`Error::NoIndex`] if the frames were opened with [`Seekable::scan`](super::Seekable::scan).
    /// - [`Error::Unsupported`] if the damage is in a frame without checks.
    /// - Those of the source. The position does not change, and the call can be repeated.
    ///
    /// # Returns
    ///
    /// `None` if the content at the position can be read, or if there is none. The length of the gap is 0 if
    /// the block at the position is good, but an error behind it or in the check before it has kept a read
    /// from returning it. A good block at a point of the index, behind a damaged check, can be returned when
    /// reading in order and be lost after a seek.
    pub fn skip_damage(&mut self) -> io::Result<Option<Gap>> {
        let s = self.shared.clone();
        if !s.indexed {
            return Err(Error::NoIndex.into());
        }
        let pos = self.pos;
        if pos >= s.content || !self.kept(pos).is_empty() {
            return Ok(None);
        }
        if if_good(self.load(pos, &mut [], 0, &mut false))?.is_some() {
            return Ok(None);
        }
        let checks = |i: usize| s.frames[s.points[i].frame as usize].header.checks;
        // The first point is at 0.
        let first = s.points.partition_point(|p| p.content <= pos) - 1;
        if !checks(first) {
            return Err(Error::Unsupported.into());
        }
        let (mut to, mut other) = (s.content, None);
        for i in first..s.points.len() {
            let found = match checks(i) {
                true => self.next_good(&s, i, pos, &mut other)?,
                // Nothing there can be proven, and nothing has to be: reading goes on as always.
                false => Some(s.points[i].content),
            };
            if let Some(found) = found {
                to = found.max(pos);
                break;
            }
        }
        self.pos = to;
        Ok(Some(Gap {
            at: pos,
            len: to - pos,
        }))
    }
    /// Finds the first good block with content from `pos` on, between point `i` and the next one. Keeps it,
    /// and returns where it starts. `other` is what the check before the point may have been, and is replaced
    /// by that for the next point.
    fn next_good(
        &mut self,
        s: &Shared<S>,
        i: usize,
        pos: u64,
        other: &mut Option<u32>,
    ) -> io::Result<Option<u64>> {
        let (mut w, mut proven) = (s.walk(i), false);
        let start = s.frames[w.frame].content;
        let mut before = other.take();
        if let Some(last) = &self.resume {
            if last.point == i && start + last.walk.records.content <= pos {
                (w, proven) = (last.walk.clone(), last.proven);
            }
        }
        // The start of the block that `w` is in. A point is one too.
        let mut block = w.clone();
        while !w.at_end() {
            let Some(seen) = s.see(&mut self.window, &w, before.take())? else {
                return Ok(None);
            };
            let here = start + w.records.content;
            let mut next = w.clone();
            if !next.pass(start, &seen.r) {
                return Ok(None);
            }
            let wanted = start + next.records.content > pos;
            // A record before the position is decoded too, if the block can go on up to there.
            let r = &seen.r;
            if r.start == 0 {
                block = w.clone();
            }
            let rest = (w.records.block_size - r.start) as u64;
            let needed = w.records.goes_on(r) && pos.saturating_sub(here) < rest;
            let whole = r.start == 0 || self.ready == here;
            let kept = seen.good && whole && (wanted || needed) && self.keep(s, &w, r)?;
            self.ready = if kept {
                here + r.raw_len as u64
            } else {
                u64::MAX
            };
            if kept && wanted {
                self.kept = (here, seen.r.raw_len);
                self.walk = Some(next.clone());
                self.resume = Some(Resume {
                    point: i,
                    walk: if w.records.goes_on(r) { block } else { next },
                    proven,
                });
                return Ok(Some(here));
            }
            if !seen.good || wanted {
                // This one is lost. The next one follows its check, or if that is the only damage, the
                // check that it should have.
                before = (!seen.good).then_some(seen.check);
                if !proven && !s.unbroken(&mut self.window, next.clone(), before)? {
                    return Ok(None);
                }
                proven = true;
            }
            w = next;
        }
        *other = before;
        Ok(None)
    }
    /// Decompresses the good record `r` at `w` to the memory of the cursor, which has what is before it in its
    /// block. Returns whether that worked: a block can be wrong although its check is right, and an empty end
    /// has none. No content is kept there, because a read has failed before.
    fn keep(&mut self, s: &Shared<S>, w: &Walk, r: &Record) -> io::Result<bool> {
        let header = &s.frames[w.frame].header;
        let at = w.at + r.head as u64;
        let block = self
            .window
            .get(&s.source, at, r.total, w.end.stored, r.total)?;
        let dict = s.dict.as_ref().filter(|_| header.dict_id.is_some());
        if r.raw_len == 0 {
            return Ok(false);
        }
        let (follows, bs) = (w.records.goes_on(r), header.block_size());
        let (to, ring) = ((&mut [][..], 0), &mut self.ring);
        Ok(decode_record(&self.blocks, block, r, follows, bs, dict, to, false, ring).is_ok())
    }
}
