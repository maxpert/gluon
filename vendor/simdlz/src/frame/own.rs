//! Data of an application, in trailers of its own.

use std::collections::VecDeque;

use super::{low32, Trailer, CHECK, MORE, TRAILER_HEAD};
use crate::Error;

/// The tag of a trailer that says nothing: it was announced, and then there was no data.
const NOTHING: u32 = 2;

/// Whether a trailer with this tag, which is without [`MORE`], holds data of an application.
pub(super) fn is_own(tag: u32) -> bool {
    tag == 0 || (0x1_0000..MORE).contains(&tag)
}

/// The data in the opaque bytes `b`, if their check is right.
pub(super) fn verified(b: &[u8], h: u32) -> Result<&[u8], Error> {
    let n = b.len().checked_sub(CHECK).ok_or(Error::Corrupt)?;
    let (data, check) = b.split_at(n);
    if low32(data).wrapping_add(h).to_le_bytes() != *check {
        return Err(Error::ChecksumMismatch);
    }
    Ok(data)
}

/// The length of the opaque bytes for `n` bytes of data.
fn opaque_len(n: usize) -> Result<u32, Error> {
    let len = u32::try_from(n).ok();
    let len = len.and_then(|n| n.checked_add(CHECK as u32));
    len.ok_or(Error::InputTooLarge)
}

/// Writes the head of a trailer to the start of `dst`.
fn write_head(dst: &mut [u8], tag: u32, len: usize, h: u32) {
    dst[..4].copy_from_slice(&tag.to_le_bytes());
    dst[4..8].copy_from_slice(&(len as u32).to_le_bytes());
    let n_check = low32(&dst[..8]).wrapping_add(h);
    dst[8..TRAILER_HEAD].copy_from_slice(&n_check.to_le_bytes());
}

// ------------------------------------------------------------------ writing

/// Data that waits for the end of its frame, as the trailers that it will be. A frame can have ended
/// and not be written yet when there is data for the next one: then its trailers are in front.
pub(super) struct Outbox {
    /// The most bytes of trailers.
    most: usize,
    trailers: Vec<u8>,
    /// How many of these bytes belong to frames that have ended.
    ended: usize,
    /// Written if there are no trailers.
    nothing: [u8; TRAILER_HEAD],
    /// The hashes of the frame in front are there, and it gets no more data.
    sealed: bool,
    /// How many bytes were passed on.
    passed: usize,
}

impl Outbox {
    /// What an entry takes besides its data.
    const COST: usize = TRAILER_HEAD + CHECK;

    /// Allocates nothing.
    pub(super) fn new(most: usize) -> Outbox {
        Outbox {
            most,
            trailers: Vec::new(),
            ended: 0,
            nothing: [0; TRAILER_HEAD],
            sealed: false,
            passed: 0,
        }
    }
    /// Keeps the memory.
    pub(super) fn clear(&mut self) {
        self.trailers.clear();
        self.ended = 0;
        self.sealed = false;
        self.passed = 0;
    }
    pub(super) fn capacity(&self) -> usize {
        self.trailers.capacity()
    }
    /// The length of the trailers of the frame that has not ended.
    pub(super) fn len(&self) -> usize {
        self.trailers.len() - self.ended
    }
    /// Whether this data fits, once `used` bytes are there.
    fn fits(&self, data: &[u8], used: usize) -> bool {
        data.len().saturating_add(Outbox::COST) <= self.most - used
    }
    /// Whether the data fits now. If not, it does when all frames that have ended are written, unless
    /// [`Outbox::check`] returns an error.
    pub(super) fn has_room(&self, data: &[u8]) -> bool {
        self.fits(data, self.trailers.len())
    }
    /// The error for an entry that its frame can never have. Returns the length of its opaque bytes.
    pub(super) fn check(&self, tag: u32, data: &[u8]) -> Result<u32, Error> {
        self.check_after(self.len(), tag, data)
    }
    /// The error that the entry would get as the first one of the next frame, after [`Outbox::clear`].
    /// If there is none, it gets none then.
    pub(super) fn check_next(&mut self, tag: u32, data: &[u8]) -> Result<(), Error> {
        self.check_after(0, tag, data)?;
        self.reserve()
    }
    /// The same for an entry behind `used` bytes of trailers of its frame.
    fn check_after(&self, used: usize, tag: u32, data: &[u8]) -> Result<u32, Error> {
        if !is_own(tag) {
            return Err(Error::InvalidParams);
        }
        let len = opaque_len(data.len())?;
        if !self.fits(data, used) {
            return Err(Error::LimitExceeded);
        }
        Ok(len)
    }
    /// All of the memory at once, so that it is known.
    fn reserve(&mut self) -> Result<(), Error> {
        if self.trailers.capacity() == 0 {
            let all = self.trailers.try_reserve_exact(self.most);
            all.map_err(|_| Error::LimitExceeded)?;
        }
        Ok(())
    }
    pub(super) fn add(&mut self, tag: u32, data: &[u8]) -> Result<(), Error> {
        let len = self.check(tag, data)?;
        if !self.has_room(data) {
            return Err(Error::LimitExceeded);
        }
        self.reserve()?;
        // The hashes need the header, which may not be written yet.
        self.trailers.extend_from_slice(&tag.to_le_bytes());
        self.trailers.extend_from_slice(&len.to_le_bytes());
        self.trailers.extend_from_slice(&[0; CHECK]);
        self.trailers.extend_from_slice(data);
        self.trailers.extend_from_slice(&[0; CHECK]);
        Ok(())
    }
    /// Ends the frame: what is added from now on belongs to the next one. Returns the length of its
    /// trailers.
    pub(super) fn end_frame(&mut self) -> usize {
        let len = self.len();
        self.ended = self.trailers.len();
        len
    }
    /// The bytes that are still to be written of the frame in front, whose trailers have `len` bytes.
    /// `more` says that another trailer follows them.
    pub(super) fn left(&mut self, len: usize, h: u32, more: bool) -> &[u8] {
        if !self.sealed {
            self.sealed = true;
            self.seal(len, h, more);
        }
        let all = match len {
            0 if more => &[],
            0 => &self.nothing[..],
            _ => &self.trailers[..len],
        };
        &all[self.passed..]
    }
    /// Says that the first `n` bytes of [`Outbox::left`] were written.
    pub(super) fn pass(&mut self, n: usize) {
        self.passed += n;
    }
    /// Drops the frame in front, which has ended and is written, with its `len` bytes.
    pub(super) fn drop_front(&mut self, len: usize) {
        self.trailers.drain(..len);
        self.ended -= len;
        self.sealed = false;
        self.passed = 0;
    }
    fn seal(&mut self, len: usize, h: u32, more: bool) {
        write_head(&mut self.nothing, NOTHING, 0, h);
        let mut rest = &mut self.trailers[..len];
        while !rest.is_empty() {
            let len = u32::from_le_bytes([rest[4], rest[5], rest[6], rest[7]]) as usize;
            let (trailer, behind) = rest.split_at_mut(TRAILER_HEAD + len);
            let tag = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
            let another = if more || !behind.is_empty() { MORE } else { 0 };
            write_head(trailer, tag | another, len, h);
            let (data, check) = trailer[TRAILER_HEAD..].split_at_mut(len - CHECK);
            check.copy_from_slice(&low32(data).wrapping_add(h).to_le_bytes());
            rest = behind;
        }
    }
}

// ------------------------------------------------------------------ reading

/// Data of an application from the end of a frame: see
/// [`Encoder::add_user_data`](super::Encoder::add_user_data).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserData {
    /// What the data is. The application that wrote it chose the number.
    pub tag: u32,
    /// How much content comes before the end of its frame. All frames count.
    pub at: u64,
    /// The data. Its check was right.
    pub bytes: Vec<u8>,
}

/// What an entry costs besides its bytes as they are stored.
const COST: usize = 128;

/// Memory for exactly `n` bytes.
pub(super) fn memory(n: usize) -> Result<Vec<u8>, Error> {
    let mut v = Vec::new();
    let all = v.try_reserve_exact(n);
    all.map_err(|_| Error::LimitExceeded)?;
    Ok(v)
}

/// Counts what entries cost, up to a limit.
pub(super) struct Room {
    pub(super) most: usize,
    pub(super) used: usize,
}

impl Room {
    /// Makes room for an entry of `len` opaque bytes, which only the head of a trailer claims so far.
    pub(super) fn take(&mut self, len: u32) -> Result<usize, Error> {
        if (len as usize) < CHECK {
            return Err(Error::Corrupt);
        }
        let used = self.used.saturating_add(COST).saturating_add(len as usize);
        if used > self.most {
            return Err(Error::LimitExceeded);
        }
        self.used = used;
        Ok(len as usize)
    }
    fn free(&mut self, len: usize) {
        self.used -= len + COST;
    }
}

/// The data that a decoder keeps for the caller.
pub(super) struct Inbox {
    tags: Vec<u32>,
    room: Room,
    waiting: VecDeque<UserData>,
    /// The tag, the length and the opaque bytes so far of a trailer that is being read.
    open: Option<(u32, usize, Vec<u8>)>,
}

impl Inbox {
    /// Keeps nothing, and allocates nothing.
    pub(super) fn new() -> Inbox {
        Inbox {
            tags: Vec::new(),
            room: Room { most: 0, used: 0 },
            waiting: VecDeque::new(),
            open: None,
        }
    }
    /// Other tags and another limit. What waits stays.
    pub(super) fn keep(&mut self, tags: &[u32], most: usize) {
        self.tags = tags.iter().copied().filter(|&t| is_own(t)).collect();
        self.room.most = most;
    }
    pub(super) fn capacity(&self) -> usize {
        let waiting = self.waiting.iter().map(|d| d.bytes.capacity());
        self.tags.capacity() * size_of::<u32>()
            + self.waiting.capacity() * size_of::<UserData>()
            + waiting.sum::<usize>()
            + self.open.as_ref().map_or(0, |o| o.2.capacity())
    }
    /// A trailer begins.
    pub(super) fn begin(&mut self, t: &Trailer) -> Result<(), Error> {
        if self.tags.contains(&t.tag) {
            let len = self.room.take(t.len)?;
            self.open = Some((t.tag, len, memory(len)?));
        }
        Ok(())
    }
    /// The next of its opaque bytes.
    pub(super) fn add(&mut self, b: &[u8]) {
        if let Some((_, _, bytes)) = &mut self.open {
            bytes.extend_from_slice(b);
        }
    }
    /// All of them were there. For `at`, see [`UserData`].
    pub(super) fn end(&mut self, h: u32, at: u64) -> Result<(), Error> {
        let Some((tag, len, mut bytes)) = self.open.take() else {
            return Ok(());
        };
        match verified(&bytes, h).map(|data| data.len()) {
            Ok(n) => {
                bytes.truncate(n);
                self.waiting.push_back(UserData { tag, at, bytes });
                Ok(())
            }
            Err(e) => {
                self.room.free(len);
                Err(e)
            }
        }
    }
    /// Drops everything.
    pub(super) fn clear(&mut self) {
        self.open = None;
        self.waiting.clear();
        self.room.used = 0;
    }
    pub(super) fn take(&mut self) -> Option<UserData> {
        let d = self.waiting.pop_front()?;
        self.room.free(d.bytes.len() + CHECK);
        Some(d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The length has 32 bits, and the check is a part of it.
    #[test]
    fn the_longest_entry() {
        let most = u32::MAX as usize - CHECK;
        assert_eq!(opaque_len(0), Ok(4));
        assert_eq!(opaque_len(most), Ok(u32::MAX));
        for n in [most + 1, usize::MAX] {
            assert_eq!(opaque_len(n), Err(Error::InputTooLarge));
        }
    }

    /// The largest claim does not overflow, also where a `usize` has 32 bits.
    #[test]
    fn a_large_claim_is_counted() {
        let mut room = Room {
            most: usize::MAX - 1,
            used: usize::MAX - 200,
        };
        assert_eq!(room.take(u32::MAX), Err(Error::LimitExceeded));
        assert_eq!(room.used, usize::MAX - 200);
        assert_eq!(room.take(3), Err(Error::Corrupt));
        assert_eq!(room.take(4), Ok(4));
    }
}
