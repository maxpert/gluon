//! What the types that compress on several threads share. A *batch* is what a thread takes at a time:
//! the content of one block or of several, whole ones but for the last. After a flush in the middle of a
//! block, it is the rest of that block first, behind the start of it, and it needs the compressor that has
//! written that start. The thread writes the records of the batch, with the hash of each where its check belongs. Whoever puts the batches in order
//! makes checks of the hashes, with one addition for each record.

use super::index::Table;
use super::{
    compress_record, head_bytes, history, int, low32, read_word, record_room, record_size,
    write_head, Chain, FrameOptions, Kind, CHECK, HEAD_MAX, THREADS_LOG2, WORD,
};
use crate::enc::{EncScratch, DIRECT_ROOM};
use crate::frame::index::Place;
use crate::{Compressor, EncoderDict, Error, MAX_BLOCK_SIZE, MAX_DICT_SIZE};

/// The content of a batch, or one block if that is more. Every lock is taken once for each batch, which
/// costs nothing at this size. Larger batches need more memory and are hardly faster.
const BATCH: usize = 64 * 1024;
/// More threads than this count as this many.
const MOST_THREADS: usize = 256;
/// What the system's threads and the lists of batches need on the heap, for each thread.
const THREAD: usize = 4096;

/// How the content of a batch ends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum End {
    /// The frame goes on. The last record is a short one if it is not full.
    Open,
    /// The frame ends, and its length is not declared: if the last record could not have been longer, an
    /// empty end follows, because an [`Encoder`](super::Encoder) has written it before it knew of the end.
    Frame,
    /// The frame ends, and its length is declared: the last record is also the end.
    Sized,
}

/// What is known of the records of a batch.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Packed {
    pub(super) len: usize,
    records: u32,
    /// The sum of the hashes, and of the positions of the records in the batch.
    sum: u32,
}

impl Packed {
    /// Moves `chain` behind the batch without a look at its records. The batch starts at `content`.
    pub(super) fn skip(&self, chain: &mut Chain, content: u64) {
        let each = chain.h.wrapping_add(content as u32);
        chain.before = chain
            .before
            .wrapping_add(self.sum)
            .wrapping_add(each.wrapping_mul(self.records));
    }
}

/// What all batches of a frame have in common.
pub(super) struct Settings {
    pub(super) block_log2: u8,
    pub(super) block: usize,
    /// The content of a full batch.
    pub(super) batch: usize,
    pub(super) checks: bool,
    pub(super) dict: Option<EncoderDict>,
}

impl Settings {
    pub(super) fn new(opts: &FrameOptions, dict: Option<&EncoderDict>) -> Result<Settings, Error> {
        let mut s = Settings::without_dict(opts);
        if let Some(dict) = dict {
            s.block_log2 = opts.log2(THREADS_LOG2, true)?;
            s.block = 1 << s.block_log2;
            s.batch = batch_size(s.block);
            s.dict = Some(dict.clone());
        }
        Ok(s)
    }
    pub(super) fn without_dict(opts: &FrameOptions) -> Settings {
        let block_log2 = opts.block_log2.unwrap_or(THREADS_LOG2);
        let block = 1 << block_log2;
        Settings {
            block_log2,
            block,
            batch: batch_size(block),
            checks: opts.checksum,
            dict: None,
        }
    }
    /// Where the next record is in its block, behind `len` bytes from `start` in a block on, if the content
    /// is flushed there.
    pub(super) fn after_flush(&self, start: usize, len: usize) -> usize {
        match self.dict {
            Some(_) => 0,
            None => (start + len) % self.block,
        }
    }
    pub(super) fn dict_id(&self) -> Option<u32> {
        self.dict.as_ref().map(|d| low32(d.as_bytes()))
    }
    /// The bytes that [`Settings::pack`] needs at most to be fast, for any batch.
    pub(super) fn room(&self) -> usize {
        room(self.batch, self.block)
    }
    /// Compresses `content[start..]` to records at the start of `out`. The bytes before that are the start of
    /// its first block, and `c` has compressed them, and nothing since. It is empty only at the end of a
    /// frame. If `out` is too short for the records, that is [`Error::OutputTooSmall`].
    pub(super) fn pack(
        &self,
        c: &mut Compressor,
        content: &[u8],
        mut start: usize,
        end: End,
        out: &mut [u8],
    ) -> Result<Packed, Error> {
        let first = start;
        debug_assert!(content.len() > first || end != End::Open);
        let mut p = Packed::default();
        let mut at = first;
        loop {
            let room = record_room(self.block, start);
            let len = room.min(content.len() - at);
            let more = at + len < content.len();
            let kind = match end {
                End::Frame | End::Sized if !more && !(end == End::Frame && len == room) => {
                    Kind::Last
                }
                _ if len == record_size(self.block) => Kind::Full,
                _ => Kind::Short,
            };
            let dst = &mut out[p.len..];
            let head = head_bytes(len, kind);
            if dst.len() < head {
                return Err(Error::OutputTooSmall);
            }
            let from = if len > 0 { history(start) } else { 0 };
            let total = if len == 0 {
                0
            } else {
                let (src, dict) = (&content[at - from..at + len], self.dict.as_ref());
                compress_record(c, src, from, kind, self.block, dict, &mut dst[head..])?
            };
            write_head(&mut dst[..head], total, len, kind, from > 0);
            let stored = head + total;
            p.len += stored;
            if self.checks {
                let (record, behind) = dst.split_at_mut(stored);
                let hash = low32(record);
                let to = behind.get_mut(..CHECK).ok_or(Error::OutputTooSmall)?;
                to.copy_from_slice(&hash.to_le_bytes());
                let position = (at - first) as u32;
                p.sum = p.sum.wrapping_add(hash).wrapping_add(position);
                p.len += CHECK;
            }
            p.records += 1;
            at += len;
            start = (start + len) % self.block;
            if !more && (end == End::Open || kind == Kind::Last) {
                return Ok(p);
            }
        }
    }
    /// Goes over `records`, which [`Settings::pack`] wrote and which start at `place`. Turns their hashes
    /// into checks if there is a `chain`, and offers them to the `table` of an index if there is one.
    pub(super) fn walk(
        &self,
        records: &mut [u8],
        place: &mut Place,
        mut chain: Option<&mut Chain>,
        mut table: Option<&mut Table>,
    ) -> Result<(), Error> {
        let mut at = 0;
        while at < records.len() {
            let record = &mut records[at..];
            let (total, kind, joined) = read_word(record)?;
            let head = head_bytes(total, kind);
            let content = match (kind, total) {
                (Kind::Full, _) => record_size(self.block),
                (_, 0) => 0,
                _ => int(&record[WORD..HEAD_MAX]) as usize + 1,
            };
            if let Some(table) = &mut table {
                if place.content > 0 && content > 0 && !joined {
                    table.offer(*place);
                }
            }
            let mut len = head + total;
            if self.checks {
                let check = &mut record[len..len + CHECK];
                if let Some(chain) = &mut chain {
                    let c = chain.add(int(check) as u32, place.content);
                    check.copy_from_slice(&c.to_le_bytes());
                }
                len += CHECK;
            }
            at += len;
            place.content += content as u64;
            place.stored += len as u64;
        }
        Ok(())
    }
}

const fn batch_size(block: usize) -> usize {
    // For `ParCompress`: with this, a point of an index is always the start of a batch.
    const { assert!(Table::GAP == BATCH as u64) };
    if block > BATCH {
        block
    } else {
        BATCH
    }
}

/// Room for the records of a batch, and for the compressor to work in it.
const fn room(batch: usize, block: usize) -> usize {
    // The last record has a longer head, and an empty end can follow. After a flush, the first one has a
    // longer head too.
    let records = batch.div_ceil(record_size(block)) + 1;
    records * (WORD + CHECK) + 2 * (HEAD_MAX - WORD) + batch + DIRECT_ROOM
}

/// The number of threads that the caller gets for `threads`.
pub(super) const fn threads(threads: usize) -> usize {
    clamp(threads, 1, MOST_THREADS)
}

/// How many batches there are at a time. With two for each thread, the threads hardly ever wait for the
/// caller. One thread does everything in turn.
pub(super) const fn batches(threads: usize) -> usize {
    if threads == 1 {
        1
    } else {
        2 * threads
    }
}

/// The most heap memory for this many threads, if each batch needs `more` bytes besides its records.
/// `content` is whether it holds its content too.
pub(super) const fn most_memory(
    block_size: usize,
    dict_len: usize,
    n: usize,
    content: bool,
    more: usize,
) -> usize {
    let block = clamp(block_size, 256, MAX_BLOCK_SIZE);
    let batch = batch_size(block);
    let each = room(batch, block) + more + if content { batch } else { 0 };
    let n = threads(n);
    let scratch = EncScratch::most_bytes(record_size(block), clamp(dict_len, 0, MAX_DICT_SIZE));
    batches(n) * each + n * (scratch + THREAD)
}

const fn clamp(n: usize, least: usize, most: usize) -> usize {
    if n < least {
        least
    } else if n > most {
        most
    } else {
        n
    }
}

/// Runs a function if a panic comes before [`OnPanic::disarm`].
pub(super) struct OnPanic<F: FnMut()>(pub(super) F);

impl<F: FnMut()> OnPanic<F> {
    pub(super) fn disarm(self) {
        core::mem::forget(self);
    }
}
impl<F: FnMut()> Drop for OnPanic<F> {
    fn drop(&mut self) {
        (self.0)()
    }
}

/// For the tests of the threads: compressing a batch that starts with this panics.
#[cfg(test)]
pub(super) const PANIC: &[u8] = b"\xF0panic here\xF1";
#[cfg(test)]
pub(super) fn maybe_panic(content: &[u8]) {
    assert!(!content.starts_with(PANIC), "a test asked for this panic");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checks are the same whether a batch is walked or skipped, and whatever its place is.
    #[test]
    fn skipping_a_batch_gives_its_last_check() {
        let opts = FrameOptions::new().block_size(256).unwrap();
        let s = Settings::without_dict(&opts);
        let mut c = Compressor::new();
        let mut out = vec![0; s.room()];
        let content: Vec<u8> = (0..5000u32)
            .map(|i| (i.wrapping_mul(i) >> 7) as u8)
            .collect();
        for (n, end, records) in [
            (0, End::Frame, 1),
            (0, End::Sized, 1),
            (1, End::Open, 1),
            (256, End::Open, 1),
            (256, End::Frame, 2),
            (256, End::Sized, 1),
            (5000, End::Open, 20),
            (5000, End::Frame, 20),
        ] {
            let p = s.pack(&mut c, &content[..n], 0, end, &mut out).unwrap();
            assert_eq!(p.records, records, "{n} {end:?}");
            let content = u32::MAX as u64 - 700;
            let mut walked = Chain {
                h: 0x9ABC_DEF0,
                before: 77,
            };
            let mut skipped = walked;
            let mut place = Place { content, stored: 9 };
            let r = s.walk(&mut out[..p.len], &mut place, Some(&mut walked), None);
            r.unwrap();
            p.skip(&mut skipped, content);
            assert_eq!(walked.before, skipped.before, "{n} {end:?}");
            assert_eq!(place.content, content + n as u64);
            assert_eq!(place.stored, 9 + p.len as u64);
        }
    }

    /// Exactly the length of the records is enough, and nothing less.
    #[test]
    fn records_need_exactly_their_length() {
        for checks in [false, true] {
            let opts = FrameOptions::new().block_size(256).unwrap();
            let s = Settings::without_dict(&opts.checksum(checks));
            let mut c = Compressor::new();
            let content: Vec<u8> = (0..700u32).map(|i| ((i % 9 * i) >> 5) as u8).collect();
            for end in [End::Open, End::Frame, End::Sized] {
                let mut out = vec![0; s.room()];
                let n = s.pack(&mut c, &content, 0, end, &mut out).unwrap().len;
                let mut exact = vec![0; n];
                assert_eq!(s.pack(&mut c, &content, 0, end, &mut exact).unwrap().len, n);
                assert_eq!(exact, out[..n]);
                for less in 0..n {
                    let r = s.pack(&mut c, &content, 0, end, &mut exact[..less]);
                    assert_eq!(r.err(), Some(Error::OutputTooSmall), "{less} of {n}");
                }
            }
        }
    }
}
