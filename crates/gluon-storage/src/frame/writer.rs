//! Rows in, frames out.
//!
//! 1. Rows fill a [`Lot`]. A full one goes to an encoder, which turns it into
//!    finished frames ([`super::lot`]).
//! 2. The [`Sequencer`] takes the lots in order. It knows the place of each frame
//!    in the file, so it completes the headers, writes the pages, and gathers the
//!    index and the note.
//! 3. A value above [`LOT`] is a stream: once all lots before it are written, its
//!    pieces go to the encoders in groups, and behind the last frame.
//!
//! Every lot starts on a new page, and nothing in it depends on another one, so the
//! file does not depend on the number of encoders.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

use gluon_simd::Kernels;

use crate::compress::{EncodeJob, EncodePool, TableEncDict, ValueEncoder};
use crate::error::{Error, Result};
use crate::key::{Kind, MAX_KEY_LEN, MAX_SEQ, MAX_VALUE_LEN, Seq, key_hash};
use crate::page::{ObjectIdentity, PAGE_SIZE, PageBuf};
use crate::table::{FrameRefs, put_record, room};
use crate::table_base::sink::{DRAIN_PAGES, PageSink};

use super::encode::RowRef;
use super::lot::{Ctx, End, Framed, GROUP, LOT, Lot, OUT_HELD, ROWS_HELD, SCRATCH};
use super::value::{EndValue, LIST, SUM, list_len, piece_seed, pieces, pieces_of, put_list};
use super::{PIECE, corrupt, header};

/// Pages that go to the sink at once.
const RUN: usize = 2 * DRAIN_PAGES;

/// The key of the last row, and that of a value above [`LOT`] with the lengths of
/// its pieces.
const ROW_HELD: usize = 2 * MAX_KEY_LEN + MAX_VALUE_LEN.div_ceil(PIECE) * size_of::<u16>();

/// The most a [`FrameWriter`] holds with a pool of `threads` encoders, or without
/// one (0), but for the encoders and [`FrameWriter::kept_bytes`]: the rows of two lots
/// more than there are encoders, the frames of all but the one being filled, what
/// the encoders work on, a run of pages, and [`ROW_HELD`].
pub(crate) const fn held_most(threads: usize) -> usize {
    let (lots, outs, runs) = match threads {
        0 => (1, 1, 1),
        n => (n + 2, n + 1, n),
    };
    lots * ROWS_HELD + outs * OUT_HELD + runs * SCRATCH + RUN * PAGE_SIZE + ROW_HELD
}

// The limits that `tests/frame_memory.rs` measures against.
const _: () = assert!(
    held_most(1) <= 4_204_919
        && held_most(2) <= 4_803_235
        && held_most(4) <= 7_023_867
        && held_most(8) <= 11_514_283
);

/// A value that is read piece by piece while a table is built, front to back.
pub trait ValueSource: Send + std::fmt::Debug {
    /// Bytes of the value.
    fn len(&self) -> usize;
    /// Whether the value is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Fills `out` with the bytes from `at` on; `at + out.len() <= len()`.
    fn read_at(&self, at: usize, out: &mut [u8]) -> Result<()>;
}

impl ValueSource for Vec<u8> {
    fn len(&self) -> usize {
        Vec::len(self)
    }
    fn read_at(&self, at: usize, out: &mut [u8]) -> Result<()> {
        out.copy_from_slice(&self[at..at + out.len()]);
        Ok(())
    }
}

/// Fills a buffer with the bytes of a value from a place on. It is asked for them
/// front to back.
pub(crate) type ReadValue<'v> = &'v mut dyn FnMut(usize, &mut [u8]) -> Result<()>;

/// A value given to the builder.
pub(crate) enum Given<'v> {
    Bytes(&'v [u8]),
    /// One of this many bytes, read while the row is added.
    Read(usize, ReadValue<'v>),
}

impl Given<'_> {
    pub(crate) fn len(&self) -> usize {
        match self {
            Given::Bytes(b) => b.len(),
            Given::Read(len, _) => *len,
        }
    }
}

/// What the finished frames leave for the rest of the table.
#[derive(Debug, Default)]
pub(crate) struct Totals {
    /// The entries of the index.
    pub refs: FrameRefs,
    /// The records of the note; to be written if `end_values > 0`.
    pub note: Vec<u8>,
    /// Pages written.
    pub pages: u32,
    pub end_values: u64,
    /// Bytes of the end values.
    pub end_raw: u64,
    /// Unpacked bytes of all packed value blocks and pieces.
    pub packed_raw: u64,
    /// Whether anything is packed, a key block too.
    pub packed: bool,
    /// Value blocks of all frames, without the end values.
    pub blocks: u32,
}

impl Totals {
    /// Bytes of the index entries and the note.
    pub(crate) fn memory_bytes(&self) -> usize {
        self.refs.memory_bytes() + self.note.capacity()
    }
}

/// The value above [`LOT`] behind the last frame.
#[derive(Debug)]
struct Stream {
    row: Vec<u8>,
    seq: Seq,
    raw: u32,
    same_key: bool,
    /// Its place in its first page, and that of the frame in the file.
    start: u16,
    at: u64,
    rows: usize,
    blocks: usize,
    lens: Vec<u16>,
}

/// Puts frames one behind the other into the file.
#[derive(Debug)]
struct Sequencer<S: PageSink> {
    sink: S,
    seed: u64,
    k: &'static Kernels,
    /// The dictionary slot of all frames.
    slot: u8,
    /// Pages that wait for the sink. The last one is not complete unless `at` is
    /// the start of a page.
    pages: Vec<PageBuf>,
    /// The place in the file up to which all is written.
    at: u64,
    /// The frame whose first page is not complete yet.
    open: Option<u64>,
    stream: Option<Stream>,
    /// The frame with the last record of the note, counted from 1.
    noted: usize,
    totals: Totals,
}

impl<S: PageSink> Sequencer<S> {
    /// The page at `at`, which is not complete.
    fn page(&mut self) -> Result<&mut PageBuf> {
        if self.at.is_multiple_of(PAGE_SIZE as u64) {
            self.pages.push([0; PAGE_SIZE]);
        }
        self.pages.last_mut().ok_or_else(|| corrupt("no open page"))
    }

    /// Goes on by `n` bytes in the open page.
    fn advance(&mut self, n: usize) -> Result<()> {
        self.at += n as u64;
        if self.at.is_multiple_of(PAGE_SIZE as u64) {
            if let Some(at) = self.open.take()
                && let Some(p) = self.pages.last_mut()
            {
                header::seal(p, at, self.seed, self.k)?;
            }
            if self.pages.len() >= RUN {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if !self.pages.is_empty() {
            self.sink.append_pages(&self.pages)?;
            self.pages.clear();
        }
        Ok(())
    }

    fn write(&mut self, mut b: &[u8]) -> Result<()> {
        while !b.is_empty() {
            let from = (self.at % PAGE_SIZE as u64) as usize;
            let (now, later) = b.split_at(b.len().min(PAGE_SIZE - from));
            self.page()?[from..from + now.len()].copy_from_slice(now);
            self.advance(now.len())?;
            b = later;
        }
        Ok(())
    }

    /// Leaves zeros up to the place `to`.
    fn skip(&mut self, to: u64) -> Result<()> {
        while self.at < to {
            let page_end = (self.at + 1).next_multiple_of(PAGE_SIZE as u64);
            self.page()?;
            self.advance((page_end.min(to) - self.at) as usize)?;
        }
        Ok(())
    }

    /// Takes the next lot or group of pieces.
    fn take(&mut self, lot: &Lot) -> Result<()> {
        self.totals.packed_raw += lot.packed_raw;
        self.totals.packed |= lot.packed;
        if lot.group {
            return self.take_pieces(lot);
        }
        let first = self.at;
        let mut out = &lot.out[..];
        for f in &lot.frames {
            let (keys, body, list);
            (keys, out) = out.split_at(f.keys.into());
            (body, out) = out.split_at(f.body as usize);
            (list, out) = out.split_at(f.list.into());
            let at = first + u64::from(f.at);
            if self.at != at {
                return Err(corrupt("a frame at another place than its lot says"));
            }
            let slot = self.slot;
            header::put(self.page()?, at, keys, f.keys_raw.into(), slot)?;
            self.open = Some(at);
            self.advance(header::LEN + keys.len())?;
            self.write(body)?;
            let row = lot.last_row(f);
            if let Some(end @ End { stream: true, .. }) = f.value {
                self.stream = Some(Stream {
                    row: row.key.to_vec(),
                    seq: row.seq,
                    raw: row.raw,
                    same_key: end.same_key,
                    start: end.at,
                    at,
                    rows: f.rows.into(),
                    blocks: f.blocks.into(),
                    lens: Vec::with_capacity(pieces_of(row.raw as usize)),
                });
                return Ok(());
            }
            let end = first + u64::from(f.end);
            self.skip(end - u64::from(f.list))?;
            self.write(list)?;
            self.count((at, end), (row.key, row.seq), f)?;
            if let Some(end) = f.value {
                let slot = self.slot;
                self.note(&EndValue {
                    at: end.at,
                    raw: row.raw,
                    same_key: end.same_key,
                    dict: slot,
                    lens: &lot.lens[f.lens.start.into()..f.lens.end.into()],
                });
            }
        }
        Ok(())
    }

    fn count(&mut self, places: (u64, u64), last: (&[u8], Seq), f: &Framed) -> Result<()> {
        self.totals.blocks += u32::from(f.blocks);
        (self.totals.refs).push(places, last, f.blocks.into(), f.rows.into())
    }

    /// Adds the end value of the last frame to the note.
    fn note(&mut self, end: &EndValue<'_>) {
        let t = &mut self.totals;
        let frame = t.refs.rows();
        // A record; the number of frames in front takes at most 5 bytes.
        room(&mut t.note, 5 + 7 + 2 * end.lens.len());
        put_record(&mut t.note, frame - self.noted, end);
        self.noted = frame;
        t.end_values += 1;
        t.end_raw += u64::from(end.raw);
    }

    fn take_pieces(&mut self, lot: &Lot) -> Result<()> {
        let mut out = &lot.out[..];
        for &len in &lot.lens {
            let (sum, stored);
            (sum, out) = out.split_at(SUM);
            (stored, out) = out.split_at(len.into());
            let Some(s) = &mut self.stream else {
                return Err(corrupt("pieces without a value"));
            };
            s.lens.push(len);
            let page_end = (s.at / PAGE_SIZE as u64 + 1) * PAGE_SIZE as u64;
            let with_sum = pieces(self.at, page_end, &[len]).any(|p| p.sum);
            if with_sum {
                self.write(sum)?;
            }
            self.write(stored)?;
        }
        Ok(())
    }

    /// Ends the value whose pieces are all written.
    fn end_stream(&mut self) -> Result<()> {
        let Some(s) = self.stream.take() else {
            return Err(corrupt("no value to end"));
        };
        // The next frame is one of another lot, so it starts on a page.
        let list = list_len(s.raw as usize) as u64;
        let end = (self.at + list).next_multiple_of(PAGE_SIZE as u64);
        self.skip(end - list)?;
        let mut b = Vec::with_capacity(list as usize);
        let seed = piece_seed(self.seed, key_hash(&s.row), s.seq, LIST);
        put_list(&s.lens, seed, &mut b);
        self.write(&b)?;
        self.totals.blocks += s.blocks as u32;
        (self.totals.refs).push((s.at, end), (&s.row, s.seq), s.blocks, s.rows)?;
        let slot = self.slot;
        self.note(&EndValue {
            at: s.start,
            raw: s.raw,
            same_key: s.same_key,
            dict: slot,
            lens: &s.lens,
        });
        Ok(())
    }

    /// Bytes held, but for the index entries and the note.
    fn held(&self) -> usize {
        let stream = self.stream.as_ref();
        self.pages.capacity() * PAGE_SIZE
            + stream.map_or(0, |s| s.row.capacity() + 2 * s.lens.capacity())
    }
}

/// A lot that an encoder is done with.
type Done = (u64, Lot, Result<()>);

/// The lots on their way to the encoders and back. Without a pool the caller's
/// thread encodes them.
struct Lots {
    pool: Option<Arc<EncodePool>>,
    /// The most encoders that work on its lots at once.
    encoders: usize,
    job: u64,
    ctx: Arc<Ctx>,
    enc: Option<ValueEncoder>,
    /// Lots sent, and lots given to the sequencer.
    sent: u64,
    given: u64,
    done: BTreeMap<u64, (Lot, Result<()>)>,
    reply: (Sender<Done>, Receiver<Done>),
    spare: Vec<Lot>,
}

impl Lots {
    /// The most that may be on their way.
    fn window(&self) -> u64 {
        self.pool.as_ref().map_or(1, |_| self.encoders as u64 + 1)
    }

    fn waiting(&self) -> u64 {
        self.sent - self.given
    }

    /// An empty lot.
    fn fresh(&mut self) -> Lot {
        self.spare.pop().unwrap_or_else(Lot::new)
    }

    /// Sends `lot`; `stream`: the hash and sequence number of the value whose
    /// pieces it holds, and the first piece.
    fn send(&mut self, mut lot: Lot, stream: Option<((u64, Seq), usize)>) {
        // So only lots on their way need room for frames, and one never gets new room
        // while an empty one has some.
        if !lot.has_out()
            && let Some(s) = self.spare.iter_mut().find(|s| s.has_out())
        {
            lot.swap_out(s);
        }
        let ticket = self.sent;
        self.sent += 1;
        let run = move |lot: &mut Lot, ctx: &Ctx, enc: &mut Option<ValueEncoder>| match stream {
            Some((row, no)) => lot.run_pieces(ctx, enc, row, no),
            None => lot.run(ctx, enc),
        };
        let Some(pool) = &self.pool else {
            let got = run(&mut lot, &self.ctx, &mut self.enc);
            self.done.insert(ticket, (lot, got));
            return;
        };
        let (ctx, reply) = (Arc::clone(&self.ctx), self.reply.0.clone());
        let job: EncodeJob = Box::new(move |enc| {
            let got = catch_unwind(AssertUnwindSafe(|| run(&mut lot, &ctx, enc)));
            let got = got.unwrap_or_else(|_| {
                *enc = None;
                Err(invalid("an encode worker panicked while it made frames"))
            });
            // Before the reply: a table with all its replies is the only one left
            // that holds its dictionary.
            drop(ctx);
            // A table that failed no longer listens.
            let _ = reply.send((ticket, lot, got));
        });
        if let Err(job) = pool.submit_job(self.job, job) {
            // The pool is shut down.
            job(&mut self.enc);
        }
    }

    /// The next lot in order; `wait`: if it is on its way, waits for it.
    fn next(&mut self, wait: bool) -> Result<Option<Lot>> {
        loop {
            if let Some((lot, got)) = self.done.remove(&self.given) {
                self.given += 1;
                return got.map(|()| Some(lot));
            }
            if self.waiting() == 0 {
                return Ok(None);
            }
            // This end holds a sender, so the channel never closes.
            let got = if wait {
                self.reply.1.recv().ok()
            } else {
                self.reply.1.try_recv().ok()
            };
            let Some((ticket, lot, result)) = got else {
                return Ok(None);
            };
            self.done.insert(ticket, (lot, result));
        }
    }

    /// Bytes held. A lot on its way counts with all it can hold, and as many of them
    /// as there are encoders with what these work on.
    fn held(&self) -> usize {
        let waiting = self.waiting() as usize;
        waiting * (ROWS_HELD + OUT_HELD)
            + waiting.min(self.encoders) * SCRATCH
            + self.spare.iter().map(|l| l.held()).sum::<usize>()
            + self.enc.as_ref().map_or(0, ValueEncoder::memory_bytes)
    }
}

impl Drop for Lots {
    fn drop(&mut self) {
        if let Some(p) = &self.pool {
            p.withdraw(self.job);
        }
    }
}

impl std::fmt::Debug for Lots {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lots").finish_non_exhaustive()
    }
}

/// The builder of a table's frames.
#[derive(Debug)]
pub(crate) struct FrameWriter<S: PageSink> {
    seq: Sequencer<S>,
    lots: Lots,
    /// The lot that takes rows.
    lot: Option<Lot>,
    /// If the last row changed what the builder holds: the most of
    /// [`FrameWriter::working_bytes`] meanwhile.
    changed: Option<usize>,
    last_key: Vec<u8>,
    last_seq: Option<Seq>,
    /// [`FrameWriter::mark`]: the lots sent before it, and the bytes of the file with
    /// them, once they are written.
    mark: (u64, u64),
}

fn invalid(msg: &str) -> Error {
    Error::InvalidArgument(msg.into())
}

impl<S: PageSink> FrameWriter<S> {
    /// `pack`: whether blocks are packed at all; `dict`: the dictionary for all
    /// value blocks.
    pub(crate) fn new(
        sink: S,
        id: ObjectIdentity,
        k: &'static Kernels,
        pack: bool,
        dict: Option<Arc<TableEncDict>>,
        pool: Option<Arc<EncodePool>>,
    ) -> FrameWriter<S> {
        let seed = id.seed();
        FrameWriter {
            seq: Sequencer {
                sink,
                seed,
                k,
                slot: u8::from(dict.is_some()),
                pages: Vec::with_capacity(RUN),
                at: 0,
                open: None,
                stream: None,
                noted: 0,
                totals: Totals::default(),
            },
            lots: Lots {
                encoders: pool.as_ref().map_or(1, |p| p.threads()),
                job: pool.as_ref().map_or(0, |p| p.job()),
                pool,
                ctx: Arc::new(Ctx { seed, pack, dict }),
                enc: None,
                sent: 0,
                given: 0,
                done: BTreeMap::new(),
                reply: channel(),
                spare: Vec::new(),
            },
            lot: None,
            changed: None,
            last_key: Vec::with_capacity(MAX_KEY_LEN),
            last_seq: None,
            mark: (0, 0),
        }
    }

    /// At most `n` encoders of the pool work for it at once, and it holds no more than
    /// with a pool of `n` ([`held_most`]). Changes no byte. Before the first row.
    pub(crate) fn limit_encoders(&mut self, n: usize) {
        self.lots.encoders = self.lots.encoders.min(n.max(1));
    }

    /// Marks the end of the last lot that was sent, in place of the mark before.
    /// Returns the bytes of the rows behind it ([`Lot::raw`]). Changes no byte.
    pub(crate) fn mark(&mut self) -> u64 {
        // The place is that of the mark if no lot is on its way.
        self.mark = (self.lots.sent, self.seq.at);
        self.lot.as_ref().map_or(0, |l| l.raw() as u64)
    }

    /// The bytes of the file up to the mark. Waits only for the lots before it. The
    /// same with any number of encoders, however far they are.
    pub(crate) fn marked(&mut self) -> Result<u64> {
        self.changed = None;
        while self.lots.given < self.mark.0 {
            self.write_next(true)?;
        }
        Ok(self.mark.1)
    }

    /// Whether the next row may be this one; true if its key is that of the
    /// last row.
    pub(crate) fn check(&self, key: &[u8], seq: Seq, kind: Kind, len: usize) -> Result<bool> {
        if key.len() > MAX_KEY_LEN || len > MAX_VALUE_LEN || seq > MAX_SEQ {
            return Err(invalid("frame: a key, value or sequence number too large"));
        }
        if kind == Kind::Tombstone && len > 0 {
            return Err(invalid("frame: a tombstone with a value"));
        }
        match self.last_seq {
            None => Ok(false),
            Some(last) => match self.last_key.as_slice().cmp(key) {
                std::cmp::Ordering::Less => Ok(false),
                std::cmp::Ordering::Equal if seq < last => Ok(true),
                _ => Err(invalid("frame: a row out of order")),
            },
        }
    }

    /// Adds a row that [`FrameWriter::check`] allowed, with its answer. After
    /// an error the builder must not be used.
    pub(crate) fn add(
        &mut self,
        key: &[u8],
        hash: u64,
        seq: Seq,
        kind: Kind,
        value: Given<'_>,
        same_key: bool,
    ) -> Result<()> {
        self.changed = None;
        let len = value.len();
        if let Some(full) = self.lot.take_if(|l| !l.takes(key.len(), len)) {
            self.send(full, None)?;
        }
        let lot = match &mut self.lot {
            Some(l) => l,
            None => {
                let l = self.lots.fresh();
                let l = self.lot.insert(l);
                self.changed = self.changed.or(Some(0));
                l
            }
        };
        let row = RowRef {
            key,
            seq,
            delete: kind == Kind::Tombstone,
            // At most `MAX_VALUE_LEN`.
            raw: len as u32,
        };
        self.last_key.clear();
        self.last_key.extend_from_slice(key);
        self.last_seq = Some(seq);
        if len > LOT {
            lot.add(&row, same_key);
            self.stream((hash, seq), value)?;
        } else {
            match value {
                Given::Bytes(v) => lot.add_with(&row, same_key, v),
                Given::Read(_, read) => {
                    let out = lot.add(&row, same_key);
                    for (i, piece) in out.chunks_mut(PIECE).enumerate() {
                        read(i * PIECE, piece)?;
                    }
                }
            }
        }
        if self.changed.is_some() {
            self.changed = self.changed.max(Some(self.working_bytes()));
        }
        Ok(())
    }

    /// Sends a lot once there is room for it on the way, and writes what is
    /// finished.
    fn send(&mut self, lot: Lot, stream: Option<((u64, Seq), usize)>) -> Result<()> {
        // Before it is sent: its frames go where those of a lot that is written were.
        while self.lots.waiting() >= self.lots.window() {
            self.write_next(true)?;
        }
        self.lots.send(lot, stream);
        let held = self.working_bytes();
        self.changed = self.changed.max(Some(held));
        // Without a pool the lot is done.
        while self.write_next(self.lots.pool.is_none())? {}
        Ok(())
    }

    /// Writes the next lot, if it is there.
    fn write_next(&mut self, wait: bool) -> Result<bool> {
        let Some(mut lot) = self.lots.next(wait)? else {
            return Ok(false);
        };
        self.seq.take(&lot)?;
        if self.lots.given == self.mark.0 {
            self.mark.1 = self.seq.at;
        }
        debug_assert!(lot.held() <= ROWS_HELD + OUT_HELD, "{}", lot.held());
        lot.clear();
        self.lots.spare.push(lot);
        self.changed = self.changed.max(Some(self.working_bytes()));
        Ok(true)
    }

    /// Writes all that was sent.
    fn drain(&mut self) -> Result<()> {
        while self.lots.waiting() > 0 {
            self.write_next(true)?;
        }
        Ok(())
    }

    /// Writes the frame of the last row and its value.
    fn stream(&mut self, row: (u64, Seq), mut value: Given<'_>) -> Result<()> {
        if let Some(lot) = self.lot.take() {
            self.send(lot, None)?;
        }
        self.drain()?;
        for at in (0..value.len()).step_by(GROUP) {
            let mut lot = self.lots.fresh();
            let raw = lot.pieces(GROUP.min(value.len() - at));
            match &mut value {
                Given::Bytes(v) => raw.copy_from_slice(&v[at..at + raw.len()]),
                Given::Read(_, read) => {
                    for (i, piece) in raw.chunks_mut(PIECE).enumerate() {
                        read(at + i * PIECE, piece)?;
                    }
                }
            }
            self.send(lot, Some((row, at / PIECE)))?;
        }
        self.drain()?;
        self.seq.end_stream()
    }

    /// Whether the last row changed what the builder holds; if it did, the most of
    /// [`FrameWriter::working_bytes`] meanwhile.
    pub(crate) fn changed(&self) -> Option<usize> {
        self.changed
    }

    /// Bytes of the index entries and the note, which grow with the table and are
    /// held until it is finished. They never shrink.
    pub(crate) fn kept_bytes(&self) -> usize {
        self.seq.totals.memory_bytes()
    }

    /// Bytes the builder holds now besides [`FrameWriter::kept_bytes`]; at most
    /// [`held_most`] and the encoder of a builder without a pool.
    pub(crate) fn working_bytes(&self) -> usize {
        self.seq.held()
            + self.lots.held()
            + self.lot.as_ref().map_or(0, |l| l.held())
            + self.last_key.capacity()
    }

    /// The key of the last row.
    pub(crate) fn last_key(&self) -> &[u8] {
        &self.last_key
    }

    /// Writes what is left.
    pub(crate) fn finish(mut self) -> Result<(S, Totals)> {
        if let Some(lot) = self.lot.take().filter(|l| !l.is_empty()) {
            self.send(lot, None)?;
        }
        self.drain()?;
        self.seq.flush()?;
        let mut totals = self.seq.totals;
        totals.pages = u32::try_from(self.seq.at / PAGE_SIZE as u64)
            .map_err(|_| invalid("the table passes 2^32 pages"))?;
        Ok((self.seq.sink, totals))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table_base::sink::MemSink;

    const ID: ObjectIdentity = ObjectIdentity {
        store_uuid: *b"frame-table-test",
        origin_shard: 0,
        object_id: 1,
        nonce: 2,
    };

    /// A mark gives the same place with any number of encoders, also if lots behind it
    /// are written, and the rows behind it count for their real bytes.
    #[test]
    fn a_mark_does_not_depend_on_the_encoders() {
        let run = |threads: usize| {
            let pool = (threads > 0).then(|| Arc::new(EncodePool::start(threads).unwrap()));
            let k = gluon_simd::kernels();
            let mut w = FrameWriter::new(MemSink::default(), ID, k, true, None, pool);
            let (mut got, mut raw, mut before) = (Vec::new(), 0, 0);
            for i in 0..60_000u32 {
                let key = i.to_be_bytes();
                let v = [i as u8; 60];
                let v = Given::Bytes(&v[..i as usize % 60]);
                raw += 16 + 4 + v.len() as u64;
                w.add(&key, key_hash(&key), 1, Kind::Value, v, false)
                    .unwrap();
                if i % 3_000 == 0 {
                    got.push((w.marked().unwrap(), before));
                    let behind = w.mark();
                    before = raw - behind;
                    if w.lots.sent == 0 {
                        assert_eq!(behind, raw);
                    }
                }
            }
            got
        };
        let want = run(0);
        assert!(want.last().unwrap().0 > 0, "{want:?}");
        assert!(want.is_sorted(), "{want:?}");
        for threads in [1, 4] {
            assert_eq!(run(threads), want, "{threads} encoders");
        }
    }

    /// A lot that makes its encoder panic is an error for the builder, and the
    /// encoders go on with other tables. Every wait of the builder is for a reply,
    /// which must come.
    #[test]
    fn an_encoder_that_panics_is_an_error() {
        let (done, wait) = channel();
        let test = std::thread::spawn(move || {
            for threads in [1, 4] {
                let pool = Arc::new(EncodePool::start(threads).unwrap());
                let writer = || {
                    let (id, k) = (ID, gluon_simd::kernels());
                    let pool = Some(Arc::clone(&pool));
                    FrameWriter::new(MemSink::default(), id, k, true, None, pool)
                };
                let v = [7; 6000];
                let add = |w: &mut FrameWriter<MemSink>, i: u32| {
                    let key = i.to_be_bytes();
                    w.add(
                        &key,
                        key_hash(&key),
                        1,
                        Kind::Value,
                        Given::Bytes(&v),
                        false,
                    )
                };
                // While rows are added, and at the end.
                for (rows, damaged) in [(4000, 200), (100, 99)] {
                    let mut w = writer();
                    let mut got = Ok(());
                    for i in 0..rows {
                        got = add(&mut w, i);
                        if got.is_err() {
                            break;
                        }
                        if i == damaged {
                            w.lot.as_mut().unwrap().damage();
                        }
                    }
                    let e = match got {
                        Err(e) => e,
                        Ok(()) => w.finish().unwrap_err(),
                    };
                    assert!(e.to_string().contains("panicked"), "{e}");
                }
                let mut w = writer();
                (0..1000).for_each(|i| add(&mut w, i).unwrap());
                assert!(w.finish().unwrap().1.pages > 0);
            }
            done.send(()).unwrap();
        });
        let got = wait.recv_timeout(std::time::Duration::from_secs(60));
        assert!(got.is_ok(), "hangs or fails");
        test.join().unwrap();
    }
}
