//! The tables that a merge writes.
//!
//! The rows go to the builder that a flush uses ([`TableBuilder`]). A merge
//! differs from a flush in three things:
//!
//! - **The dictionary.** A flush looks at its memtable twice. A merge sees its rows
//!   once, so it keeps the first ones of each output
//!   ([`Buffer`], at most [`compress::PREFIX_BUFFER_BYTES`]), trains on their
//!   values, and then hands them on. The samples are cut and joined as the blocks of
//!   frames are ([`Samples`]), and a dictionary is kept by the rule of every table.
//!   Small outputs that follow each other share one ([`Trained`]).
//! - **The end of an output.** It is cut on the bytes of its frames
//!   ([`FrameOutput::reaches`]).
//! - **Values of more than [`STEP`] bytes** are never held whole. They go from the
//!   input to the builder in steps ([`Steps`]), while their row is added.
//!
//! What it holds is charged as in a flush: the index entries, the note and the
//! filter to the metadata share, all else to the background share.

use std::ops::Range;
use std::sync::Arc;

use crate::budget::{self, Charge, Kind as Share};
use crate::compress::{
    self, Codec, ENC_DICT_BYTES, ENCODER_CONTEXT_BYTES, HELD_OUT_BYTES, KeepScore,
    MAX_TRAIN_SAMPLES, MIN_TRAIN_BYTES, PREFIX_BUFFER_BYTES, PREFIX_BYTES, TRAINER_BYTES,
    TableEncDict, ValueEncoder, decoded_room,
};
use crate::error::{Error, Result};
use crate::frame::writer::{Given, ReadValue};
use crate::frame::{PIECE, SHARE};
use crate::key::{Kind, MAX_KEY_LEN, Seq};
use crate::manifest::TableMeta;
use crate::range_del::FragList;
use crate::table::{TableBuilder, TableOptions};
use crate::table_base::pages::ObjectIdentity;
use crate::table_base::sink::FileSink;
use crate::table_cache::{MetaCharge, TableCache};

use super::encode::{Encode, Shared, Turn, expected_candidates, stored_estimate};
use super::{Background, ENTRY_OVERHEAD, Job, build_path, table_meta};

/// The most bytes of a value that a merge holds: 256 KiB, a multiple of [`PIECE`]. A
/// part of a split merge holds its part of them (`budget::part_step`).
pub(crate) const STEP: usize = 256 << 10;
/// Bytes of a list of the first rows' heads, and of one of their keys.
const ROOM: usize = 64 << 10;
/// The most bytes of first rows.
pub(crate) const FIRST_ROWS: usize = PREFIX_BUFFER_BYTES as usize;
/// Bytes of a list of their values, or one value that has more.
const VALUES: usize = 4 * ROOM;
/// The most a [`Buffer`] holds: its rows, the lists that are being filled, the end of
/// each full list of keys, a list of values that is there twice while its room is cut
/// to size, and the ends of the samples, of which two that touch have more than
/// [`SHARE`] bytes.
pub(crate) const FIRST_HELD: u64 = (FIRST_ROWS
    + 2 * ROOM
    + 2 * VALUES
    + FIRST_ROWS / (ROOM / MAX_KEY_LEN - 1)
    + 4 * (FIRST_ROWS / SHARE + 1) * size_of::<usize>()) as u64;

/// What first rows leave free while the dictionary of the output before is kept to be
/// tried on them: it and the encoder that tries it. So an output holds no more than
/// [`FIRST_HELD`] then either.
const TRY_ROOM: usize = (ENC_DICT_BYTES + ENCODER_CONTEXT_BYTES) as usize;

const _: () = assert!(STEP.is_multiple_of(PIECE));

/// Consecutive tables of at most this many bytes together share a dictionary, as the
/// rows of one table of the default size do. Training costs the same for a table of
/// any size: for one of 2 MiB, more than packing its rows.
pub(crate) const DICT_SPAN: u64 = 64 << 20;

/// The dictionary that an output trained, for the outputs that follow it in the same
/// merge or part.
pub(super) struct Trained {
    dict: Arc<TableEncDict>,
    /// Bytes of the tables written with it.
    stored: u64,
    /// What the dictionary holds.
    charge: Charge,
}

/// The samples of a dictionary, one after the other: values of at most [`SHARE`]
/// bytes joined as a frame joins them, longer ones cut as their blocks are.
#[derive(Default)]
pub(crate) struct Samples {
    pub bytes: Vec<u8>,
    pub ends: Vec<usize>,
}

impl Samples {
    pub(crate) fn iter(&self) -> impl Iterator<Item = &[u8]> {
        let mut from = 0;
        self.ends.iter().map(move |&to| {
            let s = &self.bytes[from..to];
            from = to;
            s
        })
    }

    /// Bytes held.
    fn held(&self) -> usize {
        self.bytes.capacity() + self.ends.capacity() * size_of::<usize>()
    }

    /// Ends the open sample.
    pub(crate) fn cut(&mut self) {
        if self.ends.last().map_or(0, |&e| e) < self.bytes.len() {
            self.ends.push(self.bytes.len());
        }
    }

    /// Bytes of the open sample.
    fn open(&self) -> usize {
        self.bytes.len() - self.ends.last().map_or(0, |&e| e)
    }

    /// Ends the open sample if a value of `len` bytes does not go into it.
    fn next(&mut self, len: usize) {
        if self.open() + len > SHARE {
            self.cut();
        }
    }

    /// Adds `value`, or as many of its pieces as `cap` bytes in all leave room for.
    /// Returns the bytes taken.
    pub(crate) fn add(&mut self, value: &[u8], cap: usize) -> usize {
        self.next(value.len());
        let before = self.bytes.len();
        for part in value.chunks(PIECE) {
            if self.bytes.len() + part.len() > cap {
                break;
            }
            self.bytes.extend_from_slice(part);
            if value.len() > SHARE {
                self.cut();
            }
        }
        self.bytes.len() - before
    }

    /// Adds a whole value of `len` bytes that `read` gives.
    fn add_read(&mut self, len: usize, read: ReadValue<'_>) -> Result<()> {
        self.next(len);
        for at in (0..len).step_by(PIECE) {
            let from = self.bytes.len();
            self.bytes.resize(from + PIECE.min(len - at), 0);
            read(at, &mut self.bytes[from..])?;
            if len > SHARE {
                self.cut();
            }
        }
        Ok(())
    }

    /// [`keep`] of the samples in one list.
    pub(crate) fn keep(
        &self,
        dict: Arc<TableEncDict>,
        min: usize,
        all: impl FnOnce(&KeepScore) -> u64,
    ) -> Result<Option<Arc<TableEncDict>>> {
        keep(std::slice::from_ref(self), dict, min, all)
    }

    /// [`train`] and [`keep`].
    pub(crate) fn dictionary(
        &self,
        min: usize,
        all: impl FnOnce(&KeepScore) -> u64,
    ) -> Result<Option<Arc<TableEncDict>>> {
        match train(std::slice::from_ref(self), min) {
            Some(dict) => self.keep(Arc::new(dict), min, all),
            None => Ok(None),
        }
    }
}

/// The samples to train on, and the last ones, which decide.
fn split(lists: &[Samples]) -> (Vec<&[u8]>, Vec<&[u8]>) {
    let mut samples: Vec<&[u8]> = lists.iter().flat_map(Samples::iter).collect();
    let (mut held_out, mut from) = (0, samples.len());
    while from > 0 && held_out + samples[from - 1].len() <= HELD_OUT_BYTES {
        from -= 1;
        held_out += samples[from].len();
    }
    let test = samples.split_off(from);
    samples.truncate(MAX_TRAIN_SAMPLES);
    (samples, test)
}

/// A dictionary trained on the samples. A training error gives none.
fn train(lists: &[Samples], min: usize) -> Option<TableEncDict> {
    compress::train(&split(lists).0, min).ok().flatten()
}

/// `dict`, if it saves more than it costs by the rule every table has. `all`: the
/// bytes of values that the table will have.
fn keep(
    lists: &[Samples],
    dict: Arc<TableEncDict>,
    min: usize,
    all: impl FnOnce(&KeepScore) -> u64,
) -> Result<Option<Arc<TableEncDict>>> {
    let test = split(lists).1;
    let score = compress::score_dictionary(&mut ValueEncoder::new()?, &dict, &test, min);
    let keep = score.keep(dict.as_bytes().len(), all(&score));
    Ok(keep.then_some(dict))
}

/// The first rows of an output, until its dictionary is decided. They lie in lists that
/// never grow, so none is there twice, and each goes once its rows are handed on.
#[derive(Default)]
struct Buffer {
    rows: Vec<Vec<Row>>,
    keys: Vec<Vec<u8>>,
    /// The values, one behind the other, cut into samples. A new list starts with a
    /// sample.
    values: Vec<Samples>,
    /// Rows, and the bytes of their keys and values.
    count: usize,
    key_bytes: usize,
    value_bytes: usize,
    /// Bytes that the full lists of values hold.
    full: usize,
}

/// A row of a [`Buffer`] whose key and value lie behind those of the row before.
struct Row {
    seq: Seq,
    original: Seq,
    /// At most `MAX_VALUE_LEN` and `MAX_KEY_LEN`.
    value: u32,
    key: u16,
    kind: Kind,
}

impl Buffer {
    /// Bytes of its rows, as every estimate of an output counts them.
    fn raw(&self) -> usize {
        self.count * ENTRY_OVERHEAD as usize + self.key_bytes + self.value_bytes
    }

    /// Bytes held.
    fn held(&self) -> usize {
        (self.rows.len() + self.keys.len()) * ROOM
            + self.full
            + self.values.last().map_or(0, |v| v.held())
    }

    /// What counts to [`FIRST_ROWS`], with a row more of `key` and `value` bytes.
    fn used_with(&self, key: usize, value: usize) -> usize {
        let used = self.count * size_of::<Row>() + self.key_bytes + self.value_bytes;
        used + size_of::<Row>() + key + value
    }

    /// Ends the open sample.
    fn cut(&mut self) {
        if let Some(v) = self.values.last_mut() {
            v.cut();
        }
    }

    /// Adds a row but for its value, and gives the list for that; `None`, and nothing is
    /// added, if the row would pass [`FIRST_ROWS`].
    fn add(&mut self, key: &[u8], row: Row) -> Option<&mut Samples> {
        let value = row.value as usize;
        if self.used_with(key.len(), value) > FIRST_ROWS {
            return None;
        }
        self.count += 1;
        self.key_bytes += key.len();
        self.value_bytes += value;
        match self.rows.last_mut().filter(|r| r.len() < r.capacity()) {
            Some(rows) => rows.push(row),
            None => {
                let mut rows = Vec::with_capacity(ROOM / size_of::<Row>());
                rows.push(row);
                self.rows.push(rows);
            }
        }
        match (self.keys.last_mut()).filter(|k| k.capacity() - k.len() >= key.len()) {
            Some(keys) => keys.extend_from_slice(key),
            None => {
                let mut keys = Vec::with_capacity(ROOM);
                keys.extend_from_slice(key);
                self.keys.push(keys);
            }
        }
        // A sample has room for all of it once it is started.
        let need = value.max(SHARE);
        let fits = self.values.last_mut().is_some_and(|v| {
            v.next(value);
            v.open() > 0 || v.bytes.capacity() - v.bytes.len() >= need
        });
        if !fits {
            if let Some(v) = self.values.last_mut() {
                v.bytes.shrink_to_fit();
                self.full += v.held();
            }
            self.values.push(Samples {
                bytes: Vec::with_capacity(need.max(VALUES)),
                ends: Vec::new(),
            });
        }
        self.values.last_mut()
    }
}

/// Gives the bytes of some lists back, piece by piece as they were added. Each list goes
/// when the next one starts.
struct Parts<I> {
    lists: I,
    now: Vec<u8>,
    at: usize,
}

impl<I: Iterator<Item = Vec<u8>>> Parts<I> {
    fn new(lists: I) -> Parts<I> {
        Parts {
            lists,
            now: Vec::new(),
            at: 0,
        }
    }

    fn next(&mut self, n: usize) -> Result<&[u8]> {
        while n > 0
            && self.at == self.now.len()
            && let Some(l) = self.lists.next()
        {
            (self.now, self.at) = (l, 0);
        }
        let from = self.at;
        self.at += n;
        (self.now.get(from..self.at)).ok_or_else(|| Error::corruption("first rows without bytes"))
    }
}

/// The steps in which a long value goes from an input to an output.
pub(super) struct Steps {
    buf: Vec<u8>,
    /// The most bytes read at once.
    step: usize,
    /// The place in the value of the first byte of `buf`.
    from: usize,
    charge: Charge,
    /// The last value could not be read: the input is damaged, not the output.
    failed: bool,
}

impl Steps {
    /// Steps of `step` bytes, a multiple of [`PIECE`].
    pub(super) fn new(job: &Job<'_>, step: usize) -> Steps {
        Steps {
            buf: Vec::new(),
            step,
            from: 0,
            charge: Charge::new(job.tables.ledger(), Share::Background, 0),
            failed: false,
        }
    }

    /// Gives `add` a value of `len` bytes as a function that reads it front to back.
    /// `next` appends the bytes from the place it is given on, at most to the end of
    /// the range.
    pub(super) fn give<T>(
        &mut self,
        len: usize,
        mut next: impl FnMut(Range<usize>, &mut Vec<u8>) -> Result<()>,
        add: impl FnOnce(Given<'_>) -> Result<T>,
    ) -> Result<T> {
        let Steps {
            buf,
            step,
            from,
            charge,
            failed,
        } = self;
        buf.clear();
        // With the unpacker's room, so that it does not double.
        let room = decoded_room(len.min(*step));
        if buf.capacity() < room {
            buf.reserve_exact(room);
        }
        *from = 0;
        let mut read = |at: usize, out: &mut [u8]| -> Result<()> {
            let mut done = 0;
            while done < out.len() {
                let place = at + done;
                if place >= *from + buf.len() {
                    buf.clear();
                    *from = place;
                    let r = next(place..len.min(place + *step), buf);
                    charge.set(buf.capacity() as u64);
                    if r.is_err() || buf.is_empty() {
                        *failed = true;
                        r?;
                        return Err(Error::corruption("a value that ends too early"));
                    }
                }
                let here = buf.get(place - *from..).unwrap_or_default();
                let n = here.len().min(out.len() - done);
                out[done..done + n].copy_from_slice(&here[..n]);
                done += n;
            }
            Ok(())
        };
        add(Given::Read(len, &mut read))
    }

    /// Before a value: nothing failed yet.
    pub(super) fn reset(&mut self) {
        self.failed = false;
    }

    /// Whether the value given last could not be read.
    pub(super) fn failed(&self) -> bool {
        self.failed
    }
}

/// The size of an output, from rows alone and never from how far the encoders are, so
/// that the tables do not depend on the threads.
#[derive(Debug, Default)]
struct Size {
    /// Bytes of the file up to a mark, and what the rows in them count for.
    stored: u64,
    of: u64,
    /// What the rows before the next mark count for.
    mark: u64,
    /// What all rows count for.
    raw: u64,
}

impl Size {
    /// The bytes of the file once all rows are in it, if they pack as those before
    /// them did. `unknown`: for rows that count for 1, before any is written.
    fn likely(&self, unknown: u64) -> u64 {
        let left = self.raw.saturating_sub(self.of);
        let more = match self.of {
            0 => left.saturating_mul(unknown),
            of => {
                let more = u128::from(left) * u128::from(self.stored) / u128::from(of);
                u64::try_from(more).unwrap_or(u64::MAX)
            }
        };
        self.stored.saturating_add(more)
    }
}

/// A table being written by a merge.
pub(super) struct FrameOutput {
    id: ObjectIdentity,
    options: TableOptions,
    encode: Option<Encode>,
    tables: Arc<TableCache>,
    form: (u64, Option<Seq>),
    /// What the parts of a split merge share.
    shared: Option<Arc<Shared>>,
    /// Distinct user keys added.
    keys: u64,
    size: Size,
    /// The first rows, with the file that waits for them.
    first: Option<(FileSink, Buffer)>,
    /// The dictionary of the output before it, until this one's is decided.
    before: Option<Trained>,
    /// Its own one, and the bytes of the tables before it that have it too.
    dict: Option<(Arc<TableEncDict>, u64)>,
    /// Once they are written.
    builder: Option<TableBuilder<FileSink>>,
    range_dels: Option<Arc<FragList>>,
    /// The first rows, the trainer and the dictionary.
    charge: Charge,
    /// The part's turn to hold the most, while it has it. Last: the next part gets it once
    /// all else is gone.
    turn: Option<Turn>,
}

/// The bytes of values that a table which starts with `first` will have, for
/// [`keep`]. `all`: it has no other rows.
fn expected(first: &Buffer, encode: &Encode, all: bool) -> impl FnOnce(&KeepScore) -> u64 {
    let (raw, values) = (first.raw() as u64, first.value_bytes as u64);
    let target = encode.target_stored;
    move |score| {
        let stored = stored_estimate(raw, values, score);
        expected_candidates(values, stored, target, all)
    }
}

fn ended() -> Error {
    Error::InvalidArgument("a table after an error".into())
}

impl FrameOutput {
    /// Creates table `number` under its `build-` name. `before`: what
    /// [`FrameOutput::finish`] gave for the output before it.
    pub(super) fn create(
        job: &Job<'_>,
        number: u64,
        form: (u64, Option<Seq>),
        shared: Option<&Arc<Shared>>,
        before: Option<Trained>,
    ) -> Result<FrameOutput> {
        let id = ObjectIdentity {
            store_uuid: job.identity.store_uuid,
            origin_shard: job.identity.origin_shard,
            object_id: number,
            nonce: job.fs.nonce(),
        };
        let sink = FileSink::create(job.fs, &build_path(job.dir, number))?;
        let encode = job.encode.clone();
        let mut out = FrameOutput {
            id,
            options: TableOptions {
                codec: encode.as_ref().map_or(Codec::None, |_| Codec::Simdlz),
                ..TableOptions::default()
            },
            encode,
            tables: Arc::clone(job.tables),
            form,
            shared: shared.cloned(),
            turn: None,
            keys: 0,
            size: Size::default(),
            first: None,
            before: before.filter(|t| t.stored.saturating_add(job.table_bytes) <= DICT_SPAN),
            dict: None,
            builder: None,
            range_dels: None,
            charge: Charge::new(job.tables.ledger(), Share::Background, 0),
        };
        if out.encode.as_ref().is_some_and(|e| e.dictionaries) {
            out.first = Some((sink, Buffer::default()));
        } else {
            out.builder = Some(out.build(sink, None));
        }
        Ok(out)
    }

    fn build(&self, sink: FileSink, dict: Option<Arc<TableEncDict>>) -> TableBuilder<FileSink> {
        let working = Charge::new(self.tables.ledger(), Share::Background, 0);
        let kept = MetaCharge::in_cache(&self.tables);
        let pool = self.encode.as_ref().and_then(|e| e.pool.clone());
        let threads = pool.as_ref().map_or(1, |p| p.threads());
        let parts = self.shared.as_ref().map_or(1, |s| s.parts());
        let k = gluon_simd::kernels();
        let mut b = TableBuilder::with_pool(sink, self.options, self.id, dict, pool, k)
            .limit_encoders(budget::part_encoders(threads, parts))
            .charged_apart(Box::new(Background(working)), Box::new(kept));
        b.set_form(self.form.0, self.form.1);
        b
    }

    /// Waits for the turn, if the output is one of a part and does not have it.
    fn take_turn(&mut self) {
        if self.turn.is_none() {
            self.turn = self.shared.as_ref().map(Shared::turn);
        }
    }

    /// Whether the output may hold the hashes of its keys only with the turn.
    fn needs_turn(&self) -> bool {
        (self.shared.as_ref()).is_some_and(|s| self.keys > s.waits().free_keys())
    }

    /// Distinct user keys added.
    pub(super) fn keys(&self) -> u64 {
        self.keys
    }

    /// Adds a row stored at `seq` that was written at `original`.
    pub(super) fn add(
        &mut self,
        key: &[u8],
        (seq, original): (Seq, Seq),
        kind: Kind,
        value: Given<'_>,
        new_key: bool,
    ) -> Result<()> {
        let len = value.len();
        self.keys += u64::from(new_key);
        self.size.raw += ENTRY_OVERHEAD + (key.len() + len) as u64;
        if let Some((_, first)) = &mut self.first {
            if self.before.is_some() && first.used_with(key.len(), len) > FIRST_ROWS - TRY_ROOM {
                // Few values among many bytes: too little to try it on, and no room.
                self.before = None;
            }
            let row = Row {
                seq,
                original,
                value: len as u32,
                key: key.len() as u16,
                kind,
            };
            if let Some(values) = first.add(key, row) {
                match value {
                    Given::Bytes(v) => {
                        values.add(v, usize::MAX);
                    }
                    Given::Read(len, read) => values.add_read(len, read)?,
                }
                let held = first.held() as u64;
                self.charge.set(held);
                // Enough to see whether the dictionary at hand fits these rows.
                if self.before.is_some() && first.value_bytes >= HELD_OUT_BYTES {
                    self.reuse()?;
                }
                return Ok(());
            }
            self.start(false)?;
        }
        if new_key && self.needs_turn() {
            self.take_turn();
        }
        let b = self.builder.as_mut().ok_or_else(ended)?;
        b.add_given(key, seq, original, kind, value)
    }

    /// Takes the dictionary of the output before it, if the first rows say that it saves
    /// more than it costs here too. If not, this output trains its own.
    fn reuse(&mut self) -> Result<()> {
        let (Some(before), Some((_, first))) = (self.before.take(), &mut self.first) else {
            return Ok(());
        };
        let Trained {
            dict,
            stored,
            charge,
        } = before;
        let encode = self.encode.as_ref().ok_or_else(ended)?;
        first.cut();
        let held = first.held() as u64;
        self.charge.set(held + ENCODER_CONTEXT_BYTES);
        let expected = expected(first, encode, false);
        let kept = keep(&first.values, dict, encode.min_value_bytes, expected)?;
        let dict_bytes = kept.as_ref().map_or(0, |_| ENC_DICT_BYTES);
        self.charge.set(held + dict_bytes);
        drop(charge);
        if let Some(dict) = kept {
            self.dict = Some((dict, stored));
            self.start(false)?;
        }
        Ok(())
    }

    /// Decides about the dictionary and hands the first rows on. `all`: the table has
    /// no others.
    fn start(&mut self, all: bool) -> Result<()> {
        if self.first.is_none() {
            return Ok(());
        }
        // Few rows or none: the dictionary of the output before is not needed.
        self.before = None;
        // Unless every part has room for the trainer, or for its first rows and a
        // builder, one part at a time has it.
        if self.shared.as_ref().is_some_and(|s| s.waits().to_train()) {
            self.take_turn();
        }
        let Some((sink, mut first)) = self.first.take() else {
            return Ok(());
        };
        let encode = self.encode.as_ref().ok_or_else(ended)?;
        let held = first.held() as u64;
        first.cut();
        let dict = if let Some((dict, _)) = &self.dict {
            Some(Arc::clone(dict))
        } else if first.value_bytes < MIN_TRAIN_BYTES {
            None
        } else {
            let min = encode.min_value_bytes;
            let trained = {
                #[cfg(test)]
                let _in = match &self.shared {
                    Some(s) => s.trains()?,
                    None => None,
                };
                // With the trainer's copy of the samples.
                let copy = first.value_bytes.min(PREFIX_BYTES) as u64;
                self.charge.set(held + copy + TRAINER_BYTES);
                let trained = train(&first.values, min);
                // The encoder that scores.
                self.charge
                    .set(held + ENC_DICT_BYTES + ENCODER_CONTEXT_BYTES);
                trained
            };
            let expected = expected(&first, encode, all);
            match trained {
                Some(dict) => keep(&first.values, Arc::new(dict), min, expected)?,
                None => None,
            }
        };
        if let (Some(dict), None) = (&dict, &self.dict) {
            self.dict = Some((Arc::clone(dict), 0));
        }
        let dict_bytes = dict.as_ref().map_or(0, |_| ENC_DICT_BYTES);
        self.charge.set(held + dict_bytes);
        let mut b = self.build(sink, dict);
        let Buffer {
            rows, keys, values, ..
        } = first;
        let mut keys = Parts::new(keys.into_iter());
        let mut values = Parts::new(values.into_iter().map(|v| v.bytes));
        // A list of rows is larger than the hashes of their keys, which come instead.
        for r in rows.into_iter().flatten() {
            let given = Given::Bytes(values.next(r.value as usize)?);
            let key = keys.next(r.key.into())?;
            b.add_given(key, r.seq, r.original, r.kind, given)?;
        }
        drop((keys, values));
        self.charge.set(dict_bytes);
        self.builder = Some(b);
        if !self.needs_turn() {
            self.turn = None;
        }
        Ok(())
    }

    /// Whether the frames, with `pending` more bytes, reach `table_bytes`.
    ///
    /// The size is an estimate from a mark ([`FrameWriter::mark`]), and marks follow
    /// each other every `table_bytes / 8` of rows. So rows that pack worse than those
    /// before them are noticed after twice that much and a lot. The lots before a mark
    /// are written by then, unless the table is small for the number of encoders. All
    /// encoders are waited for only when the estimate says that this is the end.
    ///
    /// [`FrameWriter::mark`]: crate::frame::writer::FrameWriter::mark
    pub(super) fn reaches(&mut self, table_bytes: u64, pending: u64) -> Result<bool> {
        if self.size.raw - self.size.mark >= table_bytes / 8
            && let Some(b) = &mut self.builder
        {
            (self.size.stored, self.size.of) = (b.marked()?, self.size.mark);
            self.size.mark = self.size.raw.saturating_sub(b.mark());
        }
        // A row takes at most about twice what it counts for: one of just above half
        // a page that does not pack.
        if self.size.likely(2).saturating_add(pending) < table_bytes {
            return Ok(false);
        }
        if self.first.is_some() {
            if self.size.raw.saturating_add(pending) < table_bytes {
                return Ok(false);
            }
            self.start(false)?;
        }
        let b = self.builder.as_mut().ok_or_else(ended)?;
        self.size.mark = self.size.raw.saturating_sub(b.mark());
        (self.size.stored, self.size.of) = (b.marked()?, self.size.mark);
        Ok(self.size.likely(1).saturating_add(pending) >= table_bytes)
    }

    /// The table's range tombstones.
    pub(super) fn range_dels(&mut self, list: Arc<FragList>) {
        self.range_dels = Some(list);
    }

    /// Writes the rest of the table and syncs the file. Also gives its dictionary for
    /// the next output.
    pub(super) fn finish(mut self) -> Result<(TableMeta, Option<Trained>)> {
        self.start(true)?;
        let mut b = self.builder.take().ok_or_else(ended)?;
        let list = self.range_dels.take();
        if let Some(l) = &list {
            b.range_dels(Arc::clone(l))?;
        }
        let (sink, meta) = b.finish()?;
        drop(sink);
        let f = &meta.footer;
        let meta = table_meta(self.id, meta.pages, f, list.as_deref());
        let trained = self.dict.take().map(|(dict, stored)| Trained {
            dict,
            stored: stored.saturating_add(meta.size),
            // It holds nothing else any more.
            charge: self.charge,
        });
        Ok((meta, trained))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// First rows in lists give the samples of the same values in one piece, and come
    /// back as they were added. Whatever their sizes, they hold at most [`FIRST_HELD`].
    #[test]
    fn first_rows_in_lists_are_those_in_one_piece() {
        /// The bytes of the key and of the value of a row.
        type Size = fn(usize) -> (usize, usize);
        let sizes: [(&str, Size); 7] = [
            ("small", |i| (16, 200 + i % 300)),
            ("tombstones", |_| (MAX_KEY_LEN, 0)),
            ("tiny", |i| (3, i % 3)),
            ("a page", |i| (20, SHARE - 1 + i % 3)),
            ("pieces", |i| (20, i * 7_919 % (3 * PIECE))),
            ("more than a list", |i| (20, VALUES - 1 + i % 3)),
            ("mixed", |i| {
                let value = [0, 100, 5_000, 300_000, 60][i % 5];
                (1 + i % MAX_KEY_LEN, value)
            }),
        ];
        for (name, size) in sizes {
            let row = |i: usize| {
                let (k, v) = size(i);
                (vec![i as u8; k], vec![(i / 7) as u8; v])
            };
            let (mut b, mut one) = (Buffer::default(), Samples::default());
            let mut n = 0;
            loop {
                let (key, value) = row(n);
                let head = Row {
                    seq: n as Seq,
                    original: 0,
                    value: value.len() as u32,
                    key: key.len() as u16,
                    kind: Kind::Value,
                };
                let Some(values) = b.add(&key, head) else {
                    break;
                };
                if n.is_multiple_of(2) {
                    values.add(&value, usize::MAX);
                } else {
                    let read = &mut |at: usize, out: &mut [u8]| {
                        out.copy_from_slice(&value[at..at + out.len()]);
                        Ok(())
                    };
                    values.add_read(value.len(), read).unwrap();
                }
                one.add(&value, usize::MAX);
                n += 1;
                assert!(b.held() as u64 <= FIRST_HELD, "{name}: {}", b.held());
                // So what they leave of their most is there for other things.
                let slack = FIRST_HELD as usize - FIRST_ROWS;
                let used = b.used_with(0, 0) - size_of::<Row>();
                assert!(b.held() <= used + slack, "{name}: {} of {used}", b.held());
            }
            one.cut();
            b.values.last_mut().unwrap().cut();
            assert!(
                b.values.iter().flat_map(Samples::iter).eq(one.iter()),
                "{name}"
            );
            assert_eq!(b.value_bytes, one.bytes.len());
            assert!(
                b.raw() + n * 8 + 2 * MAX_KEY_LEN + 2 * VALUES > FIRST_ROWS,
                "{name}"
            );
            let mut keys = Parts::new(b.keys.into_iter());
            let mut values = Parts::new(b.values.into_iter().map(|v| v.bytes));
            for (i, r) in b.rows.into_iter().flatten().enumerate() {
                let (key, value) = row(i);
                assert_eq!(r.seq, i as Seq);
                assert_eq!(keys.next(r.key.into()).unwrap(), key, "{name}: {i}");
                assert!(
                    values.next(r.value as usize).unwrap() == value,
                    "{name}: {i}"
                );
            }
            assert!(keys.next(1).is_err() && values.next(1).is_err());
        }
    }
}
