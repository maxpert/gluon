//! What a repair reads of a table, and the tables it writes.
//!
//! [`FrameReader`] gives the rows of one table to the merge. The index and the filter are never read:
//! [`Walk`] finds the frames by themselves.
//!
//! - **A damaged frame** loses all its rows: a lost range from the last key before
//!   it to the first key behind it. Places where a frame may be lost count only if
//!   the table's rows are fewer than its footer, or its manifest record, says. Then
//!   all of them do, also those that only may have held one: nothing says which.
//! - **A damaged end value**, or one whose pieces cannot be found, is a lost value.
//! - **A damaged dictionary** loses the values packed with it: lost values, and the
//!   ranges of their keys.
//! - **Without a footer** the dictionaries cannot be found: where they start, how
//!   long they are and what they hash to stands there alone. So only values that
//!   are not packed, or packed without a dictionary, are salvaged.

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use gluon_simd::Kernels;

use crate::budget::{self, Charge, Ledger};
use crate::compaction::{Background, build_path, table_meta};
use crate::compress::{Codec, ENCODER_CONTEXT_BYTES, TableDict, decoded_room};
use crate::error::{Error, Result};
use crate::frame::PIECE;
use crate::frame::writer::{Given, held_most};
use crate::fs::{Fs, ReadableFile};
use crate::key::{Kind, Seq};
use crate::manifest::{Identity, TableMeta};
use crate::table::salvage::{Gap, MOST, Region, Step, WALK_HELD, Walk};
use crate::table::{TableBuilder, TableOptions};
use crate::table_base::pages::{ObjectIdentity, PAGE_SIZE};
use crate::table_base::sink::FileSink;

use super::{Class, Input, KeyRange, SpotFile, TableRepair, Window, load_dicts};

const PAGE: u64 = PAGE_SIZE as u64;

/// Pages a reader reads at once.
pub(super) const WINDOW: u32 = 16;

// Whatever the walk asks for fits, wherever in a page it starts.
const _: () = assert!(MOST.div_ceil(PAGE_SIZE) < WINDOW as usize);

/// What a reader holds besides its window and its dictionaries.
pub(super) const READER_HELD: u64 = (WALK_HELD + 2 * PIECE) as u64;

/// The most ranges of [`FrameReader::maybe`]: good tables have some too.
const MAYBE_MOST: usize = 256;

/// Where a table has its note, and how many rows.
#[derive(Debug, Clone, Default)]
pub(super) struct FramesIn {
    /// The pages of the note; empty if there is none, or if it was not found.
    pub note: Range<u32>,
    /// The rows the table had.
    pub rows: Option<u64>,
}

/// The pages of the frames, through the window of the reader.
struct Pages<'r> {
    file: &'r SpotFile,
    win: &'r mut Window,
    end: u32,
}

impl Region for Pages<'_> {
    fn bytes(&mut self, at: Range<u64>) -> Result<&[u8]> {
        let lost = || Error::corruption("repair: bytes behind the frames");
        let first = u32::try_from(at.start / PAGE).map_err(|_| lost())?;
        let behind = u32::try_from(at.end.div_ceil(PAGE)).map_err(|_| lost())?;
        let need = behind.checked_sub(first).filter(|_| behind <= self.end);
        self.win
            .ensure(self.file, first, need.ok_or_else(lost)?, self.end)?;
        let from = (at.start % PAGE) as usize;
        let len = (at.end - at.start) as usize;
        self.win.bytes(first, from, from + len).ok_or_else(lost)
    }

    fn file(&self) -> &dyn ReadableFile {
        self.file
    }
}

/// One table as a source of the merge.
pub(super) struct FrameReader {
    pub input: usize,
    pub number: u64,
    file: SpotFile,
    win: Window,
    end: u32,
    walk: Walk,
    /// Slot `s` at `s`; `None`: lost.
    dicts: Vec<Option<TableDict>>,
    /// The rows of the frame, and the current one.
    rows: usize,
    i: usize,
    pub key: Vec<u8>,
    pub seq: Seq,
    pub class: Class,
    /// The unpacked value block that starts at row `block`, whether it did unpack,
    /// and the current value in it.
    block: Option<usize>,
    block_ok: bool,
    unpacked: Vec<u8>,
    value: Range<usize>,
    /// The rows seen, of those the table had.
    seen: u64,
    of: Option<u64>,
    /// The places with damage, where frames are lost.
    gaps: Vec<KeyRange>,
    /// The places that look as if no frame had started there, but may have held one.
    maybe: Vec<KeyRange>,
    /// The current value is lost with its dictionary, and the range of such rows.
    dict_lost: bool,
    lost_run: Option<KeyRange>,
    /// Where the frames end was read in the footer.
    end_known: bool,
    smallest: Option<Vec<u8>>,
    largest: Option<Vec<u8>>,
}

impl FrameReader {
    pub(super) fn open(
        input: usize,
        t: &Input,
        fs: &Arc<dyn Fs>,
        dir: &Path,
        k: &'static Kernels,
    ) -> Result<FrameReader> {
        let file = SpotFile::new(fs.open(&dir.join(&t.name))?);
        let dicts = match &t.footer {
            Some(f) => load_dicts(&file, f, k)?,
            None => vec![Some(TableDict::none())],
        };
        // The planted `RepairTrustsIndex` with a bad index finds no frame.
        let end = if t.index_lost { 0 } else { t.frames_end };
        Ok(FrameReader {
            input,
            number: t.number,
            file,
            win: Window::new(t.window),
            end,
            walk: Walk::new(end, t.frames.note.clone(), t.id.object_id, t.seed, k),
            dicts,
            rows: 0,
            i: 0,
            key: Vec::new(),
            seq: 0,
            class: Class::Tomb,
            block: None,
            block_ok: false,
            unpacked: Vec::with_capacity(decoded_room(PIECE)),
            value: 0..0,
            seen: 0,
            of: t.frames.rows,
            gaps: Vec::new(),
            maybe: Vec::new(),
            dict_lost: false,
            lost_run: None,
            end_known: t.footer.is_some(),
            smallest: t.smallest.clone(),
            largest: t.largest.clone(),
        })
    }

    /// Moves to the next row; `false` at the table's end. Lost ranges go to `rep`.
    pub(super) fn next(&mut self, rep: &mut TableRepair) -> Result<bool> {
        if self.i + 1 < self.rows {
            self.i += 1;
            self.load()?;
            self.note_lost(rep);
            return Ok(true);
        }
        let before = if self.seen > 0 {
            Some(self.key.clone())
        } else {
            self.smallest.clone()
        };
        let mut region = Pages {
            file: &self.file,
            win: &mut self.win,
            end: self.end,
        };
        let gap = match self.walk.next(&mut region)? {
            Step::Frame { gap } => gap,
            Step::End { gap } => {
                self.rows = 0;
                self.finish(before, gap, rep);
                return Ok(false);
            }
        };
        self.rows = self.walk.keys()?.rows();
        self.seen += self.rows as u64;
        (self.i, self.block) = (0, None);
        self.load()?;
        self.note_lost(rep);
        let place = || KeyRange {
            lower: before,
            upper: Some(self.key.clone()),
        };
        match gap {
            Gap::No => {}
            Gap::Maybe => {
                self.maybe.push(place());
                if self.maybe.len() > MAYBE_MOST {
                    join_pairs(&mut self.maybe);
                }
            }
            Gap::Yes => self.gaps.push(place()),
        }
        Ok(true)
    }

    /// Reports what was lost, once every frame was read. `last`: the last key;
    /// `gap`: that behind it.
    fn finish(&mut self, last: Option<Vec<u8>>, gap: Gap, rep: &mut TableRepair) {
        rep.lost_ranges.extend(self.lost_run.take());
        let mut gaps = std::mem::take(&mut self.gaps);
        gaps.append(&mut self.maybe);
        if self.of.is_some_and(|n| self.seen >= n) {
            // Every row was read.
            return;
        }
        // Rows are missing. If the last ones are not, they are in the gaps.
        let more = self.largest.is_none() || last < self.largest || self.seen == 0;
        let behind = match gap {
            Gap::No => false,
            Gap::Maybe => true,
            Gap::Yes => self.end_known,
        };
        let tail = more || gaps.is_empty() || behind;
        rep.lost_ranges.extend(gaps);
        if tail {
            rep.lost_ranges.push(KeyRange {
                lower: last,
                upper: self.largest.clone(),
            });
        }
    }

    /// Reads row `i` of the frame.
    fn load(&mut self) -> Result<()> {
        let kb = self.walk.keys()?;
        let row = kb.row(self.i);
        self.key.clear();
        kb.key_append(self.i, &mut self.key);
        self.seq = row.seq;
        self.value = 0..0;
        self.dict_lost = false;
        let dict = self.dicts.get(usize::from(kb.dict()));
        let dict = dict.and_then(|d| d.as_ref());
        self.class = if row.delete {
            Class::Tomb
        } else if row.end_value {
            self.dict_lost = dict.is_none() && self.walk.end_packed()?;
            if self.dict_lost || !self.walk.end_known()? {
                Class::Lost
            } else {
                Class::End
            }
        } else if row.raw == 0 {
            Class::Value
        } else {
            let b = kb.block_of(self.i);
            if self.block != Some(b.rows.start) {
                self.block_ok = self.walk.block(self.i, dict, &mut self.unpacked)?;
                self.block = Some(b.rows.start);
            }
            if self.block_ok {
                self.value = b.offset..b.offset + row.raw as usize;
                Class::Value
            } else {
                self.dict_lost = true;
                Class::Lost
            }
        };
        Ok(())
    }

    /// The range of rows whose values are lost with their dictionary: extended by
    /// the current one, or closed.
    fn note_lost(&mut self, rep: &mut TableRepair) {
        if !self.dict_lost {
            rep.lost_ranges.extend(self.lost_run.take());
            return;
        }
        let key = Some(self.key.clone());
        match &mut self.lost_run {
            Some(r) => r.upper = key,
            None => {
                self.lost_run = Some(KeyRange {
                    lower: key.clone(),
                    upper: key,
                });
            }
        }
    }

    /// The current value, if it is not an end value.
    pub(super) fn value(&self) -> &[u8] {
        self.unpacked.get(self.value.clone()).unwrap_or(&[])
    }

    /// Checks the end value of the current row, and appends it to `out` if that is
    /// given. `false`: it is damaged.
    pub(super) fn end_value(&mut self, out: Option<&mut Vec<u8>>) -> Result<bool> {
        let slot = self.walk.keys()?.dict();
        let dict = self.dicts.get(usize::from(slot)).and_then(|d| d.as_ref());
        let mut region = Pages {
            file: &self.file,
            win: &mut self.win,
            end: self.end,
        };
        self.walk.read_end(&mut region, dict, out)
    }
}

/// Makes one range of every two neighbours. It names what lies between them too.
fn join_pairs(ranges: &mut Vec<KeyRange>) {
    let mut all = std::mem::take(ranges).into_iter();
    while let Some(mut r) = all.next() {
        if let Some(next) = all.next() {
            r.upper = next.upper;
        }
        ranges.push(r);
    }
}

/// What the writer of an output holds at most, besides its index entries, note and
/// key hashes: `packs`: with an encoder.
pub(super) fn writer_bytes(packs: bool) -> u64 {
    held_most(0) as u64 + if packs { ENCODER_CONTEXT_BYTES } else { 0 }
}

/// A table that a repair writes: as a flush does, under a build name, and
/// on the caller's thread. It trains no dictionary.
pub(super) struct FrameOut {
    id: ObjectIdentity,
    b: TableBuilder<FileSink>,
}

impl FrameOut {
    pub(super) fn create(
        fs: &Arc<dyn Fs>,
        dir: &Path,
        number: u64,
        identity: &Identity,
        packs: bool,
        ledger: &Arc<Ledger>,
    ) -> Result<FrameOut> {
        let id = ObjectIdentity {
            store_uuid: identity.store_uuid,
            origin_shard: identity.origin_shard,
            object_id: number,
            nonce: fs.nonce(),
        };
        let options = TableOptions {
            codec: if packs { Codec::Simdlz } else { Codec::None },
            ..TableOptions::default()
        };
        let sink = FileSink::create(fs, &build_path(dir, number))?;
        let charge = Background(Charge::new(ledger, budget::Kind::Background, 0));
        let b = TableBuilder::new(sink, options, id, None).charged(Box::new(charge));
        Ok(FrameOut { id, b })
    }

    pub(super) fn add(&mut self, key: &[u8], seq: Seq, original: Seq, value: &[u8]) -> Result<()> {
        self.b
            .add_given(key, seq, original, Kind::Value, Given::Bytes(value))
    }

    /// Writes the rest; the file is synced then.
    pub(super) fn finish(self) -> Result<TableMeta> {
        let (sink, meta) = self.b.finish()?;
        drop(sink);
        Ok(table_meta(self.id, meta.pages, &meta.footer, None))
    }
}
