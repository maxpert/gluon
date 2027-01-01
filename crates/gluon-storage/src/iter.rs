//! Merging iteration over memtables and tables.
//!
//! A [`MergingIter`] merges sorted sources (memtables, single tables, and
//! levels of non-overlapping tables) into one stream in internal order:
//! user key ascending, then seq descending. Scans ([`scan`]) and compaction
//! both read through it; a scan then keeps, per user key, the newest version
//! at or below its snapshot and skips tombstones.
//!
//! - **Lending sources.** A source does not hand out owned entries. It steps
//!   ([`Source::advance`]) and lends its current entry: the user key from a
//!   buffer the source owns and reuses (a table iterator decodes the key into
//!   it; a memtable cursor copies a refill's entries into flat buffers), the
//!   value straight from the cached block or the memtable cursor's buffer. A
//!   scan copies only the pairs it returns; hidden, shadowed and deleted
//!   entries are passed over in place, and nothing is allocated per entry.
//! - **Prefix-keyed selection.** The merge keeps one [`Head`] per source:
//!   its current key's 8-byte big-endian prefix ([`key_prefix`]), the key's
//!   length and the seq. Two heads compare by prefix first; on a tie, by
//!   the length if either key is at most 8 bytes long, else by the key
//!   bytes from byte 8 on through `Kernels::mismatch`; then by seq,
//!   descending. That is exactly `cmp_internal` (see
//!   `memtable::cmp_prefixed` for why). Equal internal keys, which unique
//!   seqs rule out, go to the earlier (newer) source.
//! - **Selection structure.** A loser tree: after a step, only the
//!   stepped source's path to the root is replayed. Up to
//!   [`LINEAR_MAX_SOURCES`] sources (measured: 1) a linear pass over the
//!   heads instead. Both pick the least head under the same total order,
//!   so they agree exactly.
//! - **One source left.** A source with no entry left, or none below the upper
//!   bound, is finished until the next seek. While one source is left a step
//!   moves it with no selection, and a scan whose last source is a table or a
//!   level reads that one's entries directly ([`Source::rest`]).
//! - **Reverse.** A merge positioned by [`MergingIter::seek_rev`] or
//!   [`MergingIter::seek_rev_before`] yields internal keys in reverse: user
//!   key descending, then seq ascending. The selection is the same loser tree
//!   (or linear pass) over the same heads, with the order reversed by a const
//!   generic on the compare, so the forward path pays nothing for it.
//!   A merge does not turn round in place: a direction change is a re-seek of
//!   every source (`DbIter` does it). Each source steps back on its own: a
//!   memtable cursor by reverse refills, a table by its frames backwards
//!   (and a shell by its index level 0 pages backwards), a level by its tables
//!   from last to first.

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use gluon_simd::Kernels;

use crate::bounds::handle_bounds;
use crate::cache::Pages;
use crate::db::{RangeBuf, TableHandle, Version};
use crate::error::{Error, Result};
use crate::key::{Kind, Seq};
use crate::memtable::{MemCell, MemRange, Memtable, Moved, Place, key_prefix};
use crate::pinned::PinnedRows;
use crate::planted::{Canary, planted};
use crate::range_del::SpanCursor;
use crate::table::{EndAt, How, TableIter};
#[cfg(test)]
use crate::table_base::scan::Entry;
use crate::table_base::scan::{BOUND_PAGES, BoundKey, READAHEAD_PAGES, ReadAhead, Room};
use crate::table_cache::LoadedTable;

/// Bytes of a key its head's prefix holds.
const PREFIX_LEN: usize = 8;

/// Most sources merged by a linear pass over the heads; with more, the
/// merge uses a loser tree. Measured, the crossover is below 2: the tree
/// is never slower, so every merge of two or more sources uses it, and the
/// linear pass is left for a single source (where both are trivial) and
/// as the tree's oracle in the tests.
///
/// - **Microbenchmark** (`iter::tests::selection_crossover`, ignored; run
///   it with `--release --ignored --nocapture`): `k` interleaved
///   memtables, so the winner changes at every step, with keys that tie
///   on their 8-byte prefix (every compare goes on to `mismatch`) and keys
///   whose prefix decides. Apple M-series, NEON, a loaded machine; ns per
///   merged entry, linear / tree. Prefix ties: k = 2: 98 / 90, 3: 118 /
///   99, 4: 116 / 94, 5: 127 / 91, 8: 172 / 98, 12: 229 / 116, 16: 289 /
///   113. Prefix decides: k = 2: 75 / 68, 3: 77 / 70, 4: 81 / 68, 5: 86 /
///   73, 8: 90 / 75, 12: 98 / 78, 16: 112 / 77.
/// - **End to end** (`tests/scan_merge_bench.rs`, 1M keys, YCSB E scans):
///   ns per scan with the linear pass for up to 5 sources against the
///   tree: 3 sources 8,366 / 7,976, 4: 10,115 / 8,954, 5: 12,758 / 10,330.
///
/// The reason is not specific to this machine: a step of the linear pass
/// costs `k - 1` head compares and the tree's replay at most
/// `ceil(log2 k)`, which is equal at `k = 2` and fewer above, and a head
/// compare (a prefix tie, then an indirect `mismatch` call) costs more
/// than the replay's bookkeeping.
pub(crate) const LINEAR_MAX_SOURCES: usize = 1;

/// The value of a source's current entry ([`Source::value`]). A large value (over
/// 64 KiB, which a table keeps apart) is not read as the source steps, and is a
/// variant of its own, so no caller can take it for an empty one.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Val<'s> {
    Bytes(&'s [u8]),
    /// The end value of a frame, unread.
    End(EndAt<'s>),
}

impl Val<'_> {
    /// The value's bytes in a buffer of their own, a large one read straight
    /// into it.
    #[inline]
    fn into_vec(self) -> Result<Vec<u8>> {
        match self {
            Val::Bytes(b) => Ok(b.to_vec()),
            Val::End(b) => {
                let mut out = Vec::new();
                b.append_to(&mut out)?;
                Ok(out)
            }
        }
    }

    /// [`Val::into_vec`], for the unit tests.
    #[cfg(test)]
    fn to_vec(self) -> Vec<u8> {
        self.into_vec().expect("a value that reads")
    }
}

/// One run of entries in internal order.
pub(crate) enum Source<'a> {
    /// A memtable, streamed from its range cursor. An iterator's becomes
    /// `Table` once the memtable is handed over to its table
    /// ([`Source::follow`]), and keeps how to read that one.
    Mem(MemRange, Option<Over<'a>>),
    /// One table.
    Table(TableSource<'a>),
    /// A level of non-overlapping tables sorted by key, read one at a time.
    Level(LevelIter<'a>),
}

impl fmt::Debug for Source<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Source::Mem(..) => f.write_str("Source::Mem"),
            Source::Table(_) => f.write_str("Source::Table"),
            Source::Level(l) => write!(f, "Source::Level({} tables)", l.tables.get().len()),
        }
    }
}

/// How a long-lived iterator (`DbIter`) reads its sources, and so the table
/// that replaces a memtable's: through `pages` if the store has a cache, else
/// from the files, in a user scan's adaptive reads with no limit hint. It makes
/// each source where the caller keeps it, one at a time.
#[derive(Debug, Clone)]
pub(crate) struct Over<'a> {
    pub pages: Option<&'a Pages>,
    /// The reader's lower bound, which bounds the reads in reverse of tables of
    /// frames.
    pub lower: Option<BoundKey<'a>>,
    /// The reader's upper bound, exclusive. A source that takes keys ahead relies on it.
    pub upper: Option<BoundKey<'a>>,
    /// `IterOptions::keys_only`: the sources decode no packed value and point
    /// to no large one (the keys are still read).
    pub keys_only: bool,
    /// `IterOptions::whole_range`: the reader reads up to its upper bound.
    pub whole_range: bool,
}

/// What a reader's rows lie between, for the sizes of its reads.
#[derive(Debug, Clone, Default)]
struct Bounds<'a> {
    lower: Option<BoundKey<'a>>,
    /// Exclusive.
    upper: Option<BoundKey<'a>>,
}

impl<'a> Over<'a> {
    fn reads(&self) -> Reads {
        if self.whole_range {
            Reads::Whole
        } else {
            Reads::Scan
        }
    }

    /// One table as its own source, loaded now.
    pub(crate) fn table(&self, h: &Arc<TableHandle>) -> Result<Source<'a>> {
        Ok(Source::Table(self.source(h)?))
    }

    /// Level `level` of `version` as one source that owns the version: for a
    /// reader that owns its pin.
    pub(crate) fn level(&self, version: &Arc<Version>, level: usize) -> Source<'a> {
        let tables = LevelTables::Owned(Arc::clone(version), level);
        Source::Level(LevelIter::new(
            tables,
            self.pages,
            self.reads(),
            self.bounds(),
            self.keys_only,
        ))
    }

    /// What `cell` holds: the memtable, or already the table its flush wrote.
    /// Positioned as [`Source::mem`].
    pub(crate) fn cell(&self, cell: &Arc<MemCell>) -> Result<Source<'a>> {
        let table = match &**cell.place() {
            Place::Mem(_) => None,
            Place::Table(t) => Some(Arc::clone(t)),
        };
        match table {
            Some(t) => self.table(&t),
            None => Ok(Source::Mem(MemCell::range(cell), Some(self.clone()))),
        }
    }

    fn bounds(&self) -> Bounds<'a> {
        Bounds {
            lower: self.lower.clone(),
            upper: self.upper.clone(),
        }
    }

    fn source(&self, h: &Arc<TableHandle>) -> Result<TableSource<'a>> {
        let t = h.table()?;
        let (pages, keys_only) = (self.pages, self.keys_only);
        let bounds = self.bounds();
        Ok(TableSource::new(t, pages, self.reads(), bounds, keys_only))
    }
}

/// Where a merge's step failed: the source's index (newest first, as the merge
/// lists them) and, for a level source, the file number of the table it was
/// reading, or loading, when the step failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fault {
    pub source: usize,
    pub table: Option<u64>,
}

impl<'a> Source<'a> {
    /// The [`Fault`] of a step of this source (source `i`) that just failed. A
    /// level source's table is the one it reads (`next - 1` while `live`: a
    /// step within it failed) or the one it was loading (`next`:
    /// `LevelIter::open` failed before it moved `next` on). Read only on an
    /// error path.
    pub(crate) fn fault(&self, i: usize) -> Fault {
        let table = match self {
            Source::Level(l) => {
                let at = if l.live {
                    l.next.checked_sub(1)
                } else {
                    Some(l.next)
                };
                at.and_then(|at| l.tables.get().get(at))
                    .map(|h| h.meta.number)
            }
            Source::Mem(..) | Source::Table(_) => None,
        };
        Fault { source: i, table }
    }

    /// A memtable source, positioned before the memtable's first entry. It
    /// reads nothing until the first step, so a seek right after costs
    /// only the seek.
    pub(crate) fn mem(mem: &Arc<Memtable>) -> Source<'a> {
        Source::Mem(mem.range(b""), None)
    }

    /// A step of a memtable source, either way, returned false. If its
    /// memtable was handed over to the table its flush wrote, this becomes a
    /// source over that table, on the entry the step was to reach. On an error
    /// it stays as it was, and a seek tries again.
    #[cold]
    #[inline(never)]
    fn follow(&mut self) -> Result<bool> {
        let Source::Mem(m, Some(over)) = self else {
            return Ok(false);
        };
        let Some(at) = m.moved() else {
            return Ok(false);
        };
        let mut t = over.source(&at.table)?;
        let live = t.resume(&at)?;
        *self = Source::Table(t);
        Ok(live)
    }

    /// Positions the source so that the next step reaches its first entry
    /// whose user key is `>= key`. No entry is current until then. Any
    /// source can be moved so on its own, forward or back, at any time
    /// ([`MergingIter::seek`] moves them all; a range tombstone's skip-to-key
    /// would move one, then replay the selection).
    fn seek(&mut self, key: &[u8]) -> Result<()> {
        match self {
            Source::Mem(m, _) => {
                // The cursor seeks in the skiplist on its next refill;
                // nothing before `key` is read or copied.
                m.seek(key);
                Ok(())
            }
            Source::Table(t) => t.it.seek(key),
            Source::Level(l) => l.seek(key),
        }
    }

    /// Steps to the next entry; `Ok(false)` at the end.
    #[inline]
    fn advance(&mut self) -> Result<bool> {
        match self {
            Source::Mem(m, _) => {
                if m.advance() {
                    return Ok(true);
                }
                self.follow()
            }
            Source::Table(t) => t.it.step(&mut t.cur),
            Source::Level(l) => l.advance(),
        }
    }

    /// Steps past every remaining version of the current user key, to the
    /// first entry with a larger one; `Ok(false)` at the end.
    fn skip_user_key(&mut self) -> Result<bool> {
        match self {
            Source::Mem(m, _) => {
                if m.skip_user_key() {
                    return Ok(true);
                }
                self.follow()
            }
            Source::Table(t) => t.it.skip(&mut t.cur),
            Source::Level(l) => l.skip_user_key(),
        }
    }

    /// Positions the source so that the next [`Source::prev`] reaches its last
    /// entry whose user key is `<= key` (its last entry if `None`). No entry
    /// is current until then.
    fn seek_rev(&mut self, key: Option<&[u8]>) -> Result<()> {
        match self {
            Source::Mem(m, _) => {
                match key {
                    Some(k) => m.seek_rev(k),
                    None => m.seek_to_last(),
                }
                Ok(())
            }
            Source::Table(t) => match key {
                Some(k) => t.it.seek_for_prev(k),
                None => t.it.seek_to_last(),
            },
            Source::Level(l) => l.seek_rev(key),
        }
    }

    /// As [`Source::seek_rev`], on the last entry whose user key is
    /// `< key` (a direction switch).
    fn seek_rev_before(&mut self, key: &[u8]) -> Result<()> {
        match self {
            Source::Mem(m, _) => {
                m.seek_rev_before(key);
                Ok(())
            }
            Source::Table(t) => t.it.seek_before(key),
            Source::Level(l) => l.seek_rev_before(key),
        }
    }

    /// Steps back to the previous entry; `Ok(false)` before the first.
    #[inline]
    fn prev(&mut self) -> Result<bool> {
        match self {
            Source::Mem(m, _) => {
                if m.prev() {
                    return Ok(true);
                }
                self.follow()
            }
            Source::Table(t) => t.it.step_back(&mut t.cur),
            Source::Level(l) => l.prev(),
        }
    }

    /// Steps back past every remaining version of the current user key,
    /// to the last entry with a smaller one; `Ok(false)` before the first.
    fn skip_user_key_back(&mut self) -> Result<bool> {
        match self {
            Source::Mem(m, _) => {
                if m.skip_user_key_back() {
                    return Ok(true);
                }
                self.follow()
            }
            Source::Table(t) => t.it.skip_back(&mut t.cur),
            Source::Level(l) => l.skip_user_key_back(),
        }
    }

    /// The next read starts again at one frame (a direction switch).
    fn restart_read_ahead(&mut self) {
        match self {
            Source::Table(t) => t.it.restart_read_ahead(),
            Source::Level(l) => {
                if let Some(it) = l.it.as_mut() {
                    it.restart_read_ahead();
                }
            }
            Source::Mem(..) => {}
        }
    }

    /// The current entry's user key, valid until the next step.
    #[inline(always)]
    pub(crate) fn key(&self) -> &[u8] {
        match self {
            Source::Mem(m, _) => m.key(),
            Source::Table(t) => &t.cur.key,
            Source::Level(l) => {
                if l.live {
                    &l.cur.key
                } else {
                    &[]
                }
            }
        }
    }

    /// [`key_prefix`] of the current entry's user key.
    #[inline]
    fn prefix(&self) -> u64 {
        match self {
            // Kept from the skiplist node; not recomputed.
            Source::Mem(m, _) => m.prefix(),
            _ => key_prefix(self.key()),
        }
    }

    /// The current entry's seq.
    #[inline]
    pub(crate) fn seq(&self) -> Seq {
        match self {
            Source::Mem(m, _) => m.seq(),
            Source::Table(t) => t.cur.seq,
            Source::Level(l) => l.cur.seq,
        }
    }

    /// The current entry's kind.
    #[inline]
    pub(crate) fn kind(&self) -> Kind {
        match self {
            Source::Mem(m, _) => m.kind(),
            Source::Table(t) => t.cur.kind,
            Source::Level(l) => l.cur.kind,
        }
    }

    /// Bytes of buffers the source holds: its read-ahead and entry buffers, or
    /// its memtable cursor's.
    #[inline]
    fn held_bytes(&self) -> usize {
        match self {
            Source::Mem(m, _) => m.buffer_bytes(),
            Source::Table(t) => t.cur.held_bytes() + t.it.held_bytes(),
            Source::Level(l) => l.cur.held_bytes() + l.it.as_ref().map_or(0, TableIt::held_bytes),
        }
    }

    /// The current entry's value, valid until the next step. A table's block is
    /// unpacked on the first call that needs it, and the end value of a frame is not
    /// read: [`Val::End`] says where it is. (A key-only scan's values are empty.)
    #[inline]
    pub(crate) fn value(&self) -> Result<Val<'_>> {
        match self {
            Source::Mem(m, _) => Ok(Val::Bytes(m.value())),
            Source::Table(t) => t.cur.value(Some(&t.it)),
            Source::Level(l) => {
                if l.live {
                    l.cur.value(l.it.as_ref())
                } else {
                    Ok(Val::Bytes(&[]))
                }
            }
        }
    }

    /// The iterator of the table that the source reads now.
    pub(crate) fn table_it(&self) -> Option<&TableIter<'a>> {
        let it = match self {
            Source::Table(t) => Some(&t.it),
            Source::Level(l) => l.it.as_ref(),
            Source::Mem(..) => None,
        };
        it.map(|it| &*it.0)
    }

    /// [`Source::table_it`] to move, and the current entry, which has to follow.
    fn table_it_mut(&mut self) -> Option<(&mut TableIter<'a>, &mut Current)> {
        let (it, cur) = match self {
            Source::Table(t) => (&mut t.it, &mut t.cur),
            Source::Level(l) if l.live => (l.it.as_mut()?, &mut l.cur),
            _ => return None,
        };
        Some((&mut it.0, cur))
    }
}

/// A table source's current entry. The next step compares with the key before it,
/// so the key is copied into a buffer the source owns and reuses. The value is left
/// to the source's iterator, which has not moved since the step.
#[derive(Debug)]
struct Current {
    key: Vec<u8>,
    seq: Seq,
    kind: Kind,
    /// A key-only scan (`IterOptions::keys_only`): no value is looked at,
    /// and each reads as empty.
    keys_only: bool,
    /// The current value is such a one.
    skipped: bool,
}

/// Where the value of a `DbIter`'s saved entry is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Form {
    /// In the saved entry's buffer.
    Raw,
    /// The end value of a frame, unread.
    Frame,
}

impl Current {
    /// The key buffer starts with `room`'s bytes ([`Room::key`]). It grows to
    /// the largest key the source passes and keeps that room.
    fn new(keys_only: bool, room: Room) -> Current {
        Current {
            key: Vec::with_capacity(room.key()),
            seq: 0,
            kind: Kind::Value,
            keys_only,
            skipped: false,
        }
    }

    /// Bytes its buffers hold.
    #[inline]
    fn held_bytes(&self) -> usize {
        self.key.capacity()
    }

    /// Takes the row a table stepped to: its key is copied, and its
    /// value left to the iterator.
    #[inline]
    fn set_frame(&mut self, it: &TableIter<'_>) -> Result<()> {
        (self.seq, self.kind) = it.entry_into(&mut self.key)?;
        self.skipped = self.keys_only;
        Ok(())
    }

    /// The current entry's value, given by the source's iterator `it`.
    #[inline]
    fn value<'s>(&'s self, it: Option<&'s TableIt<'_>>) -> Result<Val<'s>> {
        match it {
            _ if self.skipped => Ok(Val::Bytes(&[])),
            Some(i) => i.0.value(),
            None => Err(source_moved()),
        }
    }
}

/// One packed value's decode, made on the first read of the value, through
/// `&self` (the lending iterators' `value()` takes `&self`): a [`OnceCell`]
/// holds the decoded buffer, or the failure. [`Lazy::ready`] (`&mut`, at the
/// step) takes the last decode's buffer back for the next value and grows it
/// to that value's raw length, so the decode allocates nothing and the charge
/// taken at the step covers it.
///
/// [`OnceCell`]: std::cell::OnceCell
#[derive(Default)]
pub(crate) struct Lazy {
    /// The decode, once made: the value, or `None` when it failed.
    done: std::cell::OnceCell<Option<Vec<u8>>>,
    /// The buffer the next decode goes into.
    spare: std::cell::Cell<Vec<u8>>,
    /// The decoded buffer's capacity, as reserved at the last reset (what
    /// the holder charges).
    pub(crate) room: usize,
}

impl Lazy {
    /// Ready for a new value of `raw` bytes: the last decode's buffer is kept and
    /// grown to the value's room. `None`: no room is made.
    pub(crate) fn ready(&mut self, raw: Option<usize>) {
        let spare = self.spare.get_mut();
        if let Some(Some(v)) = self.done.take() {
            *spare = v;
        }
        spare.clear();
        if let Some(raw) = raw {
            let room = crate::compress::decoded_room(raw);
            if spare.capacity() < room {
                spare.reserve_exact(room);
            }
        }
        self.room = spare.capacity();
    }

    /// The decoded value: `decode` (into an empty buffer) runs on the
    /// first call only; a failure is `Corruption` on this call and every
    /// later one, and no bytes are lent.
    pub(crate) fn get(&self, decode: impl FnOnce(&mut Vec<u8>) -> Result<()>) -> Result<&[u8]> {
        if let Some(d) = self.done.get() {
            return d.as_deref().ok_or_else(failed_before);
        }
        let mut buf = self.spare.take();
        buf.clear();
        let (r, made) = match decode(&mut buf) {
            Ok(()) => (Ok(()), Some(buf)),
            Err(e) => {
                buf.clear();
                self.spare.set(buf);
                (Err(e), None)
            }
        };
        let d = self.done.get_or_init(|| made);
        r?;
        d.as_deref().ok_or_else(failed_before)
    }
}

impl fmt::Debug for Lazy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lazy")
            .field("decoded", &self.done.get().is_some())
            .field("room", &self.room)
            .finish_non_exhaustive()
    }
}

/// A value read after its source's iterator moved.
#[cold]
fn source_moved() -> Error {
    Error::InvalidArgument("a value read after its source moved".into())
}

/// A packed value whose decode failed, read again.
#[cold]
fn failed_before() -> Error {
    Error::corruption("a packed value whose decode failed")
}

/// The iterator over a table, with a cache or without. Its values come from
/// [`TableIter::value`].
pub(crate) struct TableIt<'a>(Box<TableIter<'a>>);

/// How a merge's table iterators read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reads {
    /// A user scan: adaptive read-ahead (one frame, then doubling up to
    /// `READAHEAD_PAGES`), through the cache if there is one.
    Scan,
    /// [`Reads::Scan`] by a reader that reads up to its upper bound: the first
    /// read takes the range at once.
    Whole,
    /// An engine scan of at most this many entries: adaptive, each source's
    /// reads sized from what the limit still asks for.
    Hinted(usize),
    /// Compaction: reads of this many pages (`P_c`; at most `READAHEAD_PAGES`)
    /// from the first, from the file (its inputs are read in order, whole).
    Direct { pages: u64 },
}

impl Reads {
    /// A long-lived iterator makes its buffers as it needs them; a bounded
    /// scan and a compaction at once.
    fn room(self) -> Room {
        match self {
            Reads::Scan | Reads::Whole => Room::OnDemand,
            Reads::Hinted(_) | Reads::Direct { .. } => Room::Full,
        }
    }
}

impl<'a> TableIt<'a> {
    /// An iterator over `t`, through `pages` if given, its reads bounded by the
    /// reader's `upper` bound (`more`: the range below it goes on in another
    /// table), starting from the
    /// read-ahead state `ra` (a buffer to reuse, a read size, the entries
    /// yielded) a previous table of the same source handed over.
    fn new(
        t: Arc<LoadedTable>,
        pages: Option<&'a Pages>,
        reads: Reads,
        bounds: Bounds<'a>,
        more: bool,
        keys_only: bool,
        ra: ReadAhead,
    ) -> TableIt<'a> {
        let Bounds { lower, upper } = bounds;
        let widest = match reads {
            Reads::Whole => u64::MAX,
            _ if more => 0,
            _ => BOUND_PAGES,
        };
        let how = How {
            keys_only,
            limit: match reads {
                Reads::Hinted(limit) => Some(limit),
                _ => None,
            },
            lower,
            upper,
            widest,
            pace: match reads {
                // At most `READAHEAD_PAGES`.
                Reads::Direct { pages } => Some(pages as u32),
                _ => None,
            },
        };
        TableIt(Box::new(TableIter::new(t, pages, how, ra)))
    }

    /// Bytes the iterator holds, itself too.
    #[inline]
    fn held_bytes(&self) -> usize {
        self.0.held_bytes()
    }

    /// The read-ahead buffer and size, for the source's next table.
    fn take_read_ahead(&mut self) -> ReadAhead {
        self.0.take_read_ahead()
    }

    fn seek(&mut self, key: &[u8]) -> Result<()> {
        self.0.seek(key)
    }

    /// Steps to the next entry, copied into `cur`; `Ok(false)` at the end.
    #[inline]
    fn step(&mut self, cur: &mut Current) -> Result<bool> {
        let live = self.0.next()?;
        if live {
            cur.set_frame(&self.0)?;
        }
        Ok(live)
    }

    /// Steps past every entry whose user key is `cur`'s, to the first
    /// with another, copied into `cur`; `Ok(false)` at the end. Passed
    /// entries are compared in place, not copied.
    fn skip(&mut self, cur: &mut Current) -> Result<bool> {
        loop {
            if !self.0.next()? {
                return Ok(false);
            }
            if self.0.key_is(&cur.key)? {
                continue;
            }
            cur.set_frame(&self.0)?;
            return Ok(true);
        }
    }

    /// Positions after the last entry whose user key is `<= key`
    /// (a seek).
    fn seek_for_prev(&mut self, key: &[u8]) -> Result<()> {
        self.0.seek_back(Some(key), true, false)
    }

    /// Positions after the last entry whose user key is `< key`.
    fn seek_before(&mut self, key: &[u8]) -> Result<()> {
        self.0.seek_back(Some(key), false, false)
    }

    /// Positions after the table's last entry (a seek).
    fn seek_to_last(&mut self) -> Result<()> {
        self.0.seek_back(None, true, false)
    }

    /// Positions after the table's last entry, keeping the read size handed
    /// over (a level's reverse walk).
    fn seek_end(&mut self) -> Result<()> {
        self.0.seek_back(None, true, true)
    }

    /// The next read starts again at one frame.
    fn restart_read_ahead(&mut self) {
        self.0.restart_read_ahead()
    }

    /// Steps back to the previous entry, copied into `cur`; `Ok(false)` before
    /// the first.
    #[inline]
    fn step_back(&mut self, cur: &mut Current) -> Result<bool> {
        let live = self.0.prev()?;
        if live {
            cur.set_frame(&self.0)?;
        }
        Ok(live)
    }

    /// Steps back past every entry whose user key is `cur`'s, to the last with
    /// a smaller one, copied into `cur`; `Ok(false)` before the first. Passed
    /// entries are compared in place.
    fn skip_back(&mut self, cur: &mut Current) -> Result<bool> {
        loop {
            if !self.0.prev()? {
                return Ok(false);
            }
            if self.0.key_is(&cur.key)? {
                continue;
            }
            cur.set_frame(&self.0)?;
            return Ok(true);
        }
    }
}

/// One table as a source.
pub(crate) struct TableSource<'a> {
    it: TableIt<'a>,
    cur: Current,
}

impl<'a> TableSource<'a> {
    #[inline]
    fn new(
        t: Arc<LoadedTable>,
        pages: Option<&'a Pages>,
        reads: Reads,
        bounds: Bounds<'a>,
        keys_only: bool,
    ) -> TableSource<'a> {
        let cur = Current::new(keys_only, reads.room());
        TableSource {
            it: TableIt::new(
                t,
                pages,
                reads,
                bounds,
                false,
                keys_only,
                ReadAhead::default(),
            ),
            cur,
        }
    }

    /// Steps to the entry a memtable cursor at `at` would have read next. The
    /// table may lack versions the memtable held, so the position is found by
    /// comparing, never by an exact match.
    fn resume(&mut self, at: &Moved<'_>) -> Result<bool> {
        let (it, cur) = (&mut self.it, &mut self.cur);
        // The canary: the versions of the key not read yet are lost.
        let after = if planted(Canary::IterResumeSkipsKey) {
            at.after.map(|_| if at.rev { Seq::MAX } else { 0 })
        } else {
            at.after
        };
        if !at.rev {
            // From the first version of `key`, or strictly after `(key, q)`:
            // older ones.
            it.seek(at.key)?;
            let mut live = it.step(cur)?;
            if let Some(q) = after {
                while live && cur.seq >= q && cur.key == at.key {
                    live = it.step(cur)?;
                }
            }
            return Ok(live);
        }
        match after {
            _ if at.from_end => it.seek_to_last()?,
            // Before every version of `key`.
            Some(Seq::MAX) => it.seek_before(at.key)?,
            _ => it.seek_for_prev(at.key)?,
        }
        let mut live = it.step_back(cur)?;
        // Strictly before `(key, q)`: newer versions.
        if let Some(q) = after.filter(|_| !at.from_end) {
            while live && cur.seq <= q && cur.key == at.key {
                live = it.step_back(cur)?;
            }
        }
        Ok(live)
    }
}

/// The tables a [`LevelIter`] reads: borrowed from a version the caller pins
/// for the merge's life (compaction, `Db::scan`: no atomic on their path), or
/// owned through the version itself (a `DbIter`, which owns its pin and cannot
/// lend from it to its own fields): one `Arc` increment for the version, not
/// one per table.
pub(crate) enum LevelTables<'a> {
    Borrowed(&'a [Arc<TableHandle>]),
    Owned(Arc<Version>, usize),
}

impl LevelTables<'_> {
    /// The level's tables, sorted by key.
    #[inline]
    fn get(&self) -> &[Arc<TableHandle>] {
        match self {
            LevelTables::Borrowed(t) => t,
            LevelTables::Owned(v, l) => v.levels.get(*l).map_or(&[], Vec::as_slice),
        }
    }
}

/// The tables of one level (L1+), sorted and non-overlapping, read one
/// after the other. Each table is loaded through the table cache when the
/// level reaches it and held by its iterator only while the level reads it:
/// moving on drops the table it passed, so a merge holds one table per level,
/// not every table it passed. Its entries go through one [`Current`], whose
/// buffers carry over from table to table.
pub(crate) struct LevelIter<'a> {
    tables: LevelTables<'a>,
    /// The block cache the tables read through, or `None` to read their
    /// files directly.
    pages: Option<&'a Pages>,
    /// How the tables' iterators read.
    reads: Reads,
    /// The reader's bounds, for each table's reads.
    bounds: Bounds<'a>,
    /// Next table to open when the current one is exhausted.
    next: usize,
    it: Option<TableIt<'a>>,
    cur: Current,
    /// Whether `it` is positioned in table `next - 1` and may have more.
    live: bool,
}

impl<'a> LevelIter<'a> {
    /// The level before its first table, none of them loaded.
    #[inline]
    fn new(
        tables: LevelTables<'a>,
        pages: Option<&'a Pages>,
        reads: Reads,
        bounds: Bounds<'a>,
        keys_only: bool,
    ) -> LevelIter<'a> {
        LevelIter {
            tables,
            pages,
            reads,
            bounds,
            next: 0,
            it: None,
            cur: Current::new(keys_only, reads.room()),
            live: false,
        }
    }

    /// Points the iterator at table `i`, before its first entry, loading
    /// the table through the table cache if it is not. Returns whether there
    /// is a table `i`. The table read before is let go first, so the level
    /// never holds two. Its read-ahead buffer and read size go to the next
    /// table's iterator: a scan across the level reuses one buffer, and a
    /// sequential scan keeps its read size from table to table (a seek starts
    /// it again).
    fn open(&mut self, i: usize) -> Result<bool> {
        let ra = self
            .it
            .take()
            .map(|mut it| it.take_read_ahead())
            .unwrap_or_default();
        self.live = false;
        let Some(h) = self.tables.get().get(i) else {
            // The level holds no table past its last.
            return Ok(false);
        };
        let t = h.table()?;
        let bounds = self.bounds.clone();
        let more = bounds.upper.as_ref().is_some_and(|u| {
            let next = self.tables.get().get(i + 1);
            next.is_some_and(|n| n.meta.smallest.as_slice() < u.key())
        });
        let keys_only = self.cur.keys_only;
        let it = TableIt::new(t, self.pages, self.reads, bounds, more, keys_only, ra);
        self.it = Some(it);
        self.next = i + 1;
        self.live = true;
        Ok(true)
    }

    fn seek(&mut self, key: &[u8]) -> Result<()> {
        // The first table that does not end before `key`: every earlier one
        // ends below it (fence search over table bounds).
        let i = self
            .tables
            .get()
            .partition_point(|t| handle_bounds(t).ends_before(key));
        self.live = false;
        self.next = i;
        if self.open(i)?
            && let Some(it) = self.it.as_mut()
        {
            it.seek(key)?;
        }
        Ok(())
    }

    fn advance(&mut self) -> Result<bool> {
        loop {
            if self.live
                && let Some(it) = self.it.as_mut()
            {
                if it.step(&mut self.cur)? {
                    return Ok(true);
                }
                self.live = false;
            }
            if !self.open(self.next)? {
                return Ok(false);
            }
        }
    }

    /// Steps past every version of the current user key, across the
    /// level's tables: the key stays in the current entry's buffer from
    /// table to table, so this holds even if a user key were split between
    /// two tables (compaction never splits one).
    fn skip_user_key(&mut self) -> Result<bool> {
        if !self.live {
            return self.advance();
        }
        loop {
            if self.live
                && let Some(it) = self.it.as_mut()
            {
                if it.skip(&mut self.cur)? {
                    return Ok(true);
                }
                self.live = false;
            }
            if !self.open(self.next)? {
                return Ok(false);
            }
        }
    }

    /// Opens the last table whose smallest key is `<= key` (the last table if
    /// `None`) and positions after its last entry whose user key is `<= key`;
    /// with no such table the level has nothing in reverse. The read-ahead
    /// state is handed over by [`LevelIter::open`], as forward.
    fn seek_rev(&mut self, key: Option<&[u8]>) -> Result<()> {
        let tables = self.tables.get();
        let i = match key {
            Some(k) => tables.partition_point(|t| t.meta.smallest.as_slice() <= k),
            None => tables.len(),
        };
        self.live = false;
        let Some(i) = i.checked_sub(1).filter(|&i| !self.is_below(i)) else {
            self.next = 0;
            return Ok(());
        };
        if self.open(i)?
            && let Some(it) = self.it.as_mut()
        {
            match key {
                Some(k) => it.seek_for_prev(k)?,
                None => it.seek_to_last()?,
            }
        }
        Ok(())
    }

    /// As [`LevelIter::seek_rev`], on the last entry whose user key is
    /// `< key`: the last table whose smallest key is `< key`.
    fn seek_rev_before(&mut self, key: &[u8]) -> Result<()> {
        let i = self
            .tables
            .get()
            .partition_point(|t| t.meta.smallest.as_slice() < key);
        self.live = false;
        let Some(i) = i.checked_sub(1).filter(|&i| !self.is_below(i)) else {
            self.next = 0;
            return Ok(());
        };
        if self.open(i)?
            && let Some(it) = self.it.as_mut()
        {
            it.seek_before(key)?;
        }
        Ok(())
    }

    /// Whether table `i` ends below the lower bound, and so do all before it: a
    /// reverse walk ends in front of it.
    fn is_below(&self, i: usize) -> bool {
        let (table, lower) = (self.tables.get().get(i), &self.bounds.lower);
        let below = |l: &BoundKey<'_>| table.is_some_and(|t| handle_bounds(t).ends_before(l.key()));
        lower.as_ref().is_some_and(below)
    }

    /// Opens the table before the one read (`next - 2`, as `open` leaves
    /// `next` one past the table it opens), positioned after its last
    /// entry; `false` (and nothing before) at the level's first table, or at
    /// the first with rows at or above the lower bound.
    fn open_back(&mut self) -> Result<bool> {
        let i = self.next.checked_sub(2).filter(|&i| !self.is_below(i));
        let Some(i) = i else {
            self.next = 0;
            self.live = false;
            return Ok(false);
        };
        if !self.open(i)? {
            return Ok(false);
        }
        if let Some(it) = self.it.as_mut() {
            it.seek_end()?;
        }
        Ok(true)
    }

    /// Steps back to the previous entry, across the level's tables;
    /// `Ok(false)` before the first.
    fn prev(&mut self) -> Result<bool> {
        loop {
            if self.live
                && let Some(it) = self.it.as_mut()
            {
                if it.step_back(&mut self.cur)? {
                    return Ok(true);
                }
                self.live = false;
            }
            if !self.open_back()? {
                return Ok(false);
            }
        }
    }

    /// Steps back past every version of the current user key, across the
    /// level's tables (the key stays in the current entry's buffer from table
    /// to table, as forward).
    fn skip_user_key_back(&mut self) -> Result<bool> {
        if !self.live {
            return self.prev();
        }
        loop {
            if self.live
                && let Some(it) = self.it.as_mut()
            {
                if it.skip_back(&mut self.cur)? {
                    return Ok(true);
                }
                self.live = false;
            }
            if !self.open_back()? {
                return Ok(false);
            }
        }
    }
}

/// What one merge reads: its L0 tables, loaded when added, and its levels,
/// whose tables load as the merge reaches them.
///
/// - **L0 tables** ([`ReadSet::table`]) are loaded when added: each is its
///   own source (L0 tables overlap), which owns it.
/// - **A level** ([`ReadSet::level`]) is one source that loads each table
///   when it reaches it and lets it go when it moves on, so a short scan loads
///   only the tables it reads and a long one holds one table of the level at a
///   time.
/// - **Through the cache** (a user scan with a block cache): each table's
///   iterator reads through its own view of it. Without (compaction; no
///   cache) the iterators read their files.
/// - **Read sizes**: a user scan's iterators read adaptively (one frame, then
///   doubling up to `READAHEAD_PAGES` pages), with a cache or without; an
///   engine scan's ([`ReadSet::scan`]) start at the hint its limit gives, and
///   every read of a source holds at most the hint of what the limit still
///   asks for; compaction's read `READAHEAD_PAGES` pages from the first
///   ([`ReadSet::new`] with `None`).
pub(crate) struct ReadSet<'a> {
    pages: Option<&'a Pages>,
    reads: Reads,
    bounds: Bounds<'a>,
    tables: Vec<Arc<LoadedTable>>,
    levels: Vec<&'a [Arc<TableHandle>]>,
}

impl<'a> ReadSet<'a> {
    /// A set whose tables read through `pages` and fill it (a user scan,
    /// adaptive reads), or, with `None`, read their files directly in
    /// `READAHEAD_PAGES`-page reads (compaction).
    pub(crate) fn new(pages: Option<&'a Pages>) -> ReadSet<'a> {
        ReadSet {
            pages,
            reads: if pages.is_some() {
                Reads::Scan
            } else {
                Reads::Direct {
                    pages: READAHEAD_PAGES,
                }
            },
            bounds: Bounds::default(),
            tables: Vec::new(),
            levels: Vec::new(),
        }
    }

    /// Compaction's set: from the files, in reads of `read_pages` pages
    /// (`P_c`), within `1..=READAHEAD_PAGES`.
    pub(crate) fn compaction(read_pages: u64) -> ReadSet<'a> {
        ReadSet {
            reads: Reads::Direct {
                pages: read_pages.clamp(1, READAHEAD_PAGES),
            },
            ..ReadSet::new(None)
        }
    }

    /// A user scan's set of at most `limit` entries: through `pages` if the
    /// store has a cache, else from the files; adaptive reads either way,
    /// sized from `limit` and not past `end`.
    pub(crate) fn scan(
        pages: Option<&'a Pages>,
        limit: usize,
        end: Option<&'a [u8]>,
    ) -> ReadSet<'a> {
        ReadSet {
            bounds: Bounds {
                lower: None,
                upper: end.map(BoundKey::Lent),
            },
            reads: Reads::Hinted(limit),
            ..ReadSet::new(pages)
        }
    }

    /// Adds one table as its own source, loading it now.
    pub(crate) fn table(&mut self, h: &Arc<TableHandle>) -> Result<()> {
        self.tables.push(h.table()?);
        Ok(())
    }

    /// Adds a level (sorted, non-overlapping tables) as one source.
    pub(crate) fn level(&mut self, tables: &'a [Arc<TableHandle>]) {
        self.levels.push(tables);
    }

    /// The sources, newest first: `mems`, then the tables in the order
    /// added, then the levels in the order added. The sources own the
    /// tables from here; the set keeps none.
    pub(crate) fn sources<'m>(
        &mut self,
        mems: impl IntoIterator<Item = &'m Arc<Memtable>>,
    ) -> Vec<Source<'a>> {
        let (pages, reads) = (self.pages, self.reads);
        let bounds = || self.bounds.clone();
        let tables = std::mem::take(&mut self.tables);
        let levels = std::mem::take(&mut self.levels);
        let mems = mems.into_iter();
        let mut out = Vec::with_capacity(mems.size_hint().0 + tables.len() + levels.len());
        out.extend(mems.map(Source::mem));
        for t in tables {
            out.push(Source::Table(TableSource::new(
                t,
                pages,
                reads,
                bounds(),
                false,
            )));
        }
        for l in levels {
            let tables = LevelTables::Borrowed(l);
            out.push(Source::Level(LevelIter::new(
                tables,
                pages,
                reads,
                bounds(),
                false,
            )));
        }
        out
    }
}

/// What the merge keeps of a source's current entry: enough to order most
/// pairs of heads without touching the key bytes.
#[derive(Debug, Clone, Copy)]
struct Head {
    /// [`key_prefix`] of the user key.
    prefix: u64,
    /// Length of the user key.
    len: usize,
    seq: Seq,
    /// False once the source is exhausted, or past the merge's upper bound.
    live: bool,
}

impl Head {
    const DONE: Head = Head {
        prefix: u64::MAX,
        len: 0,
        seq: 0,
        live: false,
    };

    /// [`Head::of`] of a forward merge: a source whose entry is at `stop` or
    /// past it has none left.
    #[inline(always)]
    fn before(s: &Source<'_>, live: bool, stop: Option<&Stop<'_>>) -> Head {
        let h = Head::of(s, live);
        match stop {
            Some(at)
                if h.live
                    && (h.prefix > at.prefix
                        || h.prefix == at.prefix && s.key() >= at.upper.key()) =>
            {
                Head::DONE
            }
            _ => h,
        }
    }

    fn of(s: &Source<'_>, live: bool) -> Head {
        if !live {
            return Head::DONE;
        }
        Head {
            prefix: s.prefix(),
            len: s.key().len(),
            seq: s.seq(),
            live: true,
        }
    }
}

/// Where a forward merge ends: the reader's upper bound (exclusive), with its
/// [`key_prefix`], which decides most compares.
struct Stop<'a> {
    prefix: u64,
    upper: BoundKey<'a>,
}

impl<'a> Stop<'a> {
    fn at(upper: BoundKey<'a>) -> Stop<'a> {
        Stop {
            prefix: key_prefix(upper.key()),
            upper,
        }
    }
}

/// Merges sources into one stream in internal order.
///
/// `W`: a watched merge (a `DbIter`'s) notes after each step whether the
/// stepped source's buffers grew; an unwatched one (`Db::scan`, compaction)
/// compiles without that check.
pub(crate) struct MergingIter<'a, const W: bool = false> {
    sources: Vec<Source<'a>>,
    /// One per source.
    heads: Vec<Head>,
    kernels: &'static Kernels,
    /// Whether selection uses the loser tree (else a linear pass).
    use_tree: bool,
    /// The loser tree, in heap layout over `k` leaves: `tree[0]` is the
    /// winner, `tree[p]` for `1 <= p < k` the loser at internal node `p`;
    /// leaf `i` sits at position `k + i`. Then, at `k..3k`, scratch for
    /// rebuilding it: the winner at each position (one allocation for
    /// both). Empty in linear mode.
    tree: Vec<usize>,
    /// The source holding the least head, if any is live.
    winner: Option<usize>,
    /// Watched only: each source's buffer bytes when last charged; a step
    /// that leaves a source above its mark sets `grew`. Empty otherwise.
    seen: Vec<usize>,
    /// Watched only: a stepped source's buffers grew since
    /// [`MergingIter::take_grew`].
    grew: bool,
    /// The merge runs in reverse (set by the reverse seeks, cleared by
    /// [`MergingIter::seek`]). Selection then orders by the exact reverse of
    /// internal order through its own instance of the compare
    /// (`less::<true>`), so the forward compare carries no direction test.
    rev: bool,
    /// Where the merge ends, forward.
    stop: Option<Stop<'a>>,
    /// At most one head is live. The others stay done until a seek, so a step
    /// needs no selection.
    alone: bool,
}

impl<const W: bool> fmt::Debug for MergingIter<'_, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MergingIter")
            .field("sources", &self.sources)
            .field("use_tree", &self.use_tree)
            .field("winner", &self.winner)
            .finish()
    }
}

impl<'a> MergingIter<'a> {
    /// Merges `sources`, listed newest first, from the first entry whose user key
    /// is `>= start` (from the beginning if `None`), up to `upper` when it runs
    /// forward.
    pub(crate) fn below(
        sources: Vec<Source<'a>>,
        start: Option<&[u8]>,
        upper: Option<BoundKey<'a>>,
    ) -> Result<Self> {
        Self::with_kernels(sources, start, upper, gluon_simd::kernels())
    }

    /// As [`MergingIter::below`], comparing keys through `kernels`.
    fn with_kernels(
        sources: Vec<Source<'a>>,
        start: Option<&[u8]>,
        upper: Option<BoundKey<'a>>,
        kernels: &'static Kernels,
    ) -> Result<Self> {
        let tree = sources.len() > LINEAR_MAX_SOURCES;
        Self::selection(sources, start, upper, kernels, tree).map_err(|(e, _)| e)
    }

    /// As `MergingIter::new`, comparing keys through `kernels`, with the
    /// selection structure forced: the loser tree if `tree`, else the linear
    /// pass.
    #[cfg(test)]
    fn with_selection(
        sources: Vec<Source<'a>>,
        start: Option<&[u8]>,
        kernels: &'static Kernels,
        tree: bool,
    ) -> Result<Self> {
        Self::selection(sources, start, None, kernels, tree).map_err(|(e, _)| e)
    }

    /// As [`MergingIter::below`] with no upper bound, for a compaction: an
    /// error names the source whose first step raised it ([`Fault`]), so the
    /// job can tell which input table it read.
    pub(crate) fn new_attributed(
        sources: Vec<Source<'a>>,
        start: Option<&[u8]>,
    ) -> std::result::Result<Self, (Error, Fault)> {
        let tree = sources.len() > LINEAR_MAX_SOURCES;
        Self::selection(sources, start, None, gluon_simd::kernels(), tree)
    }

    /// The merge, positioned; an error with its [`Fault`].
    fn selection(
        mut sources: Vec<Source<'a>>,
        start: Option<&[u8]>,
        upper: Option<BoundKey<'a>>,
        kernels: &'static Kernels,
        tree: bool,
    ) -> std::result::Result<Self, (Error, Fault)> {
        let stop = upper.map(Stop::at);
        let mut heads = Vec::with_capacity(sources.len());
        for (i, s) in sources.iter_mut().enumerate() {
            let step = match start {
                Some(k) => s.seek(k).and_then(|()| s.advance()),
                None => s.advance(),
            };
            match step {
                Ok(live) => heads.push(Head::before(s, live, stop.as_ref())),
                Err(e) => return Err((e, s.fault(i))),
            }
        }
        let k = sources.len();
        let mut it = MergingIter {
            sources,
            heads,
            kernels,
            use_tree: tree,
            tree: if tree { vec![0; 3 * k] } else { Vec::new() },
            winner: None,
            seen: Vec::new(),
            grew: false,
            rev: false,
            stop,
            alone: false,
        };
        it.rebuild::<false>();
        Ok(it)
    }

    /// A merge over `sources` (newest first) positioned nowhere: no source is
    /// read until the first seek of either kind (a `DbIter` whose first call
    /// is a reverse seek reads no first frame of any table). `upper` as in
    /// [`MergingIter::below`].
    pub(crate) fn unpositioned(sources: Vec<Source<'a>>, upper: Option<BoundKey<'a>>) -> Self {
        let k = sources.len();
        let tree = k > LINEAR_MAX_SOURCES;
        MergingIter {
            heads: vec![Head::DONE; k],
            sources,
            kernels: gluon_simd::kernels(),
            use_tree: tree,
            tree: if tree { vec![0; 3 * k] } else { Vec::new() },
            winner: None,
            seen: Vec::new(),
            grew: false,
            rev: false,
            stop: upper.map(Stop::at),
            alone: false,
        }
    }

    /// This merge, watched (see `W`): a `DbIter`'s, which charges its
    /// sources' buffers and recharges after a step in which one grew.
    pub(crate) fn watched(self) -> MergingIter<'a, true> {
        let seen = self.sources.iter().map(Source::held_bytes).collect();
        MergingIter {
            sources: self.sources,
            heads: self.heads,
            kernels: self.kernels,
            use_tree: self.use_tree,
            tree: self.tree,
            winner: self.winner,
            seen,
            grew: false,
            rev: self.rev,
            stop: self.stop,
            alone: self.alone,
        }
    }
}

impl<'a, const W: bool> MergingIter<'a, W> {
    /// Positions every source at its first entry whose user key is
    /// `>= key` (each source's first entry if `None`), as a new merge over
    /// the same sources would be (a long-lived iterator's seeks). Every source
    /// is moved and the selection rebuilt, so a merge an error left
    /// half-stepped is whole again after this succeeds.
    pub(crate) fn seek(&mut self, key: Option<&[u8]>) -> Result<()> {
        let key = key.unwrap_or_default();
        self.rev = false;
        for i in 0..self.sources.len() {
            self.heads[i] = Head::DONE;
            self.sources[i].seek(key)?;
            let live = self.sources[i].advance()?;
            self.set_head(i, live);
        }
        self.rebuild::<false>();
        Ok(())
    }

    /// Watched: whether a source's buffers grew in a step since
    /// [`MergingIter::take_grew`]. Always false unwatched.
    #[inline]
    pub(crate) fn grew(&self) -> bool {
        W && self.grew
    }

    /// Watched: clears [`MergingIter::grew`] and marks every source's
    /// buffer bytes now. Walks every source: for a recharge, not per step.
    pub(crate) fn take_grew(&mut self) {
        if W {
            self.grew = false;
            for (m, s) in self.seen.iter_mut().zip(&self.sources) {
                *m = s.held_bytes();
            }
        }
    }

    /// Watched: notes whether source `i`'s buffers grew past their mark
    /// after a step. Compiled out unwatched.
    #[inline(always)]
    fn note(&mut self, i: usize) {
        if W && self.sources[i].held_bytes() > self.seen.get(i).copied().unwrap_or(usize::MAX) {
            self.grew = true;
        }
    }

    /// Bytes the merge holds: its sources' buffers, and its own selection
    /// state.
    pub(crate) fn held_bytes(&self) -> usize {
        let own = self.sources.capacity() * size_of::<Source<'_>>()
            + self.seen.capacity() * size_of::<usize>()
            + self.heads.capacity() * size_of::<Head>()
            + self.tree.capacity() * size_of::<usize>();
        self.sources
            .iter()
            .fold(own, |acc, s| acc.saturating_add(s.held_bytes()))
    }

    /// Whether source `a`'s head sorts before source `b`'s: internal order
    /// (`R` false) or its exact reverse (`R` true: user key descending,
    /// then seq ascending), exhausted sources last, and the lower index first
    /// on a full tie. A strict total order, so the linear pass and the tree
    /// agree. `R` is a const: each direction has its own compare, with no test
    /// of the direction in it.
    #[inline]
    fn less<const R: bool>(&self, a: usize, b: usize) -> bool {
        let (ha, hb) = (self.heads[a], self.heads[b]);
        if !(ha.live && hb.live) {
            return if ha.live == hb.live { a < b } else { ha.live };
        }
        if ha.prefix != hb.prefix {
            return if R {
                ha.prefix > hb.prefix
            } else {
                ha.prefix < hb.prefix
            };
        }
        let keys = if ha.len > PREFIX_LEN && hb.len > PREFIX_LEN {
            // Bytes 0..8 are equal; compare from byte 8.
            let ka = self.sources[a].key().get(PREFIX_LEN..).unwrap_or_default();
            let kb = self.sources[b].key().get(PREFIX_LEN..).unwrap_or_default();
            let m = self.kernels.mismatch(ka, kb);
            match (ka.get(m), kb.get(m)) {
                (Some(x), Some(y)) if x != y => x.cmp(y),
                _ => ka.len().cmp(&kb.len()),
            }
        } else {
            // The shorter key (at most 8 bytes, all real bytes in the
            // prefix) is a prefix of the other, or equal to it.
            ha.len.cmp(&hb.len)
        };
        let order = if !R {
            keys.then(hb.seq.cmp(&ha.seq))
        } else if planted(Canary::RevMergeIgnoresSeq) {
            keys.reverse()
        } else {
            keys.reverse().then(ha.seq.cmp(&hb.seq))
        };
        match order {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => a < b,
        }
    }

    /// Whether the live heads of `a` and `b` have equal user keys.
    /// Always inlined: `skip_user_key` asks it of every other source per row.
    #[inline(always)]
    fn same_user_key(&self, a: usize, b: usize) -> bool {
        let (ha, hb) = (self.heads[a], self.heads[b]);
        ha.live
            && hb.live
            && ha.prefix == hb.prefix
            && ha.len == hb.len
            && (ha.len <= PREFIX_LEN || self.sources[a].key() == self.sources[b].key())
    }

    /// The least live head (in direction `R`) by a linear pass.
    fn select_linear<const R: bool>(&self) -> Option<usize> {
        let mut best: Option<usize> = None;
        for i in 0..self.heads.len() {
            if !self.heads[i].live {
                continue;
            }
            best = match best {
                Some(b) if !self.less::<R>(i, b) => Some(b),
                _ => Some(i),
            };
        }
        best
    }

    /// Source `i`'s head after a step forward.
    #[inline(always)]
    fn set_head(&mut self, i: usize, live: bool) {
        self.heads[i] = Head::before(&self.sources[i], live, self.stop.as_ref());
    }

    /// Whether at most one source is left.
    fn count_live(&mut self) {
        self.alone = self.heads.iter().filter(|h| h.live).count() <= 1;
    }

    /// Whether source `w`, the winner that just stepped, is the only one left:
    /// then it stays the winner, or the merge is at its end.
    #[inline(always)]
    fn stays(&mut self, w: usize) -> bool {
        let live = self.heads[w].live;
        if self.alone {
            self.winner = live.then_some(w);
            return true;
        }
        if !live {
            self.count_live();
        }
        false
    }

    /// Recomputes the winner (in direction `R`) from every head: a linear
    /// pass, or a full rebuild of the tree.
    fn rebuild<const R: bool>(&mut self) {
        self.count_live();
        if !self.use_tree {
            self.winner = self.select_linear::<R>();
            return;
        }
        let k = self.heads.len();
        if k == 0 {
            self.winner = None;
            return;
        }
        // Winner at position `pos` of the tree: `self.tree[k + pos]`.
        for i in 0..k {
            self.tree[2 * k + i] = i;
        }
        for p in (1..k).rev() {
            let (a, b) = (self.tree[k + 2 * p], self.tree[k + 2 * p + 1]);
            let (w, l) = if self.less::<R>(a, b) { (a, b) } else { (b, a) };
            self.tree[k + p] = w;
            self.tree[p] = l;
        }
        self.tree[0] = if k == 1 { 0 } else { self.tree[k + 1] };
        self.set_tree_winner();
    }

    /// Replays the path from source `i`'s leaf to the root after `i`, the
    /// winner, changed: one compare per level (in direction `R`).
    fn replay<const R: bool>(&mut self, i: usize) {
        self.replay_inlined::<R>(i);
    }

    /// The body of [`MergingIter::replay`], for a caller that runs it once
    /// per entry.
    #[inline(always)]
    fn replay_inlined<const R: bool>(&mut self, i: usize) {
        if !self.use_tree {
            self.winner = self.select_linear::<R>();
            return;
        }
        let k = self.heads.len();
        let mut w = i;
        let mut p = (k + i) / 2;
        while p >= 1 {
            let l = self.tree[p];
            if self.less::<R>(l, w) {
                self.tree[p] = w;
                w = l;
            }
            p /= 2;
        }
        self.tree[0] = w;
        self.set_tree_winner();
    }

    fn set_tree_winner(&mut self) {
        let w = self.tree[0];
        self.winner = self.heads.get(w).is_some_and(|h| h.live).then_some(w);
    }

    /// Lends the current entry, a value to return, and those after it in its source that
    /// come before every entry of the other sources ([`TableIter::run`]). `false`: the
    /// source is no table, and nothing was done.
    fn run(&mut self, range: &Range<'_, '_>, out: &mut PinnedRows) -> Result<bool> {
        let Some(w) = self
            .winner
            .filter(|&w| self.sources[w].table_it().is_some())
        else {
            return Ok(false);
        };
        let n = self.next_other::<false>(w);
        match self.frames_before(w, n) {
            Some((it, _, below)) => it
                .run(below, range.snapshot, range.limit, out)
                .map(|()| true),
            None => Ok(false),
        }
    }

    /// The source holding the least entry, or `None` at the end. Its
    /// entry is read through [`MergingIter::source`].
    #[inline]
    pub(crate) fn current(&self) -> Option<usize> {
        self.winner
    }

    /// Source `i`, to read its current entry.
    #[inline]
    pub(crate) fn source(&self, i: usize) -> &Source<'a> {
        &self.sources[i]
    }

    /// Steps the winning source past its entry. Always inlined: it is most
    /// of a merge loop's body, one call per entry.
    #[inline(always)]
    pub(crate) fn advance(&mut self) -> Result<()> {
        let Some(w) = self.winner else {
            return Ok(());
        };
        let live = self.sources[w].advance()?;
        self.note(w);
        self.set_head(w, live);
        if self.stays(w) {
            // No selection: one source is left.
        } else if W {
            self.replay::<false>(w);
        } else {
            // A compaction's merge: the call costs it about 1%.
            self.replay_inlined::<false>(w);
        }
        Ok(())
    }

    /// Steps every source past every version of the winner's user key.
    /// Those versions are all at the front: the winner is the newest of
    /// them, and every other source's are at its head. Nothing is copied:
    /// the other sources are compared with the winner's key while it is
    /// still current, then the winner skips its own by comparing each key
    /// with the one before it.
    pub(crate) fn skip_user_key(&mut self) -> Result<()> {
        let Some(w) = self.winner else {
            return Ok(());
        };
        let mut others = false;
        if !self.alone {
            for j in 0..self.sources.len() {
                if j != w && self.same_user_key(j, w) {
                    let live = self.sources[j].skip_user_key()?;
                    self.note(j);
                    self.set_head(j, live);
                    others = true;
                }
            }
        }
        let live = self.sources[w].skip_user_key()?;
        self.note(w);
        self.set_head(w, live);
        if others {
            // A loser tree replays only the winner's path.
            self.rebuild::<false>();
        } else if !self.stays(w) {
            self.replay::<false>(w);
        }
        Ok(())
    }

    /// Turns the merge to reverse and positions every source on its last entry
    /// whose user key is `<= key` (each source's last entry if `None`); the
    /// winner is then the greatest entry in internal order among them (user
    /// key descending, seq ascending). Every source is moved and the selection
    /// rebuilt, as [`MergingIter::seek`].
    pub(crate) fn seek_rev(&mut self, key: Option<&[u8]>) -> Result<()> {
        self.rev = true;
        for i in 0..self.sources.len() {
            self.heads[i] = Head::DONE;
            self.sources[i].seek_rev(key)?;
            let live = self.sources[i].prev()?;
            self.heads[i] = Head::of(&self.sources[i], live);
        }
        self.rebuild::<true>();
        Ok(())
    }

    /// As [`MergingIter::seek_rev`], on each source's last entry whose
    /// user key is `< key` (a direction switch).
    pub(crate) fn seek_rev_before(&mut self, key: &[u8]) -> Result<()> {
        self.rev = true;
        for i in 0..self.sources.len() {
            self.heads[i] = Head::DONE;
            self.sources[i].seek_rev_before(key)?;
            let live = self.sources[i].prev()?;
            self.heads[i] = Head::of(&self.sources[i], live);
        }
        self.rebuild::<true>();
        Ok(())
    }

    /// In reverse, steps the winning source back past its entry (the
    /// reverse twin of [`MergingIter::advance`]). `InvalidArgument` on a
    /// forward merge: a merge turns by seeking.
    pub(crate) fn prev(&mut self) -> Result<()> {
        if !self.rev {
            return Err(not_reversed());
        }
        let Some(w) = self.winner else {
            return Ok(());
        };
        let live = self.sources[w].prev()?;
        self.note(w);
        self.heads[w] = Head::of(&self.sources[w], live);
        if !self.stays(w) {
            self.replay::<true>(w);
        }
        Ok(())
    }

    /// In reverse, steps every source holding the winner's user key back
    /// past all its versions (the reverse twin of
    /// [`MergingIter::skip_user_key`]): they are all at the heads, since
    /// the winner's key is the greatest of them.
    pub(crate) fn skip_user_key_back(&mut self) -> Result<()> {
        if !self.rev {
            return Err(not_reversed());
        }
        let Some(w) = self.winner else {
            return Ok(());
        };
        let mut others = false;
        if !self.alone {
            for j in 0..self.sources.len() {
                if j != w && self.same_user_key(j, w) {
                    let live = self.sources[j].skip_user_key_back()?;
                    self.note(j);
                    self.heads[j] = Head::of(&self.sources[j], live);
                    others = true;
                }
            }
        }
        let live = self.sources[w].skip_user_key_back()?;
        self.note(w);
        self.heads[w] = Head::of(&self.sources[w], live);
        if others {
            self.rebuild::<true>();
        } else if !self.stays(w) {
            self.replay::<true>(w);
        }
        Ok(())
    }

    /// In reverse: whether the winner's entry is known to be the newest version of its
    /// key without a step to the one before it.
    pub(crate) fn is_newest(&self) -> bool {
        self.winner.is_some_and(|w| {
            let n = self.next_other::<true>(w);
            let alone = !n.is_some_and(|n| self.same_user_key(w, n));
            alone && self.sources[w].table_it().is_some_and(TableIter::is_newest)
        })
    }

    /// The other source whose entry comes first after that of `w`, the winner, in
    /// direction `R`, the one the merge goes in: one of those that lost against it.
    /// `None`: `w` is the only one left.
    fn next_other<const R: bool>(&self, w: usize) -> Option<usize> {
        if self.alone {
            // The tree is not kept up for one source.
            return None;
        }
        let first = |a: usize, b: usize| if self.less::<R>(b, a) { b } else { a };
        let other = |i: &usize| *i != w && self.heads[*i].live;
        if !self.use_tree {
            return (0..self.heads.len()).filter(other).reduce(first);
        }
        let mut p = (self.heads.len() + w) / 2;
        let mut best = None;
        while p >= 1 {
            let l = self.tree[p];
            if other(&l) {
                best = Some(best.map_or(l, |b| first(b, l)));
            }
            p /= 2;
        }
        best
    }

    /// Source `w` to move, if it reads a table, and the key of source `n`.
    #[allow(clippy::type_complexity)]
    fn frames_before(
        &mut self,
        w: usize,
        n: Option<usize>,
    ) -> Option<(&mut TableIter<'a>, &mut Current, Option<&[u8]>)> {
        let (s, key) = match n {
            None => (&mut self.sources[w], None),
            Some(n) => {
                let [s, n] = self.sources.get_disjoint_mut([w, n]).ok()?;
                (s, Some(n.key()))
            }
        };
        let (it, cur) = s.table_it_mut()?;
        Some((it, cur, key))
    }

    /// Forward, at a row that the reader returns, if it is of a table:
    /// [`TableIter::keys_ahead`], up to the next key of another source. The merge then
    /// stands at the last row added. Whether no row comes after it.
    pub(crate) fn keys_ahead(
        &mut self,
        snapshot: Seq,
        ahead: &mut usize,
        out: &mut PinnedRows,
    ) -> Result<bool> {
        let Some(w) = self.winner else {
            return Ok(false);
        };
        let n = self.next_other::<false>(w);
        if n.is_some_and(|n| self.same_user_key(w, n)) {
            return Ok(false);
        }
        let Some((it, cur, below)) = self.frames_before(w, n) else {
            return Ok(false);
        };
        let done = it.keys_ahead(below, snapshot, ahead, out)?;
        cur.set_frame(it)?;
        self.note(w);
        // Still the first of all.
        self.heads[w] = Head::of(&self.sources[w], true);
        Ok(done)
    }

    /// In reverse, at the oldest version of a key: adds rows by
    /// [`TableIter::lend_back`], down to the next key of another source, for as long as
    /// it can, and steps past them. The merge then stands again at the oldest version of
    /// a key, or at its end. Whether the scan is done.
    pub(crate) fn lend_back(
        &mut self,
        snapshot: Seq,
        limit: usize,
        out: &mut PinnedRows,
    ) -> Result<bool> {
        while let Some(w) = self.winner {
            let n = self.next_other::<true>(w);
            if n.is_some_and(|n| self.same_user_key(w, n)) {
                break;
            }
            let Some((it, _, above)) = self.frames_before(w, n) else {
                break;
            };
            let (lent, done) = it.lend_back(above, snapshot, limit, out)?;
            if done || out.len() >= limit {
                return Ok(true);
            }
            if !lent {
                break;
            }
            self.prev()?;
        }
        Ok(false)
    }

    /// Every table source's next read starts again at one frame (a `DbIter`'s
    /// direction switch, before it re-seeks).
    pub(crate) fn restart_read_ahead(&mut self) {
        for s in &mut self.sources {
            s.restart_read_ahead();
        }
    }

    /// The next entry in internal order, copied out, or `None` at the end.
    /// For compaction, which writes every entry it keeps.
    #[cfg(test)]
    pub(crate) fn next(&mut self) -> Result<Option<Entry>> {
        let Some(w) = self.winner else {
            return Ok(None);
        };
        let s = &self.sources[w];
        let e = Entry {
            key: s.key().to_vec(),
            seq: s.seq(),
            kind: s.kind(),
            value: s.value()?.into_vec()?,
        };
        self.advance()?;
        Ok(Some(e))
    }
}

/// A reverse step on a merge that a forward seek positioned.
#[cold]
fn not_reversed() -> Error {
    Error::InvalidArgument("a reverse step on a forward merge: seek in reverse first".into())
}

/// Where a scan puts the pairs it returns: for each, the key, then its value by
/// one of the two value calls.
pub(crate) trait Rows {
    /// Rows so far.
    fn count(&self) -> usize;
    /// Whether the last row's key is `key`.
    fn last_is(&self, key: &[u8]) -> bool;
    /// Starts a row.
    fn key(&mut self, key: &[u8]);
    /// The row's value, not packed. A large one is read here.
    fn value(&mut self, v: Val<'_>) -> Result<()>;
    /// The buffer that takes a value block of a frame whole, if the rows go to
    /// one.
    #[inline]
    fn whole_blocks(&mut self) -> Option<&mut RangeBuf> {
        None
    }
    /// The rows, if they hold cache entries.
    #[inline]
    fn pins(&mut self) -> Option<&mut PinnedRows> {
        None
    }
}

/// The rows as pairs, each with memory of its own. A packed value is decoded
/// once, into its pair; without a dictionary the pair's vector keeps the
/// decoder's working room (192 B) as spare capacity.
#[derive(Default)]
pub(crate) struct Pairs(pub(crate) Vec<(Vec<u8>, Vec<u8>)>);

impl Rows for Pairs {
    #[inline]
    fn count(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn last_is(&self, key: &[u8]) -> bool {
        self.0.last().is_some_and(|(k, _)| k.as_slice() == key)
    }

    #[inline]
    fn key(&mut self, key: &[u8]) {
        self.0.push((key.to_vec(), Vec::new()));
    }

    #[inline]
    fn value(&mut self, v: Val<'_>) -> Result<()> {
        if let Some((_, out)) = self.0.last_mut() {
            *out = v.into_vec()?;
        }
        Ok(())
    }
}

/// Live pairs with `start <= key < end` (no upper bound if `end` is `None`)
/// as of `snapshot`, in key order, at most `limit` of them: for each user
/// key the newest version with `seq <= snapshot`, skipped if a tombstone.
#[cfg(test)]
pub(crate) fn scan<'a>(
    sources: Vec<Source<'a>>,
    snapshot: Seq,
    start: &[u8],
    end: Option<&'a [u8]>,
    limit: usize,
) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let mut rows = Pairs::default();
    scan_spanned(sources, snapshot, start, end, limit, None, &mut rows)?;
    Ok(rows.0)
}

/// Adds the pairs of a range to `rows`, which is empty (see [`scan_with`]).
/// `span`, if any, is asked each key's newest covering sequence; a key whose
/// newest visible version is below it is dropped.
pub(crate) fn scan_spanned<'a>(
    sources: Vec<Source<'a>>,
    snapshot: Seq,
    start: &[u8],
    end: Option<&'a [u8]>,
    limit: usize,
    span: Option<&mut SpanCursor>,
    rows: &mut impl Rows,
) -> Result<()> {
    let range = Range {
        snapshot,
        end,
        limit,
        span,
    };
    scan_with(sources, start, range, gluon_simd::kernels(), rows)
}

/// What a scan does with the merge's current entry.
enum Step {
    /// Hidden: newer than the snapshot, or an older version of the key
    /// just returned.
    Pass,
    /// The visible version is a value: return it.
    Take,
    /// The visible version is a tombstone: drop the key.
    Drop,
}

/// What a scan returns, from its start on.
pub(crate) struct Range<'a, 's> {
    pub(crate) snapshot: Seq,
    /// The upper bound, exclusive.
    pub(crate) end: Option<&'a [u8]>,
    /// The most rows.
    pub(crate) limit: usize,
    /// The range tombstones that can cover a key.
    pub(crate) span: Option<&'s mut SpanCursor>,
}

/// The scan's loop: live pairs from `start` on, as `range` says, in key order:
/// for each user key the newest version with `seq <= snapshot`, skipped if it is
/// a tombstone or covered.
///
/// Rows that hold cache entries take the rows that one source has before the next key of
/// the others as one run ([`MergingIter::run`]). Only returned pairs are copied, and of
/// the large values only theirs are read. A packed value is decoded once, straight into
/// the row and not into the source's buffer first.
///
/// Versions of the key last returned are recognised by comparing with the
/// result's last key; a visible tombstone makes the merge skip its key in every
/// source in place ([`MergingIter::skip_user_key`]), so no key is kept aside.
///
/// Once one source is left, and it is a table or a level, [`Source::rest`] reads
/// what it still has. A memtable that is left goes on here.
fn scan_with<'a>(
    sources: Vec<Source<'a>>,
    start: &[u8],
    mut range: Range<'a, '_>,
    kernels: &'static Kernels,
    rows: &mut impl Rows,
) -> Result<()> {
    if range.limit == 0 || range.end.is_some_and(|e| e <= start) {
        return Ok(());
    }
    let upper = range.end.map(BoundKey::Lent);
    let mut it = MergingIter::with_kernels(sources, Some(start), upper, kernels)?;
    while let Some(w) = it.current() {
        let s = it.source(w);
        let key = s.key();
        let step = if s.seq() > range.snapshot || rows.last_is(key) {
            Step::Pass
        } else if let Some(sp) = range.span.as_deref_mut()
            && sp.seq_at(key)?.0 > s.seq()
        {
            // The newest visible version is covered.
            Step::Drop
        } else {
            match s.kind() {
                Kind::Value => {
                    let lent = match rows.pins() {
                        Some(out) if range.span.is_none() => it.run(&range, out)?,
                        _ => false,
                    };
                    if !lent {
                        let s = it.source(w);
                        rows.key(s.key());
                        rows.value(s.value()?)?;
                    }
                    Step::Take
                }
                Kind::Tombstone => Step::Drop,
            }
        };
        let s = it.source(w);
        if it.alone && matches!(s, Source::Table(_) | Source::Level(_)) {
            let dropped = matches!(step, Step::Drop).then(|| s.key().to_vec());
            return it.sources[w].rest(&mut range, dropped, rows);
        }
        match step {
            // Behind the last row nothing is read or unpacked.
            Step::Take if rows.count() >= range.limit => break,
            Step::Pass | Step::Take => it.advance()?,
            Step::Drop => it.skip_user_key()?,
        }
    }
    Ok(())
}

impl Source<'_> {
    /// Adds what a table or level source has after its current entry to `rows`,
    /// read from the table iterators with no merge and no copy of an entry.
    /// `dropped`: the current entry's key, if it is deleted.
    fn rest(
        &mut self,
        range: &mut Range<'_, '_>,
        dropped: Option<Vec<u8>>,
        rows: &mut impl Rows,
    ) -> Result<()> {
        let mut gone = Gone {
            on: dropped.is_some(),
            key: dropped.unwrap_or_default(),
        };
        match self {
            Source::Table(t) => {
                t.it.0.rest(range, &mut gone, rows)?;
            }
            Source::Level(l) => loop {
                if l.live
                    && let Some(it) = l.it.as_mut()
                {
                    if it.0.rest(range, &mut gone, rows)? {
                        break;
                    }
                    l.live = false;
                }
                if !l.open(l.next)? {
                    break;
                }
            },
            Source::Mem(..) => {
                return Err(Error::InvalidArgument("not a table or a level".into()));
            }
        }
        Ok(())
    }
}

/// The key last dropped by [`Source::rest`], whose older versions are passed.
pub(crate) struct Gone {
    pub(crate) key: Vec<u8>,
    pub(crate) on: bool,
}

impl Gone {
    #[inline]
    pub(crate) fn set(&mut self, key: &[u8]) {
        self.key.clear();
        self.key.extend_from_slice(key);
        self.on = true;
    }
}

/// Tests of the reverse merge.
#[cfg(test)]
mod rev_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::SimRng;
    use crate::key::cmp_internal;

    /// `k` memtables holding `n` keys between them; key `i` goes to
    /// memtable `i % k`, so the merge changes source at every step.
    fn interleaved(k: usize, n: usize, versions: usize) -> Vec<Arc<Memtable>> {
        interleaved_keys(k, n, versions, |i| format!("user{i:012}").into_bytes())
    }

    /// As [`interleaved`], with key `i` given by `key(i)`.
    fn interleaved_keys(
        k: usize,
        n: usize,
        versions: usize,
        key: impl Fn(usize) -> Vec<u8>,
    ) -> Vec<Arc<Memtable>> {
        let mems: Vec<Arc<Memtable>> = (0..k).map(|_| Arc::new(Memtable::new())).collect();
        let mut seq = 0;
        for v in 0..versions {
            for i in 0..n {
                seq += 1;
                mems[(i + v) % k].insert(&key(i * 7919 % n), seq, Kind::Value, b"v");
            }
        }
        mems
    }

    fn merge_all(mems: &[Arc<Memtable>], tree: bool, kernels: &'static Kernels) -> Vec<Entry> {
        let sources = mems.iter().map(Source::mem).collect();
        let mut it = MergingIter::with_selection(sources, None, kernels, tree).unwrap();
        let mut out = Vec::new();
        while let Some(e) = it.next().unwrap() {
            out.push(e);
        }
        out
    }

    /// The linear pass and the loser tree give the same stream, in
    /// internal order, for every source count around the crossover, at
    /// every SIMD level, over keys that tie on their prefix.
    #[test]
    fn linear_and_tree_selection_agree() {
        let mut rng = SimRng::new(19);
        for k in 1..=13 {
            let mems: Vec<Arc<Memtable>> = (0..k).map(|_| Arc::new(Memtable::new())).collect();
            for seq in 1..=400u64 {
                let mut key = b"abcdefg".to_vec();
                for _ in 0..rng.below(4) {
                    key.push([0u8, 1, 0xFF][rng.below(3) as usize]);
                }
                let kind = if rng.chance(1, 4) {
                    Kind::Tombstone
                } else {
                    Kind::Value
                };
                mems[rng.below(k as u64) as usize].insert(&key, seq, kind, &seq.to_le_bytes());
            }
            for level in gluon_simd::SimdLevel::available() {
                let kernels = Kernels::for_level(level).unwrap();
                let lin = merge_all(&mems, false, kernels);
                let tree = merge_all(&mems, true, kernels);
                assert_eq!(lin.len(), 400, "k {k}");
                assert_eq!(lin, tree, "k {k}, {}", level.name());
                for w in lin.windows(2) {
                    assert_eq!(
                        cmp_internal(&w[0].key, w[0].seq, &w[1].key, w[1].seq),
                        Ordering::Less,
                        "k {k}"
                    );
                }
            }
        }
    }

    /// Entries with the same key and sequence number come in the order of the
    /// sources, the first one's first, in either mode.
    #[test]
    fn equal_entries_come_in_the_order_of_the_sources() {
        for k in [2usize, 6, 13] {
            let mems: Vec<Arc<Memtable>> = (0..k).map(|_| Arc::new(Memtable::new())).collect();
            for (i, m) in mems.iter().enumerate() {
                m.insert(b"a key of more than 8 bytes", 7, Kind::Value, &[i as u8]);
                m.insert(b"short", 7, Kind::Value, &[i as u8]);
            }
            let want: Vec<u8> = (0..k as u8).chain(0..k as u8).collect();
            for level in gluon_simd::SimdLevel::available() {
                for tree in [false, true] {
                    let all = merge_all(&mems, tree, Kernels::for_level(level).unwrap());
                    let got: Vec<u8> = all.iter().map(|e| e.value[0]).collect();
                    assert_eq!(got, want, "{k} sources, tree {tree}, {}", level.name());
                }
            }
        }
    }

    /// Skipping a user key drains it from every source, in either mode.
    #[test]
    fn skip_user_key_drains_every_source() {
        for tree in [false, true] {
            let mems = interleaved(6, 50, 3);
            let sources = mems.iter().map(Source::mem).collect();
            let mut it =
                MergingIter::with_selection(sources, None, gluon_simd::kernels(), tree).unwrap();
            let mut keys = Vec::new();
            while let Some(w) = it.current() {
                keys.push(it.source(w).key().to_vec());
                it.skip_user_key().unwrap();
            }
            let mut want: Vec<Vec<u8>> = (0..50)
                .map(|i| format!("user{i:012}").into_bytes())
                .collect();
            want.sort();
            assert_eq!(keys, want, "tree {tree}");
        }
    }

    /// A level's iterator skips a user key's versions even across a table
    /// boundary (compaction never splits a key, but the skip does not
    /// rely on it), keeping its key buffers from table to table; and a
    /// scan over it hides every version below a tombstone.
    #[test]
    fn level_skip_crosses_tables() {
        use crate::fs::{Fs, SimFs};
        use crate::table::{Table, TableBuilder, TableOptions};
        use crate::table_base::pages::ObjectIdentity;
        use crate::table_base::sink::FileSink;
        use crate::table_base::table_path;
        use crate::table_cache::identity;
        use std::path::Path;

        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("db")).unwrap();
        let tables: [&[(&[u8], Seq, Kind)]; 2] = [
            &[
                (b"a", 9, Kind::Value),
                (b"k", 8, Kind::Tombstone),
                (b"k", 7, Kind::Value),
            ],
            &[
                (b"k", 6, Kind::Value),
                (b"k", 5, Kind::Value),
                (b"z", 4, Kind::Value),
            ],
        ];
        let handles: Vec<Arc<TableHandle>> = tables
            .iter()
            .enumerate()
            .map(|(n, entries)| {
                let number = n as u64 + 1;
                let path = table_path(Path::new("db"), number);
                let id = ObjectIdentity {
                    store_uuid: [4; 16],
                    origin_shard: 0,
                    object_id: number,
                    nonce: 7,
                };
                let sink = FileSink::create(&fs, &path).unwrap();
                let mut b = TableBuilder::new(sink, TableOptions::default(), id, None);
                for (k, seq, kind) in entries.iter() {
                    let v = seq.to_le_bytes();
                    let v: &[u8] = if *kind == Kind::Value { &v } else { b"" };
                    b.add(k, *seq, *kind, v).unwrap();
                }
                let (_, m) = b.finish().unwrap();
                let meta = crate::manifest::TableMeta {
                    number,
                    size: u64::from(m.pages) * 4096,
                    smallest: m.footer.smallest.clone(),
                    largest: m.footer.largest.clone(),
                    min_seq: m.footer.min_seq,
                    max_seq: m.footer.max_seq,
                    entries: m.footer.entries,
                    nonce: 7,
                    store_uuid: [4; 16],
                    origin_shard: 0,
                    rd: None,
                };
                let table =
                    Table::open(fs.open(&path).unwrap(), m.pages, &identity(&meta)).unwrap();
                TableHandle::fixed(meta, Arc::new(LoadedTable::fixed(table)))
            })
            .collect();

        let mut set = ReadSet::compaction(READAHEAD_PAGES);
        set.level(&handles);
        let mut sources = set.sources(std::iter::empty());
        let s = &mut sources[0];
        assert!(s.advance().unwrap());
        assert!(s.advance().unwrap());
        assert_eq!((s.key(), s.seq()), (&b"k"[..], 8));
        assert!(s.skip_user_key().unwrap());
        assert_eq!((s.key(), s.seq()), (&b"z"[..], 4));
        assert!(!s.skip_user_key().unwrap());
        drop(sources);

        // Through a cache, which the scan fills.
        let pages = crate::cache::Pages::with_shards(1 << 20, 1);
        let mut set = ReadSet::new(Some(&pages));
        set.level(&handles);
        let got = scan(set.sources(std::iter::empty()), 100, b"", None, 10).unwrap();
        assert_eq!(
            got,
            vec![
                (b"a".to_vec(), 9u64.to_le_bytes().to_vec()),
                (b"z".to_vec(), 4u64.to_le_bytes().to_vec())
            ]
        );
        assert!(pages.entries() > 0, "a scan through the cache fills it");
    }

    /// The measurement behind [`LINEAR_MAX_SOURCES`]: ns per merged entry
    /// for `k` interleaved sources, linear pass against loser tree.
    #[test]
    #[ignore = "measurement: run with --release --ignored --nocapture"]
    fn selection_crossover() {
        let n = 200_000;
        let kernels = gluon_simd::kernels();
        println!("selection crossover, simd {}", kernels.level().name());
        // Keys that tie on their 8-byte prefix (every compare goes on to
        // `mismatch`) and keys that differ in it (the prefix decides).
        type KeyFn = fn(usize) -> Vec<u8>;
        let shapes: [(&str, KeyFn); 2] = [
            ("prefix ties", |i| format!("user{i:012}").into_bytes()),
            ("prefix decides", |i| {
                let mut k = (i as u64).to_be_bytes().to_vec();
                k.extend_from_slice(b"user");
                k
            }),
        ];
        for (shape, key) in shapes {
            println!(" keys: {shape}");
            for k in [2usize, 3, 4, 5, 6, 8, 10, 12, 16] {
                let mems = interleaved_keys(k, n, 1, key);
                let mut best = [f64::MAX; 2];
                for _ in 0..5 {
                    for (m, tree) in [false, true].into_iter().enumerate() {
                        let t = std::time::Instant::now();
                        let sources = mems.iter().map(Source::mem).collect();
                        let mut it =
                            MergingIter::with_selection(sources, None, kernels, tree).unwrap();
                        let mut count = 0usize;
                        while let Some(w) = it.current() {
                            count += it.source(w).key().len();
                            it.advance().unwrap();
                        }
                        std::hint::black_box(count);
                        best[m] = best[m].min(t.elapsed().as_nanos() as f64 / n as f64);
                    }
                }
                println!(
                    "  k {k:2}: linear {:.1} ns/entry, tree {:.1} ns/entry",
                    best[0], best[1]
                );
            }
        }
    }
}
