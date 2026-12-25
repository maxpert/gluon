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
//! - **Reverse.** A merge positioned by [`MergingIter::seek_rev`] or
//!   [`MergingIter::seek_rev_before`] yields internal keys in reverse: user
//!   key descending, then seq ascending. The selection is the same loser tree
//!   (or linear pass) over the same heads, with the order reversed by a const
//!   generic on the compare, so the forward path compiles to the code it was.
//!   A merge does not turn round in place: a direction change is a re-seek of
//!   every source (`DbIter` does it). Each source steps back on its own: a
//!   memtable cursor by reverse refills, a table by its key pages backwards
//!   (and a shell by its index level 0 pages backwards), a level by its tables
//!   from last to first. v1 tables are forward only: a reverse seek over one
//!   is `InvalidArgument`.

use std::borrow::Borrow;
use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use gluon_simd::Kernels;

#[cfg(test)]
use crate::block::Entry;
use crate::bounds::handle_bounds;
use crate::cache::{CacheRef, Pages};
use crate::db::{TableHandle, Version};
use crate::error::{Error, Result};
use crate::key::{Kind, Seq};
use crate::memtable::{MemCell, MemRange, Memtable, Moved, Place, key_prefix};
use crate::page::{Canary, ValueKind, planted};
use crate::range_del::SpanCursor;
use crate::table::TableIter;
use crate::table_cache::{LoadedTable, kind_of};
use crate::table2::{
    EntryRef, LargeAt, PageCache, READAHEAD_PAGES, ReadAhead, ReadCounters, Room, Table2,
    Table2Iter,
};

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
    /// In the table, unread.
    Large(LargeAt<'s>),
}

impl Val<'_> {
    /// The value's bytes in a buffer of their own, a large one read straight
    /// into it.
    #[inline]
    fn into_vec(self) -> Result<Vec<u8>> {
        match self {
            Val::Bytes(b) => Ok(b.to_vec()),
            Val::Large(l) => {
                let mut out = Vec::new();
                l.input()?.read_into(&mut out)?;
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
    /// One table v2.
    Table(TableSource<'a>),
    /// A level of non-overlapping tables sorted by key, read one at a time.
    Level(LevelIter<'a>),
    /// One v1 table: only through the [`scan_sources`] test hook, whose
    /// tests build v1 tables (`table.rs` stays as a test oracle).
    V1(TableIter),
}

impl fmt::Debug for Source<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Source::Mem(..) => f.write_str("Source::Mem"),
            Source::Table(_) => f.write_str("Source::Table"),
            Source::Level(l) => write!(f, "Source::Level({} tables)", l.tables.get().len()),
            Source::V1(_) => f.write_str("Source::V1"),
        }
    }
}

/// How a long-lived iterator (`DbIter`) reads its sources, and so the table
/// that replaces a memtable's: through `pages` if the store has a cache, else
/// from the files, in a user scan's adaptive reads with no limit hint. It makes
/// each source where the caller keeps it, one at a time.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Over<'a> {
    pub pages: Option<&'a Pages>,
    /// `IterOptions::keys_only`: the sources decode no packed value and point
    /// to no large one (the keys are still read).
    pub keys_only: bool,
}

impl<'a> Over<'a> {
    /// One table as its own source, loaded now.
    pub(crate) fn table(self, h: &Arc<TableHandle>) -> Result<Source<'a>> {
        Ok(Source::Table(self.source(h)?))
    }

    /// Level `level` of `version` as one source that owns the version: for a
    /// reader that owns its pin.
    pub(crate) fn level(self, version: &Arc<Version>, level: usize) -> Source<'a> {
        let tables = LevelTables::Owned(Arc::clone(version), level);
        Source::Level(LevelIter::new(
            tables,
            self.pages,
            Reads::Scan,
            self.keys_only,
        ))
    }

    /// What `cell` holds: the memtable, or already the table its flush wrote.
    /// Positioned as [`Source::mem`].
    pub(crate) fn cell(self, cell: &Arc<MemCell>) -> Result<Source<'a>> {
        let table = match &**cell.place() {
            Place::Mem(_) => None,
            Place::Table(t) => Some(Arc::clone(t)),
        };
        match table {
            Some(t) => self.table(&t),
            None => Ok(Source::Mem(MemCell::range(cell), Some(self))),
        }
    }

    fn source(self, h: &Arc<TableHandle>) -> Result<TableSource<'a>> {
        let t = h.table()?;
        Ok(TableSource::new(t, self.pages, Reads::Scan, self.keys_only))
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
            Source::Mem(..) | Source::Table(_) | Source::V1(_) => None,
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
            Source::V1(t) => t.seek(key),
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
            Source::V1(t) => t.advance(),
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
            Source::V1(t) => t.skip_user_key(),
        }
    }

    /// Positions the source so that the next [`Source::prev`] reaches its last
    /// entry whose user key is `<= key` (its last entry if `None`). No entry
    /// is current until then. `InvalidArgument` on a forward-only source
    /// (`V1`).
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
            Source::V1(_) => Err(forward_only()),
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
            Source::V1(_) => Err(forward_only()),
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
            Source::V1(_) => Err(forward_only()),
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
            Source::V1(_) => Err(forward_only()),
        }
    }

    /// The next read starts again at one group (a direction switch).
    fn restart_read_ahead(&mut self) {
        match self {
            Source::Table(t) => t.it.restart_read_ahead(),
            Source::Level(l) => {
                if let Some(it) = l.it.as_mut() {
                    it.restart_read_ahead();
                }
            }
            Source::Mem(..) | Source::V1(_) => {}
        }
    }

    /// The current entry's user key, valid until the next step.
    #[inline]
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
            Source::V1(t) => t.key(),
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
            Source::V1(t) => t.seq(),
        }
    }

    /// The current entry's kind.
    #[inline]
    pub(crate) fn kind(&self) -> Kind {
        match self {
            Source::Mem(m, _) => m.kind(),
            Source::Table(t) => t.cur.kind,
            Source::Level(l) => l.cur.kind,
            Source::V1(t) => t.kind(),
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
            Source::V1(_) => 0,
        }
    }

    /// The current entry's value, valid until the next step. A table's packed
    /// value is decoded on the first call for the entry; `Corruption` if that
    /// fails (never its stored bytes). A table's large value is not read:
    /// [`Val::Large`] says where it is. (A key-only scan's packed and large
    /// values are empty.)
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
            Source::V1(t) => Ok(Val::Bytes(t.value())),
        }
    }

    /// The current entry's packed value, not decoded (`None` for a raw one or
    /// a memtable's).
    #[inline]
    pub(crate) fn packed(&self) -> Option<PackedRef<'_>> {
        match self {
            Source::Table(t) => t.cur.packed(t.it.lent()),
            Source::Level(l) if l.live => l.cur.packed(l.it.as_ref().and_then(TableIt::lent)),
            _ => None,
        }
    }
}

/// A reverse call on `Source::V1`, the `scan_sources` test hook's
/// forward-only v1 table.
#[cold]
fn forward_only() -> Error {
    Error::InvalidArgument("a v1 table source is forward-only: no reverse iteration".into())
}

/// A table source's current entry. `Table2Iter` lends each entry only until
/// its next step, while the merge reads a source's entry after other sources
/// step, so the entry is copied into these buffers, which the source owns and
/// reuses: no allocation per entry once they have grown to the largest key and
/// value.
///
/// A packed value (kinds 2 and 5) is **decoded lazily**. As the source steps
/// onto it, the decoded buffer is grown to the value's raw length (read from
/// its varint), so the charge taken at the step covers it. Its stored bytes
/// are not copied: the source's own table iterator lends them again where they
/// lie (the read-ahead buffer or a cached page, already charged), as it has
/// not moved since the step (only this source's step moves it, and that
/// replaces the entry; [`TableIt::lent`]); the decode itself runs on the first
/// [`Current::value`] for the entry, with the table's dictionary read where the
/// table keeps it. A hidden version, one passed in
/// place, or one whose value is never read is never decoded. A key-only scan
/// copies nothing.
///
/// A **large** value is left in the table: nothing of it is read or held, and
/// [`Current::value`] says where it is ([`Val::Large`]), asked of the source's
/// iterator as a packed value's stored bytes are.
#[derive(Debug)]
struct Current {
    key: Vec<u8>,
    seq: Seq,
    kind: Kind,
    /// A raw value's bytes (empty for a packed or a large one, which the
    /// source's iterator lends).
    value: Vec<u8>,
    /// Where the value is.
    form: Form,
    /// The packed value's dictionary slot.
    dict: u16,
    /// The packed value's decode.
    lazy: Lazy,
    /// The table being read, when it has a codec (its dictionaries
    /// decode its packed values); `None` for a codec-0
    /// table, whose packed entry (there is none in a table that parses) is
    /// `Corruption` when its value is read.
    codec: Option<Arc<LoadedTable>>,
    /// A key-only scan (`IterOptions::keys_only`): a packed or large value is
    /// not looked at and reads as empty.
    keys_only: bool,
}

/// Where the value of a [`Current`] or of a `DbIter`'s saved entry is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Form {
    /// In the entry's own buffer.
    Raw,
    /// Packed: decoded on the first read of the value.
    Packed,
    /// Large: in its table, unread.
    Large,
}

impl Current {
    /// The key buffer starts with `room`'s bytes ([`Room::key`]). It and the
    /// value buffer grow to the largest the source passes and keep that room.
    fn new(keys_only: bool, room: Room) -> Current {
        Current {
            key: Vec::with_capacity(room.key()),
            seq: 0,
            kind: Kind::Value,
            value: Vec::new(),
            form: Form::Raw,
            dict: 0,
            lazy: Lazy::default(),
            codec: None,
            keys_only,
        }
    }

    /// The table the source reads from now (`t`), kept when it has a codec. A
    /// packed entry of the table before (never read before the next step) can
    /// no longer decode: it would fail, never decode under the new table's
    /// dictionary.
    fn reading(&mut self, t: &Arc<LoadedTable>) {
        self.codec = (t.table().footer().codec.codec_mask != 0).then(|| Arc::clone(t));
        if self.form == Form::Packed {
            self.value.clear();
            self.lazy.reset(&[]);
        }
    }

    /// Bytes its buffers hold (the decoded buffer's as reserved at the
    /// step).
    #[inline]
    fn held_bytes(&self) -> usize {
        self.key.capacity() + self.value.capacity() + self.lazy.room
    }

    /// Copies entry `e`. A packed value (kinds 2 and 5) is set up for a lazy
    /// decode instead, and a large one left in its table (out of line).
    #[inline]
    fn set(&mut self, e: &EntryRef<'_>) -> Result<()> {
        if crate::table2::is_deferred(e.kind) {
            self.set_deferred(e);
            return Ok(());
        }
        self.form = Form::Raw;
        self.key.clear();
        self.key.extend_from_slice(e.key);
        self.seq = e.seq;
        self.kind = kind_of(e.kind);
        self.value.clear();
        self.value.extend_from_slice(e.value);
        Ok(())
    }

    /// [`Current::set`] for a packed value: the decoded buffer grown to its
    /// raw length, its stored bytes left where the iterator lends them; no
    /// decode (see the type's docs); and for a large one, of which nothing is
    /// kept. A key-only scan sets up nothing: its value reads as empty.
    #[cold]
    #[inline(never)]
    fn set_deferred(&mut self, e: &EntryRef<'_>) {
        self.key.clear();
        self.key.extend_from_slice(e.key);
        self.seq = e.seq;
        self.kind = kind_of(e.kind);
        self.value.clear();
        if self.keys_only {
            self.form = Form::Raw;
            return;
        }
        if e.kind == ValueKind::Large {
            self.form = Form::Large;
            return;
        }
        self.form = Form::Packed;
        self.dict = e.dict;
        self.lazy.reset(e.value);
    }

    /// The current entry's value: a packed one decoded on the first call,
    /// from the stored bytes the source's iterator `it` lends (`Corruption` if
    /// it fails: never its stored bytes); a large one where `it` left it.
    #[inline]
    fn value<'s>(&'s self, it: Option<&'s TableIt<'_>>) -> Result<Val<'s>> {
        match self.form {
            Form::Raw => Ok(Val::Bytes(&self.value)),
            Form::Packed => self.decoded(|| it.and_then(TableIt::lent)).map(Val::Bytes),
            // Never read as the empty `value`.
            Form::Large => it
                .and_then(TableIt::large_at)
                .map(Val::Large)
                .ok_or_else(|| {
                    Error::InvalidArgument("a large value read after its source moved".into())
                }),
        }
    }

    /// [`Current::value`] for a packed value.
    #[cold]
    #[inline(never)]
    fn decoded<'s>(&'s self, stored: impl FnOnce() -> Option<&'s [u8]>) -> Result<&'s [u8]> {
        self.lazy.get(|out| match stored() {
            Some(b) => unpack(self.codec.as_deref(), self.dict, b, out),
            None => {
                out.clear();
                Err(Error::InvalidArgument(
                    "a packed value read after its source moved".into(),
                ))
            }
        })
    }

    /// The packed entry's stored bytes (`stored`, lent by the source's
    /// iterator), table and slot, for a packed one.
    #[inline]
    fn packed<'s>(&'s self, stored: Option<&'s [u8]>) -> Option<PackedRef<'s>> {
        if self.form != Form::Packed {
            return None;
        }
        Some(PackedRef {
            stored: stored?,
            table: self.codec.as_ref(),
            dict: self.dict,
        })
    }
}

/// Decodes `stored`, a packed value of slot `dict` of `table` (`None`: a table
/// with no codec), into `out`.
pub(crate) fn unpack(
    table: Option<&LoadedTable>,
    dict: u16,
    stored: &[u8],
    out: &mut Vec<u8>,
) -> Result<()> {
    match table {
        Some(t) => t.unpack(dict, stored, out),
        None => {
            out.clear();
            Err(Error::corruption(
                "a packed value (codec 4) in a table whose footer names no codec",
            ))
        }
    }
}

/// A source's current packed entry, not decoded: its stored bytes, its table
/// (`None`: one with no codec) and its slot. The reverse resolver copies it
/// into its saved entry instead of decoding every visible version it passes,
/// and `scan_with` decodes it into the pair it returns.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PackedRef<'s> {
    pub stored: &'s [u8],
    pub table: Option<&'s Arc<LoadedTable>>,
    pub dict: u16,
}

/// One packed value's decode, made on the first read of the value, through
/// `&self` (the lending iterators' `value()` takes `&self`): a [`OnceCell`]
/// holds the decoded buffer, or the failure. [`Lazy::reset`] (`&mut`, at the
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
    /// Ready for a new packed value whose stored bytes are `stored`: the
    /// last decode's buffer kept and grown to the value's room (its varint;
    /// nothing on a bad raw length, which the decode reports).
    pub(crate) fn reset(&mut self, stored: &[u8]) {
        let spare = self.spare.get_mut();
        if let Some(Some(v)) = self.done.take() {
            *spare = v;
        }
        spare.clear();
        if let Ok((raw, _)) = crate::compress::parse_raw_len(stored) {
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

/// A packed value whose decode failed, read again.
#[cold]
fn failed_before() -> Error {
    Error::corruption("a packed value whose decode failed")
}

/// A loaded table as its iterator's owner: the iterator holds the table, and
/// so its metadata charge, for its own life and no longer, so a source that
/// moves on from a table lets it go.
pub(crate) struct Held(Arc<LoadedTable>);

impl Held {
    /// For `Db::stats`: the read counters of the table's store. Looked up when
    /// a scan event counts, so making an iterator moves no shared count.
    fn read_stats(&self) -> Option<&ReadCounters> {
        self.0.read_stats().map(|s| &**s)
    }
}

impl Borrow<Table2> for Held {
    #[inline]
    fn borrow(&self) -> &Table2 {
        self.0.table()
    }
}

/// A table v2 iterator: through the block cache, which it fills (a user scan:
/// hits verify nothing, a miss reads ahead, verifies and inserts the group it
/// reaches), or straight from the file (compaction, which must not fill the
/// cache; a user scan of a store with no cache), reading ahead and verifying
/// every group it reaches. It owns its table ([`Held`]) and its view of the
/// cache. It reads no large value ([`TableIt::large_at`]).
pub(crate) enum TableIt<'a> {
    Cached(Table2Iter<'a, CacheRef<'a>, Held, CacheRef<'a>>),
    Direct(Table2Iter<'a, PageCache, Held, PageCache>),
}

/// How a merge's table iterators read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reads {
    /// A user scan: adaptive read-ahead (one group, then doubling up to
    /// `READAHEAD_PAGES`), through the cache if there is one.
    Scan,
    /// An engine scan of at most this many entries: adaptive, each source's
    /// reads sized from what the limit still asks for.
    Hinted(usize),
    /// Compaction: reads of this many pages (`P_c`; at most `READAHEAD_PAGES`)
    /// from the first, from the file (its inputs are read in order, whole).
    Direct(u64),
}

impl Reads {
    /// A long-lived iterator makes its buffers as it needs them; a bounded
    /// scan and a compaction at once.
    fn room(self) -> Room {
        match self {
            Reads::Scan => Room::OnDemand,
            Reads::Hinted(_) | Reads::Direct(_) => Room::Full,
        }
    }
}

impl<'a> TableIt<'a> {
    /// An iterator over `t`, through `pages` if given, starting from the
    /// read-ahead state `ra` (a buffer to reuse, a read size, the entries
    /// yielded) a previous table of the same source handed over.
    fn new(
        t: Arc<LoadedTable>,
        pages: Option<&'a Pages>,
        reads: Reads,
        ra: ReadAhead,
    ) -> TableIt<'a> {
        let room = reads.room();
        match pages {
            Some(p) => {
                let it = Table2::owning_iter_in(Held(t), Some(CacheRef::new(Some(p))), room)
                    .with_read_stats(Held::read_stats)
                    .leaving_large();
                TableIt::Cached(
                    match reads {
                        Reads::Hinted(limit) => it.hinted(limit),
                        Reads::Scan | Reads::Direct(_) => it,
                    }
                    .with_read_ahead(ra),
                )
            }
            None => {
                let it = Table2::owning_iter_in(Held(t), None, room)
                    .with_read_stats(Held::read_stats)
                    .leaving_large();
                TableIt::Direct(
                    match reads {
                        Reads::Hinted(limit) => it.adaptive().hinted(limit),
                        Reads::Scan => it.adaptive(),
                        Reads::Direct(pages) => it.with_max_pages(pages).compaction_input(),
                    }
                    .with_read_ahead(ra),
                )
            }
        }
    }

    /// Bytes of buffers the iterator holds.
    #[inline]
    fn held_bytes(&self) -> usize {
        match self {
            TableIt::Cached(i) => i.buffer_bytes(),
            TableIt::Direct(i) => i.buffer_bytes(),
        }
    }

    /// The stored bytes of the packed entry the last step copied into the
    /// source's [`Current`], lent from the iterator while it has not moved
    /// since ([`Table2Iter::lent_value`]).
    #[inline]
    fn lent(&self) -> Option<&[u8]> {
        match self {
            TableIt::Cached(i) => i.lent_value(),
            TableIt::Direct(i) => i.lent_value(),
        }
    }

    /// Where the large value of the entry last stepped to is
    /// ([`Table2Iter::large_at`]).
    #[inline]
    fn large_at(&self) -> Option<LargeAt<'_>> {
        match self {
            TableIt::Cached(i) => i.large_at(),
            TableIt::Direct(i) => i.large_at(),
        }
    }

    /// Forgets the lent entry before a move other than a step.
    #[inline]
    fn unlend(&mut self) {
        match self {
            TableIt::Cached(i) => i.unlend(),
            TableIt::Direct(i) => i.unlend(),
        }
    }

    /// The read-ahead buffer and size, for the source's next table.
    fn take_read_ahead(&mut self) -> ReadAhead {
        self.unlend();
        match self {
            TableIt::Cached(i) => i.take_read_ahead(),
            TableIt::Direct(i) => i.take_read_ahead(),
        }
    }

    fn seek(&mut self, key: &[u8]) -> Result<()> {
        self.unlend();
        match self {
            TableIt::Cached(i) => i.seek(key),
            TableIt::Direct(i) => i.seek(key),
        }
    }

    /// Steps to the next entry, copied into `cur`; `Ok(false)` at the end.
    #[inline]
    fn step(&mut self, cur: &mut Current) -> Result<bool> {
        let e = match self {
            TableIt::Cached(i) => i.next()?,
            TableIt::Direct(i) => i.next()?,
        };
        match e {
            Some(e) => {
                cur.set(&e)?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Steps past every entry whose user key is `cur`'s, to the first
    /// with another, copied into `cur`; `Ok(false)` at the end. Passed
    /// entries are compared in place, not copied.
    fn skip(&mut self, cur: &mut Current) -> Result<bool> {
        loop {
            let e = match self {
                TableIt::Cached(i) => i.next()?,
                TableIt::Direct(i) => i.next()?,
            };
            match e {
                Some(e) if e.key == cur.key.as_slice() => {}
                Some(e) => {
                    cur.set(&e)?;
                    return Ok(true);
                }
                None => return Ok(false),
            }
        }
    }

    /// Positions after the last entry whose user key is `<= key`
    /// ([`Table2Iter::seek_for_prev`]).
    fn seek_for_prev(&mut self, key: &[u8]) -> Result<()> {
        self.unlend();
        match self {
            TableIt::Cached(i) => i.seek_for_prev(key),
            TableIt::Direct(i) => i.seek_for_prev(key),
        }
    }

    /// Positions after the last entry whose user key is `< key`.
    fn seek_before(&mut self, key: &[u8]) -> Result<()> {
        self.unlend();
        match self {
            TableIt::Cached(i) => i.seek_before(key),
            TableIt::Direct(i) => i.seek_before(key),
        }
    }

    /// Positions after the table's last entry (a seek).
    fn seek_to_last(&mut self) -> Result<()> {
        self.unlend();
        match self {
            TableIt::Cached(i) => i.seek_to_last(),
            TableIt::Direct(i) => i.seek_to_last(),
        }
    }

    /// Positions after the table's last entry, keeping the read size handed
    /// over (a level's reverse walk).
    fn seek_end(&mut self) -> Result<()> {
        self.unlend();
        match self {
            TableIt::Cached(i) => i.seek_end(),
            TableIt::Direct(i) => i.seek_end(),
        }
    }

    /// The next read starts again at one group.
    fn restart_read_ahead(&mut self) {
        self.unlend();
        match self {
            TableIt::Cached(i) => i.restart_read_ahead(),
            TableIt::Direct(i) => i.restart_read_ahead(),
        }
    }

    /// Steps back to the previous entry, copied into `cur`; `Ok(false)` before
    /// the first.
    #[inline]
    fn step_back(&mut self, cur: &mut Current) -> Result<bool> {
        let e = match self {
            TableIt::Cached(i) => i.prev()?,
            TableIt::Direct(i) => i.prev()?,
        };
        match e {
            Some(e) => {
                cur.set(&e)?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Steps back past every entry whose user key is `cur`'s, to the last with
    /// a smaller one, copied into `cur`; `Ok(false)` before the first. Passed
    /// entries are compared in place.
    fn skip_back(&mut self, cur: &mut Current) -> Result<bool> {
        loop {
            let e = match self {
                TableIt::Cached(i) => i.prev()?,
                TableIt::Direct(i) => i.prev()?,
            };
            match e {
                Some(e) if e.key == cur.key.as_slice() => {}
                Some(e) => {
                    cur.set(&e)?;
                    return Ok(true);
                }
                None => return Ok(false),
            }
        }
    }
}

/// One table v2 as a source.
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
        keys_only: bool,
    ) -> TableSource<'a> {
        let mut cur = Current::new(keys_only, reads.room());
        cur.reading(&t);
        TableSource {
            it: TableIt::new(t, pages, reads, ReadAhead::default()),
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
        keys_only: bool,
    ) -> LevelIter<'a> {
        LevelIter {
            tables,
            pages,
            reads,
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
            self.cur.codec = None;
            return Ok(false);
        };
        let t = h.table()?;
        self.cur.reading(&t);
        self.it = Some(TableIt::new(t, self.pages, self.reads, ra));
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
        let Some(i) = i.checked_sub(1) else {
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
        let Some(i) = i.checked_sub(1) else {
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

    /// Opens the table before the one read (`next - 2`, as `open` leaves
    /// `next` one past the table it opens), positioned after its last
    /// entry; `false` (and nothing before) at the level's first table.
    fn open_back(&mut self) -> Result<bool> {
        let Some(i) = self.next.checked_sub(2) else {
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
/// - **Read sizes**: a user scan's iterators read adaptively (one group, then
///   doubling up to `READAHEAD_PAGES` pages), with a cache or without; an
///   engine scan's ([`ReadSet::scan`]) start at the hint its limit gives, and
///   every read of a source holds at most the hint of what the limit still
///   asks for; compaction's read `READAHEAD_PAGES` pages from the first
///   ([`ReadSet::new`] with `None`).
pub(crate) struct ReadSet<'a> {
    pages: Option<&'a Pages>,
    reads: Reads,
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
                Reads::Direct(READAHEAD_PAGES)
            },
            tables: Vec::new(),
            levels: Vec::new(),
        }
    }

    /// Compaction's set: from the files, in reads of `read_pages` pages
    /// (`P_c`), within `1..=READAHEAD_PAGES`.
    pub(crate) fn compaction(read_pages: u64) -> ReadSet<'a> {
        ReadSet {
            reads: Reads::Direct(read_pages.clamp(1, READAHEAD_PAGES)),
            ..ReadSet::new(None)
        }
    }

    /// A user scan's set of at most `limit` entries: through `pages` if the
    /// store has a cache, else from the files; adaptive reads either way,
    /// sized from `limit`.
    pub(crate) fn scan(pages: Option<&'a Pages>, limit: usize) -> ReadSet<'a> {
        ReadSet {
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
        let tables = std::mem::take(&mut self.tables);
        let levels = std::mem::take(&mut self.levels);
        let mems = mems.into_iter();
        let mut out = Vec::with_capacity(mems.size_hint().0 + tables.len() + levels.len());
        out.extend(mems.map(Source::mem));
        for t in tables {
            out.push(Source::Table(TableSource::new(t, pages, reads, false)));
        }
        for l in levels {
            let tables = LevelTables::Borrowed(l);
            out.push(Source::Level(LevelIter::new(tables, pages, reads, false)));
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
    /// False once the source is exhausted.
    live: bool,
}

impl Head {
    const DONE: Head = Head {
        prefix: u64::MAX,
        len: 0,
        seq: 0,
        live: false,
    };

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
    /// Merges `sources`, listed newest first, from the first entry whose
    /// user key is `>= start` (from the beginning if `start` is `None`).
    pub(crate) fn new(sources: Vec<Source<'a>>, start: Option<&[u8]>) -> Result<Self> {
        Self::with_kernels(sources, start, gluon_simd::kernels())
    }

    /// As [`MergingIter::new`], comparing keys through `kernels`.
    pub(crate) fn with_kernels(
        sources: Vec<Source<'a>>,
        start: Option<&[u8]>,
        kernels: &'static Kernels,
    ) -> Result<Self> {
        let tree = sources.len() > LINEAR_MAX_SOURCES;
        Self::with_selection(sources, start, kernels, tree)
    }

    /// As [`MergingIter::with_kernels`], with the selection structure
    /// forced: the loser tree if `tree`, else the linear pass.
    fn with_selection(
        sources: Vec<Source<'a>>,
        start: Option<&[u8]>,
        kernels: &'static Kernels,
        tree: bool,
    ) -> Result<Self> {
        Self::selection(sources, start, kernels, tree).map_err(|(e, _)| e)
    }

    /// As [`MergingIter::new`], for a compaction: an
    /// error names the source whose first step raised it ([`Fault`]), so the
    /// job can tell which input table it read.
    pub(crate) fn new_attributed(
        sources: Vec<Source<'a>>,
        start: Option<&[u8]>,
    ) -> std::result::Result<Self, (Error, Fault)> {
        let tree = sources.len() > LINEAR_MAX_SOURCES;
        Self::selection(sources, start, gluon_simd::kernels(), tree)
    }

    /// [`MergingIter::with_selection`], an error with its [`Fault`].
    fn selection(
        mut sources: Vec<Source<'a>>,
        start: Option<&[u8]>,
        kernels: &'static Kernels,
        tree: bool,
    ) -> std::result::Result<Self, (Error, Fault)> {
        let mut heads = Vec::with_capacity(sources.len());
        for (i, s) in sources.iter_mut().enumerate() {
            let step = match start {
                Some(k) => s.seek(k).and_then(|()| s.advance()),
                None => s.advance(),
            };
            match step {
                Ok(live) => heads.push(Head::of(s, live)),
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
        };
        it.rebuild::<false>();
        Ok(it)
    }

    /// A merge over `sources` (newest first) positioned nowhere: no source is
    /// read until the first seek of either kind (a `DbIter` whose first call
    /// is a reverse seek reads no first group of any table).
    pub(crate) fn unpositioned(sources: Vec<Source<'a>>) -> Self {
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
            self.heads[i] = Head::of(&self.sources[i], live);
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
    #[inline]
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

    /// Recomputes the winner (in direction `R`) from every head: a linear
    /// pass, or a full rebuild of the tree.
    fn rebuild<const R: bool>(&mut self) {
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
        self.heads[w] = Head::of(&self.sources[w], live);
        if W {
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
        for j in 0..self.sources.len() {
            if j != w && self.same_user_key(j, w) {
                let live = self.sources[j].skip_user_key()?;
                self.note(j);
                self.heads[j] = Head::of(&self.sources[j], live);
                others = true;
            }
        }
        let live = self.sources[w].skip_user_key()?;
        self.note(w);
        self.heads[w] = Head::of(&self.sources[w], live);
        if others {
            // A loser tree replays only the winner's path.
            self.rebuild::<false>();
        } else {
            self.replay::<false>(w);
        }
        Ok(())
    }

    /// Turns the merge to reverse and positions every source on its last entry
    /// whose user key is `<= key` (each source's last entry if `None`); the
    /// winner is then the greatest entry in internal order among them (user
    /// key descending, seq ascending). Every source is moved and the selection
    /// rebuilt, as [`MergingIter::seek`]. `InvalidArgument` on a forward-only
    /// source (`Source::V1`).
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
        self.replay::<true>(w);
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
        for j in 0..self.sources.len() {
            if j != w && self.same_user_key(j, w) {
                let live = self.sources[j].skip_user_key_back()?;
                self.note(j);
                self.heads[j] = Head::of(&self.sources[j], live);
                others = true;
            }
        }
        let live = self.sources[w].skip_user_key_back()?;
        self.note(w);
        self.heads[w] = Head::of(&self.sources[w], live);
        if others {
            self.rebuild::<true>();
        } else {
            self.replay::<true>(w);
        }
        Ok(())
    }

    /// Every table source's next read starts again at one group (a `DbIter`'s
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

/// Live pairs with `start <= key < end` (no upper bound if `end` is `None`)
/// as of `snapshot`, in key order, at most `limit` of them: for each user
/// key the newest version with `seq <= snapshot`, skipped if a tombstone.
#[cfg(test)]
pub(crate) fn scan(
    sources: Vec<Source<'_>>,
    snapshot: Seq,
    start: &[u8],
    end: Option<&[u8]>,
    limit: usize,
) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
    scan_spanned(sources, snapshot, start, end, limit, None)
}

/// [`scan`] with range tombstones: `span`, if any, is asked each key's newest
/// covering sequence; a key whose newest visible version is below it is
/// dropped.
pub(crate) fn scan_spanned(
    sources: Vec<Source<'_>>,
    snapshot: Seq,
    start: &[u8],
    end: Option<&[u8]>,
    limit: usize,
    span: Option<&mut SpanCursor>,
) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
    scan_with(
        sources,
        snapshot,
        start,
        end,
        limit,
        gluon_simd::kernels(),
        span,
    )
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

/// [`scan`], comparing keys through `kernels`.
///
/// Only returned pairs are copied, and of the large values only theirs are
/// read, each straight into its pair. A packed value is decoded once, into its
/// pair and not into the source's buffer first; without a dictionary the pair's
/// vector keeps the decoder's working room (192 B) as spare capacity.
///
/// Versions of the key last returned are recognised by comparing with the
/// result's last key; a visible tombstone makes the merge skip its key in every
/// source in place ([`MergingIter::skip_user_key`]), so no key is kept aside.
fn scan_with(
    sources: Vec<Source<'_>>,
    snapshot: Seq,
    start: &[u8],
    end: Option<&[u8]>,
    limit: usize,
    kernels: &'static Kernels,
    mut span: Option<&mut SpanCursor>,
) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let mut out: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    if limit == 0 || end.is_some_and(|e| e <= start) {
        return Ok(out);
    }
    let mut it = MergingIter::with_kernels(sources, Some(start), kernels)?;
    while out.len() < limit {
        let Some(w) = it.current() else { break };
        let s = it.source(w);
        let key = s.key();
        if end.is_some_and(|end| key >= end) {
            break;
        }
        let step = if s.seq() > snapshot || out.last().is_some_and(|(k, _)| k.as_slice() == key) {
            Step::Pass
        } else if let Some(sp) = span.as_deref_mut()
            && sp.seq_at(key)?.0 > s.seq()
        {
            // The newest visible version is covered.
            Step::Drop
        } else {
            match s.kind() {
                Kind::Value => {
                    let v = match s.packed() {
                        Some(p) => {
                            let mut v = Vec::new();
                            unpack(p.table.map(|t| &**t), p.dict, p.stored, &mut v)?;
                            v
                        }
                        None => s.value()?.into_vec()?,
                    };
                    out.push((key.to_vec(), v));
                    Step::Take
                }
                Kind::Tombstone => Step::Drop,
            }
        };
        match step {
            Step::Pass | Step::Take => it.advance()?,
            Step::Drop => it.skip_user_key()?,
        }
    }
    Ok(out)
}

/// One source for [`scan_sources`]. Test hook; not API.
#[doc(hidden)]
#[derive(Debug)]
pub enum ScanSource {
    /// A memtable, read as a user scan reads it.
    Mem(Arc<Memtable>),
    /// One table (an L0 table), read as a user scan reads it.
    Table(Arc<crate::table::Table>),
    /// One level: non-overlapping tables sorted by key, each with the
    /// metadata its builder returned.
    Level(Vec<(crate::table::TableMeta, Arc<crate::table::Table>)>),
}

/// [`scan`] over `sources`, listed newest first, with the merge's key
/// comparisons made through `kernels`. Test hook: it lets the tests build any
/// mix of sources and force a SIMD level. Results must equal `Db::scan`'s for
/// the same sources and must not depend on `kernels`. Not API.
#[doc(hidden)]
pub fn scan_sources(
    sources: Vec<ScanSource>,
    snapshot: Seq,
    start: &[u8],
    end: Option<&[u8]>,
    limit: usize,
    kernels: &'static gluon_simd::Kernels,
) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
    // The hook's tables are v1 (its tests build them with the v1 table API,
    // kept as a test oracle), read by the v1 table iterator. A level's tables
    // are sorted and disjoint, so each is merged as its own source: no two of
    // them hold the same user key, so the merged stream is the one a level
    // source gives.
    let mut out: Vec<Source<'_>> = Vec::with_capacity(sources.len());
    for s in sources {
        match s {
            ScanSource::Mem(m) => out.push(Source::mem(&m)),
            // User scans fill the block cache, as `Db::scan`'s sources do.
            ScanSource::Table(t) => out.push(Source::V1(t.iter_with(true))),
            ScanSource::Level(ts) => {
                out.extend(ts.into_iter().map(|(_, t)| Source::V1(t.iter_with(true))));
            }
        }
    }
    let sources = out;
    scan_with(sources, snapshot, start, end, limit, kernels, None)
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
        use crate::table::table_path;
        use crate::table_cache::identity;
        use crate::table2::{FileSink, ObjectIdentity, Table2, Table2Builder, Table2Options};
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
        // The level's tables are table v2.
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
                let mut b = Table2Builder::new(sink, Table2Options::default(), id).unwrap();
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
                let table = Table2::open(&fs, &path, m.pages, identity(&meta)).unwrap();
                TableHandle::fixed(meta, Arc::new(LoadedTable::fixed(table)))
            })
            .collect();

        let mut set = ReadSet::new(None);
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
