//! [`PinnedValue`] and [`PinnedRows`], values that the caller holds where the block
//! cache has them.

use std::fmt;
use std::ops::Deref;
use std::sync::Arc;

use crate::error::Result;
use crate::iter::{Rows, Val};
use crate::table_base::cached::CachedPage;

/// Where a point read leaves its value if the caller can hold a cache entry.
#[derive(Debug, Default)]
pub(crate) enum Slot {
    /// The caller wants a copy.
    #[default]
    Off,
    /// Nothing yet. After a read: the value is in the read's buffer.
    Want,
    /// As `Want`, for a long value that got no place in the block cache.
    Passing,
    /// The bytes from the first number on, as many as the second says.
    Held(Arc<CachedPage>, usize, usize),
}

impl Slot {
    #[inline]
    pub(crate) fn wanted(&self) -> bool {
        !matches!(self, Slot::Off)
    }
}

/// What a point read returns: a copy, or a [`PinnedValue`].
pub(crate) trait Answer: Sized {
    fn slot() -> Slot;
    fn own(value: Vec<u8>) -> Self;
    fn of(value: PinnedValue) -> Self;
    /// The value of a read that had `slot` and `value`; makes both ready for the
    /// next one.
    fn take(slot: &mut Slot, value: &mut Vec<u8>) -> Self;
}

impl Answer for Vec<u8> {
    #[inline]
    fn slot() -> Slot {
        Slot::Off
    }

    #[inline]
    fn own(value: Vec<u8>) -> Self {
        value
    }

    #[inline]
    fn of(value: PinnedValue) -> Self {
        value.into_vec()
    }

    #[inline]
    fn take(_: &mut Slot, value: &mut Vec<u8>) -> Self {
        std::mem::take(value)
    }
}

impl Answer for PinnedValue {
    #[inline]
    fn slot() -> Slot {
        Slot::Want
    }

    #[inline]
    fn own(value: Vec<u8>) -> Self {
        PinnedValue(Place::Own(value))
    }

    #[inline]
    fn of(value: PinnedValue) -> Self {
        value
    }

    #[inline]
    fn take(slot: &mut Slot, value: &mut Vec<u8>) -> Self {
        PinnedValue(match std::mem::replace(slot, Slot::Want) {
            Slot::Held(p, at, len) => Place::Held(p, at, len),
            Slot::Passing => Place::Passing(std::mem::take(value)),
            Slot::Off | Slot::Want => Place::Own(std::mem::take(value)),
        })
    }
}

/// A value, or a part of one, that the caller holds without a copy.
///
/// [`Db::get_pinned`], [`Db::multi_get_pinned`] and [`Db::get_part_pinned`] return it.
/// It reads as a `[u8]`. The bytes stay as they are for as long as it lives, whatever
/// is written, flushed or evicted meanwhile.
///
/// **It holds memory of its own.** While it lives, the block of the cache that the
/// value lies in stays in memory: a few KiB for a short value, which shares its block
/// with others, and about its own length for a longer one
/// ([`PinnedValue::memory_bytes`]). If the cache drops the block, that memory belongs to the caller:
/// [`Options::memory_budget`] does not count it, as it does not count the copy that
/// [`Db::get`] returns. Drop the value when it is no longer needed, and use
/// [`PinnedValue::into_vec`] to keep a small value for long.
///
/// ```
/// use std::{path::Path, sync::Arc};
/// use gluon_storage::{Db, Options, fs::SimFs};
///
/// # fn main() -> gluon_storage::Result<()> {
/// let db = Db::open(Arc::new(SimFs::new()), Path::new("/db"), Options::default())?;
/// db.put(b"apple", b"red")?;
/// let value = db.get_pinned(b"apple")?.expect("it was just written");
/// db.delete(b"apple")?;
/// assert_eq!(&value[..], b"red");
/// # drop(value);
/// # db.close()
/// # }
/// ```
///
/// [`Db::get`]: crate::Db::get
/// [`Db::get_pinned`]: crate::Db::get_pinned
/// [`Db::multi_get_pinned`]: crate::Db::multi_get_pinned
/// [`Db::get_part_pinned`]: crate::Db::get_part_pinned
/// [`Options::memory_budget`]: crate::Options::memory_budget
#[derive(Clone)]
pub struct PinnedValue(Place);

#[derive(Clone)]
enum Place {
    /// No entry of the block cache has it.
    Own(Vec<u8>),
    /// As `Own`: a long value that got no place in the block cache.
    Passing(Vec<u8>),
    /// The bytes from the first number on, as many as the second says.
    Held(Arc<CachedPage>, usize, usize),
}

impl PinnedValue {
    /// The value as a `Vec`: a copy, unless it lies in no block of the cache.
    pub fn into_vec(self) -> Vec<u8> {
        match self.0 {
            Place::Own(v) | Place::Passing(v) => v,
            Place::Held(..) => self.to_vec(),
        }
    }

    /// The memory that stays in use while this value lives, in bytes: the whole
    /// block of the cache that it lies in, or its own copy. What the allocator adds by
    /// rounding up is not counted.
    pub fn memory_bytes(&self) -> usize {
        match &self.0 {
            Place::Own(v) | Place::Passing(v) => v.capacity(),
            Place::Held(p, ..) => p.all().len(),
        }
    }

    /// The bytes, if the entry cache should keep a copy of this row beside the block
    /// cache.
    ///
    /// Not if the value is most of the entry it lies in: that one is already the row's
    /// own, and the copy would hold the same bytes twice. A row among others is worth
    /// it, because it can stay when its block goes. And not if the block cache just
    /// refused the value.
    #[inline]
    pub(crate) fn for_entry_cache(&self) -> Option<&[u8]> {
        match &self.0 {
            Place::Own(v) => Some(v),
            Place::Passing(_) => None,
            Place::Held(p, _, len) => (2 * len <= p.all().len()).then_some(self),
        }
    }
}

impl Deref for PinnedValue {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        match &self.0 {
            Place::Own(v) | Place::Passing(v) => v,
            Place::Held(p, at, len) => &p.all()[*at..*at + *len],
        }
    }
}

impl AsRef<[u8]> for PinnedValue {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl fmt::Debug for PinnedValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

/// The rows of one range read, whose values stay where the block cache has them.
///
/// [`Db::scan_pinned`] and, with the last row first, [`Db::scan_rev_pinned`] fill it.
/// The keys are copied. Values that no block of the
/// cache holds are copied too: those of a memtable, those of a range in which a range
/// delete may lie, and all of them without a block cache. So are, from the last row on,
/// some values beside deleted or replaced rows. Use the same `PinnedRows` for
/// many reads: each one replaces the rows and keeps the buffers.
///
/// **It holds memory of its own.** Every block that a row lies in stays in memory until
/// the rows are cleared, replaced or dropped, also if the cache drops it. That memory
/// belongs to the caller: [`Options::memory_budget`] does not count it. It is about the
/// size of the rows, as in a [`RangeBuf`], and at most one block more at each end for
/// each level and each table of level 0, if the blocks hold little else. A block is held once, but whole: also the keys of
/// deleted rows in it, and rows that a snapshot does not see or that newer ones replace.
/// So at worst each short row holds a block of a few KiB.
/// [`PinnedRows::memory_bytes`] says how much it is.
/// Call [`PinnedRows::clear`] when the rows are no longer needed.
///
/// ```
/// use std::{path::Path, sync::Arc};
/// use gluon_storage::{Db, Options, PinnedRows, fs::SimFs};
///
/// # fn main() -> gluon_storage::Result<()> {
/// let db = Db::open(Arc::new(SimFs::new()), Path::new("/db"), Options::default())?;
/// db.put(b"a", b"1")?;
/// db.put(b"b", b"2")?;
///
/// let mut rows = PinnedRows::new();
/// db.scan_pinned(b"a", None, 100, &mut rows)?;
/// for (key, value) in rows.iter() {
///     println!("{key:?} = {value:?}");
/// }
/// assert_eq!(rows.get(1), Some((&b"b"[..], &b"2"[..])));
/// rows.clear();
/// # db.close()
/// # }
/// ```
///
/// [`Db::scan_pinned`]: crate::Db::scan_pinned
/// [`Db::scan_rev_pinned`]: crate::Db::scan_rev_pinned
/// [`Options::memory_budget`]: crate::Options::memory_budget
/// [`RangeBuf`]: crate::RangeBuf
#[derive(Default, Clone)]
pub struct PinnedRows {
    keys: Vec<u8>,
    /// Values that no entry holds.
    own: Vec<u8>,
    held: Vec<Arc<CachedPage>>,
    rows: Vec<RowAt>,
}

/// Where a row lies: its key ends at `key` and starts where the one before ends;
/// its value is `len` bytes from `at` on of entry `held`, or of `own`.
#[derive(Clone, Copy)]
struct RowAt {
    key: usize,
    held: usize,
    at: usize,
    len: usize,
}

/// For [`RowAt::held`]: the value is in `own`.
const OWN: usize = usize::MAX;

impl PinnedRows {
    /// No rows. It allocates nothing until it is filled.
    pub fn new() -> PinnedRows {
        PinnedRows::default()
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether there are no rows.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Row `i` as `(key, value)`, in the order of the range; `None` past the last row.
    #[inline]
    pub fn get(&self, i: usize) -> Option<(&[u8], &[u8])> {
        let r = self.rows.get(i)?;
        let from = match i.checked_sub(1) {
            Some(before) => self.rows.get(before)?.key,
            None => 0,
        };
        let from_bytes = match self.held.get(r.held) {
            None => &self.own[..],
            Some(p) => p.all(),
        };
        Some((
            self.keys.get(from..r.key)?,
            from_bytes.get(r.at..r.at + r.len)?,
        ))
    }

    /// The rows as `(key, value)`, in the order of the range.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&[u8], &[u8])> + ExactSizeIterator {
        (0..self.len()).map(|i| self.get(i).unwrap_or_default())
    }

    /// Removes the rows, lets go of the blocks they lie in, and keeps the buffers.
    pub fn clear(&mut self) {
        self.keys.clear();
        self.own.clear();
        self.held.clear();
        self.rows.clear();
    }

    /// The memory that stays in use while these rows are held, in bytes: the blocks
    /// of the cache that they lie in, each counted once, and the buffers, used or not.
    /// What the allocator adds by rounding up is not counted.
    pub fn memory_bytes(&self) -> usize {
        self.held.iter().map(|p| p.all().len()).sum::<usize>()
            + self.held.capacity() * size_of::<Arc<CachedPage>>()
            + self.keys.capacity()
            + self.own.capacity()
            + self.rows.capacity() * size_of::<RowAt>()
    }

    /// Bytes to append values to that no entry holds.
    #[inline]
    pub(crate) fn own(&mut self) -> &mut Vec<u8> {
        &mut self.own
    }

    /// Adds rows of one block. `entry` holds it, and beside it is its place among the
    /// blocks held here, if it was lent before; without one its bytes are in `own`.
    /// The values lie one after the other from `at` on. `key` appends the key of a row
    /// and gives the length of its value.
    #[inline]
    pub(crate) fn block(
        &mut self,
        entry: Option<(&Arc<CachedPage>, &mut usize)>,
        mut at: usize,
        rows: impl Iterator<Item = usize>,
        mut key: impl FnMut(usize, &mut Vec<u8>) -> usize,
    ) {
        let held = entry.map_or(OWN, |(p, place)| self.hold(p, place));
        for r in rows {
            let len = key(r, &mut self.keys);
            let key = self.keys.len();
            self.rows.push(RowAt { key, held, at, len });
            at += len;
        }
    }

    /// As [`PinnedRows::block`] for `rows` in reverse, the last value of which ends at
    /// `end` of the entry.
    #[inline]
    pub(crate) fn block_back(
        &mut self,
        (entry, place): (&Arc<CachedPage>, &mut usize),
        mut end: usize,
        rows: impl Iterator<Item = usize>,
        mut key: impl FnMut(usize, &mut Vec<u8>) -> usize,
    ) {
        let held = self.hold(entry, place);
        for r in rows {
            let len = key(r, &mut self.keys);
            let key = self.keys.len();
            end -= len;
            let at = end;
            self.rows.push(RowAt { key, held, at, len });
        }
    }

    /// The number of entry `p`, which it holds from now on. `place`: that number, if
    /// the source lent the entry before; it is set.
    #[inline]
    fn hold(&mut self, p: &Arc<CachedPage>, place: &mut usize) -> usize {
        // Rows before may lie in the same block, with others between, also rows of
        // other tables.
        if !(self.held.get(*place)).is_some_and(|held| Arc::ptr_eq(held, p)) {
            *place = self.held.len();
            self.held.push(Arc::clone(p));
        }
        *place
    }

    /// Takes the last row back, whose value is that of another row's entry: the entry stays.
    pub(crate) fn pop(&mut self) {
        self.rows.pop();
        self.keys.truncate(self.rows.last().map_or(0, |r| r.key));
    }

    /// The value of the last row: what a read left in `slot`, or `own` from `base`
    /// on.
    pub(crate) fn take(&mut self, slot: Slot, base: usize) {
        let (held, at, len) = match slot {
            Slot::Held(p, at, len) => {
                self.held.push(p);
                (self.held.len() - 1, at, len)
            }
            Slot::Off | Slot::Want | Slot::Passing => (OWN, base, self.own.len() - base),
        };
        if let Some(r) = self.rows.last_mut() {
            (r.held, r.at, r.len) = (held, at, len);
        }
    }
}

impl fmt::Debug for PinnedRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedRows")
            .field("rows", &self.len())
            .field("memory_bytes", &self.memory_bytes())
            .finish()
    }
}

impl Rows for PinnedRows {
    #[inline]
    fn count(&self) -> usize {
        self.rows.len()
    }

    #[inline]
    fn last_is(&self, key: &[u8]) -> bool {
        let before = self.rows.len().checked_sub(2);
        let from = before.map_or(0, |i| self.rows[i].key);
        !self.rows.is_empty() && self.keys[from..] == *key
    }

    #[inline]
    fn key(&mut self, key: &[u8]) {
        self.keys.extend_from_slice(key);
        self.rows.push(RowAt {
            key: self.keys.len(),
            held: OWN,
            at: self.own.len(),
            len: 0,
        });
    }

    fn value(&mut self, v: Val<'_>) -> Result<()> {
        let base = self.own.len();
        let mut slot = Slot::Want;
        match v {
            Val::Bytes(b) => self.own.extend_from_slice(b),
            Val::End(at) => at.pin_to(&mut slot, &mut self.own)?,
        }
        self.take(slot, base);
        Ok(())
    }

    #[inline]
    fn pins(&mut self) -> Option<&mut PinnedRows> {
        Some(self)
    }
}
