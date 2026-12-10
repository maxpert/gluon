//! The memtable: an in-memory sorted buffer of recent writes.
//!
//! Entries are kept in internal order (user key ascending, sequence number
//! descending; see [`crate::key::cmp_internal`]). Reads take a snapshot
//! sequence number and see the newest version at or below it. Tombstones are
//! entries like any other; the memtable does not hide them.
//!
//! M0 (`the design notes` §P2): a `BTreeMap` behind an `RwLock`, with
//! a byte-size estimate. The design's B+tree with SIMD heads (§6.6) comes
//! later and replaces the internals; the public surface stays as it is.
//!
//! Lookups do not allocate: the map is keyed by [`InternalKey`], which
//! borrows as `dyn LookupKey`, so `get` probes the map with a stack-held
//! `(key, snapshot)` pair and a single range query.

use std::borrow::Borrow;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::mem::size_of;
use std::ops::Bound;
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::key::{Kind, Seq, cmp_internal};

/// Estimated bookkeeping bytes per entry on top of its key and value bytes:
/// the map's key and value structs plus a share of B-tree node overhead
/// (edges, lengths, slack in partly full nodes). An estimate only; it is
/// used to decide when to flush, never persisted.
const ENTRY_OVERHEAD: usize = size_of::<InternalKey>() + size_of::<Entry>() + 16;

/// An in-memory sorted buffer of entries. `Send + Sync`: one writer inserts
/// while readers on other threads call `get` and `iter`.
#[derive(Debug)]
pub struct Memtable {
    inner: RwLock<Inner>,
}

#[derive(Debug, Default)]
struct Inner {
    map: BTreeMap<InternalKey, Entry>,
    /// Sum of key, value and [`ENTRY_OVERHEAD`] bytes over every insert.
    bytes: usize,
    /// Largest seq inserted; 0 (reserved, never a write's seq) when empty.
    max_seq: Seq,
}

/// Owned map key: a user key and the version's sequence number, ordered by
/// [`cmp_internal`].
///
/// Slice F1 seam: `Ord` is user key ascending, then seq descending, and is
/// the comparator the skiplist seeks with (`tests/memtable_cmp.rs`).
#[derive(Debug)]
pub struct InternalKey {
    key: Box<[u8]>,
    seq: Seq,
}

impl InternalKey {
    /// An internal key owning a copy of `key`.
    pub fn new(key: &[u8], seq: Seq) -> Self {
        let _ = (key, seq);
        todo!("slice F1: InternalKey::new")
    }

    /// The user key.
    pub fn user_key(&self) -> &[u8] {
        &self.key
    }

    /// The version's sequence number.
    pub fn seq(&self) -> Seq {
        self.seq
    }
}

/// Map value. Tombstones store an empty value.
#[derive(Debug)]
struct Entry {
    kind: Kind,
    value: Box<[u8]>,
}

/// A `(user key, seq)` pair in internal order, owned or borrowed. The map's
/// key type borrows as `dyn LookupKey`, which lets `get` range-query with a
/// [`Probe`] that borrows the caller's key instead of copying it.
trait LookupKey {
    fn user_key(&self) -> &[u8];
    fn seq(&self) -> Seq;
}

/// Borrowed lookup key for range queries.
struct Probe<'k> {
    key: &'k [u8],
    seq: Seq,
}

impl LookupKey for InternalKey {
    fn user_key(&self) -> &[u8] {
        &self.key
    }
    fn seq(&self) -> Seq {
        self.seq
    }
}

impl LookupKey for Probe<'_> {
    fn user_key(&self) -> &[u8] {
        self.key
    }
    fn seq(&self) -> Seq {
        self.seq
    }
}

impl PartialEq for dyn LookupKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for dyn LookupKey + '_ {}

impl PartialOrd for dyn LookupKey + '_ {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for dyn LookupKey + '_ {
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_internal(self.user_key(), self.seq(), other.user_key(), other.seq())
    }
}

// `InternalKey`'s own order must agree with its borrowed form's (the
// `Borrow` contract); both are `cmp_internal`.
impl PartialEq for InternalKey {
    fn eq(&self, other: &Self) -> bool {
        self.seq == other.seq && self.key == other.key
    }
}

impl Eq for InternalKey {}

impl PartialOrd for InternalKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for InternalKey {
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_internal(&self.key, self.seq, &other.key, other.seq)
    }
}

impl<'a> Borrow<dyn LookupKey + 'a> for InternalKey {
    fn borrow(&self) -> &(dyn LookupKey + 'a) {
        self
    }
}

impl Default for Memtable {
    fn default() -> Self {
        Memtable::new()
    }
}

impl Memtable {
    /// An empty memtable.
    pub fn new() -> Self {
        Memtable {
            inner: RwLock::new(Inner::default()),
        }
    }

    // Lock poisoning: `insert` checks everything before it mutates, and
    // `BTreeMap::insert` leaves the map consistent, so a panic while a lock
    // is held cannot leave `Inner` half-updated. Recover the guard rather
    // than cascade the panic into every reader.
    fn read(&self) -> RwLockReadGuard<'_, Inner> {
        self.inner.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> RwLockWriteGuard<'_, Inner> {
        self.inner.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// Adds one version of `key`. Tombstones carry an empty `value`; a
    /// tombstone's `value` argument is ignored and stored empty.
    ///
    /// Inserting the same `(key, seq)` twice is a caller bug (seqs are
    /// unique per write); debug builds assert against it.
    pub fn insert(&self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) {
        let value: &[u8] = match kind {
            Kind::Value => value,
            Kind::Tombstone => &[],
        };
        // Copy outside the lock so the writer holds it only for the tree
        // update.
        let ikey = InternalKey {
            key: key.into(),
            seq,
        };
        let entry = Entry {
            kind,
            value: value.into(),
        };
        let added = key
            .len()
            .saturating_add(value.len())
            .saturating_add(ENTRY_OVERHEAD);

        let mut inner = self.write();
        debug_assert!(
            !inner.map.contains_key(&ikey),
            "memtable: duplicate insert of (key, seq {seq})"
        );
        inner.map.insert(ikey, entry);
        inner.bytes = inner.bytes.saturating_add(added);
        inner.max_seq = inner.max_seq.max(seq);
    }

    /// The newest version of `key` whose seq is `<= snapshot`, as
    /// `(seq, kind, value)`.
    pub fn get(&self, key: &[u8], snapshot: Seq) -> Option<(Seq, Kind, Vec<u8>)> {
        let probe = Probe { key, seq: snapshot };
        let probe: &dyn LookupKey = &probe;
        let inner = self.read();
        // In internal order, the first entry at or after `(key, snapshot)`
        // is either the newest version of `key` with seq <= snapshot, or an
        // entry of a larger key (no such version exists).
        let (ikey, entry) = inner
            .map
            .range::<dyn LookupKey, _>((Bound::Included(probe), Bound::Unbounded))
            .next()?;
        if *ikey.key != *key {
            return None;
        }
        debug_assert!(ikey.seq <= snapshot);
        Some((ikey.seq, entry.kind, entry.value.to_vec()))
    }

    /// Estimated memory use in bytes; at least the total key and value bytes
    /// inserted, and never decreasing.
    pub fn approximate_bytes(&self) -> usize {
        self.read().bytes
    }

    /// Whether nothing has been inserted.
    pub fn is_empty(&self) -> bool {
        self.read().map.is_empty()
    }

    /// The largest seq inserted, or 0 when empty.
    pub fn max_seq(&self) -> Seq {
        self.read().max_seq
    }

    /// An owned snapshot iterator over `(key, seq, kind, value)` in internal
    /// order. It copies every entry present when called, under one read
    /// lock, so it is consistent and later inserts do not appear in it.
    pub fn iter(&self) -> MemIter {
        let inner = self.read();
        let items: Vec<_> = inner
            .map
            .iter()
            .map(|(k, e)| (k.key.to_vec(), k.seq, e.kind, e.value.to_vec()))
            .collect();
        MemIter {
            items: items.into_iter(),
        }
    }
}

impl Memtable {
    /// Slice F1 seam: an iterator over `(key, seq, kind, value)` in internal
    /// order, from the first entry whose user key is `>= start`, streaming
    /// forward without copying the map. It holds its own `Arc` of the
    /// memtable. Entries inserted after it was created may or may not
    /// appear; callers filter by seq.
    pub fn range(self: &Arc<Self>, start: &[u8]) -> MemRange {
        let _ = start;
        todo!("slice F1: Memtable::range")
    }
}

/// Iterator returned by [`Memtable::range`].
#[derive(Debug)]
pub struct MemRange {
    mem: Arc<Memtable>,
}

impl Iterator for MemRange {
    type Item = (Vec<u8>, Seq, Kind, Vec<u8>);

    fn next(&mut self) -> Option<Self::Item> {
        let _ = &self.mem;
        todo!("slice F1: MemRange::next")
    }
}

/// Owned iterator returned by [`Memtable::iter`].
#[derive(Debug)]
pub struct MemIter {
    items: std::vec::IntoIter<(Vec<u8>, Seq, Kind, Vec<u8>)>,
}

impl Iterator for MemIter {
    type Item = (Vec<u8>, Seq, Kind, Vec<u8>);

    fn next(&mut self) -> Option<Self::Item> {
        self.items.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.items.size_hint()
    }
}

#[cfg(test)]
mod tests;

/// Implementer tests for maintainer rulings not covered by `tests.rs`.
#[cfg(test)]
mod ruling_tests {
    use super::Memtable;
    use crate::key::{Kind, MAX_SEQ};

    /// Ruling: a tombstone's value argument is ignored and stored empty.
    #[test]
    fn tombstone_value_argument_is_ignored() {
        let m = Memtable::new();
        m.insert(b"k", 4, Kind::Tombstone, b"ignored");
        assert_eq!(m.get(b"k", MAX_SEQ), Some((4, Kind::Tombstone, vec![])));
        let all: Vec<_> = m.iter().collect();
        assert_eq!(all, vec![(b"k".to_vec(), 4, Kind::Tombstone, vec![])]);
        assert!(m.approximate_bytes() >= 1);
    }

    /// Ruling: inserting the same (key, seq) twice is a caller bug.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "duplicate insert")]
    fn duplicate_key_and_seq_panics_in_debug() {
        let m = Memtable::new();
        m.insert(b"k", 1, Kind::Value, b"a");
        m.insert(b"k", 1, Kind::Value, b"b");
    }

    /// Review finding 1: every entry costs at least one byte, so a flood of
    /// empty-key, empty-value entries still grows the estimate and triggers
    /// a flush.
    #[test]
    fn empty_entries_still_count_toward_approximate_bytes() {
        const N: u64 = 1000;
        let m = Memtable::new();
        for seq in 1..=N {
            m.insert(b"", seq, Kind::Value, b"");
        }
        assert!(
            m.approximate_bytes() >= N as usize,
            "approximate_bytes {} below {N} empty entries",
            m.approximate_bytes()
        );
    }

    /// Review finding 2: a panic while the write lock is held (the
    /// duplicate-insert `debug_assert`) poisons the lock; the memtable
    /// recovers the guard, keeps the original entry and accepts new inserts.
    #[cfg(debug_assertions)]
    #[test]
    fn duplicate_insert_panic_leaves_memtable_usable() {
        let m = Memtable::new();
        m.insert(b"k", 1, Kind::Value, b"a");

        let joined =
            std::thread::scope(|s| s.spawn(|| m.insert(b"k", 1, Kind::Value, b"b")).join());
        assert!(joined.is_err(), "duplicate insert should have panicked");
        assert!(m.inner.is_poisoned(), "the panic should poison the lock");

        assert_eq!(m.get(b"k", MAX_SEQ), Some((1, Kind::Value, b"a".to_vec())));
        let all: Vec<_> = m.iter().collect();
        assert_eq!(all, vec![(b"k".to_vec(), 1, Kind::Value, b"a".to_vec())]);
        assert_eq!(m.max_seq(), 1);

        m.insert(b"k", 2, Kind::Value, b"c");
        assert_eq!(m.get(b"k", MAX_SEQ), Some((2, Kind::Value, b"c".to_vec())));
        assert_eq!(m.get(b"k", 1), Some((1, Kind::Value, b"a".to_vec())));
        assert_eq!(m.max_seq(), 2);
    }
}
