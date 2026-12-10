//! The memtable: an in-memory sorted buffer of recent writes.
//!
//! Entries are kept in internal order (user key ascending, sequence number
//! descending; see [`crate::key::cmp_internal`]). Reads take a snapshot
//! sequence number and see the newest version at or below it. Tombstones are
//! entries like any other; the memtable does not hide them.
//!
//! M0 (`the design notes` §P2): a `BTreeMap` behind an `RwLock`, with
//! a byte-size estimate. The design's B+tree with SIMD heads (§6.6) comes
//! later.
//!
//! RED STUB (slice 003): every body is `todo!()`; the implementer replaces
//! this file except the `mod tests` declaration.

use crate::key::{Kind, Seq};

/// An in-memory sorted buffer of entries. `Send + Sync`: one writer inserts
/// while readers on other threads call `get` and `iter`.
#[derive(Debug)]
pub(crate) struct Memtable {
    _todo: (),
}

impl Memtable {
    /// An empty memtable.
    pub fn new() -> Self {
        todo!("slice 003: Memtable::new")
    }

    /// Adds one version of `key`. Tombstones carry an empty `value`.
    pub fn insert(&self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) {
        let _ = (key, seq, kind, value);
        todo!("slice 003: Memtable::insert")
    }

    /// The newest version of `key` whose seq is `<= snapshot`, as
    /// `(seq, kind, value)`.
    pub fn get(&self, key: &[u8], snapshot: Seq) -> Option<(Seq, Kind, Vec<u8>)> {
        let _ = (key, snapshot);
        todo!("slice 003: Memtable::get")
    }

    /// Estimated memory use in bytes; at least the total key and value bytes
    /// inserted, and never decreasing.
    pub fn approximate_bytes(&self) -> usize {
        todo!("slice 003: Memtable::approximate_bytes")
    }

    /// Whether nothing has been inserted.
    pub fn is_empty(&self) -> bool {
        todo!("slice 003: Memtable::is_empty")
    }

    /// The largest seq inserted.
    pub fn max_seq(&self) -> Seq {
        todo!("slice 003: Memtable::max_seq")
    }

    /// An owned snapshot iterator over `(key, seq, kind, value)` in internal
    /// order. It may copy.
    pub fn iter(&self) -> MemIter {
        todo!("slice 003: Memtable::iter")
    }
}

/// Owned iterator returned by [`Memtable::iter`].
#[derive(Debug)]
pub(crate) struct MemIter {
    _todo: (),
}

impl Iterator for MemIter {
    type Item = (Vec<u8>, Seq, Kind, Vec<u8>);

    fn next(&mut self) -> Option<Self::Item> {
        todo!("slice 003: MemIter::next")
    }
}

#[cfg(test)]
mod tests;
