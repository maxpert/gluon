//! Frozen runs (design 03 §2.3): sorted `GB2` data pages held in memory.

use gluon_storage::key::Kind;

use super::Lookup;

/// A sealed buffer's records as `GB2` data pages (design 03 §1.2, §1.3),
/// in `(key ascending, seq descending)` order.
#[derive(Debug)]
pub struct FrozenRun {
    _todo: (),
}

/// One entry of a frozen run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunEntry {
    /// The user key.
    pub key: Vec<u8>,
    /// The entry's sequence number.
    pub seq: u64,
    /// Value or tombstone.
    pub kind: Kind,
    /// The value; empty for a tombstone.
    pub value: Vec<u8>,
}

impl FrozenRun {
    /// The object id given at seal; every page's trailer carries it.
    pub fn object_id(&self) -> u64 {
        todo!("P2: FrozenRun::object_id")
    }

    /// Every page, concatenated: a multiple of [`super::PAGE_SIZE`] bytes.
    /// These are the exact bytes [`super::flush`] writes.
    pub fn bytes(&self) -> &[u8] {
        todo!("P2: FrozenRun::bytes")
    }

    /// Pages in the run.
    pub fn page_count(&self) -> usize {
        todo!("P2: FrozenRun::page_count")
    }

    /// Entries in the run: the sum of the pages' entry counts.
    pub fn len(&self) -> usize {
        todo!("P2: FrozenRun::len")
    }

    /// Whether the run has no entries.
    pub fn is_empty(&self) -> bool {
        todo!("P2: FrozenRun::is_empty")
    }

    /// The newest version of `key` in this run.
    pub fn get(&self, key: &[u8]) -> Option<Lookup<'_>> {
        let _ = key;
        todo!("P2: FrozenRun::get")
    }

    /// Every entry, in page order.
    pub fn iter(&self) -> RunIter<'_> {
        todo!("P2: FrozenRun::iter")
    }
}

/// Iterator of [`FrozenRun::iter`].
#[derive(Debug)]
pub struct RunIter<'a> {
    _todo: std::marker::PhantomData<&'a FrozenRun>,
}

impl Iterator for RunIter<'_> {
    type Item = RunEntry;

    fn next(&mut self) -> Option<RunEntry> {
        todo!("P2: RunIter::next")
    }
}
