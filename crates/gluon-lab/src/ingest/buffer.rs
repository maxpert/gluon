//! The active buffer (design 03 §2.2): an append-only arena with an index.

use super::{FrozenRun, IngestError, Lookup, SealSort};

/// A fixed-capacity, append-only record arena with an index for point reads.
///
/// Records are appended in arrival order. The caller supplies sequence
/// numbers, which must be non-zero and strictly rising.
#[derive(Debug)]
pub struct ActiveBuffer {
    _todo: (),
}

impl ActiveBuffer {
    /// An empty buffer of `capacity` arena bytes.
    pub fn with_capacity(capacity: usize) -> ActiveBuffer {
        let _ = capacity;
        todo!("P2: ActiveBuffer::with_capacity")
    }

    /// The capacity given at construction.
    pub fn capacity(&self) -> usize {
        todo!("P2: ActiveBuffer::capacity")
    }

    /// Arena bytes in use: at least the key and value bytes of every
    /// record held, and never more than [`ActiveBuffer::capacity`].
    pub fn used(&self) -> usize {
        todo!("P2: ActiveBuffer::used")
    }

    /// Records held (every put and delete, versions included).
    pub fn len(&self) -> usize {
        todo!("P2: ActiveBuffer::len")
    }

    /// Whether no record is held.
    pub fn is_empty(&self) -> bool {
        todo!("P2: ActiveBuffer::is_empty")
    }

    /// Appends a put. `Err(Full)` when the record does not fit; a refused
    /// record leaves the buffer unchanged.
    pub fn put(&mut self, seq: u64, key: &[u8], value: &[u8]) -> Result<(), IngestError> {
        let _ = (seq, key, value);
        todo!("P2: ActiveBuffer::put")
    }

    /// Appends a delete. `Err(Full)` when the record does not fit; a
    /// refused record leaves the buffer unchanged.
    pub fn delete(&mut self, seq: u64, key: &[u8]) -> Result<(), IngestError> {
        let _ = (seq, key);
        todo!("P2: ActiveBuffer::delete")
    }

    /// The newest version of `key` in this buffer.
    pub fn get(&self, key: &[u8]) -> Option<Lookup<'_>> {
        let _ = key;
        todo!("P2: ActiveBuffer::get")
    }

    /// Sorts the records by `(key ascending, seq descending)` with `sort`
    /// and builds a frozen run of `GB2` data pages stamped with
    /// `object_id`. The buffer is left as it was, so a benchmark can seal
    /// the same contents repeatedly.
    pub fn seal(&self, object_id: u64, sort: SealSort) -> FrozenRun {
        let _ = (object_id, sort);
        todo!("P2: ActiveBuffer::seal")
    }
}
