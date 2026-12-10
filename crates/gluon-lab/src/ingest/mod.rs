//! Spike P2: active buffer, SIMD-assisted seal and flush (`the design notes`).
//!
//! Design reference: design 03 §2 (active buffer, frozen runs, seal, flush).
//! This is a spike: correct, as `tests/ingest_*.rs` show against a
//! `BTreeMap` model and against M0, but not durable. No WAL, no recovery.
//!
//! # Seams (fixed by the red tests)
//!
//! - [`ActiveBuffer`]: a fixed-capacity append arena with an index for point
//!   reads. Capacity is a constructor parameter, in arena bytes.
//! - [`ActiveBuffer::seal`]: sorts the records by `(key ascending, seq
//!   descending)` with the sort named by [`SealSort`], and emits design 03
//!   §1.3 `GB2` data pages into a [`FrozenRun`] held in memory.
//! - [`FrozenRun::iter`]: the run's entries in page order.
//! - [`flush`]: writes a run's pages to a file through `Fs`, with one
//!   append and one sync.
//! - [`Ingest`]: the active buffer plus the frozen runs, newest first.
//!   `get` checks the active buffer, then the frozen runs newest to oldest.
//!
//! P1 owns the `GB2` page builder in `crate::page`. Until it is merged, this
//! module carries its own minimal page writer (slice file, "Reads").

mod buffer;
mod flush;
mod run;

use gluon_simd::SimdLevel;

pub use buffer::ActiveBuffer;
pub use flush::flush;
pub use run::{FrozenRun, RunEntry, RunIter};

/// Bytes in a page (design 03 §1.1).
pub const PAGE_SIZE: usize = 4096;

/// Largest key, in bytes (design 03 §0.1, format constant).
pub const MAX_KEY_LEN: usize = 1024;

/// Largest value this spike accepts, in bytes: the inline limit of design
/// 03 §1.3. Overflow values (§1.4) are out of scope for P2, so a longer
/// value is rejected rather than moved to an overflow extent.
pub const MAX_VALUE_LEN: usize = 2048;

/// Why a write was refused. A refused write changes nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IngestError {
    /// The record does not fit in the active buffer's remaining capacity.
    /// [`Ingest`] answers this by sealing; only [`ActiveBuffer`] returns it.
    Full,
    /// The key is longer than [`MAX_KEY_LEN`]; carries the length.
    KeyTooLong(usize),
    /// The value is longer than [`MAX_VALUE_LEN`]; carries the length.
    ValueTooLong(usize),
}

/// The newest version of a key in one source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lookup<'a> {
    /// The key holds this value (possibly empty).
    Value(&'a [u8]),
    /// The key is deleted.
    Deleted,
}

/// How [`ActiveBuffer::seal`] orders records.
///
/// Every variant except the canary must produce byte-identical runs for the
/// same buffer contents (acceptance 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SealSort {
    /// A plain comparison sort on full keys, then seq descending. No SIMD,
    /// no prefixes: the oracle.
    Scalar,
    /// The SIMD-assisted sort on fixed-width key prefixes, run with the
    /// kernels of this level (scalar included), falling back to a
    /// full-key comparison on prefix ties.
    Simd(SimdLevel),
    /// **Canary only** (acceptance 3). Exactly [`SealSort::Simd`] with the
    /// full-key fallback removed: records whose prefixes tie stay in
    /// whatever order the prefix pass leaves them. It must still build a
    /// run without panicking; the differential test must then catch the
    /// misordered run on key shape 3.
    #[doc(hidden)]
    PrefixOnlyCanary(SimdLevel),
}

/// The ingest path of one store: an active buffer and frozen runs.
///
/// Sequence numbers start at 1 and rise by one per write. Frozen runs get
/// object ids 1, 2, 3, ... in seal order.
#[derive(Debug)]
pub struct Ingest {
    _todo: (),
}

impl Ingest {
    /// An empty ingest path whose active buffers hold `capacity` arena
    /// bytes, sealed with `sort`. Any capacity of at least 8 KiB accepts
    /// every record within the key and value limits.
    pub fn new(capacity: usize, sort: SealSort) -> Ingest {
        let _ = (capacity, sort);
        todo!("P2: Ingest::new")
    }

    /// Sets `key` to `value` and returns the write's seq. Seals first when
    /// the record does not fit in the active buffer.
    pub fn put(&mut self, key: &[u8], value: &[u8]) -> Result<u64, IngestError> {
        let _ = (key, value);
        todo!("P2: Ingest::put")
    }

    /// Deletes `key` and returns the write's seq. Seals first when the
    /// record does not fit in the active buffer.
    pub fn delete(&mut self, key: &[u8]) -> Result<u64, IngestError> {
        let _ = key;
        todo!("P2: Ingest::delete")
    }

    /// The newest live value of `key`: the active buffer first, then the
    /// frozen runs newest to oldest. A tombstone ends the search with `None`.
    pub fn get(&self, key: &[u8]) -> Option<&[u8]> {
        let _ = key;
        todo!("P2: Ingest::get")
    }

    /// Seals the active buffer into a frozen run, which becomes the newest,
    /// and starts an empty buffer. Returns the new run, or `None` (and
    /// changes nothing) when the active buffer is empty.
    pub fn seal(&mut self) -> Option<&FrozenRun> {
        todo!("P2: Ingest::seal")
    }

    /// The active buffer.
    pub fn active(&self) -> &ActiveBuffer {
        todo!("P2: Ingest::active")
    }

    /// The frozen runs, newest first.
    pub fn frozen(&self) -> &[FrozenRun] {
        todo!("P2: Ingest::frozen")
    }

    /// Every live `(key, value)` pair over the active buffer and all
    /// frozen runs, in ascending key order; the newest version of each key
    /// wins and tombstones hide the key.
    pub fn iter(&self) -> IngestIter<'_> {
        todo!("P2: Ingest::iter")
    }
}

/// Iterator of [`Ingest::iter`].
#[derive(Debug)]
pub struct IngestIter<'a> {
    _todo: std::marker::PhantomData<&'a Ingest>,
}

impl Iterator for IngestIter<'_> {
    type Item = (Vec<u8>, Vec<u8>);

    fn next(&mut self) -> Option<Self::Item> {
        todo!("P2: IngestIter::next")
    }
}
