//! Write-ahead log: segmented, checksummed and chained (`the design notes` §P1).
//!
//! Slice 001 stub: the interface the tests in `tests/wal_crash.rs` compile
//! against. Every body is `todo!()` until the implementation lands.
//!
//! The items are `pub` (in a `#[doc(hidden)]` module) only so that the
//! integration tests can reach them; they are not part of the public API.

// Stub only: parameters are unused until the implementation lands.
#![allow(unused_variables)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::Result;
use crate::fs::Fs;
use crate::key::Seq;

/// Writes records into one segment at a time.
#[derive(Debug)]
pub struct WalWriter {
    _todo: (),
}

#[allow(clippy::len_without_is_empty)]
impl WalWriter {
    /// Creates segment `number` in `dir`. Returns after the header is written
    /// and synced and the directory is synced.
    pub fn create(
        fs: &Arc<dyn Fs>,
        dir: &Path,
        number: u64,
        prev: u64,
        prev_end: u64,
        first_seq: Seq,
    ) -> Result<Self> {
        todo!("slice 001: WalWriter::create")
    }

    /// Appends one record. Not durable until [`WalWriter::sync`] returns.
    pub fn append(&mut self, seq: Seq, body: &[u8]) -> Result<()> {
        todo!("slice 001: WalWriter::append")
    }

    /// Makes every record appended so far durable.
    pub fn sync(&mut self) -> Result<()> {
        todo!("slice 001: WalWriter::sync")
    }

    /// Rolls over to segment `number`: syncs the current segment, then
    /// creates the next one (as [`WalWriter::create`], with `prev` = the
    /// current number and `prev_end` = the current length) and writes into it
    /// from then on.
    ///
    /// Not in the P1 interface: added so that the rollover order of slice 001
    /// (criteria 3 and 10) lives in `wal.rs`. Needs maintainer approval.
    pub fn rollover(&mut self, number: u64, first_seq: Seq) -> Result<()> {
        todo!("slice 001: WalWriter::rollover")
    }

    /// Number of the segment being written.
    pub fn number(&self) -> u64 {
        todo!("slice 001: WalWriter::number")
    }

    /// Length in bytes of the segment being written, header included: the
    /// byte offset where its records end, i.e. the successor's `prev_end`.
    pub fn len(&self) -> u64 {
        todo!("slice 001: WalWriter::len")
    }
}

/// What [`recover`] found.
#[derive(Debug)]
pub struct Recovered {
    /// Every record on the chain, oldest first, as `(seq of op 0, body)`.
    pub records: Vec<(Seq, Vec<u8>)>,
    /// The tail segment and the byte offset where its valid records end.
    pub tail: Option<(u64, u64)>,
    /// Segment numbers on the chain from the floor to the tail.
    pub chain: Vec<u64>,
    /// Segments with an invalid header or off the chain.
    pub garbage: Vec<u64>,
    /// Largest sequence number recovered.
    pub max_seq: Seq,
}

/// Recovers the log in `dir` from segment `floor` (the manifest's
/// `log_number`) onwards.
pub fn recover(fs: &Arc<dyn Fs>, dir: &Path, floor: u64) -> Result<Recovered> {
    todo!("slice 001: recover")
}

/// Path of segment `n`: `wal/{n:016x}.log`.
pub fn segment_path(dir: &Path, n: u64) -> PathBuf {
    todo!("slice 001: segment_path")
}
