//! An `Fs` wrapper that counts I/O.
//!
//! Contract (pinned by `tests/harness.rs`):
//!
//! - Every call is forwarded to the inner `Fs`, including `sync_file` and
//!   `nonce`; behaviour and bytes are the inner file system's.
//! - One **read op** per successful `ReadableFile::read_exact_at` call,
//!   whatever its length (zero included); **read bytes** add `buf.len()`.
//!   `Fs::read_all` is one read op of the file's length.
//! - One **write op** per successful `WritableFile::append` call, whatever
//!   its length; **write bytes** add `data.len()`.
//! - **syncs** count successful `WritableFile::sync` and `Fs::sync_file`
//!   calls; **dir_syncs** count successful `Fs::sync_dir` calls.
//! - A call that returns `Err` counts nothing. Metadata calls (`create`,
//!   `open`, `rename`, `remove`, `list`, `exists`, `create_dir_all`) count
//!   nothing.
//! - Clones share one set of counters.

use std::io;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::{Fs, ReadableFile, WritableFile};

/// A snapshot of a [`CountingFs`]'s counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IoCounts {
    /// `read_exact_at` calls.
    pub read_ops: u64,
    /// Bytes those calls read.
    pub read_bytes: u64,
    /// `append` calls.
    pub write_ops: u64,
    /// Bytes those calls appended.
    pub write_bytes: u64,
    /// File data syncs: `WritableFile::sync` and `Fs::sync_file`.
    pub syncs: u64,
    /// Directory syncs.
    pub dir_syncs: u64,
}

/// Counts read and write ops and bytes of every file opened through it.
#[derive(Debug, Clone)]
pub struct CountingFs {
    inner: Arc<dyn Fs>,
}

impl CountingFs {
    /// Wraps `inner`, with every counter at zero.
    pub fn new(inner: Arc<dyn Fs>) -> Self {
        CountingFs { inner }
    }

    /// The counters now.
    pub fn counts(&self) -> IoCounts {
        todo!("slice 007: counting Fs")
    }
}

impl Fs for CountingFs {
    fn create_dir_all(&self, _path: &Path) -> io::Result<()> {
        todo!("slice 007: counting Fs")
    }
    fn create(&self, _path: &Path) -> io::Result<Box<dyn WritableFile>> {
        todo!("slice 007: counting Fs")
    }
    fn open(&self, _path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        todo!("slice 007: counting Fs")
    }
    fn rename(&self, _from: &Path, _to: &Path) -> io::Result<()> {
        todo!("slice 007: counting Fs")
    }
    fn remove(&self, _path: &Path) -> io::Result<()> {
        todo!("slice 007: counting Fs")
    }
    fn list(&self, _dir: &Path) -> io::Result<Vec<String>> {
        todo!("slice 007: counting Fs")
    }
    fn sync_dir(&self, _dir: &Path) -> io::Result<()> {
        todo!("slice 007: counting Fs")
    }
    fn exists(&self, _path: &Path) -> bool {
        todo!("slice 007: counting Fs")
    }
    fn nonce(&self) -> u64 {
        let _ = &self.inner;
        todo!("slice 007: counting Fs")
    }
}
