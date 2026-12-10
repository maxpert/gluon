//! Table files `{n:016x}.gtb`: m0-plan §P3, background in design §6.7.
//!
//! Layout: `[data blocks][filter block][index block][footer 64 B]`, each
//! block followed by a 16-byte trailer.
//!
//! Slice 002 red commit: interface only. Bodies are `todo!()` until the
//! implementer's green commit.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_simd::Kernels;

use crate::block::{DEFAULT_BLOCK_BYTES, Entry};
use crate::error::Result;
use crate::filter::DEFAULT_MILLIBITS_PER_KEY;
use crate::fs::Fs;
use crate::key::{Kind, Seq};

/// Path of table `number` in `dir`: `{number:016x}.gtb`.
pub fn table_path(dir: &Path, number: u64) -> PathBuf {
    let _ = (dir, number);
    todo!("slice 002")
}

/// Builder options that change a table's bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableOptions {
    /// Target data block size in bytes.
    pub block_bytes: usize,
    /// Filter density in thousandths of a bit per distinct user key.
    pub filter_millibits_per_key: u32,
}

impl Default for TableOptions {
    fn default() -> Self {
        TableOptions {
            block_bytes: DEFAULT_BLOCK_BYTES,
            filter_millibits_per_key: DEFAULT_MILLIBITS_PER_KEY,
        }
    }
}

/// What the manifest records about a finished table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableMeta {
    pub number: u64,
    pub size: u64,
    pub smallest: Vec<u8>,
    pub largest: Vec<u8>,
    pub min_seq: Seq,
    pub max_seq: Seq,
    pub entries: u64,
}

/// Writes one table file from entries added in internal order.
#[derive(Debug)]
pub struct TableBuilder {
    _todo: (),
}

impl TableBuilder {
    /// Creates the file at `path`.
    pub fn new(fs: &Arc<dyn Fs>, path: &Path, number: u64, opts: TableOptions) -> Result<Self> {
        let _ = (fs, path, number, opts);
        todo!("slice 002")
    }

    /// Appends an entry. Entries must arrive in internal order.
    pub fn add(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) -> Result<()> {
        let _ = (key, seq, kind, value);
        todo!("slice 002")
    }

    /// Writes the filter, index and footer and syncs the file. Does not sync
    /// the directory.
    pub fn finish(self) -> Result<TableMeta> {
        todo!("slice 002")
    }
}

/// An open, verified table.
#[derive(Debug)]
pub struct Table {
    _todo: (),
}

impl Table {
    /// Opens and verifies the footer, including that it names `number`.
    pub fn open(fs: &Arc<dyn Fs>, path: &Path, number: u64) -> Result<Arc<Table>> {
        Self::open_with_kernels(fs, path, number, gluon_simd::kernels())
    }

    /// As `open`, using `kernels` for every block search. Tests use this to
    /// force a SIMD level; results must not depend on it.
    pub fn open_with_kernels(
        fs: &Arc<dyn Fs>,
        path: &Path,
        number: u64,
        kernels: &'static Kernels,
    ) -> Result<Arc<Table>> {
        let _ = (fs, path, number, kernels);
        todo!("slice 002")
    }

    /// The newest version of `key` with `seq <= snapshot`, continuing into
    /// later blocks while the key's versions do.
    pub fn get(&self, key: &[u8], snapshot: Seq) -> Result<Option<(Seq, Kind, Vec<u8>)>> {
        let _ = (key, snapshot);
        todo!("slice 002")
    }

    /// Filter probe for a `key_hash`.
    pub fn may_contain(&self, hash: u64) -> bool {
        let _ = hash;
        todo!("slice 002")
    }

    /// An iterator positioned before the first entry.
    pub fn iter(self: &Arc<Self>) -> TableIter {
        todo!("slice 002")
    }
}

/// Iterates a table's entries in internal order.
#[derive(Debug)]
pub struct TableIter {
    _todo: (),
}

impl TableIter {
    /// Positions the iterator so that `next` returns the first entry whose
    /// user key is `>= key`.
    pub fn seek(&mut self, key: &[u8]) -> Result<()> {
        let _ = key;
        todo!("slice 002")
    }

    /// The next entry, or `None` at the end.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<Option<Entry>> {
        todo!("slice 002")
    }
}

/// Re-exports for the integration tests in `tests/table.rs`. Not API.
#[doc(hidden)]
pub mod testing {
    pub use super::{Table, TableBuilder, TableIter, TableMeta, TableOptions, table_path};
    pub use crate::block::{
        BLOCK_MAX_ENTRIES, BlockBuilder, BlockReader, DEFAULT_BLOCK_BYTES, Entry,
    };
    pub use crate::filter::{
        DEFAULT_MILLIBITS_PER_KEY, FilterReader, SALT, build_filter, filter_blocks,
    };
}
