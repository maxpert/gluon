//! The engine: open, write, read, flush and compact one store
//! (`the design notes` §P5, slice 005).
//!
//! RED STUB: the public surface only, written with slice 005's tests. Every
//! body is `todo!()`; the implementer replaces this file.

use std::path::Path;
use std::sync::Arc;

use crate::batch::WriteBatch;
use crate::error::Result;
use crate::fs::Fs;
use crate::key::Seq;

/// Engine options (m0-plan §P5).
#[derive(Debug, Clone)]
pub struct Options {
    /// Flush the memtable once its approximate size reaches this.
    pub memtable_bytes: usize,
    /// Target size of a WAL segment.
    pub wal_segment_bytes: u64,
    /// Target size of a table data block.
    pub block_bytes: usize,
    /// Cut compaction outputs at this size.
    pub table_bytes: u64,
    /// Compact L0 into L1 when L0 holds this many tables.
    pub l0_compaction_trigger: usize,
    /// Target size of L1.
    pub level_base_bytes: u64,
    /// Each level below L1 is this many times larger than the one above.
    pub level_multiplier: u64,
    /// Whether [`Db::put`] and [`Db::delete`] sync the WAL.
    pub sync_writes: bool,
}

/// An open store. `Send + Sync`.
#[derive(Debug)]
pub struct Db {
    _todo: (),
}

/// A consistent read view: every write published before it, none after.
#[derive(Debug)]
pub struct Snapshot {
    _todo: (),
}

impl Db {
    /// Opens (or creates) the store in `dir`.
    pub fn open(_fs: Arc<dyn Fs>, _dir: &Path, _opts: Options) -> Result<Db> {
        todo!("slice 005: Db::open")
    }

    /// Commits `batch` atomically and returns the seq of its last op. `Ok`
    /// means durable iff `sync`.
    pub fn write(&self, _batch: &WriteBatch, _sync: bool) -> Result<Seq> {
        todo!("slice 005: Db::write")
    }

    /// Sets `key` to `value`, syncing iff `Options::sync_writes`.
    pub fn put(&self, _key: &[u8], _value: &[u8]) -> Result<Seq> {
        todo!("slice 005: Db::put")
    }

    /// Deletes `key`, syncing iff `Options::sync_writes`.
    pub fn delete(&self, _key: &[u8]) -> Result<Seq> {
        todo!("slice 005: Db::delete")
    }

    /// The newest visible value of `key`.
    pub fn get(&self, _key: &[u8]) -> Result<Option<Vec<u8>>> {
        todo!("slice 005: Db::get")
    }

    /// [`Db::get`] for every key, as one batch.
    pub fn multi_get(&self, _keys: &[&[u8]]) -> Result<Vec<Option<Vec<u8>>>> {
        todo!("slice 005: Db::multi_get")
    }

    /// A snapshot at the current visible seq.
    pub fn snapshot(&self) -> Snapshot {
        todo!("slice 005: Db::snapshot")
    }

    /// [`Db::get`] at `snap`.
    pub fn get_at(&self, _snap: &Snapshot, _key: &[u8]) -> Result<Option<Vec<u8>>> {
        todo!("slice 005: Db::get_at")
    }

    /// Live pairs with `start <= key < end` (no upper bound if `end` is
    /// `None`), in key order, at most `limit` of them.
    pub fn scan(
        &self,
        _start: &[u8],
        _end: Option<&[u8]>,
        _limit: usize,
    ) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        todo!("slice 005: Db::scan")
    }

    /// [`Db::scan`] at `snap`.
    pub fn scan_at(
        &self,
        _snap: &Snapshot,
        _start: &[u8],
        _end: Option<&[u8]>,
        _limit: usize,
    ) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        todo!("slice 005: Db::scan_at")
    }

    /// Flushes the memtable to an L0 table.
    pub fn flush(&self) -> Result<()> {
        todo!("slice 005: Db::flush")
    }

    /// Runs compaction now.
    pub fn compact(&self) -> Result<()> {
        todo!("slice 005: Db::compact")
    }

    /// Makes every write so far durable.
    pub fn sync_wal(&self) -> Result<()> {
        todo!("slice 005: Db::sync_wal")
    }
}
