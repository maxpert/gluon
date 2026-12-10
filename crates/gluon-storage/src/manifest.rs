//! Manifest and versions (`the design notes` §P4): a durable,
//! replayable record of which tables exist at which level, plus
//! `log_number`, `next_file` and `last_seq`.
//!
//! Slice 004 stub: the interface the tests in `tests/manifest_crash.rs`
//! compile against. Every body is `todo!()` until the implementation lands.
//!
//! The items are `pub` (in a `#[doc(hidden)]` module) only so that the
//! integration tests can reach them; they are not part of the public API.
//!
//! `Version` (with `Arc<TableHandle>` per level) is not stubbed here: it
//! needs open tables, which belong to the engine slice.

// Stub only: parameters are unused until the implementation lands.
#![allow(unused_variables)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::Result;
use crate::fs::Fs;
use crate::key::Seq;

/// What the manifest records about one table file.
///
/// Placeholder until slice 002's `table::TableMeta` merges; the maintainer
/// unifies the two. `smallest` and `largest` are user keys.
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

/// The state a manifest records: tables per level (index = level), plus the
/// WAL floor, the file-number counter and the last sequence number.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VersionState {
    /// `levels[l]` holds the tables of level `l`.
    pub levels: Vec<Vec<TableMeta>>,
    pub log_number: u64,
    pub next_file: u64,
    pub last_seq: Seq,
}

/// One manifest edit: a tagged list, encoded in the order the builder
/// methods were called.
#[derive(Debug, Clone, Default)]
pub struct VersionEdit {
    _todo: (),
}

impl VersionEdit {
    /// An empty edit.
    pub fn new() -> Self {
        todo!("slice 004: VersionEdit::new")
    }

    /// Tag 1: `LogNumber`.
    pub fn log_number(&mut self, number: u64) -> &mut Self {
        todo!("slice 004: VersionEdit::log_number")
    }

    /// Tag 2: `NextFile`.
    pub fn next_file(&mut self, number: u64) -> &mut Self {
        todo!("slice 004: VersionEdit::next_file")
    }

    /// Tag 3: `LastSeq`.
    pub fn last_seq(&mut self, seq: Seq) -> &mut Self {
        todo!("slice 004: VersionEdit::last_seq")
    }

    /// Tag 4: `AddTable`.
    pub fn add_table(&mut self, level: u8, meta: TableMeta) -> &mut Self {
        todo!("slice 004: VersionEdit::add_table")
    }

    /// Tag 5: `RemoveTable`.
    pub fn remove_table(&mut self, level: u8, number: u64) -> &mut Self {
        todo!("slice 004: VersionEdit::remove_table")
    }
}

/// Appends edits to one manifest file.
#[derive(Debug)]
pub struct ManifestWriter {
    _todo: (),
}

impl ManifestWriter {
    /// Writes manifest `number` in `dir` holding a full snapshot of
    /// `snapshot`, syncs it and its directory entry, then installs it through
    /// `CURRENT` (`CURRENT.tmp` written and synced, renamed over `CURRENT`,
    /// directory synced). On `Ok` the new manifest is durable and current.
    pub fn create(
        fs: &Arc<dyn Fs>,
        dir: &Path,
        number: u64,
        snapshot: &VersionState,
    ) -> Result<Self> {
        todo!("slice 004: ManifestWriter::create")
    }

    /// Appends one edit and syncs it. On `Ok` the edit is durable. After a
    /// failure every later call returns `Error::Poisoned`.
    pub fn append(&mut self, edit: &VersionEdit) -> Result<()> {
        todo!("slice 004: ManifestWriter::append")
    }

    /// This manifest's file number.
    pub fn number(&self) -> u64 {
        todo!("slice 004: ManifestWriter::number")
    }
}

/// Reads `CURRENT` and the manifest it names, and replays every edit.
/// Accepts a torn final edit. Deletes nothing.
pub fn recover(fs: &Arc<dyn Fs>, dir: &Path) -> Result<VersionState> {
    todo!("slice 004: manifest::recover")
}

/// `dir/MANIFEST-{number:016x}`.
pub fn manifest_path(dir: &Path, number: u64) -> PathBuf {
    todo!("slice 004: manifest_path")
}
