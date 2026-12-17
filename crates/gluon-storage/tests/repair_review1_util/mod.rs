//! Shared support for slice 059c's review 1 regression tests
//! (`tests/repair_review1_*.rs`, `the design notes` §9).
//!
//! Builds on `repair_util` (the fixture and its checks) and `bg_util`
//! (`HookFs`). What this module adds:
//!
//! - [`Commit`]: a hook state that follows the install order (§2.6) of a
//!   repair running through a `HookFs`: it sees the rename onto `CURRENT`
//!   (the switch) and the directory sync that follows it (the commit).
//! - [`lost_holding`]: the name of a file in `lost/` holding given bytes.
//! - [`put_file`]: a new file, durably.
//!
//! # Decisions the rulings did not settle (see the test report)
//!
//! - **`RepairReport::not_moved`** (H1, the field the ruling asks for)
//!   lists paths relative to the store directory: a table is its file name
//!   `{n:016x}.gtb`. A table not moved has `lost_name == None`.
//! - **H1, EIO on a footer:** the ruling says repair's moves "must not
//!   re-read the file's contents", so the input is moved (not reported in
//!   `not_moved`); its footer's loss alone loses nothing (§8 ruling 4).

#![allow(dead_code)]

use std::path::Path;
use std::sync::{Arc, Mutex};

use gluon_storage::fs::Fs;

use crate::bg_util::Ev;
use crate::repair_util::{dir, lost_files};

/// `<dir>/CURRENT`.
pub fn is_current(p: &Path) -> bool {
    p == dir().join("CURRENT")
}

/// `<dir>/CURRENT.tmp`.
pub fn is_current_tmp(p: &Path) -> bool {
    p == dir().join("CURRENT.tmp")
}

/// `<dir>/lost` or a path under it.
pub fn in_lost(p: &Path) -> bool {
    p.starts_with(dir().join("lost"))
}

/// Where a repair running through a `HookFs` is in the install order.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Before the rename onto `CURRENT`.
    #[default]
    Before,
    /// The rename onto `CURRENT` was issued; its directory sync not yet.
    Switched,
    /// The directory sync after the switch was issued: the commit point is
    /// passed (once that sync returns).
    Committed,
}

/// A hook's view of the install order, shared with the test.
#[derive(Debug, Default, Clone)]
pub struct Commit {
    phase: Arc<Mutex<Phase>>,
}

impl Commit {
    pub fn new() -> Commit {
        Commit::default()
    }

    pub fn phase(&self) -> Phase {
        *self.phase.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Moves the phase on for `ev` (call it first in a hook) and returns
    /// the phase `ev` runs in: the switch's rename runs in `Before`, the
    /// commit's directory sync in `Switched`, everything after in
    /// `Committed`.
    pub fn see(&self, ev: &Ev<'_>) -> Phase {
        let mut ph = self.phase.lock().unwrap_or_else(|p| p.into_inner());
        let now = *ph;
        match (*ph, ev) {
            (Phase::Before, Ev::Rename(_, to)) if is_current(to) => *ph = Phase::Switched,
            (Phase::Switched, Ev::SyncDir(d)) if *d == dir() => *ph = Phase::Committed,
            _ => {}
        }
        now
    }
}

/// The name of a file in `<dir>/lost/` whose bytes are exactly `bytes`.
pub fn lost_holding(fs: &dyn Fs, bytes: &[u8]) -> Option<String> {
    lost_files(fs)
        .into_iter()
        .find(|(_, b)| b.as_slice() == bytes)
        .map(|(n, _)| n)
}

/// Creates `path` holding `bytes`, synced, and syncs its directory.
pub fn put_file(fs: &dyn Fs, path: &Path, bytes: &[u8]) {
    let mut f = fs
        .create(path)
        .unwrap_or_else(|e| panic!("test: create {}: {e}", path.display()));
    f.append(bytes).expect("test: append");
    f.sync().expect("test: sync");
    drop(f);
    fs.sync_dir(path.parent().expect("test: a parent"))
        .expect("test: sync_dir");
}

/// `EIO`, as a bad sector returns it.
pub fn eio() -> std::io::Error {
    std::io::Error::from_raw_os_error(5)
}
