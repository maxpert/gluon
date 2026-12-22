//! Slice 048a (`the design notes`): shared
//! helpers for `tests/iter_*.rs`.
//!
//! Every file that includes this module declares `mod bg_util; mod
//! iter_util;` (the `HookFs` seam, the gate and the seeds are
//! `bg_util`'s).
//!
//! # The interface under test (this red commit)
//!
//! ```text
//! Db::iter(&self, IterOptions<'_>) -> Result<DbIter<'_>>
//! IterOptions::{default, snapshot, lower_bound, upper_bound}
//! DbIter::{seek_to_first, seek, next, valid, key, value}
//! Error::OverBudget(String)
//! page::canary::Canary::{IterIgnoresSnapshot, IterTombstoneAdvances,
//!     IterUpperInclusive, PurgeIgnoresWeak, DeferBeforeEditSynced,
//!     RetireSkipped, RetireKeepsMemtableCharge}     (--cfg gluon_canary)
//! ```
//!
//! Part 1 (long-lived read pins) is driven through two holders
//! ([`PinKind`]): `Db::pin_version` (the existing seam, which stands in for
//! a long-lived reader) and a positioned `DbIter`. Before the slice, a
//! compaction whose inputs a holder pins waits for it forever, so every
//! scenario runs under a hang guard ([`within`], 10 s, the spec's
//! `within`): the passing case never depends on it.
//!
//! # Readings of the spec these helpers fix
//!
//! - **Reader-held bytes** are charged to the metadata share (ruling 2:
//!   "through `MetaCharge`"), so the tests observe them as
//!   `memory_usage().metadata.live`; `MemoryUsage` keeps its fields.
//! - **"Deferred"** is observed on disk: an input of a compaction that
//!   returned is still a file in the store directory while a holder
//!   lives.

#![allow(dead_code)]

pub mod named;

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use gluon_storage::db::{Background, VersionPin};
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::Seq;
use gluon_storage::{Db, DbIter, IterOptions, Options};

use crate::bg_util::{Ev, HookFs, l0, wait_until};

pub const DIR: &str = "/db";

/// The hang guard of every Part 1 scenario (the spec's `within`, 10 s).
pub const HANG: Duration = Duration::from_secs(10);

pub type Model = BTreeMap<Vec<u8>, Vec<u8>>;
pub type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

pub const MODES: [Background; 3] = [Background::Inline, Background::Threads, Background::Manual];

// ---------------------------------------------------------------------------
// Hang guard (carries a planted canary to the thread it spawns)

/// Runs `f` on its own thread; panics with `what` if it does not finish
/// within [`HANG`]. A planted canary (`--cfg gluon_canary`) is planted on
/// that thread too. A hang guard only.
pub fn within<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    within_for(what, HANG, f)
}

/// [`within`] with its own timeout.
pub fn within_for<T: Send + 'static>(
    what: &str,
    timeout: Duration,
    f: impl FnOnce() -> T + Send + 'static,
) -> T {
    #[cfg(gluon_canary)]
    let planted = gluon_storage::page::canary::planted();
    let (tx, rx) = mpsc::channel();
    let h = thread::Builder::new()
        .name(format!("within: {what}"))
        .spawn(move || {
            #[cfg(gluon_canary)]
            gluon_storage::page::canary::plant(planted);
            let _ = tx.send(f());
        })
        .expect("spawn the guarded thread");
    match rx.recv_timeout(timeout) {
        Ok(t) => {
            let _ = h.join();
            t
        }
        Err(mpsc::RecvTimeoutError::Timeout) => panic!(
            "{what}: did not return within {timeout:?} (a compaction or a writer waits on a \
             long-lived reader)"
        ),
        Err(mpsc::RecvTimeoutError::Disconnected) => match h.join() {
            Err(p) => std::panic::resume_unwind(p),
            Ok(()) => unreachable!("the thread sent nothing and did not panic"),
        },
    }
}

// ---------------------------------------------------------------------------
// Holders

/// What holds a version across calls in a Part 1 scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinKind {
    /// `Db::pin_version` (P1 counts it as a long-lived pin).
    Version,
    /// A `DbIter`, positioned by `seek_to_first`.
    Iter,
}

pub const KINDS: [PinKind; 2] = [PinKind::Version, PinKind::Iter];

/// A live holder.
pub enum Holder<'a> {
    Version(VersionPin),
    Iter(DbIter<'a>),
}

impl<'a> Holder<'a> {
    /// The iterator, if this holder is one.
    pub fn iter(&mut self) -> Option<&mut DbIter<'a>> {
        match self {
            Holder::Iter(it) => Some(it),
            Holder::Version(_) => None,
        }
    }
}

/// Takes a holder of `kind` on `db` now: a version pin, or an iterator at
/// the latest seq positioned by `seek_to_first`.
pub fn hold<'a>(db: &'a Db, kind: PinKind, ctx: &str) -> Holder<'a> {
    match kind {
        PinKind::Version => Holder::Version(db.pin_version()),
        PinKind::Iter => {
            let mut it = db
                .iter(IterOptions::default())
                .unwrap_or_else(|e| panic!("{ctx}: Db::iter: {e}"));
            it.seek_to_first()
                .unwrap_or_else(|e| panic!("{ctx}: seek_to_first: {e}"));
            Holder::Iter(it)
        }
    }
}

// ---------------------------------------------------------------------------
// Walking an iterator

/// Every pair from the iterator's position to its end.
pub fn rest(it: &mut DbIter<'_>) -> gluon_storage::Result<Pairs> {
    let mut out = Vec::new();
    while it.valid() {
        let k = it.key().expect("a valid iterator has a key").to_vec();
        let v = it.value().expect("a valid iterator has a value").to_vec();
        out.push((k, v));
        it.next()?;
    }
    assert!(
        it.key().is_none() && it.value().is_none(),
        "key and value are None when invalid"
    );
    Ok(out)
}

/// `seek_to_first`, then every pair.
pub fn walk_all(it: &mut DbIter<'_>) -> gluon_storage::Result<Pairs> {
    it.seek_to_first()?;
    rest(it)
}

/// A new iterator with `o`, walked from `seek_to_first`.
pub fn walk(db: &Db, o: IterOptions<'_>) -> gluon_storage::Result<Pairs> {
    let mut it = db.iter(o)?;
    walk_all(&mut it)
}

pub fn pairs(m: &Model) -> Pairs {
    m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

pub fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{}..({} B)", k[..24].escape_ascii(), k.len())
    } else {
        format!("\"{}\"", k.escape_ascii())
    }
}

/// Where two pair lists first differ.
pub fn diff(got: &Pairs, want: &Pairs) -> String {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g != w {
            return format!(
                "first difference at {i}: got ({}, {} B), want ({}, {} B)",
                show(&g.0),
                g.1.len(),
                show(&w.0),
                w.1.len()
            );
        }
    }
    format!("got {} pairs, want {}", got.len(), want.len())
}

#[track_caller]
pub fn assert_pairs(got: &Pairs, want: &Pairs, ctx: &str) {
    if got != want {
        panic!("{ctx}: {}", diff(got, want));
    }
}

// ---------------------------------------------------------------------------
// A versioned model

/// One key's versions, oldest first: seq, and value (`None`: deleted).
pub type Versions = Vec<(Seq, Option<Vec<u8>>)>;

/// Every version of every key, with its seq: the store as of any seq.
#[derive(Debug, Clone, Default)]
pub struct VModel {
    pub keys: BTreeMap<Vec<u8>, Versions>,
}

impl VModel {
    pub fn put(&mut self, k: &[u8], v: &[u8], seq: Seq) {
        self.keys
            .entry(k.to_vec())
            .or_default()
            .push((seq, Some(v.to_vec())));
    }

    pub fn del(&mut self, k: &[u8], seq: Seq) {
        self.keys.entry(k.to_vec()).or_default().push((seq, None));
    }

    /// The live pairs as of `seq`.
    pub fn at(&self, seq: Seq) -> Model {
        let mut m = Model::new();
        for (k, vs) in &self.keys {
            if let Some((_, Some(v))) = vs.iter().rev().find(|(s, _)| *s <= seq) {
                m.insert(k.clone(), v.clone());
            }
        }
        m
    }
}

// ---------------------------------------------------------------------------
// Stores

/// Small-store options for Part 1 scenarios in `mode`: nothing is
/// triggered by size unless a test lowers it, two L0 tables trigger a
/// compaction, the block cache is off and the I/O gate is static.
pub fn pin_opts(mode: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.wal_segment_bytes = 64 << 20;
    o.table_bytes = 1 << 20;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 12;
    o.level_base_bytes = 64 << 20;
    o.block_cache_bytes = 0;
    o.background = mode;
    o.max_imms = 2;
    o.adaptive_io = false;
    o
}

pub fn open_on(fs: Arc<dyn Fs>, o: &Options, ctx: &str) -> Db {
    Db::open(fs, Path::new(DIR), o.clone()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"))
}

/// The table numbers of the `.gtb` files in the store directory.
pub fn table_numbers(fs: &dyn Fs) -> BTreeSet<u64> {
    fs.list(Path::new(DIR))
        .expect("list the store directory")
        .into_iter()
        .filter_map(|n| n.strip_suffix(".gtb").map(str::to_owned))
        .filter_map(|n| u64::from_str_radix(&n, 16).ok())
        .collect()
}

pub fn table_path(n: u64) -> PathBuf {
    Path::new(DIR).join(format!("{n:016x}.gtb"))
}

/// The number of the table file at `p`, if it is one.
pub fn number_of(p: &Path) -> Option<u64> {
    let name = p.file_name()?.to_str()?;
    // Slice RPR-1: a table is created as `build-{number}.gtb`.
    let name = name.strip_prefix("build-").unwrap_or(name);
    u64::from_str_radix(name.strip_suffix(".gtb")?, 16).ok()
}

/// The table numbers the store's manifest names.
pub fn manifest_numbers(fs: &Arc<dyn Fs>) -> Result<BTreeSet<u64>, String> {
    let v = gluon_storage::manifest::recover(fs, Path::new(DIR))
        .map_err(|e| format!("recover the manifest: {e}"))?;
    Ok(v.levels.iter().flatten().map(|m| m.number).collect())
}

/// One round of 40 keys (`key0000`..), each value tagged with the round,
/// then a flush. In `Inline` and `Manual` the flush runs the compactions
/// the triggers ask for.
pub fn round(db: &Db, m: &mut Model, r: u32, ctx: &str) {
    for i in (r * 20)..(r * 20 + 40) {
        let k = format!("key{i:04}").into_bytes();
        let v = format!("r{r}-{i}-").repeat(4).into_bytes();
        db.put(&k, &v).unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
        m.insert(k, v);
    }
    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
}

/// The P1 fixture: round 0 flushed to one L0 table, a holder of `kind`
/// taken, round 1 flushed, which triggers a compaction of both tables
/// (`l0_compaction_trigger` 2) whose inputs the holder pins (round 0's
/// table). Returns the holder and the compaction's inputs once its edit is
/// installed (L0 empty).
///
/// In `Inline` and `Manual`, `flush` runs the compaction on this thread:
/// before the slice it waits for the holder forever, so callers run this
/// under [`within`].
pub fn deferred<'a>(
    db: &'a Db,
    fs: &dyn Fs,
    kind: PinKind,
    m: &mut Model,
    ctx: &str,
) -> (Holder<'a>, Vec<u64>) {
    let (holder, inputs, _) = deferred_at(db, fs, kind, m, ctx);
    (holder, inputs)
}

/// [`deferred`], also returning the model as it stood when the holder was
/// taken (after round 0, before round 1): what an iterator holder sees.
pub fn deferred_at<'a>(
    db: &'a Db,
    fs: &dyn Fs,
    kind: PinKind,
    m: &mut Model,
    ctx: &str,
) -> (Holder<'a>, Vec<u64>, Model) {
    round(db, m, 0, ctx);
    let first = table_numbers(fs);
    assert_eq!(first.len(), 1, "{ctx}: fixture: one L0 table after round 0");
    let at_hold = m.clone();
    let holder = hold(db, kind, ctx);
    round(db, m, 1, ctx);
    // The inputs: round 0's table and round 1's flush output, the lowest
    // new number (a compaction numbers its outputs after the flush that
    // triggered it installed).
    let flushed = table_numbers(fs)
        .difference(&first)
        .next()
        .copied()
        .unwrap_or_else(|| panic!("{ctx}: fixture: round 1 flushed no table"));
    let inputs: Vec<u64> = first.iter().copied().chain([flushed]).collect();
    assert!(
        wait_until(HANG, || l0(&db.shape()) == 0),
        "{ctx}: fixture: the compaction never installed its edit"
    );
    (holder, inputs, at_hold)
}

/// Asserts every table in `inputs` is still a file of the store.
#[track_caller]
pub fn assert_on_disk(fs: &dyn Fs, inputs: &[u64], ctx: &str) {
    let have = table_numbers(fs);
    for n in inputs {
        assert!(
            have.contains(n),
            "{ctx}: input {n:016x}.gtb is gone while it may still be needed (tables: {have:?})"
        );
    }
}

/// Asserts no table in `inputs` is a file of the store.
#[track_caller]
pub fn assert_gone(fs: &dyn Fs, inputs: &[u64], ctx: &str) {
    let have = table_numbers(fs);
    for n in inputs {
        assert!(
            !have.contains(n),
            "{ctx}: input {n:016x}.gtb is still on disk (tables: {have:?})"
        );
    }
}

/// Reopens the store on `fs` with `o` and checks: the inputs are gone (the
/// open deleted them, rule (a)), nothing went to `lost/`, every table the
/// manifest names exists, and a full scan equals `m` (extra keys allowed
/// only from `may_extra`).
pub fn reopen_holds(
    fs: Arc<dyn Fs>,
    o: &Options,
    m: &Model,
    inputs: &[u64],
    may_extra: &[&[u8]],
    ctx: &str,
) {
    let mut o = o.clone();
    o.background = Background::Inline;
    let db = open_on(Arc::clone(&fs), &o, &format!("{ctx}: reopen"));
    assert_gone(&*fs, inputs, &format!("{ctx}: after the reopen"));
    assert!(
        db.lost_files().is_empty(),
        "{ctx}: the reopen moved files to lost/: {:?}",
        db.lost_files()
    );
    db.check_table_cache()
        .unwrap_or_else(|e| panic!("{ctx}: a table the manifest names is missing: {e}"));
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan after the reopen: {e}"));
    let got: Pairs = got
        .into_iter()
        .filter(|(k, _)| m.contains_key(k) || !may_extra.contains(&k.as_slice()))
        .collect();
    assert_pairs(&got, &pairs(m), &format!("{ctx}: data after the reopen"));
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: close after the reopen: {e}"));
}

// ---------------------------------------------------------------------------
// The op log

/// One logged file-system operation, as `HookFs` sees it before it runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    Create(PathBuf),
    Append(PathBuf, usize),
    Sync(PathBuf),
    Open(PathBuf),
    Read(PathBuf, u64, usize),
    Rename(PathBuf, PathBuf),
    Remove(PathBuf),
    SyncDir(PathBuf),
    SyncFile(PathBuf),
}

impl Op {
    pub fn of(ev: &Ev<'_>) -> Op {
        match *ev {
            Ev::Create(p) => Op::Create(p.to_path_buf()),
            Ev::Append { path, len } => Op::Append(path.to_path_buf(), len),
            Ev::Sync(p) => Op::Sync(p.to_path_buf()),
            Ev::Open(p) => Op::Open(p.to_path_buf()),
            Ev::Read { path, offset, len } => Op::Read(path.to_path_buf(), offset, len),
            Ev::Rename(a, b) => Op::Rename(a.to_path_buf(), b.to_path_buf()),
            Ev::Remove(p) => Op::Remove(p.to_path_buf()),
            Ev::SyncDir(p) => Op::SyncDir(p.to_path_buf()),
            Ev::SyncFile(p) => Op::SyncFile(p.to_path_buf()),
        }
    }

    /// One line of a recorded trace.
    pub fn line(&self) -> String {
        let p = |p: &Path| p.display().to_string();
        match self {
            Op::Create(a) => format!("create {}", p(a)),
            Op::Append(a, n) => format!("append {} {n}", p(a)),
            Op::Sync(a) => format!("sync {}", p(a)),
            Op::Open(a) => format!("open {}", p(a)),
            Op::Read(a, o, n) => format!("read {} {o} {n}", p(a)),
            Op::Rename(a, b) => format!("rename {} {}", p(a), p(b)),
            Op::Remove(a) => format!("remove {}", p(a)),
            Op::SyncDir(a) => format!("sync_dir {}", p(a)),
            Op::SyncFile(a) => format!("sync_file {}", p(a)),
        }
    }

    pub fn is_mutating(&self) -> bool {
        !matches!(self, Op::Open(_) | Op::Read(..))
    }
}

pub type Log = Arc<Mutex<Vec<Op>>>;

/// A `HookFs` over `sim` that logs every operation, and passes each to
/// `fault` (which may fail it).
pub fn logged(
    sim: &SimFs,
    fault: impl Fn(&Op) -> io::Result<()> + Send + Sync + 'static,
) -> (Arc<HookFs>, Log) {
    let hook = HookFs::over(sim);
    let log: Log = Arc::default();
    let l = Arc::clone(&log);
    hook.set_hook(move |ev| {
        let op = Op::of(ev);
        let r = fault(&op);
        l.lock().unwrap_or_else(|e| e.into_inner()).push(op);
        r
    });
    (hook, log)
}

pub fn snapshot_log(log: &Log) -> Vec<Op> {
    log.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn is_manifest(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with("MANIFEST-"))
}

pub fn is_wal(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "log")
}

/// The manifest file names in the store directory.
pub fn manifests(fs: &dyn Fs) -> Vec<String> {
    let mut v: Vec<String> = fs
        .list(Path::new(DIR))
        .expect("list the store directory")
        .into_iter()
        .filter(|n| n.starts_with("MANIFEST-"))
        .collect();
    v.sort();
    v
}

// ---------------------------------------------------------------------------
// Background helpers

/// Runs `run_background_once` until it reports no work (at most 1,000
/// steps).
pub fn drain(db: &Db, ctx: &str) {
    for _ in 0..1000 {
        match db.run_background_once() {
            Ok(true) => {}
            Ok(false) => return,
            Err(e) => panic!("{ctx}: run_background_once: {e}"),
        }
    }
    panic!("{ctx}: background work did not run out");
}

/// In `Manual` mode, runs the pending background work so that the next
/// write cannot reach a stall; a no-op otherwise.
pub fn relieve(db: &Db, mode: Background, ctx: &str) {
    if mode == Background::Manual && db.shape().imms > 0 {
        drain(db, ctx);
    }
}

/// A value of `len` bytes naming `tag`.
pub fn value(tag: &str, len: usize) -> Vec<u8> {
    let mut v = tag.as_bytes().to_vec();
    v.resize(len.max(v.len()), b'.');
    v
}
