//! Shared helpers for the slice 018 tests (`tests/bg_*.rs`): background
//! flush and compaction.
//!
//! # The seam: `HookFs`
//!
//! The tests hold or cut background work at a chosen point with no engine
//! hook. [`HookFs`] wraps any [`Fs`] and calls a test closure before every
//! operation, with the operation and its path ([`Ev`]). The closure can:
//!
//! - **block** the calling thread on a [`Gate`] until the test opens it:
//!   this holds a flush or a compaction at a sync point, on whatever thread
//!   runs it;
//! - **cut power** on the `SimFs` underneath, so that this operation and
//!   every later one fails: a crash at a precise point;
//! - **fail** the operation with an I/O error, leaving the rest working.
//!
//! The points are told apart by file and operation, which the formats fix:
//! a table is `*.gtb`, the manifest `MANIFEST-*`. A compaction is the only
//! background step that reads a table that existed before it started, and
//! the only one that removes a table; a flush only creates, syncs and opens
//! its own new table (`Table::open` reads its tail, never offset 0 of a
//! table with data). Tests that rely on this disable the block cache and
//! issue no table reads of their own while a gate is armed.
//!
//! Wall-clock time appears only as a hang guard ([`within`], [`wait_until`])
//! and in the stall detector ([`wait_stalled`]); no assertion depends on
//! timing in the passing case.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::env;
use std::fmt;
use std::io;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use gluon_storage::db::{Background, LsmShape};
use gluon_storage::fs::{Fs, ReadableFile, SimFs, WritableFile};
use gluon_storage::{Db, Options};

pub const DIR: &str = "/db";

pub type Model = BTreeMap<Vec<u8>, Vec<u8>>;
pub type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

// ---------------------------------------------------------------------------
// HookFs

/// One file-system operation, as the hook sees it before it runs.
#[derive(Debug, Clone, Copy)]
pub enum Ev<'a> {
    Create(&'a Path),
    Append {
        path: &'a Path,
        len: usize,
    },
    Sync(&'a Path),
    Open(&'a Path),
    Read {
        path: &'a Path,
        offset: u64,
        len: usize,
    },
    Rename(&'a Path, &'a Path),
    Remove(&'a Path),
    SyncDir(&'a Path),
    SyncFile(&'a Path),
}

impl Ev<'_> {
    pub fn path(&self) -> &Path {
        match *self {
            Ev::Create(p)
            | Ev::Sync(p)
            | Ev::Open(p)
            | Ev::Remove(p)
            | Ev::SyncDir(p)
            | Ev::SyncFile(p) => p,
            Ev::Append { path, .. } | Ev::Read { path, .. } => path,
            Ev::Rename(_, to) => to,
        }
    }
}

/// Whether `p` names a table file (`*.gtb`).
pub fn is_table(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "gtb")
}

/// Whether `p` names a manifest (`MANIFEST-*`).
pub fn is_manifest(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with("MANIFEST-"))
}

/// Whether `p` names a WAL segment (`wal/*.log`).
pub fn is_log(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "log")
}

pub type Hook = Arc<dyn Fn(&Ev<'_>) -> io::Result<()> + Send + Sync>;

type Slot = Arc<RwLock<Option<Hook>>>;

fn call(slot: &Slot, ev: Ev<'_>) -> io::Result<()> {
    let hook = slot.read().unwrap_or_else(|e| e.into_inner()).clone();
    match hook {
        Some(h) => h(&ev),
        None => Ok(()),
    }
}

/// An [`Fs`] that calls a hook before every operation; see the module
/// docs.
pub struct HookFs {
    inner: Arc<dyn Fs>,
    slot: Slot,
}

impl fmt::Debug for HookFs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HookFs")
            .field("inner", &self.inner)
            .finish()
    }
}

impl HookFs {
    pub fn new(inner: Arc<dyn Fs>) -> Arc<HookFs> {
        Arc::new(HookFs {
            inner,
            slot: Arc::new(RwLock::new(None)),
        })
    }

    /// A `HookFs` over `sim`, sharing its state.
    pub fn over(sim: &SimFs) -> Arc<HookFs> {
        HookFs::new(Arc::new(sim.clone()))
    }

    pub fn set_hook(&self, h: impl Fn(&Ev<'_>) -> io::Result<()> + Send + Sync + 'static) {
        *self.slot.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(h));
    }

    pub fn clear_hook(&self) {
        *self.slot.write().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

struct HookWritable {
    inner: Box<dyn WritableFile>,
    path: PathBuf,
    slot: Slot,
}

impl fmt::Debug for HookWritable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HookWritable")
            .field("path", &self.path)
            .finish()
    }
}

impl WritableFile for HookWritable {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        call(
            &self.slot,
            Ev::Append {
                path: &self.path,
                len: data.len(),
            },
        )?;
        self.inner.append(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        call(&self.slot, Ev::Sync(&self.path))?;
        self.inner.sync()
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

struct HookReadable {
    inner: Arc<dyn ReadableFile>,
    path: PathBuf,
    slot: Slot,
}

impl fmt::Debug for HookReadable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HookReadable")
            .field("path", &self.path)
            .finish()
    }
}

impl ReadableFile for HookReadable {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        call(
            &self.slot,
            Ev::Read {
                path: &self.path,
                offset,
                len: buf.len(),
            },
        )?;
        self.inner.read_exact_at(offset, buf)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for HookFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        call(&self.slot, Ev::Create(path))?;
        let inner = self.inner.create(path)?;
        Ok(Box::new(HookWritable {
            inner,
            path: path.to_path_buf(),
            slot: Arc::clone(&self.slot),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        call(&self.slot, Ev::Open(path))?;
        let inner = self.inner.open(path)?;
        Ok(Arc::new(HookReadable {
            inner,
            path: path.to_path_buf(),
            slot: Arc::clone(&self.slot),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        call(&self.slot, Ev::Rename(from, to))?;
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        call(&self.slot, Ev::Remove(path))?;
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        call(&self.slot, Ev::SyncDir(dir))?;
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        call(&self.slot, Ev::SyncFile(path))?;
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

// ---------------------------------------------------------------------------
// Gate

#[derive(Debug, Default)]
struct GateState {
    open: bool,
    waiting: usize,
    hits: usize,
}

/// Holds every thread that calls [`Gate::pass`] until [`Gate::open`].
#[derive(Debug, Default)]
pub struct Gate {
    st: Mutex<GateState>,
    cv: Condvar,
}

impl Gate {
    pub fn new() -> Arc<Gate> {
        Arc::new(Gate::default())
    }

    fn lock(&self) -> MutexGuard<'_, GateState> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Blocks while the gate is closed.
    pub fn pass(&self) {
        let mut st = self.lock();
        st.hits += 1;
        if st.open {
            return;
        }
        st.waiting += 1;
        self.cv.notify_all();
        while !st.open {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.waiting -= 1;
        self.cv.notify_all();
    }

    /// Waits until at least `n` threads are held, up to `timeout`.
    pub fn wait_waiters(&self, n: usize, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut st = self.lock();
        while st.waiting < n {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            st = self
                .cv
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        true
    }

    pub fn waiting(&self) -> usize {
        self.lock().waiting
    }

    pub fn is_open(&self) -> bool {
        self.lock().open
    }

    pub fn hits(&self) -> usize {
        self.lock().hits
    }

    pub fn open(&self) {
        self.lock().open = true;
        self.cv.notify_all();
    }
}

/// Opens the gate when dropped, so a failing test never leaves a worker
/// held (which would hang `Db`'s drop). Declare it after the `Db`.
pub struct OpenOnDrop(pub Arc<Gate>);

impl Drop for OpenOnDrop {
    fn drop(&mut self) {
        self.0.open();
    }
}

// ---------------------------------------------------------------------------
// Hang guards

/// Runs `f` on its own thread; panics with `what` if it does not finish
/// within `timeout`. A hang guard only: the passing case does not depend on
/// the timeout.
pub fn within<T: Send + 'static>(
    what: &str,
    timeout: Duration,
    f: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (tx, rx) = mpsc::channel();
    let h = thread::spawn(move || {
        let _ = tx.send(f());
    });
    match rx.recv_timeout(timeout) {
        Ok(t) => {
            let _ = h.join();
            t
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("{what}: did not return within {timeout:?}")
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => match h.join() {
            Err(p) => std::panic::resume_unwind(p),
            Ok(()) => unreachable!("the thread sent nothing and did not panic"),
        },
    }
}

/// Polls `cond` until it holds or `timeout` passes.
pub fn wait_until(timeout: Duration, mut cond: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if cond() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        thread::sleep(Duration::from_millis(2));
    }
}

/// How [`wait_stalled`] ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stall {
    /// `progress` stopped moving below `total`, at this value.
    At(u64),
    /// Every write completed: nothing stalled.
    Finished,
}

/// Waits for writers counting into `progress` to stop moving before
/// `total`: no change across `quiet` consecutive polls 20 ms apart. Calls
/// `sample` at every poll (to check invariants while the writers run).
/// Panics after 60 s.
pub fn wait_stalled(
    progress: &AtomicU64,
    total: u64,
    quiet: u32,
    mut sample: impl FnMut(),
) -> Stall {
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut last = u64::MAX;
    let mut still = 0;
    loop {
        sample();
        let p = progress.load(Ordering::SeqCst);
        if p >= total {
            return Stall::Finished;
        }
        if p == last && p > 0 {
            still += 1;
            if still >= quiet {
                return Stall::At(p);
            }
        } else {
            still = 0;
            last = p;
        }
        assert!(
            Instant::now() < deadline,
            "writers neither stalled nor finished in 60 s (progress {p} of {total})"
        );
        thread::sleep(Duration::from_millis(20));
    }
}

// ---------------------------------------------------------------------------
// Seeds

/// Seeds from `one` (replay one) or `count` (how many, default `default`).
pub fn seeds(count: &str, one: &str, default: u64) -> Vec<u64> {
    if let Ok(s) = env::var(one) {
        return vec![s.trim().parse().expect("seed must be a u64")];
    }
    let n = env::var(count)
        .ok()
        .map(|s| s.trim().parse::<u64>().expect("seed count must be a u64"))
        .unwrap_or(default);
    (0..n).collect()
}

pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Model

pub fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{}..({} B)", k[..24].escape_ascii(), k.len())
    } else {
        format!("\"{}\"", k.escape_ascii())
    }
}

pub fn pairs(m: &Model) -> Pairs {
    m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

pub fn model_scan(m: &Model, start: &[u8], end: Option<&[u8]>, limit: usize) -> Pairs {
    if end.is_some_and(|e| e <= start) {
        return Vec::new();
    }
    let hi = match end {
        Some(e) => Bound::Excluded(e),
        None => Bound::Unbounded,
    };
    m.range::<[u8], _>((Bound::Included(start), hi))
        .take(limit)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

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

/// Asserts that a full scan and a `get` of every model key and of `extra`
/// keys match `m`.
pub fn assert_db_eq(db: &Db, m: &Model, extra: &[Vec<u8>], ctx: &str) {
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    let want = pairs(m);
    if got != want {
        panic!("{ctx}: full scan: {}", diff(&got, &want));
    }
    for k in m.keys().chain(extra) {
        let g = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
        assert_eq!(g.as_ref(), m.get(k), "{ctx}: get {}", show(k));
    }
}

// ---------------------------------------------------------------------------
// Store helpers

pub fn open(fs: Arc<dyn Fs>, opts: Options) -> gluon_storage::Result<Db> {
    Db::open(fs, Path::new(DIR), opts)
}

/// Options with nothing triggered by size, in `mode`; tests override
/// what they exercise.
pub fn base(mode: Background) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 1 << 20;
        o.wal_segment_bytes = 64 << 20;
        o.block_bytes = 1024;
        o.table_bytes = 1 << 20;
        o.l0_compaction_trigger = 4;
        o.level_base_bytes = 64 << 20;
        o.level_multiplier = 10;
        o.sync_writes = false;
        o.block_cache_bytes = 0;
        o.background = mode;
        o.max_imms = 2;
        o.l0_stop_trigger = 12;
        o
    }
}

/// L0's table count in `s`.
pub fn l0(s: &LsmShape) -> usize {
    s.tables.first().copied().unwrap_or(0)
}

/// Table files in the store directory.
pub fn table_files(fs: &dyn Fs) -> Vec<PathBuf> {
    fs.list(Path::new(DIR))
        .expect("list store dir")
        .into_iter()
        .map(|n| Path::new(DIR).join(n))
        .filter(|p| is_table(p))
        .collect()
}

/// WAL segment files (`wal/*.log`).
pub fn log_files(fs: &dyn Fs) -> Vec<PathBuf> {
    let d = Path::new(DIR).join("wal");
    fs.list(&d)
        .expect("list wal dir")
        .into_iter()
        .map(|n| d.join(n))
        .filter(|p| is_log(p))
        .collect()
}

/// A value of exactly `len` bytes that names its writer and index.
pub fn value(tag: &str, len: usize) -> Vec<u8> {
    let mut v = tag.as_bytes().to_vec();
    v.resize(len.max(v.len()), b'.');
    v
}

/// Runs `run_background_once` until it reports no work, at most `max`
/// times; returns how many steps did work. Panics on an error or if work
/// never runs out.
pub fn drain(db: &Db, max: usize, ctx: &str) -> usize {
    for i in 0..max {
        match db.run_background_once() {
            Ok(true) => {}
            Ok(false) => return i,
            Err(e) => panic!("{ctx}: run_background_once: {e}"),
        }
    }
    panic!("{ctx}: background work did not run out after {max} steps");
}
