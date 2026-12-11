//! Shared helpers for the slice 029 tests (`tests/table_cache_*.rs`): the
//! table cache, bounded open files and paged metadata
//! (`the design notes`, MEM-2).
//!
//! # The seam: `CapFs`
//!
//! [`CapFs`] wraps any [`Fs`] and counts the handles the engine holds open
//! through it, as a process's descriptor table would:
//!
//! - every readable file from [`Fs::open`] (or [`Fs::read_all`]) until its
//!   last `Arc` drops, split into **table** handles (`*.gtb`) and **other**
//!   readers (WAL segments, the manifest, `CURRENT`);
//! - every writable file from [`Fs::create`] until it drops (a WAL
//!   segment, a manifest, a table being built);
//! - every lock from [`Fs::lock`] until its guard drops;
//! - every [`Fs::sync_dir`], [`Fs::sync_file`] and [`Fs::list`] while it
//!   runs (`StdFs` opens a descriptor for each), as a **transient** handle.
//!
//! An `open`, `create`, `lock` or transient call that would take the total
//! past the cap is refused with `EMFILE` (os error 24 on macOS and Linux),
//! as the kernel refuses one past `RLIMIT_NOFILE`, and counted in
//! [`Snap::refused`]. Clones share one set of counters.
//!
//! # The fixed handles
//!
//! Besides the table cache's handles (at most `max_open_files` while the
//! tables a reader pins fit it), a store holds [`FIXED_HANDLES`] handles at
//! most, named here as acceptance 1 asks:
//!
//! | Handle | At most |
//! |---|---|
//! | the store lock (`LOCK`) | 1 |
//! | the WAL segment being written, and the next one while the writer rolls | 2 |
//! | the manifest being written | 1 |
//! | the table a flush is writing | 1 |
//! | the table a compaction is writing | 1 |
//! | a transient directory sync, file sync or listing per thread that can run one (the writer, the flush worker, the compaction worker), or a WAL segment or manifest read at open | 3 |
//!
//! So [`FIXED_HANDLES`] is 9. None of these changes in slice 029 ("This
//! slice changes no format and no durability path"). On the parent commit
//! `table_cache_bounded`'s workload peaks at 5 non-table handles in
//! `Inline` and `Manual` modes and 6 in `Threads` (3 at rest: the lock,
//! the WAL segment and the manifest). Table handles are counted apart
//! ([`Snap::peak_tables`]), so the cache's own bound is checked exactly:
//! at most `max_open_files` table files open at any instant, a table
//! opened to replace an evicted one included.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::collections::hash_map::RandomState;
use std::env;
use std::fmt;
use std::hash::BuildHasher;
use std::io;
use std::ops::Bound;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, PoisonError};

use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, WritableFile};
use gluon_storage::{Db, Options};

pub const DIR: &str = "/db";

pub type Model = BTreeMap<Vec<u8>, Vec<u8>>;
pub type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

/// Handles a store holds besides the table cache's; see the module docs.
pub const FIXED_HANDLES: u64 = 1 + 2 + 1 + 1 + 1 + 3;

/// `EMFILE` on macOS and Linux.
const EMFILE: i32 = 24;

// ---------------------------------------------------------------------------
// CapFs

/// Which kind of handle a count is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandleKind {
    Table,
    OtherReader,
    Writer,
    Lock,
    Transient,
}

/// The counters a [`CapFs`] and its clones share.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Snap {
    /// The cap on open handles (total).
    pub cap: u64,
    /// Open now, per kind.
    pub tables: u64,
    pub other_readers: u64,
    pub writers: u64,
    pub locks: u64,
    pub transient: u64,
    /// The largest total open at once.
    pub peak_total: u64,
    /// The most table handles open at once.
    pub peak_tables: u64,
    /// The most handles other than table readers open at once.
    pub peak_non_table: u64,
    /// Calls refused with `EMFILE`.
    pub refused: u64,
    /// Table files opened so far.
    pub table_opens: u64,
}

impl Snap {
    pub fn total(&self) -> u64 {
        self.tables + self.other_readers + self.writers + self.locks + self.transient
    }

    fn non_table(&self) -> u64 {
        self.total() - self.tables
    }

    fn slot(&mut self, kind: HandleKind) -> &mut u64 {
        match kind {
            HandleKind::Table => &mut self.tables,
            HandleKind::OtherReader => &mut self.other_readers,
            HandleKind::Writer => &mut self.writers,
            HandleKind::Lock => &mut self.locks,
            HandleKind::Transient => &mut self.transient,
        }
    }
}

#[derive(Debug)]
struct Counter {
    s: Mutex<Snap>,
}

impl Counter {
    fn lock(&self) -> std::sync::MutexGuard<'_, Snap> {
        self.s.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn acquire(&self, kind: HandleKind, path: &Path) -> io::Result<()> {
        let mut s = self.lock();
        if s.total() >= s.cap {
            s.refused += 1;
            return Err(io::Error::from_raw_os_error(EMFILE));
        }
        *s.slot(kind) += 1;
        if kind == HandleKind::Table {
            s.table_opens += 1;
        }
        s.peak_total = s.peak_total.max(s.total());
        s.peak_tables = s.peak_tables.max(s.tables);
        s.peak_non_table = s.peak_non_table.max(s.non_table());
        let _ = path;
        Ok(())
    }

    fn release(&self, kind: HandleKind) {
        let mut s = self.lock();
        let slot = s.slot(kind);
        assert!(*slot > 0, "CapFs: released a {kind:?} handle never taken");
        *slot -= 1;
    }
}

/// An [`Fs`] that counts open handles and refuses any past a cap; see the
/// module docs.
#[derive(Clone)]
pub struct CapFs {
    inner: Arc<dyn Fs>,
    c: Arc<Counter>,
}

impl fmt::Debug for CapFs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CapFs")
            .field("inner", &self.inner)
            .field("counts", &*self.c.lock())
            .finish()
    }
}

/// Whether `p` names a table file (`*.gtb`).
pub fn is_table(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "gtb")
}

impl CapFs {
    pub fn new(inner: Arc<dyn Fs>, cap: u64) -> CapFs {
        CapFs {
            inner,
            c: Arc::new(Counter {
                s: Mutex::new(Snap {
                    cap,
                    ..Snap::default()
                }),
            }),
        }
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }

    pub fn snap(&self) -> Snap {
        *self.c.lock()
    }

    pub fn set_cap(&self, cap: u64) {
        self.c.lock().cap = cap;
    }

    /// Starts the peaks again from the handles open now.
    pub fn reset_peaks(&self) {
        let mut s = self.c.lock();
        s.peak_total = s.total();
        s.peak_tables = s.tables;
        s.peak_non_table = s.non_table();
    }

    fn transient<T>(&self, path: &Path, f: impl FnOnce() -> io::Result<T>) -> io::Result<T> {
        self.c.acquire(HandleKind::Transient, path)?;
        let r = f();
        self.c.release(HandleKind::Transient);
        r
    }
}

struct CapReadable {
    inner: Arc<dyn ReadableFile>,
    kind: HandleKind,
    c: Arc<Counter>,
}

impl fmt::Debug for CapReadable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CapReadable")
            .field("kind", &self.kind)
            .finish()
    }
}

impl ReadableFile for CapReadable {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Drop for CapReadable {
    fn drop(&mut self) {
        self.c.release(self.kind);
    }
}

struct CapWritable {
    inner: Box<dyn WritableFile>,
    c: Arc<Counter>,
}

impl fmt::Debug for CapWritable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CapWritable")
    }
}

impl WritableFile for CapWritable {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.inner.append(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        self.inner.sync()
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Drop for CapWritable {
    fn drop(&mut self) {
        self.c.release(HandleKind::Writer);
    }
}

struct CapLock {
    _inner: Box<dyn FileLock>,
    c: Arc<Counter>,
}

impl fmt::Debug for CapLock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CapLock")
    }
}

impl FileLock for CapLock {}

impl Drop for CapLock {
    fn drop(&mut self) {
        self.c.release(HandleKind::Lock);
    }
}

impl Fs for CapFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }

    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.c.acquire(HandleKind::Writer, path)?;
        match self.inner.create(path) {
            Ok(inner) => Ok(Box::new(CapWritable {
                inner,
                c: Arc::clone(&self.c),
            })),
            Err(e) => {
                self.c.release(HandleKind::Writer);
                Err(e)
            }
        }
    }

    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let kind = if is_table(path) {
            HandleKind::Table
        } else {
            HandleKind::OtherReader
        };
        self.c.acquire(kind, path)?;
        match self.inner.open(path) {
            Ok(inner) => Ok(Arc::new(CapReadable {
                inner,
                kind,
                c: Arc::clone(&self.c),
            })),
            Err(e) => {
                self.c.release(kind);
                Err(e)
            }
        }
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.transient(dir, || self.inner.list(dir))
    }

    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.transient(dir, || self.inner.sync_dir(dir))
    }

    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }

    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.transient(path, || self.inner.sync_file(path))
    }

    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }

    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.c.acquire(HandleKind::Lock, path)?;
        match self.inner.lock(path) {
            Ok(inner) => Ok(Box::new(CapLock {
                _inner: inner,
                c: Arc::clone(&self.c),
            })),
            Err(e) => {
                self.c.release(HandleKind::Lock);
                Err(e)
            }
        }
    }
}

/// Asserts the handle bound of acceptance 1 on `s`: no call refused, at
/// most `max_open` table handles at once, and at most `max_open +`
/// [`FIXED_HANDLES`] handles in all.
pub fn assert_handles_bounded(s: &Snap, max_open: u64, ctx: &str) {
    assert_eq!(
        s.refused, 0,
        "{ctx}: {} file opens were refused at the cap of {} handles; {s:?}",
        s.refused, s.cap
    );
    assert!(
        s.peak_tables <= max_open,
        "{ctx}: {} table files open at once, above max_open_files {max_open}; {s:?}",
        s.peak_tables
    );
    assert!(
        s.peak_non_table <= FIXED_HANDLES,
        "{ctx}: {} non-table handles open at once, above the fixed {FIXED_HANDLES}; {s:?}",
        s.peak_non_table
    );
    assert!(
        s.peak_total <= max_open + FIXED_HANDLES,
        "{ctx}: {} handles open at once, above max_open_files {max_open} + {FIXED_HANDLES}; {s:?}",
        s.peak_total
    );
}

// ---------------------------------------------------------------------------
// Seeds

/// Seeds from `one` (replay one) or `count` (how many, default `default`).
pub fn seeds(count: &str, one: &str, default: u64) -> Vec<u64> {
    if let Ok(s) = env::var(one) {
        return vec![
            s.trim()
                .parse()
                .unwrap_or_else(|_| panic!("{one} must be a u64")),
        ];
    }
    let n = env::var(count)
        .ok()
        .map(|s| {
            s.trim()
                .parse::<u64>()
                .unwrap_or_else(|_| panic!("{count} must be a u64"))
        })
        .unwrap_or(default);
    (0..n).collect()
}

pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

/// Runs `f` for every seed of `seeds(count, one, default)`; a failure names
/// the seed and how to replay it.
pub fn for_each_seed(test: &str, count: &str, one: &str, default: u64, f: impl Fn(u64)) {
    for seed in seeds(count, one, default) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            panic!(
                "{test}: seed {seed} failed (replay with {one}={seed}): {}",
                panic_text(&*p)
            );
        }
    }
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

/// Asserts that a full scan, and a `get` of every model key and of `extra`
/// keys, match `m`.
pub fn assert_db_eq(db: &Db, m: &Model, extra: &[Vec<u8>], ctx: &str) {
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: full scan: {e}"));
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

/// Every table count of `Db::shape`, summed over the levels.
pub fn table_count(db: &Db) -> usize {
    db.shape().tables.iter().sum()
}

/// Levels (L0 included) that hold a table.
pub fn nonempty_levels(db: &Db) -> usize {
    db.shape().tables.iter().filter(|&&n| n > 0).count()
}

// ---------------------------------------------------------------------------
// Scratch directories, child processes and the descriptor limit

/// A fresh directory `$TMPDIR/gluon-029-<name>-<random>`, removed on drop
/// unless the thread is panicking. The random part only keeps concurrent
/// runs apart; no result depends on it.
#[derive(Debug)]
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(name: &str) -> TempDir {
        let r = RandomState::new().hash_one((std::process::id(), name));
        let p = env::temp_dir().join(format!("gluon-029-{name}-{r:016x}"));
        if p.exists() {
            std::fs::remove_dir_all(&p).unwrap();
        }
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

/// Runs the test `name` of this test binary in a child process with `env`,
/// ignored or not, and returns its output. Fails, with the child's output,
/// unless exactly that one test ran and passed.
pub fn run_child(name: &str, env: &[(&str, &str)]) -> String {
    let exe = env::current_exe().unwrap();
    let mut cmd = Command::new(exe);
    cmd.args([
        name,
        "--exact",
        "--include-ignored",
        "--nocapture",
        "--test-threads=1",
    ]);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && text.contains("1 passed"),
        "child `{name}` with {env:?} failed ({}):\n{text}",
        out.status
    );
    text
}

/// As [`run_child`], with the child's `RLIMIT_NOFILE` soft limit lowered
/// to `soft` first (`ulimit -S -n` in a shell that then `exec`s the test
/// binary; lowering needs no privilege). `soft` must not be above the hard
/// limit.
pub fn run_child_with_soft_limit(name: &str, soft: u64, env: &[(&str, &str)]) -> String {
    let exe = env::current_exe().unwrap();
    let mut cmd = Command::new("/bin/sh");
    cmd.arg("-c")
        .arg("ulimit -S -n \"$1\" || exit 97; shift; exec \"$@\"")
        .arg("sh")
        .arg(soft.to_string())
        .arg(exe)
        .args([
            name,
            "--exact",
            "--include-ignored",
            "--nocapture",
            "--test-threads=1",
        ]);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && text.contains("1 passed"),
        "child `{name}` at soft limit {soft} with {env:?} failed ({}):\n{text}",
        out.status
    );
    text
}

/// A limit as `ulimit` prints it: a number, or `unlimited` (`None`).
fn parse_limit(s: &str) -> Option<u64> {
    let s = s.trim();
    if s == "unlimited" {
        None
    } else {
        Some(
            s.parse()
                .unwrap_or_else(|_| panic!("ulimit printed {s:?}, not a number")),
        )
    }
}

/// This process's `RLIMIT_NOFILE` (soft, hard), `None` for unlimited, as a
/// child shell inherits and reports them (`ulimit -S -n`, `ulimit -H -n`). No
/// `unsafe` in the test, and the child changes nothing here.
pub fn nofile_limits() -> (Option<u64>, Option<u64>) {
    let out = Command::new("/bin/sh")
        .args(["-c", "ulimit -S -n; ulimit -H -n"])
        .output()
        .expect("run /bin/sh");
    assert!(out.status.success(), "ulimit failed: {out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    let mut lines = text.lines();
    let soft = parse_limit(lines.next().expect("ulimit -S -n"));
    let hard = parse_limit(lines.next().expect("ulimit -H -n"));
    (soft, hard)
}

/// The `max_open_files` a store derives from a soft limit (slice 029,
/// requirement "The cache is bounded twice"): half of it, at least 64, at
/// most 65,536. An unlimited soft limit derives the maximum.
pub fn derived_max_open_files(soft: Option<u64>) -> u64 {
    soft.map_or(65_536, |s| (s / 2).clamp(64, 65_536))
}
