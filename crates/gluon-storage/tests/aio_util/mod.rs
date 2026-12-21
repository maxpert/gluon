//! Shared helpers for the slice 046 tests (`tests/aio_*.rs`): the adaptive
//! I/O controller and its gate.
//!
//! - [`des`]: the discrete-event simulation the controller tests run in.
//! - [`named`]: test bodies the canaries (`aio_canary.rs`) run by name.
//! - [`CountingFs`]: counts and logs what reaches the file system under a
//!   store, classed as the gate classes it (§4): table reads, table write
//!   hand-overs, and everything else. Forwards every method, `io_clock`
//!   included, so the gate above it stays adaptive.
//! - [`BlockFs`]: holds reads of chosen table pages inside the inner file
//!   system until the test releases them, and tracks how many reads are
//!   inside it at once, per class.
//! - A store workload with a model ([`Work`]).
//!
//! Wall-clock time appears only as a hang guard ([`within`]); no assertion
//! depends on timing in the passing case.

#![allow(dead_code)]

pub mod des;
pub mod gclimb;
pub mod named;

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

use gluon_storage::db::Background;
use gluon_storage::fs::gate::{IoClass, current_class};
use gluon_storage::fs::{
    BlockBuf, FileLock, Fs, IoClock, ReadableFile, SimDevice, SimFs, SimRng, WritableFile,
};
use gluon_storage::{Db, Options};

pub const DIR: &str = "/db";
pub const PAGE: u64 = 4096;
pub const MIB: u64 = 1 << 20;

pub type Model = BTreeMap<Vec<u8>, Vec<u8>>;

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

/// `GLUON_AIO_SEED` replays one seed; otherwise `0..GLUON_AIO_SEEDS`
/// (default `default`).
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_AIO_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_AIO_SEEDS").unwrap_or(default)).collect()
}

/// A knob from the environment.
pub fn knob(name: &str, default: u64) -> u64 {
    env_u64(name).unwrap_or(default)
}

/// The text of a caught panic.
pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "a panic with a non-string payload".to_string()
    }
}

/// The hang guard: how long [`within`] waits before it calls the run a
/// deadlock. `GLUON_AIO_HANG_SECS`, default 60.
pub fn hang() -> Duration {
    Duration::from_secs(knob("GLUON_AIO_HANG_SECS", 60))
}

/// Runs `f` on a new thread and waits for it with `recv_timeout` (never a
/// sleep). A run that does not finish within [`hang`] is a deadlock: the
/// test fails, naming `ctx`. A panic in `f` fails the test with its text.
pub fn within<R: Send + 'static>(ctx: &str, f: impl FnOnce() -> R + Send + 'static) -> R {
    let (tx, rx) = mpsc::channel();
    let h = thread::spawn(move || {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        let _ = tx.send(());
        r
    });
    match rx.recv_timeout(hang()) {
        Ok(()) => match h.join().expect("the guarded thread") {
            Ok(r) => r,
            Err(p) => panic!("{ctx}: {}", panic_text(p.as_ref())),
        },
        Err(_) => panic!(
            "{ctx}: no progress within {:?}: a deadlock (a permit not released, or a \
             waiter never woken)",
            hang()
        ),
    }
}

/// Spins (yielding) until `cond` holds, failing after [`hang`]: for
/// waiting on another thread to reach a state the test cannot be told of
/// (a waiter registered in the gate). Never a sleep.
pub fn wait_until(ctx: &str, mut cond: impl FnMut() -> bool) {
    let (tx, rx) = mpsc::channel::<()>();
    let guard = thread::spawn(move || rx.recv_timeout(hang()).is_ok());
    while !cond() {
        if guard.is_finished() {
            panic!("{ctx}: the condition did not hold within {:?}", hang());
        }
        thread::yield_now();
    }
    let _ = tx.send(());
    let _ = guard.join();
}

pub fn is_table(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "gtb")
}

/// A `SimFs` with `dev` set: its virtual clock makes the gate adaptive.
pub fn sim_with(dev: SimDevice) -> SimFs {
    let fs = SimFs::new();
    fs.set_device(Some(dev));
    fs
}

/// A temporary directory under `TMPDIR` (the RAM disk, `the guidelines`),
/// removed on drop.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(name: &str) -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "gluon-aio-{}-{}-{name}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// CountingFs

/// One table read: file name, offset, length.
pub type Read = (String, u64, u64);

/// What [`CountingFs`] saw. "Gated" follows §4: a table file's
/// `read_exact_at`, `read_block`, `flush`, `sync`, and an `append` that
/// takes the bytes since the last hand-over past 1 MiB (as `StdFs`'s write
/// buffer does: the bytes since the hand-over restart at the append's own
/// length, or 0 for an append of 1 MiB or more). Every other read, append,
/// flush or sync is "other": the WAL, the manifest, `CURRENT`.
#[derive(Debug, Default)]
pub struct Counts {
    pub table_reads: AtomicU64,
    pub table_read_bytes: AtomicU64,
    pub table_flushes: AtomicU64,
    pub table_syncs: AtomicU64,
    pub table_big_appends: AtomicU64,
    pub table_appends: AtomicU64,
    pub table_append_bytes: AtomicU64,
    pub other_reads: AtomicU64,
    pub other_appends: AtomicU64,
    pub other_flushes: AtomicU64,
    pub other_syncs: AtomicU64,
    pub logging: AtomicBool,
    pub log: Mutex<Vec<Read>>,
}

/// A snapshot of [`Counts`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Snap {
    pub table_reads: u64,
    pub table_writes: u64,
    pub other_data_ops: u64,
    pub other_syncs: u64,
}

impl Snap {
    /// The ops the gate gates.
    pub fn gated(&self) -> u64 {
        self.table_reads + self.table_writes
    }
    pub fn minus(&self, o: &Snap) -> Snap {
        Snap {
            table_reads: self.table_reads - o.table_reads,
            table_writes: self.table_writes - o.table_writes,
            other_data_ops: self.other_data_ops - o.other_data_ops,
            other_syncs: self.other_syncs - o.other_syncs,
        }
    }
}

impl Counts {
    pub fn snap(&self) -> Snap {
        let g = |a: &AtomicU64| a.load(Ordering::SeqCst);
        Snap {
            table_reads: g(&self.table_reads),
            table_writes: g(&self.table_flushes)
                + g(&self.table_syncs)
                + g(&self.table_big_appends),
            other_data_ops: g(&self.other_reads)
                + g(&self.other_appends)
                + g(&self.other_flushes)
                + g(&self.other_syncs),
            other_syncs: g(&self.other_syncs),
        }
    }
    pub fn take_log(&self) -> Vec<Read> {
        std::mem::take(&mut *self.log.lock().unwrap())
    }
}

#[derive(Debug, Clone)]
pub struct CountingFs {
    pub inner: Arc<dyn Fs>,
    pub counts: Arc<Counts>,
}

impl CountingFs {
    pub fn new(inner: Arc<dyn Fs>) -> CountingFs {
        CountingFs {
            inner,
            counts: Arc::new(Counts::default()),
        }
    }
    pub fn logging(inner: Arc<dyn Fs>) -> CountingFs {
        let c = CountingFs::new(inner);
        c.counts.logging.store(true, Ordering::SeqCst);
        c
    }
    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }
}

#[derive(Debug)]
struct CountingRead {
    inner: Arc<dyn ReadableFile>,
    name: String,
    table: bool,
    counts: Arc<Counts>,
}

impl CountingRead {
    fn count(&self, offset: u64, len: u64) {
        let c = &self.counts;
        if self.table {
            c.table_reads.fetch_add(1, Ordering::SeqCst);
            c.table_read_bytes.fetch_add(len, Ordering::SeqCst);
            if c.logging.load(Ordering::SeqCst) {
                c.log.lock().unwrap().push((self.name.clone(), offset, len));
            }
        } else {
            c.other_reads.fetch_add(1, Ordering::SeqCst);
        }
    }
}

impl ReadableFile for CountingRead {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.count(offset, buf.len() as u64);
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.count(offset, len as u64);
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

#[derive(Debug)]
struct CountingWrite {
    inner: Box<dyn WritableFile>,
    table: bool,
    since_handover: u64,
    counts: Arc<Counts>,
}

impl WritableFile for CountingWrite {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        let n = data.len() as u64;
        if self.table {
            self.counts.table_appends.fetch_add(1, Ordering::SeqCst);
            self.counts
                .table_append_bytes
                .fetch_add(n, Ordering::SeqCst);
            if self.since_handover + n > MIB {
                self.counts.table_big_appends.fetch_add(1, Ordering::SeqCst);
                self.since_handover = if n >= MIB { 0 } else { n };
            } else {
                self.since_handover += n;
            }
        } else {
            self.counts.other_appends.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.append(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.since_handover = 0;
        let c = if self.table {
            &self.counts.table_flushes
        } else {
            &self.counts.other_flushes
        };
        c.fetch_add(1, Ordering::SeqCst);
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        self.since_handover = 0;
        let c = if self.table {
            &self.counts.table_syncs
        } else {
            &self.counts.other_syncs
        };
        c.fetch_add(1, Ordering::SeqCst);
        self.inner.sync()
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

impl Fs for CountingFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        Ok(Box::new(CountingWrite {
            inner: self.inner.create(path)?,
            table: is_table(path),
            since_handover: 0,
            counts: Arc::clone(&self.counts),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(Arc::new(CountingRead {
            inner: self.inner.open(path)?,
            name: file_name(path),
            table: is_table(path),
            counts: Arc::clone(&self.counts),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        self.inner.io_clock()
    }
}

// ---------------------------------------------------------------------------
// BlockFs

/// Holds chosen table reads inside the inner file system until released,
/// and tracks the reads inside it at once, per class.
#[derive(Debug, Default)]
pub struct Blocker {
    state: Mutex<BlockState>,
    cv: Condvar,
}

#[derive(Debug, Default)]
struct BlockState {
    /// Reads at these offsets of a table block while `armed`.
    offsets: Vec<u64>,
    armed: bool,
    /// Reads held now.
    held: u64,
    /// Reads inside the inner file system now and at most, per class
    /// (foreground, background).
    inside: [u64; 2],
    peak: [u64; 2],
    peak_total: u64,
}

impl Blocker {
    /// Holds every table read at an offset in `offsets` from now on.
    pub fn arm(&self, offsets: &[u64]) {
        let mut s = self.state.lock().unwrap();
        s.offsets = offsets.to_vec();
        s.armed = true;
    }
    /// Lets every held read go, and holds no more.
    pub fn release(&self) {
        self.state.lock().unwrap().armed = false;
        self.cv.notify_all();
    }
    /// Lets the reads held at `offset` go, and holds no more there.
    pub fn release_offset(&self, offset: u64) {
        self.state.lock().unwrap().offsets.retain(|&o| o != offset);
        self.cv.notify_all();
    }
    pub fn held(&self) -> u64 {
        self.state.lock().unwrap().held
    }
    /// The most reads inside at once: (foreground, background, total).
    pub fn peaks(&self) -> (u64, u64, u64) {
        let s = self.state.lock().unwrap();
        (s.peak[0], s.peak[1], s.peak_total)
    }
    pub fn reset_peaks(&self) {
        let mut s = self.state.lock().unwrap();
        s.peak = s.inside;
        s.peak_total = s.inside[0] + s.inside[1];
    }
    fn enter(&self, offset: u64) {
        let class = match current_class() {
            IoClass::Foreground => 0,
            IoClass::Background => 1,
        };
        let mut s = self.state.lock().unwrap();
        s.inside[class] += 1;
        s.peak[class] = s.peak[class].max(s.inside[class]);
        let total = s.inside[0] + s.inside[1];
        s.peak_total = s.peak_total.max(total);
        if s.armed && s.offsets.contains(&offset) {
            s.held += 1;
            while s.armed && s.offsets.contains(&offset) {
                s = self.cv.wait(s).unwrap();
            }
            s.held -= 1;
        }
    }
    fn leave(&self) {
        let class = match current_class() {
            IoClass::Foreground => 0,
            IoClass::Background => 1,
        };
        self.state.lock().unwrap().inside[class] -= 1;
    }
}

#[derive(Debug, Clone)]
pub struct BlockFs {
    pub inner: Arc<dyn Fs>,
    pub blocker: Arc<Blocker>,
}

impl BlockFs {
    pub fn new(inner: Arc<dyn Fs>) -> BlockFs {
        BlockFs {
            inner,
            blocker: Arc::new(Blocker::default()),
        }
    }
    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }
}

#[derive(Debug)]
struct BlockRead {
    inner: Arc<dyn ReadableFile>,
    table: bool,
    blocker: Arc<Blocker>,
}

impl BlockRead {
    fn around<R>(&self, offset: u64, f: impl FnOnce() -> R) -> R {
        if !self.table {
            return f();
        }
        self.blocker.enter(offset);
        let r = f();
        self.blocker.leave();
        r
    }
}

impl ReadableFile for BlockRead {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.around(offset, || self.inner.read_exact_at(offset, buf))
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.around(offset, || self.inner.read_block(offset, len, spare))
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for BlockFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(Arc::new(BlockRead {
            inner: self.inner.open(path)?,
            table: is_table(path),
            blocker: Arc::clone(&self.blocker),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        self.inner.io_clock()
    }
}

/// Writes a table-named file of `pages` pages (page `i` filled with byte
/// `i`) and syncs it.
pub fn write_table_file(fs: &dyn Fs, path: &Path, pages: u64) {
    if let Some(dir) = path.parent() {
        fs.create_dir_all(dir).unwrap();
    }
    let mut w = fs.create(path).unwrap();
    for i in 0..pages {
        w.append(&vec![i as u8; PAGE as usize]).unwrap();
    }
    w.sync().unwrap();
}

// ---------------------------------------------------------------------------
// A store workload

/// Key `i` of the immutable set A (loaded once, never changed).
pub fn a_key(i: usize) -> Vec<u8> {
    format!("a{i:08}").into_bytes()
}

/// Its value: mostly 100 B to 1.5 KB, every 37th 3,000 B (a run value,
/// past the 2,048 B inline maximum), every 151st 20,000 B.
pub fn a_val(i: usize) -> Vec<u8> {
    let len = if i % 151 == 7 {
        20_000
    } else if i % 37 == 3 {
        3_000
    } else {
        100 + (i * 7919) % 1400
    };
    let mut v = format!("A{i:08}:").into_bytes();
    let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    while v.len() < len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v.push(b'a' + (x % 26) as u8);
    }
    v.truncate(len);
    v
}

/// Key `i` of the writer's set B.
pub fn b_key(i: usize) -> Vec<u8> {
    format!("b{i:06}").into_bytes()
}

/// Version `ver` of B key `i`: it names its key and version, so a reader
/// can check any version it sees.
pub fn b_val(i: usize, ver: u64) -> Vec<u8> {
    let mut v = format!("B{i:06}:{ver:010}:").into_bytes();
    let len = 60 + ((i as u64 * 31 + ver * 17) % 900) as usize;
    v.resize(len, b'0' + (ver % 10) as u8);
    v
}

/// Parses a B value: `(i, ver)`, or `None` if it is not one.
pub fn parse_b(v: &[u8]) -> Option<(usize, u64)> {
    if v.len() < 19 || v[0] != b'B' || v[7] != b':' || v[18] != b':' {
        return None;
    }
    let i = std::str::from_utf8(&v[1..7]).ok()?.parse().ok()?;
    let ver: u64 = std::str::from_utf8(&v[8..18]).ok()?.parse().ok()?;
    (b_val(i, ver) == v).then_some((i, ver))
}

/// Options for the engine tests: small memtables and tables so flushes
/// and compactions happen, and no block cache so reads reach the tables.
pub fn small_opts(background: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 96 << 10;
    o.table_bytes = 192 << 10;
    o.l0_compaction_trigger = 2;
    o.level_base_bytes = 1 << 20;
    o.block_cache_bytes = 0;
    o.background = background;
    o
}

/// The A set of `n` keys, loaded into `db` and flushed, as a model.
pub fn load_a(db: &Db, n: usize) -> Model {
    let mut m = Model::new();
    for i in 0..n {
        let (k, v) = (a_key(i), a_val(i));
        db.put(&k, &v).unwrap();
        m.insert(k, v);
    }
    db.flush().unwrap();
    m
}

/// Runs every pending background step (`Background::Manual`).
pub fn drain(db: &Db) {
    while db.run_background_once().unwrap() {}
}

/// `put` on a `Manual` store: a writer that seals a memtable while
/// `max_imms` sealed ones wait would wait for a step nobody runs, so each
/// put is followed by the pending steps.
pub fn put_manual(db: &Db, k: &[u8], v: &[u8]) {
    db.put(k, v).unwrap();
    drain(db);
}

/// [`load_a`] on a `Manual` store.
pub fn load_a_manual(db: &Db, n: usize) -> Model {
    let mut m = Model::new();
    for i in 0..n {
        let (k, v) = (a_key(i), a_val(i));
        put_manual(db, &k, &v);
        m.insert(k, v);
    }
    db.flush().unwrap();
    drain(db);
    m
}

/// Every table file of `dir` on `fs` with its bytes.
pub fn table_files(fs: &dyn Fs, dir: &Path) -> BTreeMap<String, Vec<u8>> {
    fs.list(dir)
        .unwrap()
        .into_iter()
        .filter(|n| n.ends_with(".gtb"))
        .map(|n| {
            let b = fs.read_all(&dir.join(&n)).unwrap();
            (n, b)
        })
        .collect()
}

/// A deterministic random A index.
pub fn pick(rng: &mut SimRng, n: usize) -> usize {
    rng.below(n as u64) as usize
}
