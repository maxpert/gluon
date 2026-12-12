//! Slice 029, hot-path fix round: an eviction racing an in-flight block
//! read must never close the descriptor under the read, and the
//! `max_open_files` bound must hold.
//!
//! Block reads go through a guard on the table's file slot, not an owned
//! reference, so an eviction cannot tell a reading file from an idle one by
//! its reference count alone; it must still never close a file a read is
//! using (the swap that would close it hands the read its own reference).
//!
//! - `parked_reads_*`: deterministic. [`GateFs`] parks every table read
//!   while armed, inside the read, with the descriptor in use. The test
//!   then drives openers of other tables and checks the parked
//!   descriptors stay open and the bound holds; with all four places
//!   parked, the next opener waits (no error, no fifth descriptor) until
//!   one read ends.
//! - `stress_threads_max_open_files_4`: readers with no block cache (every
//!   get reads its file) and a writer churning flushes and compactions in
//!   `Threads` mode, under `max_open_files = 4`.

mod table_cache_util;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use gluon_storage::db::Background;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::{Db, Options, WriteBatch};
use table_cache_util::*;

const MAX_OPEN: usize = 4;

// ---------------------------------------------------------------------------
// GateFs

#[derive(Default)]
struct GateState {
    /// Park every table read that starts while set.
    armed: bool,
    next_token: u64,
    /// Parked reads not yet released, by token.
    held: BTreeSet<u64>,
    /// Reads parked now: token and path.
    parked: Vec<(u64, PathBuf)>,
    /// Open table descriptors now, by path (opens minus drops).
    open: BTreeMap<PathBuf, u64>,
    /// Reads in progress now, by path.
    reading: BTreeMap<PathBuf, u64>,
    /// Descriptors dropped while a read on the same path was in progress
    /// and no other descriptor of that path was open: a read whose file
    /// was closed under it.
    closed_under_read: u64,
}

#[derive(Default)]
struct Gate {
    s: Mutex<GateState>,
    cv: Condvar,
}

impl Gate {
    fn lock(&self) -> std::sync::MutexGuard<'_, GateState> {
        self.s.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// An [`Fs`] that can park table reads (see the module docs) and tracks
/// open descriptors and reads per table file.
#[derive(Clone)]
struct GateFs {
    inner: Arc<dyn Fs>,
    g: Arc<Gate>,
}

impl fmt::Debug for GateFs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GateFs")
    }
}

impl GateFs {
    /// Reads that start from now on park.
    fn arm(&self) {
        self.g.lock().armed = true;
    }

    /// Reads that start from now on do not park; parked ones stay parked.
    fn disarm(&self) {
        self.g.lock().armed = false;
    }

    /// Disarms and releases every parked read.
    fn release_all(&self) {
        let mut s = self.g.lock();
        s.armed = false;
        s.held.clear();
        self.g.cv.notify_all();
    }

    /// Whether a read of `p` is parked now.
    fn is_parked(&self, p: &Path) -> bool {
        self.g.lock().parked.iter().any(|(_, q)| q == p)
    }

    /// Waits until `n` reads are parked; returns their paths.
    fn wait_parked(&self, n: usize) -> Vec<PathBuf> {
        let mut s = self.g.lock();
        while s.parked.len() < n {
            let (g, t) = self
                .g
                .cv
                .wait_timeout(s, Duration::from_secs(20))
                .unwrap_or_else(PoisonError::into_inner);
            s = g;
            assert!(
                !t.timed_out() || s.parked.len() >= n,
                "timed out waiting for {n} parked reads: {:?}",
                s.parked
            );
        }
        s.parked.iter().map(|(_, p)| p.clone()).collect()
    }

    fn open_count(&self, p: &Path) -> u64 {
        self.g.lock().open.get(p).copied().unwrap_or(0)
    }

    fn closed_under_read(&self) -> u64 {
        self.g.lock().closed_under_read
    }
}

struct GateReadable {
    inner: Arc<dyn ReadableFile>,
    path: PathBuf,
    g: Arc<Gate>,
}

impl fmt::Debug for GateReadable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GateReadable")
            .field("path", &self.path)
            .finish()
    }
}

impl GateReadable {
    fn read<R>(&self, f: impl FnOnce() -> io::Result<R>) -> io::Result<R> {
        {
            let mut s = self.g.lock();
            *s.reading.entry(self.path.clone()).or_insert(0) += 1;
            if s.armed {
                let t = s.next_token;
                s.next_token += 1;
                s.held.insert(t);
                s.parked.push((t, self.path.clone()));
                self.g.cv.notify_all();
                while s.held.contains(&t) {
                    s = self.g.cv.wait(s).unwrap_or_else(PoisonError::into_inner);
                }
                s.parked.retain(|(u, _)| *u != t);
            }
        }
        // The descriptor is in use from here to the end of the read.
        let r = f();
        let mut s = self.g.lock();
        if let Some(n) = s.reading.get_mut(&self.path) {
            *n -= 1;
        }
        r
    }
}

impl ReadableFile for GateReadable {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.read(|| self.inner.read_exact_at(offset, buf))
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.read(|| self.inner.read_block(offset, len, spare))
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Drop for GateReadable {
    fn drop(&mut self) {
        let mut s = self.g.lock();
        let open = s.open.entry(self.path.clone()).or_insert(1);
        *open -= 1;
        let left = *open;
        if left == 0 && s.reading.get(&self.path).copied().unwrap_or(0) > 0 {
            s.closed_under_read += 1;
        }
    }
}

impl Fs for GateFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let inner = self.inner.open(path)?;
        if !is_table(path) {
            return Ok(inner);
        }
        *self.g.lock().open.entry(path.to_path_buf()).or_insert(0) += 1;
        Ok(Arc::new(GateReadable {
            inner,
            path: path.to_path_buf(),
            g: Arc::clone(&self.g),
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
}

// ---------------------------------------------------------------------------
// Store

const KEYS: u64 = 4000;

fn key(i: u64) -> Vec<u8> {
    format!("k{i:06}").into_bytes()
}

fn value(i: u64) -> Vec<u8> {
    let mut v = format!("v{i:06}/").into_bytes();
    v.resize(60, b'x');
    v
}

fn options(mode: Background) -> Options {
    let mut o = Options::default();
    o.memtable_bytes = 16 << 10;
    o.block_bytes = 512;
    o.table_bytes = 8 << 10;
    o.l0_compaction_trigger = 2;
    o.level_base_bytes = 1 << 30;
    o.block_cache_bytes = 0;
    o.background = mode;
    o.max_open_files = Some(MAX_OPEN);
    o
}

/// A store of `KEYS` keys in at least 12 tables below L0, on
/// `GateFs(CapFs(SimFs))`: loaded in `Inline` mode, then reopened in
/// `mode`.
fn store(mode: Background) -> (Db, GateFs, CapFs) {
    let cap = CapFs::new(Arc::new(SimFs::new()), u64::MAX);
    let gate = GateFs {
        inner: cap.arc(),
        g: Arc::new(Gate::default()),
    };
    let db = open(Arc::new(gate.clone()), options(Background::Inline)).expect("open");
    let mut b = WriteBatch::new();
    for i in 0..KEYS {
        b.put(&key(i), &value(i));
        if b.len() == 64 {
            db.write(&b, false).expect("write");
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, false).expect("write");
    }
    db.compact().expect("compact");
    db.close().expect("close");
    let db = open(Arc::new(gate.clone()), options(mode)).expect("reopen");
    let s = db.shape();
    assert!(
        s.tables.first().copied().unwrap_or(0) == 0 && table_count(&db) >= 12,
        "fixture: {s:?}"
    );
    (db, gate, cap)
}

fn get_ok(db: &Db, i: u64) {
    let got = db.get(&key(i)).unwrap_or_else(|e| panic!("get {i}: {e}"));
    assert_eq!(got, Some(value(i)), "get {i}");
}

/// Keys spread over the key space: one per eighth, so in distinct tables
/// when there are 12 or more of similar size.
fn spread(n: u64) -> Vec<u64> {
    (0..n).map(|j| j * KEYS / n + KEYS / (2 * n)).collect()
}

// ---------------------------------------------------------------------------
// Tests

/// One read parked on table X, then gets across every table from another
/// thread: openers evict and reopen the other files around X, X's
/// descriptor stays open throughout, and the bound holds.
#[test]
fn parked_read_survives_eviction_churn() {
    let (db, gate, cap) = store(Background::Manual);
    let db = Arc::new(db);
    cap.reset_peaks();
    let before = db.table_cache_stats().evicted;

    gate.arm();
    let a = {
        let db = Arc::clone(&db);
        thread::spawn(move || get_ok(&db, KEYS / 2))
    };
    let x = gate.wait_parked(1).remove(0);
    // X's read stays parked, inside the read; nothing else parks.
    gate.disarm();
    let churn = {
        let db = Arc::clone(&db);
        thread::spawn(move || {
            for round in 0..3u64 {
                for i in (round..KEYS).step_by(97) {
                    get_ok(&db, i);
                }
            }
        })
    };
    churn.join().expect("churn thread");
    assert!(gate.is_parked(&x), "fixture: X's read left its park");
    assert!(
        gate.open_count(&x) >= 1,
        "{}: descriptor closed while its read was parked",
        x.display()
    );
    gate.release_all();
    a.join().expect("parked reader");

    let snap = cap.snap();
    assert_eq!(
        gate.closed_under_read(),
        0,
        "a descriptor closed under a read"
    );
    assert_eq!(snap.refused, 0, "{snap:?}");
    assert!(
        snap.peak_tables <= MAX_OPEN as u64,
        "{} table descriptors open at once, max_open_files {MAX_OPEN}: {snap:?}",
        snap.peak_tables
    );
    assert!(
        db.table_cache_stats().evicted > before,
        "fixture: the churn never evicted"
    );
}

/// Eight readers of eight tables, every read parked inside the read
/// (pinned files included), against four places: at most four reads can
/// be in their files, and the rest wait to open one (no error, no fifth
/// descriptor). Once the parked reads end, every waiting opener must be
/// woken, with nothing else happening in the store, and complete.
#[test]
fn parked_reads_fill_the_bound_and_the_next_opener_waits() {
    let (db, gate, cap) = store(Background::Manual);
    let db = Arc::new(db);
    cap.reset_peaks();
    let ids = spread(2 * MAX_OPEN as u64);

    gate.arm();
    let done = Arc::new(AtomicU64::new(0));
    let mut readers = Vec::new();
    for &i in &ids {
        let (db, done) = (Arc::clone(&db), Arc::clone(&done));
        readers.push(thread::spawn(move || {
            get_ok(&db, i);
            done.fetch_add(1, Ordering::SeqCst);
        }));
    }
    let parked = gate.wait_parked(1);
    thread::sleep(Duration::from_millis(300));
    let parked = {
        let now = gate.wait_parked(parked.len());
        let mut distinct = now.clone();
        distinct.sort();
        distinct.dedup();
        assert_eq!(
            distinct.len(),
            now.len(),
            "two reads parked on one file: {now:?}"
        );
        now
    };
    assert!(
        parked.len() <= MAX_OPEN,
        "{} reads in their files at once: {parked:?}",
        parked.len()
    );
    assert_eq!(
        done.load(Ordering::SeqCst),
        0,
        "a read finished while every read parks"
    );
    let snap = cap.snap();
    assert!(snap.peak_tables <= MAX_OPEN as u64, "{snap:?}");
    assert_eq!(snap.refused, 0, "{snap:?}");
    for p in &parked {
        assert!(
            gate.open_count(p) >= 1,
            "{} closed under its read",
            p.display()
        );
    }
    // Those not parked wait for a place.
    assert!(
        parked.len() < ids.len(),
        "fixture: every reader parked, none waits"
    );

    // The parked reads end and their files go idle: the waiting openers
    // must be woken to evict them.
    gate.release_all();
    for _ in 0..2000 {
        if done.load(Ordering::SeqCst) == ids.len() as u64 {
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(
        done.load(Ordering::SeqCst),
        ids.len() as u64,
        "a waiting opener was never woken after the parked reads ended"
    );
    for r in readers {
        r.join().expect("reader");
    }
    let snap = cap.snap();
    assert_eq!(
        gate.closed_under_read(),
        0,
        "a descriptor closed under a read"
    );
    assert_eq!(snap.refused, 0, "{snap:?}");
    assert!(snap.peak_tables <= MAX_OPEN as u64, "{snap:?}");
}

/// Readers with no block cache and a writer churning flushes and
/// compactions in `Threads` mode, under `max_open_files = 4`.
#[test]
fn stress_threads_max_open_files_4() {
    let (db, gate, cap) = store(Background::Threads);
    let db = Arc::new(db);
    cap.reset_peaks();
    let stop = Arc::new(AtomicBool::new(false));
    let reads = Arc::new(AtomicU64::new(0));
    let mut threads = Vec::new();
    for t in 0..4u64 {
        let (db, stop, reads) = (Arc::clone(&db), Arc::clone(&stop), Arc::clone(&reads));
        threads.push(thread::spawn(move || {
            let mut rng = SimRng::new(0x29 + t);
            while !stop.load(Ordering::Relaxed) {
                let i = rng.below(KEYS);
                if rng.chance(1, 8) {
                    // Below `KEYS` only: the writer owns the keys above.
                    let end = (i + 40).min(KEYS);
                    let got = db
                        .scan(&key(i), Some(&key(end)), 40)
                        .unwrap_or_else(|e| panic!("scan {i}: {e}"));
                    let want: Vec<_> = (i..end).map(|j| (key(j), value(j))).collect();
                    assert_eq!(got, want, "scan {i}");
                } else {
                    get_ok(&db, i);
                }
                reads.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }
    // The writer rewrites keys above `KEYS` (readers never look there),
    // so flushes and compactions keep replacing tables.
    let writer = {
        let db = Arc::clone(&db);
        thread::spawn(move || {
            for round in 0..6u64 {
                let mut b = WriteBatch::new();
                for i in KEYS..KEYS + 1500 {
                    let mut v = value(i);
                    v[0] = b'a' + round as u8;
                    b.put(&key(i), &v);
                    if b.len() == 64 {
                        db.write(&b, false).expect("writer");
                        b = WriteBatch::new();
                    }
                }
                db.flush().expect("flush");
            }
            db.compact().expect("compact");
        })
    };
    writer.join().expect("writer");
    while reads.load(Ordering::Relaxed) < 20_000 && !threads.iter().any(|t| t.is_finished()) {
        thread::sleep(Duration::from_millis(5));
    }
    stop.store(true, Ordering::Relaxed);
    for t in threads {
        t.join().expect("reader");
    }
    let snap = cap.snap();
    assert_eq!(
        gate.closed_under_read(),
        0,
        "a descriptor closed under a read"
    );
    assert_eq!(snap.refused, 0, "{snap:?}");
    assert!(snap.peak_tables <= MAX_OPEN as u64, "{snap:?}");
    assert!(db.table_cache_stats().evicted > 0, "fixture: never evicted");
    let db = Arc::into_inner(db).expect("sole owner");
    db.close().expect("close");
}
