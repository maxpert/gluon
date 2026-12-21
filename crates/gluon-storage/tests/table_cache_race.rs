//! Slice 029, hot-path fix round and review fixes: races between the
//! table cache's evictions, opens and loads and the reads that use them.
//!
//! Block reads go through an `ArcSwap` guard on the table's file slot, not
//! an owned reference, so an eviction cannot tell a reading file from an
//! idle one by its reference count. No file is closed under a read all the
//! same: the swap that takes the file out of its slot pays the guard's
//! debt (arc-swap), so the read then owns a reference and the file closes
//! only when it ends. Putting the file back when the swap finds it in use
//! only avoids evicting a file that will be read again at once.
//!
//! - `parked_*`: deterministic. [`GateFs`] parks table reads (all of them,
//!   or data-page reads only) inside the read, with the descriptor in
//!   use, and parks `Fs::open` of one chosen table. The tests then drive
//!   other openers and loads and check that descriptors stay open under
//!   reads, the bound holds, waiting openers and loaders are woken, and
//!   tables held over the metadata share are freed when released.
//! - `stress_threads_max_open_files_4`: readers with no block cache (every
//!   get reads its file) and a writer churning flushes and compactions in
//!   `Threads` mode, under `max_open_files = 4`.
//!
//! Every test runs under a watchdog: a waiter that is never woken (or
//! pinning that took every place) fails it in 120 s instead of hanging.

mod table_cache_util;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use gluon_storage::db::Background;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::table2::PAGE_SIZE;
use gluon_storage::{Db, Options, WriteBatch};
use gluon_sys::StagingSlots;
use table_cache_util::*;

const MAX_OPEN: usize = 4;

// ---------------------------------------------------------------------------
// GateFs

#[derive(Default)]
struct GateState {
    /// Park every table read that starts while set.
    armed: bool,
    /// While armed, park data-page reads only, not the footer, filter and
    /// index reads of a table load (see [`is_load_read`]).
    blocks_only: bool,
    /// Park `Fs::open` of this path while set.
    open_gate: Option<PathBuf>,
    /// Opens parked now.
    opens_parked: u64,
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
        let mut s = self.g.lock();
        s.armed = true;
        s.blocks_only = false;
    }

    /// Data-page reads that start from now on park.
    fn arm_blocks(&self) {
        let mut s = self.g.lock();
        s.armed = true;
        s.blocks_only = true;
    }

    /// Opens of `p` from now on park until [`GateFs::release_open`].
    fn gate_open(&self, p: &Path) {
        self.g.lock().open_gate = Some(p.to_path_buf());
    }

    fn release_open(&self) {
        self.g.lock().open_gate = None;
        self.g.cv.notify_all();
    }

    /// Waits until `n` opens are parked.
    fn wait_opens_parked(&self, n: u64) {
        let mut s = self.g.lock();
        while s.opens_parked < n {
            let (g, t) = self
                .g
                .cv
                .wait_timeout(s, Duration::from_secs(20))
                .unwrap_or_else(PoisonError::into_inner);
            s = g;
            assert!(
                !t.timed_out() || s.opens_parked >= n,
                "timed out waiting for {n} parked opens"
            );
        }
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

/// Whether a read of `len` bytes at `offset` of a table file of `file_len`
/// bytes is one of a table load's reads: it reaches the footer page (the
/// last page) or the page right before it.
///
/// Slice 040: a table v2 load reads the footer page (`read_exact_at`), then
/// the filter and index pages, which end at the footer (`read_block`). A
/// point read reads a key page (`read_exact_at`) and a scan reads ahead
/// over key pages (`read_block`), all before the filter and index pages,
/// which take at least one page each. (v1 told them apart by the call:
/// only data blocks came through `read_block`.)
fn is_load_read(offset: u64, len: u64, file_len: u64) -> bool {
    offset.saturating_add(len) >= file_len.saturating_sub(PAGE_SIZE as u64)
}

impl GateReadable {
    fn read<R>(&self, data: bool, f: impl FnOnce() -> io::Result<R>) -> io::Result<R> {
        {
            let mut s = self.g.lock();
            *s.reading.entry(self.path.clone()).or_insert(0) += 1;
            if s.armed && (data || !s.blocks_only) {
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
        let data = !is_load_read(offset, buf.len() as u64, self.inner.len());
        self.read(data, || self.inner.read_exact_at(offset, buf))
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        let data = !is_load_read(offset, len as u64, self.inner.len());
        self.read(data, || self.inner.read_block(offset, len, spare))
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
        {
            let mut s = self.g.lock();
            if s.open_gate.as_deref() == Some(path) {
                s.opens_parked += 1;
                self.g.cv.notify_all();
                while s.open_gate.as_deref() == Some(path) {
                    s = self.g.cv.wait(s).unwrap_or_else(PoisonError::into_inner);
                }
                s.opens_parked -= 1;
            }
        }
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
    let mut o = Options::legacy_runs();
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
    db.flush().expect("flush");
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

/// Runs `f` on its own thread; fails if it is still running after `secs`
/// seconds (the stuck thread is left behind; the process exits with the
/// test binary).
fn watchdog(name: &str, secs: u64, f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = mpsc::channel();
    let h = thread::spawn(move || {
        f();
        let _ = tx.send(());
    });
    match rx.recv_timeout(Duration::from_secs(secs)) {
        Ok(()) => h.join().expect(name),
        Err(RecvTimeoutError::Disconnected) => {
            if let Err(p) = h.join() {
                std::panic::resume_unwind(p);
            }
        }
        Err(RecvTimeoutError::Timeout) => panic!(
            "{name}: still running after {secs} s: a waiter was never woken, or pinned \
             files took every place"
        ),
    }
}

/// Runs `f` on a thread; the flag says when it has finished.
fn finishes(f: impl FnOnce() + Send + 'static) -> (thread::JoinHandle<()>, Arc<AtomicBool>) {
    let done = Arc::new(AtomicBool::new(false));
    let d = Arc::clone(&done);
    let h = thread::spawn(move || {
        f();
        d.store(true, Ordering::SeqCst);
    });
    (h, done)
}

/// Waits up to 20 s for every flag.
fn wait_done(done: &[&AtomicBool], what: &str) {
    for _ in 0..2000 {
        if done.iter().all(|d| d.load(Ordering::SeqCst)) {
            return;
        }
        thread::sleep(Duration::from_millis(10));
    }
    panic!("{what}: not finished 20 s after release");
}

// ---------------------------------------------------------------------------
// A store whose metadata passes its share

const MIB: u64 = 1 << 20;
const METADATA_FLOOR: u64 = 16 * MIB;
const BIG_KEY_LEN: usize = 1000;
/// About 40 tables of about 1 MiB of metadata each (1000-byte keys, one
/// per 1 KiB block): two and a half times the 16 MiB share.
const BIG_KEYS: u64 = 40_000;
/// Keys this far apart are in distinct tables (about 1000 keys a table).
const BIG_STRIDE: u64 = 1500;

fn big_key(i: u64) -> Vec<u8> {
    let mut k = format!("b{i:09}").into_bytes();
    k.resize(BIG_KEY_LEN, b'.');
    k
}

fn big_value(i: u64) -> Vec<u8> {
    format!("{i:016}").into_bytes()
}

fn big_options(mode: Background, cache: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.max_imms = 1;
    o.block_bytes = 1024;
    o.table_bytes = 1 << 20;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 4;
    o.level_base_bytes = 1 << 40;
    o.block_cache_bytes = cache;
    o.background = mode;
    o.max_open_files = Some(1024);
    o.memory_budget = BUDGET;
    o
}

/// The smallest budget a store accepts.
const BUDGET: u64 = 256 * MIB;

/// The block cache that leaves the metadata share at its 16 MiB floor in
/// `BUDGET`, after the decoder pool (slice CC, C7, m5: taken from the
/// metadata share).
fn big_cache(sim: &SimFs) -> u64 {
    let probe = big_options(Background::Inline, 0);
    let pool = gluon_storage::budget::decoder_pool_bytes(&probe);
    let db = Db::open(Arc::new(sim.clone()), Path::new("/probe"), probe).expect("probe open");
    let u = db.memory_usage();
    db.close().expect("probe close");
    BUDGET - u.memtables.limit - u.background.limit - pool - METADATA_FLOOR
}

/// `BIG_KEYS` keys in about 40 tables below L0 on `GateFs(SimFs)`, with
/// the metadata share below the sum of the shell charges (slice 050):
/// loaded in `Inline` mode, then reopened in `mode`.
fn big_store(mode: Background) -> (Db, GateFs) {
    let sim = SimFs::new();
    let cache = big_cache(&sim);
    let gate = GateFs {
        inner: Arc::new(sim),
        g: Arc::new(Gate::default()),
    };
    let db = open(
        Arc::new(gate.clone()),
        big_options(Background::Inline, cache),
    )
    .expect("open");
    let mut b = WriteBatch::new();
    for i in 0..BIG_KEYS {
        b.put(&big_key(i), &big_value(i));
        if b.len() == 32 {
            db.write(&b, false).expect("write");
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, false).expect("write");
    }
    db.flush().expect("flush");
    db.compact().expect("compact");
    db.close().expect("close");
    // Slice 050: at the floor the tables past the share load as shells
    // and nothing is evicted. The share is set below the sum of the shell
    // charges (about half of it), so loads still evict and these tests keep
    // testing parked loads and scans under eviction.
    let probe = open(
        Arc::new(gate.clone()),
        big_options(Background::Inline, cache),
    )
    .expect("probe reopen");
    probe.check_table_cache().expect("probe load");
    let charges = probe.table_charges();
    let shell = charges
        .iter()
        .filter(|c| c.form == gluon_storage::table_cache::TableForm::Shell)
        .map(|c| c.charge)
        .max()
        .expect("fixture: no table is a shell at the floor");
    // About half the shells, off a shell boundary: open charges the
    // adaptive I/O controller (`CONTROL_CHARGE`, 4,096 B) to metadata after
    // the tables load, so a limit at an exact multiple of the shell charge
    // leaves `live` over the share by that charge after open.
    // Slice 058: open also charges the page cache's staging slots
    // (`StagingSlots`, `SLOTS` x `SLOT_BYTES`) to metadata while the cache
    // has a frame arena; the share holds them on top of the shells.
    let o = big_options(mode, cache);
    let staging = if o.block_cache_bytes > 0 && o.wire_frames {
        (StagingSlots::SLOTS * StagingSlots::SLOT_BYTES) as u64
    } else {
        0
    };
    let limit = staging + shell * (charges.len() as u64 / 2) + shell * 3 / 4;
    probe.close().expect("probe close");
    let mut o = o;
    o.metadata_limit = Some(limit);
    let db = open(Arc::new(gate.clone()), o).expect("reopen");
    let (s, u) = (db.shape(), db.memory_usage());
    assert_eq!(u.metadata.limit, limit, "fixture: {u:?}");
    assert!(
        s.tables.first().copied().unwrap_or(0) == 0 && table_count(&db) >= 30,
        "fixture: {s:?}"
    );
    let st = db.table_cache_stats();
    assert!(
        st.evicted + st.shell_evictions > 0 && u.metadata.live <= u.metadata.limit,
        "fixture: the tables' metadata must pass the share: {u:?}; {st:?}"
    );
    (db, gate)
}

fn big_get_ok(db: &Db, i: u64) {
    let got = db
        .get(&big_key(i))
        .unwrap_or_else(|e| panic!("get {i}: {e}"));
    assert_eq!(got, Some(big_value(i)), "get {i}");
}

/// The table file `read` goes through: the path of the first table read
/// (data-page read, if `blocks`) it parks on.
fn table_of(gate: &GateFs, blocks: bool, read: impl FnOnce() + Send + 'static) -> PathBuf {
    if blocks {
        gate.arm_blocks();
    } else {
        gate.arm();
    }
    let h = thread::spawn(read);
    let p = gate.wait_parked(1).remove(0);
    gate.release_all();
    h.join().expect("probe read");
    p
}

// ---------------------------------------------------------------------------
// Tests

/// One read parked on table X, then gets across every table from another
/// thread: openers evict and reopen the other files around X, X's
/// descriptor stays open throughout, and the bound holds.
#[test]
fn parked_read_survives_eviction_churn() {
    watchdog(
        "parked_read_survives_eviction_churn",
        120,
        parked_read_survives_eviction_churn_body,
    );
}

fn parked_read_survives_eviction_churn_body() {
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
    watchdog(
        "parked_reads_fill_the_bound_and_the_next_opener_waits",
        120,
        parked_reads_fill_the_bound_and_the_next_opener_waits_body,
    );
}

fn parked_reads_fill_the_bound_and_the_next_opener_waits_body() {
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
    watchdog(
        "stress_threads_max_open_files_4",
        120,
        stress_threads_max_open_files_4_body,
    );
}

fn stress_threads_max_open_files_4_body() {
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

/// Review fix 1: tables a read holds while a load pushes `live` over the
/// share must not stay loaded once released. Data-page reads of scans
/// park inside the read (each scan holds its table) until loading the
/// next scan's table passes the share; after the scans end, with no
/// further load, `live` must be within the share again.
#[test]
fn parked_scans_over_the_share_are_freed_when_released() {
    watchdog(
        "parked_scans_over_the_share_are_freed_when_released",
        120,
        parked_scans_over_the_share_are_freed_when_released_body,
    );
}

fn parked_scans_over_the_share_are_freed_when_released_body() {
    let (db, gate) = big_store(Background::Manual);
    let db = Arc::new(db);
    gate.arm_blocks();
    let mut scans = Vec::new();
    let mut over = None;
    // From the top: the tables loaded last at open, never pinned.
    for j in 0..BIG_KEYS / BIG_STRIDE {
        let i = BIG_KEYS - 1 - j * BIG_STRIDE;
        let db2 = Arc::clone(&db);
        scans.push(thread::spawn(move || {
            let got = db2
                .scan(&big_key(i), None, 1)
                .unwrap_or_else(|e| panic!("scan {i}: {e}"));
            assert_eq!(got, vec![(big_key(i), big_value(i))], "scan {i}");
        }));
        gate.wait_parked(scans.len());
        let u = db.memory_usage();
        if u.over {
            over = Some(u);
            break;
        }
    }
    let over = over.expect("fixture: the held tables never passed the share");
    gate.release_all();
    for s in scans {
        s.join().expect("scan");
    }
    let u = db.memory_usage();
    assert!(
        u.metadata.live <= u.metadata.limit && !u.over,
        "metadata stayed over its share after the holders let go: {} B of {} B \
         (while held: {} B); {u:?}",
        u.metadata.live,
        u.metadata.limit,
        over.metadata.live
    );
}

/// Review fix 3, the file path: two readers miss on one table's closed
/// file while the first one's `Fs::open` is parked; the second waits for
/// that open and must finish once it ends.
#[test]
fn parked_open_wakes_the_second_opener() {
    watchdog(
        "parked_open_wakes_the_second_opener",
        120,
        parked_open_wakes_the_second_opener_body,
    );
}

fn parked_open_wakes_the_second_opener_body() {
    let (db, gate, _cap) = store(Background::Manual);
    let db = Arc::new(db);
    let top = KEYS - 1;
    let x = {
        let db = Arc::clone(&db);
        table_of(&gate, true, move || get_ok(&db, top))
    };
    // Close X's file: read the bottom tables until it is evicted (4
    // places, at most 2 pinned, and those pinned at open, before X).
    for _ in 0..50 {
        if gate.open_count(&x) == 0 {
            break;
        }
        for &i in &spread(8)[..4] {
            get_ok(&db, i);
        }
    }
    assert_eq!(
        gate.open_count(&x),
        0,
        "fixture: {} still open",
        x.display()
    );

    gate.gate_open(&x);
    let (r1, d1) = {
        let db = Arc::clone(&db);
        finishes(move || get_ok(&db, top))
    };
    gate.wait_opens_parked(1);
    let (r2, d2) = {
        let db = Arc::clone(&db);
        finishes(move || get_ok(&db, top - 1))
    };
    thread::sleep(Duration::from_millis(300));
    assert!(
        !d2.load(Ordering::SeqCst),
        "the second reader did not wait for the open"
    );
    gate.release_open();
    wait_done(&[&d1, &d2], "readers of a file being opened");
    r1.join().expect("first reader");
    r2.join().expect("second reader");
}

/// Review fix 3, the load path: two readers miss on one table's metadata
/// while the first one's load is parked in `Fs::open`; the second waits
/// for that load (one load, not two) and must finish once it ends.
#[test]
fn parked_load_wakes_the_second_loader() {
    watchdog(
        "parked_load_wakes_the_second_loader",
        120,
        parked_load_wakes_the_second_loader_body,
    );
}

fn parked_load_wakes_the_second_loader_body() {
    let (db, gate) = big_store(Background::Manual);
    let db = Arc::new(db);
    let top = BIG_KEYS - 1;
    let x = {
        let db = Arc::clone(&db);
        table_of(&gate, true, move || big_get_ok(&db, top))
    };
    // Evict X's metadata: read the other tables, around the CLOCK more
    // than twice.
    for _ in 0..3 {
        for i in (0..BIG_KEYS - 2 * BIG_STRIDE).step_by(500) {
            big_get_ok(&db, i);
        }
    }
    assert_eq!(
        gate.open_count(&x),
        0,
        "fixture: {} still open",
        x.display()
    );

    let opened = db.table_cache_stats().opened;
    gate.gate_open(&x);
    let (r1, d1) = {
        let db = Arc::clone(&db);
        finishes(move || big_get_ok(&db, top))
    };
    gate.wait_opens_parked(1);
    let (r2, d2) = {
        let db = Arc::clone(&db);
        finishes(move || big_get_ok(&db, top - 1))
    };
    thread::sleep(Duration::from_millis(300));
    assert!(
        !d2.load(Ordering::SeqCst),
        "the second reader did not wait for the load"
    );
    gate.release_open();
    wait_done(&[&d1, &d2], "readers of a table being loaded");
    r1.join().expect("first reader");
    r2.join().expect("second reader");
    assert_eq!(
        db.table_cache_stats().opened,
        opened + 1,
        "fixture: X must be loaded once, by the first reader"
    );
}
