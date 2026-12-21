//! Slice 047, acceptance 3 (**allocation**): the get path's changes that
//! slice 047 kept (G's lean gate path, V's identity check) allocate
//! nothing.
//!
//! - **Engine** ([`full_cache_adaptive`], [`cache_off_adaptive`],
//!   [`full_cache_static`], [`cache_off_static`]): with a full 64-page cache
//!   and with the cache off, 1,000 cold single-page `get`s of values
//!   allocate exactly 1,000 times (the results), and cold tombstone and
//!   absent misses allocate 0. Each runs two sweeps of the same keys: the
//!   first reads each key page for the first time (the full check), the
//!   second re-reads the same bytes after the cache let them go (V's
//!   identity check). "Adaptive" is `SimFs` with a device (the gate
//!   adaptive, warmed into Steady before the sweeps, so most reads take
//!   the unsampled path); "static" is `SimFs` with none.
//! - **A full memtable** ([`full_memtable_adaptive`]): the same with keys
//!   outside the sweep in the memtable (the memtable searched, not skipped).
//! - **Gate** ([`a_gated_read_allocates_nothing`]): one read through
//!   `GatedFs` into a caller's buffer allocates 0: static, adaptive in
//!   Startup, adaptive in Steady (sampled and unsampled), adaptive with a
//!   background op in flight.
//!
//! The store is `getcpu_alloc`'s (one L0 table of 91,000 keys of 8 B,
//! 100 B values, every tenth key a tombstone and every tenth absent at a
//! snapshot; a key-page miss is one 4 KiB read). `getcpu_alloc`,
//! `get_alloc_*`, `g5_alloc` and `aio_alloc` stay as they are (green).
//!
//! The counting allocator is `getcpu_alloc`'s: it forwards to `System`,
//! counting on the armed thread; the tests run one at a time.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test getpath_alloc`.

#[path = "getpath_util/gate.rs"]
mod getpath_gate_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use gluon_storage::cache::{ENTRY_OVERHEAD, PAGE_CHARGE};
use gluon_storage::db::Background;
use gluon_storage::fs::gate::{ControlConfig, FG_SAMPLE, GatedFs, IoClass, IoMode};
use gluon_storage::fs::{BlockBuf, FileLock, Fs, IoClock, ReadableFile, SimFs, WritableFile};
use gluon_storage::{Db, Options, Snapshot, WriteBatch};

use getpath_gate_util::{HOLD_OFFSET, ScriptFs, device, read, table, wait_until};

// ---------------------------------------------------------------------------
// Counting allocator

struct Counting;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
}

/// Bytes allocated minus bytes freed, every thread.
static LIVE: AtomicI64 = AtomicI64::new(0);

fn count(size: usize) {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        let _ = BYTES.try_with(|c| c.set(c.get() + size as u64));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters touch only
// thread-locals with `const` initialisers and an atomic, which never
// allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            LIVE.fetch_add(layout.size() as i64, Ordering::Relaxed);
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            LIVE.fetch_add(layout.size() as i64, Ordering::Relaxed);
        }
        p
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            LIVE.fetch_add(new_size as i64 - layout.size() as i64, Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as i64, Ordering::Relaxed);
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The allocations `f` makes on this thread and their bytes.
fn measure<R>(f: impl FnOnce() -> R) -> (u64, u64, R) {
    ALLOCS.with(|c| c.set(0));
    BYTES.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    (ALLOCS.with(Cell::get), BYTES.with(Cell::get), r)
}

/// The tests of this binary run one at a time (the live balance is
/// process-wide).
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// A file system that counts table reads and pages, without allocating

#[derive(Debug, Clone)]
struct CountFs {
    inner: Arc<dyn Fs>,
    reads: Arc<AtomicU64>,
    pages: Arc<AtomicU64>,
}

#[derive(Debug)]
struct CountReader {
    inner: Arc<dyn ReadableFile>,
    fs: Option<CountFs>,
}

impl CountReader {
    fn note(&self, len: usize) {
        if let Some(f) = &self.fs {
            f.reads.fetch_add(1, Ordering::Relaxed);
            f.pages
                .fetch_add((len as u64).div_ceil(4096), Ordering::Relaxed);
        }
    }
}

impl ReadableFile for CountReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.note(buf.len());
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.note(len);
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for CountFs {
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
        let table = path.extension().is_some_and(|e| e == "gtb");
        Ok(Arc::new(CountReader {
            inner: self.inner.open(path)?,
            fs: table.then(|| self.clone()),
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
    // Forwarded, so a device's clock makes the gate adaptive.
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        self.inner.io_clock()
    }
}

// ---------------------------------------------------------------------------
// The store

const N: usize = 91_000;
const STRIDE: usize = 61;
const SWEEP_END: usize = 82_000;
const VALUE_GETS: usize = 1_000;
const CACHE_PAGES: u64 = 64;

fn key(i: usize) -> Vec<u8> {
    format!("k{i:07}").into_bytes()
}

fn value(i: usize) -> Vec<u8> {
    let mut v = format!("{i:07}:").into_bytes();
    v.resize(100, b'v' ^ (i as u8 & 7));
    v
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Value,
    Tombstone,
    Late,
}

fn class(i: usize) -> Class {
    match i % 10 {
        3 => Class::Tombstone,
        7 => Class::Late,
        _ => Class::Value,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Gate {
    /// `SimFs` with no device: the gate is static.
    Static,
    /// `SimFs` with a device: the gate is adaptive.
    Adaptive,
}

struct AllocStore {
    snap: Option<Snapshot>,
    db: Option<Db>,
    fs: CountFs,
    name: String,
}

fn opts(cache_bytes: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.background = Background::Inline;
    o.block_cache_bytes = cache_bytes;
    o
}

impl AllocStore {
    fn new(gate: Gate, cache_bytes: u64, memtable: bool, name: &str) -> AllocStore {
        let sim = SimFs::new();
        if gate == Gate::Adaptive {
            sim.set_device(Some(device(0, 0)));
        }
        let fs = CountFs {
            inner: Arc::new(sim),
            reads: Arc::new(AtomicU64::new(0)),
            pages: Arc::new(AtomicU64::new(0)),
        };
        let name = format!("{name} ({gate:?}, cache {cache_bytes} B, memtable {memtable})");
        let db = Db::open(
            Arc::new(fs.clone()),
            &PathBuf::from("/db"),
            opts(cache_bytes),
        )
        .unwrap_or_else(|e| panic!("{name}: open: {e}"));
        let mut b = WriteBatch::new();
        let mut late = Vec::new();
        for i in 0..N {
            match class(i) {
                Class::Value => {
                    b.put(&key(i), &value(i));
                }
                Class::Tombstone => {
                    b.delete(&key(i));
                }
                Class::Late => late.push(i),
            }
            if b.len() >= 1_024 {
                db.write(&b, false).unwrap();
                b = WriteBatch::new();
            }
        }
        db.write(&b, false).unwrap();
        let snap = db.snapshot();
        let mut b = WriteBatch::new();
        for &i in &late {
            b.put(&key(i), &value(i));
        }
        db.write(&b, false).unwrap();
        db.flush().unwrap_or_else(|e| panic!("{name}: flush: {e}"));
        let shape = db.shape();
        assert_eq!(
            shape.tables.iter().sum::<usize>(),
            1,
            "{name}: test bug: not one table: {shape:?}"
        );
        if memtable {
            // Keys after every table key, so no sweep key is answered by
            // the memtable.
            let mut b = WriteBatch::new();
            for i in 0..2_000 {
                b.put(format!("m{i:07}").as_bytes(), &value(i));
            }
            db.write(&b, false).unwrap();
            let shape = db.shape();
            assert_eq!(
                shape.tables.iter().sum::<usize>(),
                1,
                "{name}: test bug: the memtable was flushed: {shape:?}"
            );
        }
        AllocStore {
            snap: Some(snap),
            db: Some(db),
            fs,
            name,
        }
    }

    fn db(&self) -> &Db {
        self.db.as_ref().unwrap()
    }

    fn read(&self, i: usize) -> Option<Vec<u8>> {
        self.read_key(i, &key(i))
    }

    fn read_key(&self, i: usize, k: &[u8]) -> Option<Vec<u8>> {
        match class(i) {
            Class::Late => self.db().get_at(self.snap.as_ref().unwrap(), k),
            _ => self.db().get(k),
        }
        .unwrap_or_else(|e| panic!("{}: read {i}: {e}", self.name))
    }

    fn want(i: usize) -> Option<Vec<u8>> {
        match class(i) {
            Class::Value => Some(value(i)),
            Class::Tombstone | Class::Late => None,
        }
    }

    fn io(&self) -> (u64, u64) {
        (
            self.fs.reads.load(Ordering::Relaxed),
            self.fs.pages.load(Ordering::Relaxed),
        )
    }

    /// Reads the keys above the sweep, cold, `rounds` times over (the
    /// 148 key pages there cycle through the 64-page cache, so each round
    /// misses), filling the cache, giving the thread its spare frames and
    /// moving an adaptive gate out of Startup.
    fn warm(&self, rounds: usize) {
        for _ in 0..rounds {
            for i in (SWEEP_END..N).step_by(STRIDE) {
                let got = self.read(i);
                assert!(
                    got == Self::want(i),
                    "{}: warm-up {i}: a wrong answer",
                    self.name
                );
            }
        }
    }
}

impl Drop for AllocStore {
    fn drop(&mut self) {
        drop(self.snap.take());
        if let Some(db) = self.db.take() {
            let _ = db.close();
        }
    }
}

/// `getcpu_alloc`'s sweep: one key per stride step, of the class the
/// step's turn asks for, until `VALUE_GETS` values.
fn sweep() -> Vec<usize> {
    let mut out = Vec::new();
    let mut values = 0;
    let mut step = 0;
    while values < VALUE_GETS {
        let want = match step % 8 {
            0 => Class::Tombstone,
            4 => Class::Late,
            _ => Class::Value,
        };
        let base = step * STRIDE;
        let i = (base..base + 10).find(|&i| class(i) == want).unwrap();
        assert!(i < SWEEP_END, "test bug: the sweep passed {SWEEP_END}");
        if want == Class::Value {
            values += 1;
        }
        out.push(i);
        step += 1;
    }
    out
}

/// One measured sweep: each read is one cold read of one page and
/// allocates exactly its result.
fn measured_sweep(s: &AllocStore, pass: &str) {
    let mut totals = [(0u64, 0u64); 3];
    for (n, i) in sweep().into_iter().enumerate() {
        let c = class(i);
        let ctx = format!("{}: {pass}, measured read {n}, key {i} ({c:?})", s.name);
        let k = key(i);
        let io0 = s.io();
        let (allocs, bytes, got) = measure(|| s.read_key(i, &k));
        let io1 = s.io();
        assert_eq!(
            (io1.0 - io0.0, io1.1 - io0.1),
            (1, 1),
            "{ctx}: test bug: not one cold read of one page"
        );
        assert!(got == AllocStore::want(i), "{ctx}: a wrong answer");
        let want_allocs = u64::from(c == Class::Value);
        assert_eq!(
            allocs, want_allocs,
            "{ctx}: {allocs} allocations ({bytes} B), want {want_allocs} (the result only)"
        );
        let t = &mut totals[c as usize];
        t.0 += 1;
        t.1 += allocs;
        black_box(got);
    }
    assert_eq!(
        totals[Class::Value as usize],
        (VALUE_GETS as u64, VALUE_GETS as u64),
        "{}: {pass}",
        s.name
    );
    assert!(
        totals[Class::Tombstone as usize].0 >= 100 && totals[Class::Late as usize].0 >= 100,
        "test bug: {totals:?}"
    );
}

/// Acceptance 3 for one configuration: the warm-up, then two measured
/// sweeps (first reads, then re-reads of the same pages).
fn only_results(gate: Gate, cache_bytes: u64, memtable: bool, name: &str) {
    let _g = serial();
    getpath_gate_util::on_fresh_thread(|| {
        let s = AllocStore::new(gate, cache_bytes, memtable, name);
        s.warm(if gate == Gate::Adaptive { 10 } else { 1 });
        if cache_bytes > 0 {
            // Slice 055 (ruling 8.3): the ghost's keys are charged against
            // the shard, so a full cache holds its capacity less the
            // ghost's charge, in whole pages.
            let pages = s.db().page_cache().expect("a block cache");
            assert_eq!(
                pages.shards(),
                1,
                "{}: test bug: more than one shard",
                s.name
            );
            assert_eq!(
                pages.shard_capacity(),
                cache_bytes,
                "{}: test bug: shard capacity",
                s.name
            );
            let ghost = pages.s3fifo_stats(0).ghost_bytes;
            assert!(
                ghost <= cache_bytes,
                "{}: the ghost is charged {ghost} B of {cache_bytes} B",
                s.name
            );
            let want = (cache_bytes - ghost) / (PAGE_CHARGE + ENTRY_OVERHEAD);
            assert!(
                want > CACHE_PAGES / 2,
                "{}: test bug: the ghost ({ghost} B) leaves room for {want} of {CACHE_PAGES} \
                 pages",
                s.name
            );
            assert_eq!(
                s.db().cache_entries(),
                want,
                "{}: test bug: the cache is not full after the warm-up: {want} pages fit in \
                 {cache_bytes} B beside a ghost charged {ghost} B",
                s.name
            );
        }
        let st = s.db().io_stats();
        let want = match gate {
            Gate::Adaptive => IoMode::Steady,
            Gate::Static => IoMode::Static,
        };
        assert_eq!(
            st.mode, want,
            "{}: test bug: the gate's mode after the warm-up",
            s.name
        );
        measured_sweep(&s, "first reads");
        measured_sweep(&s, "re-reads of verified pages");
    });
}

fn full_cache_bytes() -> u64 {
    CACHE_PAGES * (PAGE_CHARGE + ENTRY_OVERHEAD)
}

#[test]
fn full_cache_adaptive() {
    only_results(
        Gate::Adaptive,
        full_cache_bytes(),
        false,
        "full_cache_adaptive",
    );
}

#[test]
fn cache_off_adaptive() {
    only_results(Gate::Adaptive, 0, false, "cache_off_adaptive");
}

#[test]
fn full_cache_static() {
    only_results(Gate::Static, full_cache_bytes(), false, "full_cache_static");
}

#[test]
fn cache_off_static() {
    only_results(Gate::Static, 0, false, "cache_off_static");
}

#[test]
fn full_memtable_adaptive() {
    only_results(
        Gate::Adaptive,
        full_cache_bytes(),
        true,
        "full_memtable_adaptive",
    );
}

// ---------------------------------------------------------------------------
// The gate alone

/// One measured foreground read of 4 KiB at offset 0 through `f`.
fn measured_read(f: &Arc<dyn ReadableFile>, buf: &mut [u8], ctx: &str) {
    let (allocs, bytes, ()) = measure(|| read(f, IoClass::Foreground, 0, buf));
    assert_eq!(
        allocs, 0,
        "{ctx}: a gated read allocated {allocs} times ({bytes} B)"
    );
}

#[test]
fn a_gated_read_allocates_nothing() {
    let _g = serial();
    // Static: no I/O clock.
    getpath_gate_util::on_fresh_thread(|| {
        let mut buf = vec![0u8; 4096];
        let script = ScriptFs::new();
        let g = GatedFs::new(script.inner.clone(), ControlConfig::default());
        let f = g.open(&table()).unwrap();
        read(&f, IoClass::Foreground, 0, &mut buf);
        assert_eq!(g.stats().mode, IoMode::Static, "test bug");
        for n in 0..64 {
            measured_read(&f, &mut buf, &format!("static, read {n}"));
        }
    });
    // Adaptive.
    getpath_gate_util::on_fresh_thread(|| {
        let mut buf = vec![0u8; 4096];
        let script = ScriptFs::new();
        let g = Arc::new(GatedFs::new(script.arc(), ControlConfig::default()));
        let f = g.open(&table()).unwrap();
        read(&f, IoClass::Foreground, 0, &mut buf);
        for n in 0..64 {
            assert_eq!(g.stats().mode, IoMode::Startup, "test bug");
            measured_read(&f, &mut buf, &format!("adaptive, Startup, read {n}"));
        }
        let mut n = 0;
        while g.stats().mode != IoMode::Steady {
            read(&f, IoClass::Foreground, 0, &mut buf);
            n += 1;
            assert!(n < 100_000, "test bug: no Steady");
        }
        // Several sampling periods: sampled and unsampled reads.
        for n in 0..4 * FG_SAMPLE {
            measured_read(&f, &mut buf, &format!("adaptive, Steady, read {n}"));
        }
        // A background op in flight.
        script.hold.arm();
        thread::scope(|sc| {
            let g2 = Arc::clone(&g);
            let bg = sc.spawn(move || {
                let f = g2.open(&table()).unwrap();
                let mut b = vec![0u8; 4096];
                read(&f, IoClass::Background, HOLD_OFFSET, &mut b);
            });
            wait_until("the background read inside", || {
                script.hold.inside.load(Ordering::SeqCst) == 1
            });
            for n in 0..16 {
                measured_read(
                    &f,
                    &mut buf,
                    &format!("adaptive, background in flight, read {n}"),
                );
            }
            script.hold.release();
            bg.join().unwrap();
        });
    });
}
