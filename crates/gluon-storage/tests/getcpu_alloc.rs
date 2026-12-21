//! Slice 045, acceptance 2 (**no allocation**) and Contents 2 (recycled
//! frames): once the cache is full, or with the cache off, a cold
//! single-page `get` allocates nothing but its result.
//!
//! - **Full 64-page cache** ([`full_cache_simfs`], [`full_cache_stdfs_uncached`]):
//!   1,000 cold single-page `get`s of values allocate exactly 1,000 times
//!   (the results, one each); cold tombstone and absent misses allocate 0.
//! - **Cache off** ([`cache_off_simfs`], [`cache_off_stdfs_uncached`]): the same.
//! - **While the cache fills** ([`while_the_cache_fills_a_miss_allocates_at_most_2_per_page_admitted`]):
//!   at most 2 allocations per page admitted besides the value (a guard:
//!   044a's bound).
//! - **Live heap** ([`live_heap_after_10000_gets_grows_by_at_most_spare_pages_frames`]):
//!   after 10,000 `get`s (cache full, and cache off) the live heap has
//!   grown by at most `SPARE_PAGES` frames of `PAGE_CHARGE` bytes (a
//!   guard).
//! - **`PAGE_CHARGE` is exact** ([`a_frame_costs_exactly_page_charge`]):
//!   a cold single-page miss with no spare frame allocates exactly
//!   `PAGE_CHARGE` bytes for the page it admits (a guard: Contents 2).
//!
//! The store: one L0 table of 91,000 keys of 8 bytes, 100 B values,
//! every tenth key deleted (a tombstone in the table) and every tenth key
//! written after a snapshot (absent at that snapshot: `get_at` reads its
//! key page and finds no visible version). Every group's run is 0, so a
//! key-page miss is one 4 KiB read. "Cold" is checked per measured
//! operation: exactly one read of one page (a counting file system that
//! uses atomics only). The sweep visits keys 61 apart in key order (more
//! than a key page's entries), so each measured `get` reads a key page no
//! earlier `get` of the sweep read; the warm-up reads another part of the
//! key space, fills the cache and gives the thread its spares.
//!
//! This binary installs a global allocator that forwards to `System`. It
//! counts, on the thread that armed it, the allocations (`alloc`,
//! `alloc_zeroed`, `realloc`) and their bytes, and keeps a process-wide
//! live-bytes balance. Its tests run one at a time (`SERIAL`), so the
//! live balance sees no other test. `StdFs::uncached()` stores live under
//! `TMPDIR` (the RAM disk).

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gluon_storage::cache::{ENTRY_OVERHEAD, PAGE_CHARGE, Priority};
use gluon_storage::db::Background;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, StdFs, WritableFile};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::pipeline::SPARE_PAGES;
use gluon_storage::table2::{CachedPage, PageClass, Table2, Table2Cache};
use gluon_storage::{Db, Options, Snapshot, WriteBatch};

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
}

// ---------------------------------------------------------------------------
// The store

/// Keys in the store.
const N: usize = 91_000;
/// The measured sweep's stride, in keys: more than a key page holds.
const STRIDE: usize = 61;
/// The measured sweep stays below this key; the warm-up reads above it.
const SWEEP_END: usize = 82_000;
/// The value gets the acceptance names.
const VALUE_GETS: usize = 1_000;
/// Pages of the full cache.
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
    /// Written after the snapshot: absent at it.
    Late,
}

fn class(i: usize) -> Class {
    match i % 10 {
        3 => Class::Tombstone,
        7 => Class::Late,
        _ => Class::Value,
    }
}

/// A directory under `TMPDIR` (the RAM disk), removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let p = std::env::temp_dir().join(format!("getcpu-alloc-{}-{name}", std::process::id()));
        if p.exists() {
            std::fs::remove_dir_all(&p).unwrap();
        }
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct AllocStore {
    // Dropped in this order: the snapshot before the store.
    snap: Option<Snapshot>,
    db: Option<Db>,
    fs: CountFs,
    _dir: Option<TempDir>,
    name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backing {
    Sim,
    StdUncached,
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
    fn new(backing: Backing, cache_bytes: u64, name: &str) -> AllocStore {
        let (inner, dir, path): (Arc<dyn Fs>, Option<TempDir>, PathBuf) = match backing {
            Backing::Sim => (Arc::new(SimFs::new()), None, PathBuf::from("/db")),
            Backing::StdUncached => {
                let d = TempDir::new(name);
                let p = d.0.clone();
                (StdFs::uncached(), Some(d), p)
            }
        };
        let fs = CountFs {
            inner,
            reads: Arc::new(AtomicU64::new(0)),
            pages: Arc::new(AtomicU64::new(0)),
        };
        let name = format!("{name} ({backing:?}, cache {cache_bytes} B)");
        let db = Db::open(Arc::new(fs.clone()), &path, opts(cache_bytes))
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
        AllocStore {
            snap: Some(snap),
            db: Some(db),
            fs,
            _dir: dir,
            name,
        }
    }

    fn db(&self) -> &Db {
        self.db.as_ref().unwrap()
    }

    /// The read for key `i`: `get`, or `get_at` the snapshot for a late
    /// key.
    fn read(&self, i: usize) -> Option<Vec<u8>> {
        self.read_key(i, &key(i))
    }

    /// [`AllocStore::read`] of `k`, which is `key(i)` (made by the caller,
    /// outside a measurement).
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

    /// The reads and pages so far.
    fn io(&self) -> (u64, u64) {
        (
            self.fs.reads.load(Ordering::Relaxed),
            self.fs.pages.load(Ordering::Relaxed),
        )
    }

    /// Reads the keys above the sweep (cold), so the cache is full and the
    /// thread has spare frames.
    fn warm(&self) {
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

impl Drop for AllocStore {
    fn drop(&mut self) {
        drop(self.snap.take());
        if let Some(db) = self.db.take() {
            let _ = db.close();
        }
    }
}

/// The sweep's keys: one per stride step, of the class the step's turn
/// asks for (every eighth step a tombstone, every eighth step plus 4 a
/// late key, the others values), until `VALUE_GETS` values.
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

/// Acceptance 2: after the warm-up, each measured cold single-page read
/// allocates exactly its result: 1 for a value, 0 for a tombstone or an
/// absent key.
fn only_results(backing: Backing, cache_bytes: u64, name: &str) {
    let _g = serial();
    let s = AllocStore::new(backing, cache_bytes, name);
    s.warm();
    if cache_bytes > 0 {
        // Slice 055 (ruling 8.3): the ghost's keys are charged against the
        // shard, so a full cache holds its capacity less the ghost's
        // charge, in whole pages.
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
            "{}: test bug: the ghost ({ghost} B) leaves room for {want} of {CACHE_PAGES} pages",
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
    let mut totals = [(0u64, 0u64); 3];
    for (n, i) in sweep().into_iter().enumerate() {
        let c = class(i);
        let ctx = format!("{}: measured read {n}, key {i} ({c:?})", s.name);
        let k = key(i);
        let io0 = s.io();
        let (allocs, bytes, got) = measure(|| s.read_key(i, &k));
        let io1 = s.io();
        assert_eq!(
            (io1.0 - io0.0, io1.1 - io0.1),
            (1, 1),
            "{ctx}: test bug: not one cold read of one page"
        );
        let want = AllocStore::want(i);
        assert!(got == want, "{ctx}: a wrong answer");
        let want_allocs = u64::from(c == Class::Value);
        assert_eq!(
            allocs, want_allocs,
            "{ctx}: {allocs} allocations ({bytes} B), want {want_allocs} (the result only: \
             the page is read into a spare frame and the evicted or unkept page becomes \
             the next spare)"
        );
        let t = &mut totals[c as usize];
        t.0 += 1;
        t.1 += allocs;
        black_box(got);
    }
    assert_eq!(
        totals[Class::Value as usize],
        (VALUE_GETS as u64, VALUE_GETS as u64),
        "{}",
        s.name
    );
    assert!(
        totals[Class::Tombstone as usize].0 >= 100 && totals[Class::Late as usize].0 >= 100,
        "test bug: {totals:?}"
    );
    eprintln!("{}: (gets, allocations) by class {totals:?}", s.name);
}

fn full_cache_bytes() -> u64 {
    CACHE_PAGES * (PAGE_CHARGE + ENTRY_OVERHEAD)
}

#[test]
fn full_cache_simfs() {
    only_results(Backing::Sim, full_cache_bytes(), "full_cache_simfs");
}

#[test]
fn full_cache_stdfs_uncached() {
    only_results(
        Backing::StdUncached,
        full_cache_bytes(),
        "full_cache_stdfs_uncached",
    );
}

#[test]
fn cache_off_simfs() {
    only_results(Backing::Sim, 0, "cache_off_simfs");
}

#[test]
fn cache_off_stdfs_uncached() {
    only_results(Backing::StdUncached, 0, "cache_off_stdfs_uncached");
}

#[test]
fn while_the_cache_fills_a_miss_allocates_at_most_2_per_page_admitted() {
    let _g = serial();
    for backing in [Backing::Sim, Backing::StdUncached] {
        let s = AllocStore::new(backing, full_cache_bytes(), "filling");
        // One read first: the thread's first read sets up what it keeps.
        let _ = s.read(SWEEP_END);
        let mut cases = 0;
        for (n, i) in sweep().into_iter().enumerate() {
            if s.db().cache_entries() + 1 >= CACHE_PAGES {
                break;
            }
            let ctx = format!("{}: read {n}, key {i}", s.name);
            let k = key(i);
            let e0 = s.db().cache_entries();
            let (allocs, bytes, got) = measure(|| s.read_key(i, &k));
            assert!(got == AllocStore::want(i), "{ctx}: a wrong answer");
            let admitted = s.db().cache_entries() - e0;
            assert_eq!(admitted, 1, "{ctx}: test bug: not one page admitted");
            let result = u64::from(got.is_some());
            assert!(
                allocs - result <= 2 * admitted,
                "{ctx}: {allocs} allocations ({bytes} B) for a result and {admitted} page \
                 admitted, want at most {result} + 2 per page"
            );
            cases += 1;
        }
        assert!(cases >= 40, "test bug: {cases} cases");
    }
}

#[test]
fn live_heap_after_10000_gets_grows_by_at_most_spare_pages_frames() {
    let _g = serial();
    for cache_bytes in [full_cache_bytes(), 0] {
        let s = AllocStore::new(Backing::Sim, cache_bytes, "live heap");
        s.warm();
        // A second warm-up pass over other keys: every spare the thread
        // keeps is made before the measurement.
        for i in (SWEEP_END + 7..N).step_by(STRIDE) {
            black_box(s.read(i));
        }
        let before = LIVE.load(Ordering::Relaxed);
        let mut x: u64 = 0x0045_1234;
        for op in 0..10_000u64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let i = (x % SWEEP_END as u64) as usize;
            let got = s.read(i);
            assert!(
                got == AllocStore::want(i),
                "{}: op {op}, key {i}: a wrong answer",
                s.name
            );
            drop(got);
        }
        let grown = LIVE.load(Ordering::Relaxed) - before;
        let bound = (SPARE_PAGES as u64 * PAGE_CHARGE) as i64;
        eprintln!(
            "{}: live heap grew by {grown} B over 10,000 gets (bound {bound} B)",
            s.name
        );
        assert!(
            grown <= bound,
            "{}: the live heap grew by {grown} B over 10,000 gets, more than SPARE_PAGES \
             ({SPARE_PAGES}) frames of PAGE_CHARGE ({PAGE_CHARGE} B) = {bound} B",
            s.name
        );
    }
}

// ---------------------------------------------------------------------------
// PAGE_CHARGE

/// A [`Table2Cache`] whose storage is allocated up front, so an insert
/// allocates nothing.
struct VecCache {
    pages: Vec<(u32, PageClass, Arc<CachedPage>)>,
}

impl Table2Cache for VecCache {
    fn get(&mut self, _: u64, page: u32, class: PageClass) -> Option<Arc<CachedPage>> {
        self.pages
            .iter()
            .find(|(p, c, _)| *p == page && *c == class)
            .map(|(_, _, v)| Arc::clone(v))
    }

    fn insert(&mut self, _: u64, page: u32, class: PageClass, value: Arc<CachedPage>) {
        assert!(
            self.pages.len() < self.pages.capacity(),
            "test bug: VecCache full"
        );
        self.pages.push((page, class, value));
    }

    fn insert_with(
        &mut self,
        id: u64,
        page: u32,
        class: PageClass,
        value: Arc<CachedPage>,
        _: Priority,
    ) {
        self.insert(id, page, class, value);
    }
}

#[test]
fn a_frame_costs_exactly_page_charge() {
    let _g = serial();
    let fx = g5_util::inline_only();
    let groups = fx.geo.groups();
    assert!(groups >= 12, "test bug");
    // Opened on the file system directly: no logging (which allocates).
    let raw: Arc<dyn Fs> = Arc::new(SimFs::new());
    raw.create_dir_all(Path::new("/t")).unwrap();
    let path = Path::new("/t/000000000000002d.gtb");
    let mut f = raw.create(path).unwrap();
    f.append(&fx.bytes).unwrap();
    f.sync().unwrap();
    raw.sync_dir(Path::new("/t")).unwrap();
    let t = Table2::open(&raw, path, (fx.bytes.len() / 4096) as u32, fx.id).unwrap();
    getcpu_util::on_fresh_thread(|| {
        let mut cache = VecCache {
            pages: Vec::with_capacity(4 * groups as usize),
        };
        let mut out = Vec::with_capacity(1 << 16);
        // The thread's first read: whatever it sets up once.
        let k0 = fx.keys_of(0)[0].clone();
        t.get_value_gap(&k0, MAX_SEQ, &mut cache, &mut out, 1)
            .unwrap();
        let mut cases = 0;
        for o in (2..groups).step_by(2) {
            let k = fx.keys_of(o)[1].clone();
            let n0 = cache.pages.len();
            let (allocs, bytes, r) =
                measure(|| t.get_value_gap(&k, MAX_SEQ, &mut cache, &mut out, 1));
            let ctx = format!("{}: group {o}, get {}", fx.name, g5_util::show(&k));
            r.unwrap_or_else(|e| panic!("{ctx}: {e}"))
                .unwrap_or_else(|| panic!("{ctx}: not found"));
            assert_eq!(
                cache.pages.len(),
                n0 + 1,
                "{ctx}: test bug: not one page admitted"
            );
            assert!(
                allocs <= 2,
                "{ctx}: {allocs} allocations for one page admitted with no spare frame"
            );
            assert_eq!(
                bytes, PAGE_CHARGE,
                "{ctx}: one page admitted with no spare frame allocated {bytes} B in \
                 {allocs} allocations; PAGE_CHARGE ({PAGE_CHARGE} B) must be exactly what one \
                 cached page holds"
            );
            cases += 1;
        }
        assert!(cases >= 5, "test bug: {cases} cases");
    });
}

#[test]
fn page_charge_stays_in_its_range() {
    // Decision 2: PAGE_CHARGE may grow by the frame handle, within the
    // existing `4096..=4096 + 128` range.
    assert!(
        (4_096..=4_096 + 128).contains(&PAGE_CHARGE),
        "PAGE_CHARGE {PAGE_CHARGE} outside 4096..=4224"
    );
}
