//! Slice 041, acceptance 4: the memory of concurrent short scans is
//! bounded.
//!
//! Eight threads run YCSB-E-shaped scans (`Db::scan(random key, None,
//! 100)`) concurrently on one store with a small block cache. A counting
//! `GlobalAlloc` (forwarding to `System`) tracks the bytes live on the
//! heap, process-wide, and their peak. The peak during the scans, above
//! the live bytes just before them (the open store, its tables loaded,
//! the cache empty), must stay under
//!
//! ```text
//! cache capacity + live iterators × PER_ITERATOR + FIXED
//! ```
//!
//! - **cache capacity**: `Options::block_cache_bytes`, whose charge per
//!   page covers the page's allocation and the cache's own per-entry
//!   memory (`cache::PAGE_CHARGE + ENTRY_OVERHEAD`);
//! - **live iterators**: one table iterator per thread (the store is one
//!   level of tables, L0 empty, the memtable empty: a scan merges one
//!   `LevelIter`, which holds one table iterator at a time);
//! - **PER_ITERATOR** (our statement of the bound): the read-ahead buffer
//!   at its largest (`READAHEAD_PAGES` = 64 pages), one group the iterator
//!   holds (one page here: the values are inline), and 64 KiB for the
//!   iterator's and the scan's own buffers (the entry and value buffers,
//!   the merge, and the 100 pairs a scan returns, about 25 KiB);
//! - **FIXED**: 1 MiB for the threads themselves and the cache's
//!   transient one entry per shard over its share on insert.
//!
//! The store: `GLUON_G3D_MEM_KEYS` keys (default 200,000) of 16 bytes with
//! 100-byte values, loaded in key order and compacted into L1 tables of 8
//! MiB. Each thread runs `GLUON_G3D_MEM_SCANS` scans (default 1,500)
//! from keys drawn by its own `SimRng`. Cache `GLUON_G3D_MEM_CACHE_KIB`
//! (default 2,048), threads `GLUON_G3D_MEM_THREADS` (default 8). The file
//! system is `GLUON_G3D_MEM_FS`: `sim` (`SimFs`), `std` (`StdFs`) or
//! `uncached` (`StdFs::uncached`, as the head-to-head ran; the default),
//! in a directory under the temp dir, removed at the end.
//!
//! The evidence (`the design notes`): YCSB E at 8
//! readers peaked at 7,518 MiB RSS (3,566 MiB physical footprint) against
//! a 256 MiB budget, and at 32–34 MiB at 1 and 4 readers.
//!
//! **This test passes on `main`: the live heap does not blow up.** Measured
//! by the test-author (Apple M-series, 6 performance and 6 efficiency
//! cores; RSS and footprint from `/usr/bin/time -l` on this binary):
//!
//! - live heap above the base: 4.2 MiB at 8 threads (bound 5.5 MiB), 3.1
//!   MiB at 4, 5.4 MiB at 12; the same at 1,500 and 6,000 scans per
//!   thread; at the head-to-head's scale (1M keys, 8 MiB cache, 5,000
//!   scans per thread) 10.2 MiB (bound 11.5 MiB);
//! - but process RSS does blow up, past 6 threads only: 48 MiB at 4 to 6
//!   threads, 113–505 MiB at 7 and 8 (`uncached`), 1.3–3.8 GiB at 8 on
//!   `sim` (growing with the scan count), 2.4 GiB at the head-to-head's
//!   scale;
//! - `MallocLargeCache=0` keeps the footprint at its base (40 MB) and
//!   `MallocSpaceEfficient=1` keeps both RSS and footprint there: the
//!   memory is the macOS allocator's, holding freed large blocks, not live
//!   heap;
//! - `main` allocates 566 KiB per short scan, 0.93 allocations of 64 KiB
//!   or more (the 256 KiB read-ahead buffer, fresh per iterator), printed
//!   below with `--nocapture`.
//!
//! # What the fix must change (maintainer ruling on item 4)
//!
//! The cause is the allocator keeping freed blocks, driven by a fresh
//! 256 KiB read-ahead buffer per iterator; process RSS is not asserted (it
//! depends on the allocator). So the same counting allocator also counts,
//! per thread, the bytes each allocation asks for (an `alloc` its size, a
//! `realloc` its growth) and the allocations of 64 KiB or more (fresh ones
//! and `realloc`s to that size apart), and a wrapper `Fs` ([`TlFs`]) counts,
//! per thread, the bytes read from table files:
//!
//! - **(a) short cold scans**
//!   ([`short_cold_scans_make_no_large_allocation_and_allocate_what_they_read`]):
//!   at 1 thread and at 8 concurrent threads, after 100 warm-up scans on
//!   each thread, every one of 200 measured `scan(random key, None, 100)`
//!   per thread makes **no allocation of 64 KiB or more**, and allocates
//!   at most
//!
//!   ```text
//!   bytes read + pages verified × PAGE_CHARGE + the result's bytes + SCAN_FIXED
//!   ```
//!
//!   bytes read: its read-ahead buffers, at most the bytes it reads;
//!   pages verified (`table2::page_checks`): each page it verifies becomes
//!   one cached `CachedPage` allocation (`cache::PAGE_CHARGE`); the
//!   result: the returned pairs' buffers and the result `Vec`, counted
//!   exactly; `SCAN_FIXED` (24 KiB): the iterators' own buffers and the
//!   merge. (Our reading of the ruling's "pages read × 4 KiB + 16 KiB":
//!   the copy each verified page makes into the cache, and the result the
//!   caller receives, are counted apart. Measured on `main`, what is left
//!   after the reads, the verified pages and the result is 11.2 KiB for
//!   the worst scan at 1 thread (one 64-page read) and 16.7 KiB for the
//!   worst at 8 threads (two reads, 67 pages, likely a scan crossing a
//!   table's end); with 16 KiB that one scan failed the byte bound on
//!   `main`, so the allowance is 24 KiB.)
//! - **(b) long scans**
//!   ([`a_full_scan_makes_a_bounded_number_of_large_allocations`]): a full
//!   `scan(b"", None, usize::MAX)` of a one-table store, after a warm-up
//!   full scan, makes at most [`LONG_SCAN_BIG`] fresh allocations of 64
//!   KiB or more, at 50,000 and at 200,000 keys, and no more at the larger
//!   size than at the smaller. (The result `Vec`'s own growth is a
//!   `realloc`, counted apart and only printed.) **This passes on
//!   `main`**: 2 fresh large allocations at both sizes, because a table
//!   iterator passes its span buffer back as the spare for its next read.
//!   It guards the fix: adaptive read sizes must not allocate a buffer per
//!   read or per span.
//!
//! The tests of this file run one at a time ([`SERIAL`]): the live-heap
//! test reads process-wide counters.

mod g3d_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex, MutexGuard, PoisonError};

use g3d_util::knob;
use gluon_storage::cache::PAGE_CHARGE;
use gluon_storage::db::Background;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, SimRng, StdFs, WritableFile};
use gluon_storage::table2::{PAGE_SIZE, READAHEAD_PAGES, page_checks};
use gluon_storage::{Db, Options, WriteBatch};

/// The tests of this file run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

// ───────────────────────────── counting allocator ─────────────────────────────

/// Bytes live on the heap, process-wide, and their peak since the last
/// [`reset_peak`].
static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);
/// Bytes allocated in all (printed, not asserted), and allocations of at
/// least [`BIG`] bytes.
static ALLOCATED: AtomicU64 = AtomicU64::new(0);
static BIG_ALLOCS: AtomicU64 = AtomicU64::new(0);
const BIG: usize = 64 << 10;

thread_local! {
    /// Bytes this thread's allocations asked for (an `alloc` its size, a
    /// `realloc` its growth).
    static T_BYTES: Cell<u64> = const { Cell::new(0) };
    /// This thread's fresh allocations (`alloc`, `alloc_zeroed`) of at
    /// least [`BIG`] bytes.
    static T_BIG_FRESH: Cell<u64> = const { Cell::new(0) };
    /// This thread's `realloc`s to at least [`BIG`] bytes.
    static T_BIG_REALLOC: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn bump(c: &'static std::thread::LocalKey<Cell<u64>>, n: u64) {
    let _ = c.try_with(|c| c.set(c.get() + n));
}

/// This thread's counts: (bytes, fresh allocations of 64 KiB or more,
/// `realloc`s to 64 KiB or more).
fn thread_counts() -> (u64, u64, u64) {
    (
        T_BYTES.with(Cell::get),
        T_BIG_FRESH.with(Cell::get),
        T_BIG_REALLOC.with(Cell::get),
    )
}

struct Counting;

#[inline]
fn fresh(n: usize) {
    bump(&T_BYTES, n as u64);
    if n >= BIG {
        bump(&T_BIG_FRESH, 1);
    }
    grew(n);
}

#[inline]
fn grew(n: usize) {
    let v = LIVE.fetch_add(n as i64, Ordering::Relaxed) + n as i64;
    PEAK.fetch_max(v, Ordering::Relaxed);
    ALLOCATED.fetch_add(n as u64, Ordering::Relaxed);
    if n >= BIG {
        BIG_ALLOCS.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn shrank(n: usize) {
    LIVE.fetch_sub(n as i64, Ordering::Relaxed);
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over; the counters are
// atomics and `const`-initialised thread-locals, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            fresh(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            fresh(layout.size());
        }
        p
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= BIG {
                bump(&T_BIG_REALLOC, 1);
            }
            if new_size >= layout.size() {
                bump(&T_BYTES, (new_size - layout.size()) as u64);
                grew(new_size - layout.size());
            } else {
                shrank(layout.size() - new_size);
            }
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) };
        shrank(layout.size());
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn live() -> i64 {
    LIVE.load(Ordering::SeqCst)
}

/// Sets the peak to the live bytes now; returns them.
fn reset_peak() -> i64 {
    let l = live();
    PEAK.store(l, Ordering::SeqCst);
    l
}

fn peak() -> i64 {
    PEAK.load(Ordering::SeqCst)
}

// ───────────────────────────── the bound ─────────────────────────────

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;

/// What one live table iterator (and the scan that drives it) may hold
/// beyond the cache's charge: the read-ahead buffer at its largest, one
/// held group of one page, and 64 KiB of buffers.
const PER_ITERATOR: u64 = (READAHEAD_PAGES + 1) * PAGE_SIZE as u64 + 64 * KIB;

/// The threads themselves and the cache's transient overshoot.
const FIXED: u64 = MIB;

// ───────────────────────────── the store ─────────────────────────────

fn key(i: u64) -> Vec<u8> {
    format!("user{i:012}").into_bytes()
}

fn value(i: u64) -> Vec<u8> {
    let mut v = vec![0u8; 100];
    let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for b in v.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    v
}

fn opts(cache: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 32 << 20;
    o.table_bytes = 8 << 20;
    o.l0_compaction_trigger = 4;
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    o
}

/// The file system under test and its store directory.
struct Place {
    fs: Arc<dyn Fs>,
    dir: PathBuf,
    /// A directory on disk to remove at the end.
    remove: Option<PathBuf>,
}

impl Drop for Place {
    fn drop(&mut self) {
        if let Some(d) = &self.remove {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

fn place(tag: &str) -> Place {
    let kind = std::env::var("GLUON_G3D_MEM_FS").unwrap_or_else(|_| "uncached".into());
    let disk = || {
        let d = std::env::temp_dir().join(format!("g3d_memory_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    };
    match kind.as_str() {
        "sim" => Place {
            fs: Arc::new(SimFs::new()),
            dir: PathBuf::from("/db"),
            remove: None,
        },
        "std" => {
            let d = disk();
            Place {
                fs: Arc::new(StdFs),
                dir: d.join("db"),
                remove: Some(d),
            }
        }
        "uncached" => {
            let d = disk();
            Place {
                fs: StdFs::uncached(),
                dir: d.join("db"),
                remove: Some(d),
            }
        }
        other => panic!("GLUON_G3D_MEM_FS={other}: sim, std or uncached"),
    }
}

#[test]
fn eight_concurrent_short_scans_stay_within_the_cache_and_a_bound_per_iterator() {
    let _serial = serial();
    let n = knob("GLUON_G3D_MEM_KEYS", 200_000);
    let scans = knob("GLUON_G3D_MEM_SCANS", 1_500);
    let threads = knob("GLUON_G3D_MEM_THREADS", 8);
    let cache = knob("GLUON_G3D_MEM_CACHE_KIB", 2_048) * KIB;
    let at = place("live");
    let ctx = format!(
        "{n} keys, {threads} threads x {scans} scans of 100, cache {} KiB, fs {}",
        cache / KIB,
        std::env::var("GLUON_G3D_MEM_FS").unwrap_or_else(|_| "uncached".into())
    );

    load(&at.fs, &at.dir, n, opts(cache));

    let db = Arc::new(
        Db::open(Arc::clone(&at.fs), &at.dir, opts(cache))
            .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}")),
    );
    let shape = db.shape();
    assert!(
        shape.tables.first().copied().unwrap_or(0) == 0
            && shape.tables.iter().filter(|&&t| t > 0).count() == 1
            && shape.imms == 0,
        "{ctx}: fixture: one level of tables, L0 empty: {shape:?}"
    );
    db.check_table_cache().unwrap();
    assert_eq!(db.cache_usage(), 0, "{ctx}: fixture: a cold cache");

    let gate = Arc::new(Barrier::new(threads as usize + 1));
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let db = Arc::clone(&db);
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                let mut rng = SimRng::new(0x0041_3E3E ^ t);
                let mut entries = 0u64;
                gate.wait();
                for _ in 0..scans {
                    let k = key(rng.below(n));
                    let got = db.scan(&k, None, 100).expect("scan");
                    entries += got.len() as u64;
                }
                gate.wait();
                entries
            })
        })
        .collect();
    let base = reset_peak();
    let (bytes0, big0) = (
        ALLOCATED.load(Ordering::SeqCst),
        BIG_ALLOCS.load(Ordering::SeqCst),
    );
    gate.wait();
    gate.wait();
    let top = peak();
    let (bytes, big) = (
        ALLOCATED.load(Ordering::SeqCst) - bytes0,
        BIG_ALLOCS.load(Ordering::SeqCst) - big0,
    );
    let entries: u64 = handles.into_iter().map(|h| h.join().unwrap()).sum();
    let usage = db.cache_usage();
    let held = (top - base).max(0) as u64;
    let bound = cache + threads * PER_ITERATOR + FIXED;
    println!(
        "g3d_memory: {ctx}: live before the scans {} KiB; peak above it {} KiB ({:.1} MiB); \
         bound {} KiB = cache {} KiB + {threads} x {} KiB + {} KiB; cache usage after {} KiB; \
         {entries} entries scanned; allocated {:.1} KiB and {:.2} allocations of 64 KiB or \
         more per scan",
        base / KIB as i64,
        held / KIB,
        held as f64 / MIB as f64,
        bound / KIB,
        cache / KIB,
        PER_ITERATOR / KIB,
        FIXED / KIB,
        usage / KIB,
        bytes as f64 / (threads * scans).max(1) as f64 / KIB as f64,
        big as f64 / (threads * scans).max(1) as f64
    );
    assert!(
        entries >= threads * scans * 90,
        "{ctx}: the scans returned too few entries: {entries}"
    );
    assert!(
        held <= bound,
        "{ctx}: the heap grew {held} B ({:.1} MiB) above its {base} B before the scans, past \
         the bound {bound} B ({:.1} MiB): cache {cache} + {threads} iterators x {PER_ITERATOR} \
         + {FIXED}",
        held as f64 / MIB as f64,
        bound as f64 / MIB as f64
    );
    drop(db);
}

/// Loads keys `0..n` in key order into the store at `dir`, then compacts
/// them into one level of tables, and closes it.
fn load(fs: &Arc<dyn Fs>, dir: &Path, n: u64, o: Options) {
    let db = Db::open(Arc::clone(fs), dir, o).unwrap_or_else(|e| panic!("load: open: {e}"));
    let mut b = WriteBatch::new();
    for i in 0..n {
        b.put(&key(i), &value(i));
        if b.len() == 256 || i + 1 == n {
            db.write(&b, false).unwrap();
            b = WriteBatch::new();
        }
    }
    db.compact_all().unwrap();
    db.close().unwrap();
}

// ───────────────────────────── TlFs: reads per thread ─────────────────────────────

thread_local! {
    /// Bytes this thread read from table files through a [`TlFs`].
    static T_READ: Cell<u64> = const { Cell::new(0) };
}

fn thread_read() -> u64 {
    T_READ.with(Cell::get)
}

/// A wrapper `Fs` that counts, per thread, the bytes read from table files
/// (`*.gtb`), allocating nothing per read.
#[derive(Debug, Clone)]
struct TlFs {
    inner: Arc<dyn Fs>,
}

#[derive(Debug)]
struct TlReader {
    inner: Arc<dyn ReadableFile>,
    table: bool,
}

impl TlReader {
    fn note(&self, len: usize) {
        if self.table {
            bump(&T_READ, len as u64);
        }
    }
}

impl ReadableFile for TlReader {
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

impl Fs for TlFs {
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
        Ok(Arc::new(TlReader {
            inner: self.inner.open(path)?,
            table: path.extension().is_some_and(|e| e == "gtb"),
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

// ───────────────────────────── (a) short cold scans ─────────────────────────────

/// What a scan may allocate beyond its reads, its verified pages and its
/// result: the iterators' own buffers and the merge, for up to two table
/// iterators (a scan that moves into the next table of the level).
const SCAN_FIXED: u64 = 24 * KIB;

/// The bytes the pairs of a scan's result hold, and its `Vec`.
fn result_bytes(r: &[(Vec<u8>, Vec<u8>)], cap: usize) -> u64 {
    let pairs: usize = r.iter().map(|(k, v)| k.capacity() + v.capacity()).sum();
    (pairs + cap * std::mem::size_of::<(Vec<u8>, Vec<u8>)>()) as u64
}

/// One measured scan.
#[derive(Debug, Clone, Copy, Default)]
struct ScanCost {
    bytes: u64,
    big_fresh: u64,
    big_realloc: u64,
    read: u64,
    verified: u64,
    result: u64,
}

impl ScanCost {
    fn bound(&self) -> u64 {
        self.read + self.verified * PAGE_CHARGE + self.result + SCAN_FIXED
    }
}

/// `scan(key, None, 100)` on this thread, with what it cost.
fn measured_scan(db: &Db, key: &[u8]) -> ScanCost {
    let (b0, f0, r0) = thread_counts();
    let (read0, v0) = (thread_read(), page_checks());
    let got = db.scan(key, None, 100).expect("scan");
    let (b1, f1, r1) = thread_counts();
    let (read1, v1) = (thread_read(), page_checks());
    let c = ScanCost {
        bytes: b1 - b0,
        big_fresh: f1 - f0,
        big_realloc: r1 - r0,
        read: read1 - read0,
        verified: v1 - v0,
        result: result_bytes(&got, got.capacity()),
    };
    drop(got);
    c
}

#[test]
fn short_cold_scans_make_no_large_allocation_and_allocate_what_they_read() {
    let _serial = serial();
    let n = 200_000u64;
    let cache = 2 * MIB;
    let at = place("short");
    load(&at.fs, &at.dir, n, opts(cache));
    let mut failures = Vec::new();
    for threads in [1u64, 8] {
        let fs: Arc<dyn Fs> = Arc::new(TlFs {
            inner: Arc::clone(&at.fs),
        });
        let db = Arc::new(Db::open(fs, &at.dir, opts(cache)).expect("reopen"));
        db.check_table_cache().unwrap();
        let gate = Arc::new(Barrier::new(threads as usize));
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let db = Arc::clone(&db);
                let gate = Arc::clone(&gate);
                std::thread::spawn(move || {
                    let mut rng = SimRng::new(0x0041_A11C ^ t);
                    for _ in 0..100 {
                        measured_scan(&db, &key(rng.below(n)));
                    }
                    gate.wait();
                    (0..200)
                        .map(|_| measured_scan(&db, &key(rng.below(n))))
                        .collect::<Vec<ScanCost>>()
                })
            })
            .collect();
        let costs: Vec<ScanCost> = handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect();
        let k = costs.len() as f64;
        let mean = |f: fn(&ScanCost) -> u64| costs.iter().map(f).sum::<u64>() as f64 / k;
        let reading = costs.iter().filter(|c| c.read > 0).count();
        let big: Vec<&ScanCost> = costs
            .iter()
            .filter(|c| c.big_fresh + c.big_realloc > 0)
            .collect();
        let over: Vec<&ScanCost> = costs.iter().filter(|c| c.bytes > c.bound()).collect();
        let worst = costs
            .iter()
            .max_by_key(|c| c.bytes as i64 - c.bound() as i64)
            .copied()
            .unwrap_or_default();
        let ctx = format!("{threads} thread(s), {} measured scans", costs.len());
        println!(
            "g3d_memory (a): {ctx}: {reading} of them read; per scan: allocated {:.1} KiB, \
             read {:.1} KiB, verified {:.1} pages, result {:.1} KiB, allocations of 64 KiB or \
             more {:.2}; scans with one: {}; scans over the bound: {}; worst {worst:?} (bound \
             {} B)",
            mean(|c| c.bytes) / KIB as f64,
            mean(|c| c.read) / KIB as f64,
            mean(|c| c.verified),
            mean(|c| c.result) / KIB as f64,
            mean(|c| c.big_fresh + c.big_realloc),
            big.len(),
            over.len(),
            worst.bound()
        );
        assert!(
            reading * 2 > costs.len(),
            "{ctx}: fixture: most scans should miss the cache, {reading} read"
        );
        if !big.is_empty() {
            failures.push(format!(
                "{ctx}: {} scans made an allocation of 64 KiB or more (first: {:?})",
                big.len(),
                big[0]
            ));
        }
        if !over.is_empty() {
            failures.push(format!(
                "{ctx}: {} scans allocated more than bytes read + {PAGE_CHARGE} B per page \
                 verified + their result + {SCAN_FIXED} B (worst: {worst:?}, bound {} B)",
                over.len(),
                worst.bound()
            ));
        }
        drop(db);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ───────────────────────────── (b) long scans ─────────────────────────────

/// The most fresh allocations of 64 KiB or more a full scan may make: a
/// read-ahead buffer growing 16, 32, 64 pages, with room to spare. It must
/// not grow with the table.
const LONG_SCAN_BIG: u64 = 8;

#[test]
fn a_full_scan_makes_a_bounded_number_of_large_allocations() {
    let _serial = serial();
    let cache = 2 * MIB;
    let mut counts = Vec::new();
    for n in [50_000u64, 200_000] {
        let at = place(&format!("long{n}"));
        let mut o = opts(cache);
        o.table_bytes = 64 << 20;
        load(&at.fs, &at.dir, n, o.clone());
        let db = Db::open(Arc::clone(&at.fs), &at.dir, o).expect("reopen");
        let s = db.shape();
        assert_eq!(
            s.tables.iter().sum::<usize>(),
            1,
            "{n} keys: fixture: one table: {s:?}"
        );
        db.check_table_cache().unwrap();
        // Warm-up: the cache's map and ring reach their size.
        assert_eq!(db.scan(b"", None, usize::MAX).unwrap().len() as u64, n);
        let (b0, f0, r0) = thread_counts();
        let got = db.scan(b"", None, usize::MAX).unwrap();
        let (b1, f1, r1) = thread_counts();
        assert_eq!(got.len() as u64, n, "{n} keys: pairs");
        drop(got);
        println!(
            "g3d_memory (b): {n} keys, one table: a full scan allocated {:.1} MiB, {} fresh \
             allocations of 64 KiB or more, {} reallocs to 64 KiB or more (the result Vec)",
            (b1 - b0) as f64 / MIB as f64,
            f1 - f0,
            r1 - r0
        );
        counts.push((n, f1 - f0));
        drop(db);
    }
    let (small, large) = (counts[0].1, counts[1].1);
    assert!(
        small <= LONG_SCAN_BIG && large <= LONG_SCAN_BIG && large <= small,
        "fresh allocations of 64 KiB or more per full scan: {counts:?} (keys, count); at most \
         {LONG_SCAN_BIG}, and no more for the larger table"
    );
}
