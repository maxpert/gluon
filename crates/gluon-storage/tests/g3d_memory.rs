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

mod g3d_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};

use g3d_util::knob;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng, StdFs};
use gluon_storage::table2::{PAGE_SIZE, READAHEAD_PAGES};
use gluon_storage::{Db, Options, WriteBatch};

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

struct Counting;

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
// atomics, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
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
    let mut o = Options::default();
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

fn place() -> Place {
    let kind = std::env::var("GLUON_G3D_MEM_FS").unwrap_or_else(|_| "uncached".into());
    let disk = || {
        let d = std::env::temp_dir().join(format!("g3d_memory_{}", std::process::id()));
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
    let n = knob("GLUON_G3D_MEM_KEYS", 200_000);
    let scans = knob("GLUON_G3D_MEM_SCANS", 1_500);
    let threads = knob("GLUON_G3D_MEM_THREADS", 8);
    let cache = knob("GLUON_G3D_MEM_CACHE_KIB", 2_048) * KIB;
    let at = place();
    let ctx = format!(
        "{n} keys, {threads} threads x {scans} scans of 100, cache {} KiB, fs {}",
        cache / KIB,
        std::env::var("GLUON_G3D_MEM_FS").unwrap_or_else(|_| "uncached".into())
    );

    // Load in key order, then one level of tables.
    {
        let db = Db::open(Arc::clone(&at.fs), &at.dir, opts(cache))
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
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
