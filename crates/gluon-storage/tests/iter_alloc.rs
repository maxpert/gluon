//! **Allocation and memory** of `DbIter`, under a counting `GlobalAlloc` that
//! forwards to `System`.
//!
//! - **`next` allocates nothing after warm-up** over hidden versions,
//!   tombstones, and visible short and long values, from tables (a warm
//!   cache that holds them all) and from the memtable.
//! - **Creation** allocates at most [`CREATE_FIXED`] plus one per source
//!   (the memtable, each sealed memtable, each L0 table, each non-empty
//!   level), measured at 1, 4 and 8 L0 tables.
//! - **Open, one seek, drop** over tables in a warm cache: at most
//!   [`OPEN_FIXED`] allocations plus [`OPEN_PER_TABLE`] per table read, holding
//!   at most [`OPEN_BYTES`] per table, all freed by the drop.
//! - **10,000 versions of one key**: a walk over them allocates nothing per
//!   version (the same as over 100 versions, within [`WALK_SLACK`]).
//! - **Memory**: eight threads, each holding an iterator through
//!   seek-plus-100 walks over a store with a small cache. The peak live heap
//!   above the baseline stays within the cache's bytes plus 8 × the
//!   per-iterator bound (its buffers at [`V_MAX`]); the test prints the
//!   bound.
//!
//! Counts are per thread and only while armed; live bytes are global, so
//! every test here takes [`SERIAL`] and the memory test runs alone.
//!
//! Run: `cargo test -p gluon-storage --release --test iter_alloc`.

mod bg_util;
mod iter_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Barrier, Mutex, MutexGuard};

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, IterOptions, Options};

use iter_util::*;

// ---------------------------------------------------------------------------
// Counting allocator

struct Counting;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);

fn count() {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
    }
}

fn grow(n: usize) {
    let now = LIVE.fetch_add(n as i64, Ordering::Relaxed) + n as i64;
    PEAK.fetch_max(now, Ordering::Relaxed);
}

fn shrink(n: usize) {
    LIVE.fetch_sub(n as i64, Ordering::Relaxed);
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters touch only
// atomics and thread-locals with `const` initialisers, which never
// allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        grow(layout.size());
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        grow(layout.size());
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        grow(new_size);
        shrink(layout.size());
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        shrink(layout.size());
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocations `f` makes on this thread.
fn allocations<R>(f: impl FnOnce() -> R) -> (u64, R) {
    ALLOCS.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    (ALLOCS.with(Cell::get), r)
}

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// Stated constants

/// Allocations `Db::iter` may make besides one per source.
const CREATE_FIXED: u64 = 16;
/// Allocations opening an iterator and one seek may make besides those of each
/// table read: the sources, the merge and its selection state.
const OPEN_FIXED: u64 = 6;
/// Per table read: two key buffers, the value, the frame's page list and the
/// layout's state.
const OPEN_PER_TABLE: u64 = 5;
/// Bytes held per table read after the seek (short keys, 100 B values): no
/// buffer is made for a case the seek did not meet.
const OPEN_BYTES: i64 = 2 << 10;
/// Allocations a whole warm walk may make, whatever it passes over.
const WALK_SLACK: u64 = 8;
/// The largest value the memory test stores.
const V_MAX: u64 = 4096;
/// One source's read-ahead buffer, at most.
const READ_AHEAD: u64 = 256 << 10;
/// The key buffer.
const KEY_BUF: u64 = 1 << 10;
/// Per-iterator fixed state (the merge, the source handles, the bounds),
/// a stated allowance.
const ITER_FIXED: u64 = 64 << 10;

fn opts(cache: u64) -> Options {
    let mut o = pin_opts(Background::Inline);
    o.block_cache_bytes = cache;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o
}

// ---------------------------------------------------------------------------
// next allocates nothing

/// Keys `r/<region>/<i>`: `hidden` (5 versions each, the older ones kept by
/// a snapshot), `dead` (deleted), `inline` (100 B), `run` (1,500 B).
fn regions(db: &Db) {
    for v in 0..5 {
        for i in 0..200 {
            db.put(
                format!("r/hidden/{i:04}").as_bytes(),
                &value(&format!("h{v}"), 40),
            )
            .unwrap();
        }
    }
    for i in 0..200 {
        db.put(format!("r/dead/{i:04}").as_bytes(), b"x").unwrap();
        db.delete(format!("r/dead/{i:04}").as_bytes()).unwrap();
        db.put(format!("r/inline/{i:04}").as_bytes(), &value("inline", 100))
            .unwrap();
        db.put(format!("r/run/{i:04}").as_bytes(), &value("run", 1500))
            .unwrap();
    }
}

#[test]
fn next_allocates_nothing_after_warm_up() {
    let _s = serial();
    for source in ["tables", "memtable", "both"] {
        let sim = SimFs::new();
        let db = open_on(Arc::new(sim.clone()), &opts(64 << 20), "alloc");
        let snap = db.snapshot();
        regions(&db);
        if source != "memtable" {
            db.flush().unwrap();
        }
        if source == "both" {
            regions(&db);
        }
        let mut it = db.iter(IterOptions::default()).unwrap();
        for _ in 0..2 {
            walk_all(&mut it).unwrap();
        }
        it.seek_to_first().unwrap();
        let (n, steps) = allocations(|| {
            let mut steps = 0u64;
            while it.valid() {
                it.next().unwrap();
                steps += 1;
            }
            steps
        });
        assert!(steps >= 600, "{source}: test bug: {steps} steps");
        assert_eq!(
            n, 0,
            "{source}: {n} allocations over {steps} warm `next` calls (hidden versions, \
             tombstones, short and long values)"
        );
        drop(it);
        drop(snap);
        db.close().unwrap();
    }
}

// ---------------------------------------------------------------------------
// Creation

#[test]
fn creation_allocates_a_constant_plus_one_per_source() {
    let _s = serial();
    let mut seen = Vec::new();
    for l0 in [1usize, 4, 8] {
        let sim = SimFs::new();
        let db = open_on(Arc::new(sim.clone()), &opts(8 << 20), "creation");
        for t in 0..l0 {
            for i in 0..100 {
                db.put(format!("t{t}/{i:04}").as_bytes(), &value("v", 50))
                    .unwrap();
            }
            db.flush().unwrap();
        }
        db.put(b"mem", b"x").unwrap();
        let s = db.shape();
        let sources = 1
            + s.imms as u64
            + s.tables.iter().skip(1).filter(|&&n| n > 0).count() as u64
            + s.tables.first().copied().unwrap_or(0) as u64;
        // Warm-up (one-time per-thread setup).
        drop(db.iter(IterOptions::default()).unwrap());
        let (n, it) = allocations(|| db.iter(IterOptions::default()).unwrap());
        drop(it);
        eprintln!("{l0} L0 tables, {sources} sources: Db::iter allocates {n}");
        assert!(
            n <= CREATE_FIXED + sources,
            "{l0} L0 tables: Db::iter allocates {n}, above {CREATE_FIXED} + {sources} sources"
        );
        seen.push((sources, n));
        db.close().unwrap();
    }
    let (s0, n0) = seen[0];
    let (s2, n2) = seen[2];
    assert!(
        n2.saturating_sub(n0) <= s2 - s0,
        "creation grows by more than one allocation per source: {seen:?}"
    );
}

#[test]
fn open_seek_and_drop_allocate_little_per_table() {
    let _s = serial();
    for (layout, mut o) in [("default", Options::default()), ("runs", Options::plain())] {
        o.block_cache_bytes = 16 << 20;
        o.background = Background::Inline;
        o.l0_compaction_trigger = 64;
        o.l0_stop_trigger = 64;
        // A merge of that many tables has a large reserve.
        o.memory_budget = 272 << 20;
        let db = open_on(Arc::new(SimFs::new()), &o, "open");
        let key = |i: u32| format!("key{i:013}");
        for i in 0..20_000 {
            db.put(key(i).as_bytes(), &value("v", 100)).unwrap();
        }
        db.flush().unwrap();
        db.compact_all().unwrap();
        for t in 0..3 {
            for i in 0..500 {
                db.put(key(i * 40 + t).as_bytes(), &value("n", 100))
                    .unwrap();
            }
            db.flush().unwrap();
        }
        let tables = 4;
        let shape = db.shape().tables;
        assert_eq!(shape[0], 3, "{layout}: test bug: {shape:?}");
        assert_eq!(shape[1..].iter().filter(|&&n| n > 0).count(), 1);
        // Warm: the cache, and what the first iterators set up once.
        walk_all(&mut db.iter(IterOptions::default()).unwrap()).unwrap();
        for i in (0..20_000).step_by(997) {
            let k = key(i);
            let base = LIVE.load(Ordering::SeqCst);
            let (n, it) = allocations(|| {
                let mut it = db.iter(IterOptions::default()).unwrap();
                it.seek(k.as_bytes()).unwrap();
                it
            });
            assert_eq!(it.key(), Some(k.as_bytes()));
            let held = LIVE.load(Ordering::SeqCst) - base;
            drop(it);
            let left = LIVE.load(Ordering::SeqCst) - base;
            assert!(
                n <= OPEN_FIXED + OPEN_PER_TABLE * tables && held <= OPEN_BYTES * tables as i64,
                "{layout}: open and seek to {k} over {tables} tables: {n} allocations, {held} B"
            );
            assert_eq!(left, 0, "{layout}: bytes left after the drop");
        }
        db.close().unwrap();
    }
}

// ---------------------------------------------------------------------------
// Many versions

fn versions_walk(versions: u32) -> u64 {
    let sim = SimFs::new();
    let db = open_on(Arc::new(sim.clone()), &opts(64 << 20), "versions");
    for i in 0..50 {
        db.put(format!("a{i:03}").as_bytes(), b"before").unwrap();
    }
    let snap = db.snapshot();
    for v in 0..versions {
        db.put(b"hot", &value(&format!("{v}"), 24)).unwrap();
    }
    for i in 0..50 {
        db.put(format!("z{i:03}").as_bytes(), b"after").unwrap();
    }
    db.flush().unwrap();
    let mut it = db.iter(IterOptions::default()).unwrap();
    for _ in 0..2 {
        assert_eq!(walk_all(&mut it).unwrap().len(), 101, "{versions} versions");
    }
    let (n, len) = allocations(|| {
        it.seek_to_first().unwrap();
        let mut len = 0;
        while it.valid() {
            len += 1;
            it.next().unwrap();
        }
        len
    });
    assert_eq!(len, 101);
    drop(it);
    drop(snap);
    db.close().unwrap();
    n
}

#[test]
fn a_walk_over_10000_versions_allocates_nothing_per_version() {
    let _s = serial();
    let few = versions_walk(100);
    let many = versions_walk(10_000);
    eprintln!("warm walk allocations: 100 versions {few}, 10,000 versions {many}");
    assert!(
        few <= WALK_SLACK,
        "a warm walk over 100 versions allocates {few}"
    );
    assert!(
        many <= few + WALK_SLACK,
        "a warm walk over 10,000 versions allocates {many}, against {few} over 100"
    );
}

// ---------------------------------------------------------------------------
// Memory

#[test]
fn eight_iterators_stay_within_the_cache_plus_their_bound() {
    let _s = serial();
    let cache = 1u64 << 20;
    let sim = SimFs::new();
    let mut o = opts(cache);
    o.l0_compaction_trigger = 4;
    o.memtable_bytes = 1 << 20;
    let db = Arc::new(open_on(Arc::new(sim.clone()), &o, "memory"));
    let mut rng = SimRng::new(0x048A_A110);
    let mut keys = Vec::new();
    for i in 0..20_000u32 {
        let k = format!("key{i:08}").into_bytes();
        let len = if i % 50 == 0 { V_MAX } else { 100 } as usize;
        db.put(&k, &value(&format!("{i}"), len)).unwrap();
        keys.push(k);
    }
    db.flush().unwrap();
    for i in 0..2_000u32 {
        let k = format!("key{:08}", rng.below(20_000)).into_bytes();
        db.put(&k, &value(&format!("m{i}"), 100)).unwrap();
    }
    db.check_table_cache().unwrap();
    let s = db.shape();
    let tables = s.tables.first().copied().unwrap_or(0) as u64
        + s.tables.iter().skip(1).filter(|&&n| n > 0).count() as u64;
    let mems = 1 + s.imms as u64;
    let bound = tables * READ_AHEAD + KEY_BUF + 2 * V_MAX + mems * READ_AHEAD + ITER_FIXED;
    eprintln!(
        "per-iterator bound: {bound} B ({tables} table sources x {READ_AHEAD} + key {KEY_BUF} \
         + value 2 x {V_MAX} + {mems} memtable sources x {READ_AHEAD} + fixed {ITER_FIXED}); \
         cache {cache} B"
    );
    // Warm the cache to its capacity, so the baseline holds it.
    for _ in 0..2 {
        drop(db.scan(b"", None, usize::MAX).unwrap());
    }
    let keys = Arc::new(keys);
    let start = Arc::new(Barrier::new(9));
    let base = LIVE.load(Ordering::SeqCst);
    PEAK.store(base, Ordering::SeqCst);
    let handles: Vec<_> = (0..8u64)
        .map(|t| {
            let (db, keys, start) = (Arc::clone(&db), Arc::clone(&keys), Arc::clone(&start));
            std::thread::spawn(move || {
                let mut rng = SimRng::new(t);
                // Wait at the barrier even if creation fails, so the main
                // thread never hangs on it.
                let it = db.iter(IterOptions::default());
                start.wait();
                let mut it = it.unwrap();
                for _ in 0..50 {
                    let k = &keys[rng.below(keys.len() as u64) as usize];
                    it.seek(k).unwrap();
                    for _ in 0..100 {
                        if !it.valid() {
                            break;
                        }
                        it.next().unwrap();
                    }
                }
            })
        })
        .collect();
    start.wait();
    for h in handles {
        h.join().unwrap();
    }
    let peak = PEAK.load(Ordering::SeqCst) - base;
    let limit = cache + 8 * bound;
    eprintln!("peak live heap above the baseline: {peak} B; limit {limit} B");
    assert!(
        peak <= limit as i64,
        "eight iterators raised the live heap by {peak} B, above the cache ({cache} B) plus \
         8 x {bound} B"
    );
}
