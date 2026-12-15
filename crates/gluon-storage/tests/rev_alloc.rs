//! Slice 048b, acceptance §4.7: **allocation and memory** of `DbIter` in
//! reverse, under a counting `GlobalAlloc` that forwards to `System`
//! (copied from `iter_alloc.rs`).
//!
//! - **`prev` allocates nothing after warm-up** over hidden versions,
//!   tombstones, and visible inline and run values, from tables (a warm
//!   cache that holds them all), from the memtable, and from both.
//! - **10,000 versions of one key across sources** (an L0 table, a second
//!   L0 table and the memtable, all kept by a snapshot): a warm reverse
//!   walk allocates nothing per version (the same as over 100 versions,
//!   within [`WALK_SLACK`]): the saved entry is reused.
//! - **The charge grows by the saved buffers only:** the metadata charge
//!   an iterator holds after a full reverse walk exceeds the one a full
//!   forward walk holds by at most the saved key ([`KEY_BUF`]) and the
//!   saved value (twice the largest value passed, for a growing buffer's
//!   capacity).
//! - **Peak heap:** eight threads, each holding an iterator through
//!   `seek_for_prev` plus 100 `prev` walks over a store with a small cache.
//!   The peak live heap above the baseline stays within the cache's bytes
//!   plus 8 × (048a's per-iterator bound plus the saved key and value);
//!   the test prints the bound.
//!
//! Counts are per thread and only while armed; live bytes are global, so
//! every test here takes [`SERIAL`].
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rev_alloc`.

mod bg_util;
mod iter_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Barrier, Mutex, MutexGuard};

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, DbIter, IterOptions, Options};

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
// Stated constants (048a's, plus the saved entry)

/// Allocations a whole warm walk may make, whatever it passes over.
const WALK_SLACK: u64 = 8;
/// The largest value the memory tests store.
const V_MAX: u64 = 4096;
/// P3: one source's read-ahead buffer, at most.
const READ_AHEAD: u64 = 256 << 10;
/// P3: the key buffer (and R5: the saved key's starting size).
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

/// A full reverse walk from `seek_to_last`: the keys, last first.
fn walk_back(it: &mut DbIter<'_>) -> Vec<Vec<u8>> {
    it.seek_to_last().unwrap();
    let mut out = Vec::new();
    while it.valid() {
        out.push(it.key().unwrap().to_vec());
        it.prev().unwrap();
    }
    out
}

// ---------------------------------------------------------------------------
// prev allocates nothing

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
fn prev_allocates_nothing_after_warm_up() {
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
            assert_eq!(walk_back(&mut it).len(), 600, "{source}: test bug: keys");
        }
        it.seek_to_last().unwrap();
        let (n, steps) = allocations(|| {
            let mut steps = 0u64;
            while it.valid() {
                it.prev().unwrap();
                steps += 1;
            }
            steps
        });
        assert!(steps >= 600, "{source}: test bug: {steps} steps");
        assert_eq!(
            n, 0,
            "{source}: {n} allocations over {steps} warm `prev` calls (hidden versions, \
             tombstones, inline and run values)"
        );
        drop(it);
        drop(snap);
        db.close().unwrap();
    }
}

// ---------------------------------------------------------------------------
// Many versions across sources

/// `versions` versions of `hot` (kept by a snapshot) split over two L0
/// tables and the memtable, between 50 keys on each side: the allocations
/// of a warm full reverse walk.
fn versions_walk_back(versions: u32) -> u64 {
    let sim = SimFs::new();
    let db = open_on(Arc::new(sim.clone()), &opts(64 << 20), "versions");
    for i in 0..50 {
        db.put(format!("a{i:03}").as_bytes(), b"before").unwrap();
    }
    let snap = db.snapshot();
    let third = versions / 3;
    for v in 0..versions {
        db.put(b"hot", &value(&format!("{v}"), 24)).unwrap();
        if v + 1 == third || v + 1 == 2 * third {
            db.flush().unwrap();
        }
    }
    for i in 0..50 {
        db.put(format!("z{i:03}").as_bytes(), b"after").unwrap();
    }
    let s = db.shape();
    assert!(
        s.tables.first().copied().unwrap_or(0) >= 2,
        "test bug: {versions} versions: L0 tables {:?}",
        s.tables
    );
    let mut it = db.iter(IterOptions::default()).unwrap();
    for _ in 0..2 {
        let keys = walk_back(&mut it);
        assert_eq!(keys.len(), 101, "{versions} versions");
    }
    let (n, len) = allocations(|| {
        it.seek_to_last().unwrap();
        let mut len = 0;
        while it.valid() {
            len += 1;
            it.prev().unwrap();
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
fn a_reverse_walk_over_10000_versions_across_sources_allocates_nothing_per_version() {
    let _s = serial();
    let few = versions_walk_back(100);
    let many = versions_walk_back(10_000);
    eprintln!("warm reverse walk allocations: 100 versions {few}, 10,000 versions {many}");
    assert!(
        few <= WALK_SLACK,
        "a warm reverse walk over 100 versions allocates {few}"
    );
    assert!(
        many <= few + WALK_SLACK,
        "a warm reverse walk over 10,000 versions allocates {many}, against {few} over 100"
    );
}

// ---------------------------------------------------------------------------
// The charge

/// The metadata charge an iterator holds after `walk`: the metadata
/// share's live bytes while it is held, less after it is dropped.
fn charge_after(db: &Db, walk: impl FnOnce(&mut DbIter<'_>)) -> i64 {
    let mut it = db.iter(IterOptions::default()).unwrap();
    walk(&mut it);
    let held = db.memory_usage().metadata.live as i64;
    drop(it);
    let after = db.memory_usage().metadata.live as i64;
    held - after
}

/// R5: the saved key and value buffers are charged as 048a's P3, and are
/// all a reverse walk adds: the charge after a full reverse walk exceeds a
/// full forward walk's by at most [`KEY_BUF`] plus twice the largest value
/// passed ([`V_MAX`]), over tables, the memtable and both.
#[test]
fn the_charge_grows_by_the_saved_buffers_only() {
    let _s = serial();
    for source in ["tables", "memtable", "both"] {
        let sim = SimFs::new();
        let db = open_on(Arc::new(sim.clone()), &opts(8 << 20), "charge");
        let fill = |tag: &str| {
            for i in 0..2_000u32 {
                let len = if i % 100 == 7 { V_MAX } else { 100 } as usize;
                db.put(
                    format!("c/{i:06}").as_bytes(),
                    &value(&format!("{tag}{i}"), len),
                )
                .unwrap();
            }
        };
        fill("a");
        if source != "memtable" {
            db.flush().unwrap();
        }
        if source == "both" {
            fill("b");
        }
        // Warm the tables' metadata and the cache, so the walks below
        // change only their own charge.
        for _ in 0..2 {
            let mut it = db.iter(IterOptions::default()).unwrap();
            assert_eq!(walk_all(&mut it).unwrap().len(), 2_000);
        }
        let fwd = charge_after(&db, |it| {
            assert_eq!(walk_all(it).unwrap().len(), 2_000);
        });
        let rev = charge_after(&db, |it| {
            assert_eq!(walk_back(it).len(), 2_000);
        });
        let slack = (KEY_BUF + 2 * V_MAX) as i64;
        eprintln!("{source}: charge after a forward walk {fwd} B, after a reverse walk {rev} B");
        assert!(
            fwd > 0,
            "{source}: test bug: a forward iterator charges {fwd} B"
        );
        assert!(
            rev <= fwd + slack,
            "{source}: a reverse walk's iterator charges {rev} B, above the forward walk's \
             {fwd} B plus the saved key and value ({slack} B)"
        );
        assert!(
            rev > 0,
            "{source}: a reverse walk's iterator charges {rev} B: its buffers are not charged"
        );
        db.close().unwrap();
    }
}

// ---------------------------------------------------------------------------
// Memory

#[test]
fn eight_reverse_iterators_stay_within_the_cache_plus_their_bound() {
    let _s = serial();
    let cache = 1u64 << 20;
    let sim = SimFs::new();
    let mut o = opts(cache);
    o.l0_compaction_trigger = 4;
    o.memtable_bytes = 1 << 20;
    let db = Arc::new(open_on(Arc::new(sim.clone()), &o, "memory"));
    let mut rng = SimRng::new(0x048B_A110);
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
    let base_bound = tables * READ_AHEAD + KEY_BUF + 2 * V_MAX + mems * READ_AHEAD + ITER_FIXED;
    let bound = base_bound + KEY_BUF + 2 * V_MAX;
    eprintln!(
        "per-iterator bound: {bound} B (048a's {base_bound} B: {tables} table sources x \
         {READ_AHEAD} + key {KEY_BUF} + value 2 x {V_MAX} + {mems} memtable sources x \
         {READ_AHEAD} + fixed {ITER_FIXED}; plus the saved key {KEY_BUF} and value 2 x \
         {V_MAX}); cache {cache} B"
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
                let mut rng = SimRng::new(t ^ 0x048B);
                // Wait at the barrier even if creation fails, so the main
                // thread never hangs on it.
                let it = db.iter(IterOptions::default());
                start.wait();
                let mut it = it.unwrap();
                for _ in 0..50 {
                    let k = &keys[rng.below(keys.len() as u64) as usize];
                    it.seek_for_prev(k).unwrap();
                    for _ in 0..100 {
                        if !it.valid() {
                            break;
                        }
                        it.prev().unwrap();
                    }
                }
            })
        })
        .collect();
    start.wait();
    let mut panics = Vec::new();
    for h in handles {
        if let Err(p) = h.join() {
            panics.push(bg_util::panic_text(&*p));
        }
    }
    assert!(panics.is_empty(), "reader threads panicked: {panics:?}");
    let peak = PEAK.load(Ordering::SeqCst) - base;
    let limit = cache + 8 * bound;
    eprintln!("peak live heap above the baseline: {peak} B; limit {limit} B");
    assert!(
        peak <= limit as i64,
        "eight reverse iterators raised the live heap by {peak} B, above the cache \
         ({cache} B) plus 8 x {bound} B"
    );
}
