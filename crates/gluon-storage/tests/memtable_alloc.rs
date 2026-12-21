//! Slice F1, acceptance 4 and the second canary of acceptance 6
//! (`the design notes`): after N inserts,
//! opening a range iterator and taking 50 entries allocates O(50), not O(N).
//!
//! This binary installs a counting global allocator. Counts are per thread
//! and only while a measurement is running, so tests running in parallel do
//! not disturb each other. Each measurement runs once untimed first, so
//! one-time per-thread setup (for example epoch registration in a lock-free
//! map) is not charged to it.
//!
//! The budget is fixed and independent of N: 1,024 allocations and 256 KiB
//! for `Memtable::range` plus 50 steps, which leaves room for a bounded
//! refill buffer of a few hundred entries. A full copy of N = 100,000
//! entries needs at least 2N allocations. The same bound, with room for the
//! merge and the output, applies to `Db::scan` over a memtable-resident
//! store, which is how requirement 4 (scans use the range iterator) shows.
//!
//! What this cannot see: an iterator that walks from the beginning without
//! allocating per skipped entry. The canary below shows that an iterator
//! starting at the beginning and skipping to `start` through the same item
//! type breaks the bound; that holds while items are owned copies (the
//! `MemRange` seam's item type).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::SimFs;
use gluon_storage::key::{Kind, Seq};
use gluon_storage::memtable::Memtable;
use gluon_storage::{Db, Options, WriteBatch};

// ---------------------------------------------------------------------------
// Counting allocator
// ---------------------------------------------------------------------------

struct Counting;

thread_local! {
    // `const` initialisers and no destructors: reading these never
    // allocates, so the allocator can use them.
    static ON: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
}

fn record(size: usize) {
    let _ = ON.try_with(|on| {
        if on.get() {
            let _ = ALLOCS.try_with(|a| a.set(a.get() + 1));
            let _ = BYTES.try_with(|b| b.set(b.get() + size as u64));
        }
    });
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over; the counting touches only
// thread-local `Cell`s and never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System` underneath.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[derive(Debug, Clone, Copy)]
struct Counts {
    allocs: u64,
    bytes: u64,
}

/// Runs `f` with counting on for this thread; returns its result and the
/// allocations it made.
fn measure<R>(f: impl FnOnce() -> R) -> (R, Counts) {
    ALLOCS.with(|a| a.set(0));
    BYTES.with(|b| b.set(0));
    ON.with(|on| on.set(true));
    let r = f();
    ON.with(|on| on.set(false));
    let c = Counts {
        allocs: ALLOCS.with(|a| a.get()),
        bytes: BYTES.with(|b| b.get()),
    };
    (r, c)
}

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

const N: u64 = 100_000;
const TAKE: usize = 50;

/// Budget for `Memtable::range` and 50 steps.
const RANGE_ALLOCS: u64 = 1024;
const RANGE_BYTES: u64 = 256 << 10;
/// Budget for `Db::scan(start, None, 50)`: the range plus the merge, the
/// visibility filter and the 50 output pairs.
const SCAN_ALLOCS: u64 = 2048;
const SCAN_BYTES: u64 = 512 << 10;

/// 16-byte keys, ascending in `i`.
fn key(i: u64) -> Vec<u8> {
    format!("k{i:015}").into_bytes()
}

/// 16-byte values naming their key.
fn value(i: u64) -> Vec<u8> {
    format!("v{i:015}").into_bytes()
}

fn filled_memtable() -> Arc<Memtable> {
    let m = Arc::new(Memtable::new());
    for i in 0..N {
        m.insert(&key(i), i + 1, Kind::Value, &value(i));
    }
    m
}

type Item = (Vec<u8>, Seq, Kind, Vec<u8>);

fn check_entries(got: &[Item], from: u64, ctx: &str) {
    assert_eq!(got.len(), TAKE, "{ctx}: entries taken");
    for (j, e) in got.iter().enumerate() {
        let i = from + j as u64;
        assert!(
            e.0 == key(i) && e.1 == i + 1 && e.2 == Kind::Value && e.3 == value(i),
            "{ctx}: entry {j} is not key {i}"
        );
    }
}

fn within(c: Counts, allocs: u64, bytes: u64) -> bool {
    c.allocs <= allocs && c.bytes <= bytes
}

/// Starts in the first quarter, the middle and near the end; an iterator
/// that starts at the beginning walks past N/4 to N-100 entries first.
const STARTS: [u64; 3] = [N / 4, N / 2, N - 100];

// ---------------------------------------------------------------------------
// Acceptance 4
// ---------------------------------------------------------------------------

#[test]
fn range_and_take_50_allocates_independent_of_memtable_size() {
    let m = filled_memtable();
    for from in STARTS {
        let start = key(from);
        let run = || m.range(&start).take(TAKE).collect::<Vec<Item>>();
        let _warm = run();
        let (got, c) = measure(run);
        let ctx = format!("range(key {from}).take({TAKE}) over {N} entries");
        check_entries(&got, from, &ctx);
        assert!(
            within(c, RANGE_ALLOCS, RANGE_BYTES),
            "{ctx}: {} allocations, {} bytes; budget {RANGE_ALLOCS} and {RANGE_BYTES} (a copy of the map would be O({N}))",
            c.allocs,
            c.bytes
        );
    }
}

/// `Db::scan` reads the memtable through the range iterator, so a short
/// scan over a large memtable is cheap too.
#[test]
fn db_scan_of_50_allocates_independent_of_memtable_size() {
    let fs = SimFs::new();
    let opts = {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 256 << 20;
        o.wal_segment_bytes = 256 << 20;
        o.table_bytes = 8 << 20;
        o.level_base_bytes = 256 << 20;
        o.sync_writes = false;
        // Slice 028: these shares exceed the 256 MiB default budget.
        o.memory_budget = 1 << 40;
        o
    };
    let db = Db::open(Arc::new(fs), Path::new("/db"), opts).expect("open");
    let mut i = 0;
    while i < N {
        let mut b = WriteBatch::new();
        for j in i..(i + 1000).min(N) {
            b.put(&key(j), &value(j));
        }
        db.write(&b, false).expect("write");
        i += 1000;
    }
    for from in STARTS {
        let start = key(from);
        let run = || db.scan(&start, None, TAKE).expect("scan");
        let _warm = run();
        let (got, c) = measure(run);
        let ctx = format!("Db::scan(key {from}, None, {TAKE}) over a {N}-entry memtable");
        assert_eq!(got.len(), TAKE, "{ctx}: pairs");
        for (j, (k, v)) in got.iter().enumerate() {
            let i = from + j as u64;
            assert!(
                *k == key(i) && *v == value(i),
                "{ctx}: pair {j} is not key {i}"
            );
        }
        assert!(
            within(c, SCAN_ALLOCS, SCAN_BYTES),
            "{ctx}: {} allocations, {} bytes; budget {SCAN_ALLOCS} and {SCAN_BYTES} (a copy of the memtable would be O({N}))",
            c.allocs,
            c.bytes
        );
    }
}

// ---------------------------------------------------------------------------
// Acceptance 6, second canary: an iterator that starts at the beginning
// ---------------------------------------------------------------------------

/// The same measurement, over an iterator that starts at the beginning
/// (`range` from the smallest key) and skips forward to `start`: it returns
/// the right entries but must break the budget.
#[test]
fn canary_iterator_from_the_beginning_breaks_the_budget() {
    let m = filled_memtable();
    let from = N / 2;
    let start = key(from);
    let run = || {
        m.range(b"")
            .skip_while(|e| e.0 < start)
            .take(TAKE)
            .collect::<Vec<Item>>()
    };
    let _warm = run();
    let (got, c) = measure(run);
    let ctx = format!("from-the-beginning iterator to key {from}");
    check_entries(&got, from, &ctx);
    assert!(
        !within(c, RANGE_ALLOCS, RANGE_BYTES),
        "{ctx}: {} allocations, {} bytes fit the budget; the no-copy test cannot tell a seek from a walk",
        c.allocs,
        c.bytes
    );
}
