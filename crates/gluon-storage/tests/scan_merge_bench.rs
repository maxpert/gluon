//! Slice 019 (`the design notes`), acceptance 5:
//! YCSB-E-like short scans, in ns per scan and allocations per scan.
//! Reports only; not a gate.
//!
//! ```sh
//! scripts/heavy cargo test -p gluon-storage --release --test scan_merge_bench -- --ignored --nocapture
//! GLUON_SIMD=scalar scripts/heavy cargo test -p gluon-storage --release --test scan_merge_bench -- --ignored --nocapture
//! ```
//!
//! - **Store.** `Db` on `SimFs`, 1M keys (`GLUON_SCAN_BENCH_KEYS`) of
//!   YCSB's shape (`user` and the decimal of a hashed id, so neighbours
//!   often tie on their 8-byte prefix) with 100-byte values, 4 KiB blocks
//!   and a 1 GiB block cache. Loaded and compacted into L1, then 10% of
//!   the keys overwritten into each of `L0` L0 tables, and 5% into the
//!   memtable: 3, 4 and 5 sources for `L0` = 1, 2, 3.
//! - **Scans.** 100k (`GLUON_SCAN_BENCH_SCANS`) scans from a uniformly
//!   drawn stored key, of 1-100 pairs uniformly (YCSB E's default), at the
//!   newest seq; the same seeded sequence in every pass. Every block is
//!   cached first by a full scan, so this measures the merge, not reads.
//! - **Figures.** ns per scan, the median of 5 timed passes with the
//!   counter off; allocations per scan from one more counted pass; pairs
//!   per scan.
//!
//! It uses only the `Db` API, so the same file run on the slice's red
//! commit gives the "before" numbers and on its last commit the "after".

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

// ---------------------------------------------------------------------------
// Counting allocator
// ---------------------------------------------------------------------------

struct Counting;

thread_local! {
    // `const` initialisers and no destructors: reading these never
    // allocates, so the allocator can use them.
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

fn count() {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counter only touches
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

// ---------------------------------------------------------------------------
// Store and workload
// ---------------------------------------------------------------------------

const PASSES: usize = 5;
const VALUE_LEN: usize = 100;
const MAX_SCAN: u64 = 100;

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .map(|s| {
            s.trim()
                .parse()
                .unwrap_or_else(|_| panic!("{name} must be a u64"))
        })
        .unwrap_or(default)
}

/// SplitMix64 finaliser: YCSB hashes its ids before forming keys.
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn ycsb_key(id: u64) -> Vec<u8> {
    format!("user{}", mix(id)).into_bytes()
}

fn value(id: u64, version: u64) -> Vec<u8> {
    let mut v = format!("{id}:{version}:").into_bytes();
    v.resize(VALUE_LEN, b'v');
    v
}

fn opts() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 1 << 30;
        o.wal_segment_bytes = 1 << 30;
        o.block_bytes = 4096;
        o.table_bytes = 64 << 20;
        o.l0_compaction_trigger = 1000;
        o.level_base_bytes = 1 << 40;
        o.level_multiplier = 10;
        o.sync_writes = false;
        o.block_cache_bytes = 1 << 30;
        // Slice 028: these shares exceed the 256 MiB default budget.
        o.memory_budget = 1 << 40;
        o
    }
}

fn put_all(db: &Db, ids: impl Iterator<Item = u64>, version: u64) {
    let mut b = WriteBatch::new();
    let mut n = 0;
    for id in ids {
        b.put(&ycsb_key(id), &value(id, version));
        n += 1;
        if n == 1000 {
            db.write(&b, false).unwrap();
            b = WriteBatch::new();
            n = 0;
        }
    }
    if n > 0 {
        db.write(&b, false).unwrap();
    }
}

/// The store with `l0` L0 tables: sources = memtable + `l0` + L1.
fn store(keys: u64, l0: usize) -> Db {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    let db = Db::open(fs, Path::new("/db"), opts()).unwrap();
    put_all(&db, 0..keys, 0);
    db.flush().unwrap();
    db.compact().unwrap();
    let mut rng = SimRng::new(0x05CA_1019 + l0 as u64);
    for t in 0..l0 {
        let ids: Vec<u64> = (0..keys / 10).map(|_| rng.below(keys)).collect();
        put_all(&db, ids.into_iter(), 1 + t as u64);
        db.flush().unwrap();
    }
    let ids: Vec<u64> = (0..keys / 20).map(|_| rng.below(keys)).collect();
    put_all(&db, ids.into_iter(), 100);
    // Cache every block.
    db.scan(b"", None, usize::MAX).unwrap();
    db.scan(b"", None, usize::MAX).unwrap();
    db
}

/// One pass of `scans` seeded scans; returns pairs read.
fn pass(db: &Db, keys: u64, scans: u64) -> u64 {
    let mut rng = SimRng::new(0x000E_5CA4);
    let mut pairs = 0u64;
    for _ in 0..scans {
        let start = ycsb_key(rng.below(keys));
        let len = 1 + rng.below(MAX_SCAN) as usize;
        let out = db.scan(&start, None, len).unwrap();
        pairs += out.len() as u64;
        black_box(out);
    }
    pairs
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Acceptance 5: ns and allocations per YCSB-E-like scan over 3-5 sources.
#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn ycsb_e_scan_ns_and_allocations_per_scan() {
    let keys = env_u64("GLUON_SCAN_BENCH_KEYS", 1_000_000);
    let scans = env_u64("GLUON_SCAN_BENCH_SCANS", 100_000);
    println!(
        "scan_merge_bench: {keys} keys, {scans} scans of 1..={MAX_SCAN} pairs, simd {}",
        gluon_simd::kernels().level().name()
    );
    for l0 in 1..=3usize {
        let db = store(keys, l0);
        let sources = l0 + 2;
        // Untimed warm-up pass.
        pass(&db, keys, scans.min(10_000));
        let mut ns = Vec::new();
        let mut pairs = 0;
        for _ in 0..PASSES {
            let t = Instant::now();
            pairs = pass(&db, keys, scans);
            ns.push(t.elapsed().as_nanos() as f64 / scans as f64);
        }
        ALLOCS.with(|c| c.set(0));
        ARMED.with(|a| a.set(true));
        pass(&db, keys, scans);
        ARMED.with(|a| a.set(false));
        let allocs = ALLOCS.with(Cell::get) as f64 / scans as f64;
        println!(
            "  sources {sources}: {:.0} ns/scan (median of {PASSES}), {allocs:.1} allocations/scan, \
             {:.1} pairs/scan",
            median(ns),
            pairs as f64 / scans as f64
        );
    }
}
