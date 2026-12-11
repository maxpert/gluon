//! Slice 016, acceptance 3 (`the design notes`):
//! memtable get and insert ns/op at 1M entries, before and after. Reported,
//! not a pass/fail gate, so every test here is `#[ignore]` and the gate
//! never runs them. They read the wall clock, which the gated tests never
//! do.
//!
//! Run in release only (debug numbers are meaningless; debug inserts also
//! run a duplicate check):
//!
//! ```sh
//! scripts/heavy cargo test -p gluon-storage --release --test memtable_prefix_bench -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Two key shapes, 16 bytes each, inserted in a seeded random order:
//!
//! - `distinct`: `gluon-bench`'s keys (big-endian `2 * i`, then 8 zero
//!   bytes), where the first 8 bytes always decide; the inline prefix's
//!   best case.
//! - `tied`: `b"gluon:k:"` then big-endian `2 * i`, where every compare
//!   ties on the prefix and falls back to the full key; its worst case.
//!
//! `get_hit` probes every inserted key in another random order;
//! `get_miss` probes keys between them (odd `i`). `hot_get` measures gets
//! of one key from 1, 2 and 4 threads: with a reference count per node
//! visited, the threads write the same cache lines and the per-thread cost
//! grows with the thread count (requirement 2).
//!
//! Knobs: `GLUON_MEMTABLE_BENCH_N` (default 1,000,000 entries),
//! `GLUON_MEMTABLE_BENCH_VALUE` (value bytes, default 100),
//! `GLUON_MEMTABLE_BENCH_HOT_GETS` (gets per thread, default 1,000,000).

use std::env;
use std::hint::black_box;
use std::sync::Barrier;
use std::thread;
use std::time::Instant;

use gluon_storage::fs::SimRng;
use gluon_storage::key::{Kind, MAX_SEQ};
use gluon_storage::memtable::Memtable;

const KEY_LEN: usize = 16;

fn env_u64(name: &str, default: u64) -> u64 {
    env::var(name)
        .map(|s| {
            s.trim()
                .parse()
                .unwrap_or_else(|_| panic!("{name} must be a u64"))
        })
        .unwrap_or(default)
}

fn warn_if_debug() {
    if cfg!(debug_assertions) {
        println!("memtable_bench: WARNING debug build; run with --release for real numbers");
    }
}

/// Writes key number `i` of `shape` into `out` (16 bytes).
fn write_key(shape: &str, i: u64, out: &mut [u8]) {
    match shape {
        "distinct" => {
            out[..8].copy_from_slice(&i.to_be_bytes());
            out[8..].fill(0);
        }
        "tied" => {
            out[..8].copy_from_slice(b"gluon:k:");
            out[8..].copy_from_slice(&i.to_be_bytes());
        }
        _ => unreachable!("unknown key shape {shape}"),
    }
}

/// `0..n` in a seeded random order.
fn shuffled(n: u64, seed: u64) -> Vec<u64> {
    let mut v: Vec<u64> = (0..n).collect();
    let mut rng = SimRng::new(seed);
    for i in (1..v.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        v.swap(i, j);
    }
    v
}

/// Keys `f(order[j])` for each `j`, built up front so key building and
/// allocation stay out of the timed loops.
fn keys(shape: &str, order: &[u64], f: impl Fn(u64) -> u64) -> Vec<[u8; KEY_LEN]> {
    order
        .iter()
        .map(|&i| {
            let mut k = [0u8; KEY_LEN];
            write_key(shape, f(i), &mut k);
            k
        })
        .collect()
}

fn ns_per_op(start: Instant, ops: u64) -> f64 {
    start.elapsed().as_nanos() as f64 / ops.max(1) as f64
}

#[test]
#[ignore = "microbenchmark: run explicitly in release"]
fn bench_memtable_insert_and_get() {
    warn_if_debug();
    let n = env_u64("GLUON_MEMTABLE_BENCH_N", 1_000_000);
    let value = vec![0x5A; env_u64("GLUON_MEMTABLE_BENCH_VALUE", 100) as usize];
    for shape in ["distinct", "tied"] {
        let insert_keys = keys(shape, &shuffled(n, 0x0160_0001), |i| 2 * i);
        let hit_keys = keys(shape, &shuffled(n, 0x0160_0002), |i| 2 * i);
        let miss_keys = keys(shape, &shuffled(n, 0x0160_0003), |i| 2 * i + 1);

        let m = Memtable::new();
        let t = Instant::now();
        for (seq, k) in (1..).zip(&insert_keys) {
            m.insert(k, seq, Kind::Value, &value);
        }
        let insert = ns_per_op(t, n);

        let t = Instant::now();
        let mut found = 0u64;
        for k in &hit_keys {
            found += u64::from(black_box(m.get(black_box(k), MAX_SEQ)).is_some());
        }
        let get_hit = ns_per_op(t, n);
        assert_eq!(found, n, "every hit key is found");

        let t = Instant::now();
        let mut missed = 0u64;
        for k in &miss_keys {
            missed += u64::from(black_box(m.get(black_box(k), MAX_SEQ)).is_none());
        }
        let get_miss = ns_per_op(t, n);
        assert_eq!(missed, n, "no miss key is found");

        println!(
            "memtable_bench shape={shape} n={n} value={} insert_ns={insert:.1} get_hit_ns={get_hit:.1} get_miss_ns={get_miss:.1}",
            value.len()
        );
    }
}

#[test]
#[ignore = "microbenchmark: run explicitly in release"]
fn bench_memtable_hot_key_get_scaling() {
    warn_if_debug();
    const ENTRIES: u64 = 100_000;
    let gets = env_u64("GLUON_MEMTABLE_BENCH_HOT_GETS", 1_000_000);
    let m = Memtable::new();
    let mut k = [0u8; KEY_LEN];
    for (seq, i) in (1..).zip(shuffled(ENTRIES, 0x0160_0004)) {
        write_key("distinct", 2 * i, &mut k);
        m.insert(&k, seq, Kind::Value, b"value");
    }
    let mut hot = [0u8; KEY_LEN];
    write_key("distinct", ENTRIES, &mut hot);

    for threads in [1usize, 2, 4] {
        let barrier = Barrier::new(threads);
        let per_thread: Vec<f64> = thread::scope(|s| {
            let hs: Vec<_> = (0..threads)
                .map(|_| {
                    s.spawn(|| {
                        barrier.wait();
                        let t = Instant::now();
                        for _ in 0..gets {
                            black_box(m.get(black_box(&hot), MAX_SEQ));
                        }
                        ns_per_op(t, gets)
                    })
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().expect("bench thread"))
                .collect()
        });
        let mean = per_thread.iter().sum::<f64>() / per_thread.len() as f64;
        println!(
            "memtable_bench hot_get threads={threads} entries={ENTRIES} gets_per_thread={gets} ns_per_get={mean:.1}"
        );
    }
}
