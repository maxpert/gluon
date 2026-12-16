//! Slice 055 §5.2 (hit-path CPU): the targeted microbenchmark of a block
//! cache hit, ns per `BlockCache::get` that hits, at 1, 4 and 8 threads
//! (`#[ignore]`; not a red test). A (`main`) against B (this slice),
//! interleaved by the caller; the gate is B/A ≤ 1.03 per thread count.
//!
//! The shape is the h2h cache: 8 MiB (`GLUON_CACHE_BENCH_MB`), sharded as
//! the engine shards it (`shard_count` of the cores and the capacity),
//! entries charged `PAGE_CHARGE` (the engine's page), filled to 98% of
//! what it holds with no eviction, keys as `page_key` makes them (two
//! tables, `page << 2`). Each thread then gets uniform random resident
//! keys (its own sequence, precomputed), so every get is a hit: the map
//! lookup, the handle's clone and the policy's touch (CLOCK's reference
//! bit on A, S3-FIFO's frequency on B). The handle is an `Arc<u64>`; the
//! engine's is an `Arc<CachedPage>`, cloned the same way (`CachedPage`
//! cannot be made outside the crate).
//!
//! Uses only the API of `main` `036ec3b`, so the same file builds A:
//!
//! ```sh
//! git worktree add $ram/a 036ec3b && cp crates/gluon-storage/tests/cache_bench.rs $ram/a/crates/gluon-storage/tests/
//! (cd $ram/a && CARGO_TARGET_DIR=$ram/target-a scripts/heavy cargo test -p gluon-storage --release --test cache_bench --no-run)
//! scripts/heavy cargo test -p gluon-storage --release --test cache_bench --no-run
//! for pass in 1 2 3; do
//!   GLUON_CACHE_BENCH_LABEL=A GLUON_CACHE_BENCH_PASS=$pass $A --ignored --nocapture --exact cache_bench_hits
//!   GLUON_CACHE_BENCH_LABEL=B GLUON_CACHE_BENCH_PASS=$pass $B --ignored --nocapture --exact cache_bench_hits
//! done | grep 'cache_bench row:'
//! ```
//!
//! Environment: `GLUON_CACHE_BENCH_THREADS` (default `1,4,8`),
//! `GLUON_CACHE_BENCH_GETS` (per thread, default 4,000,000),
//! `GLUON_CACHE_BENCH_MB` (default 8), `GLUON_CACHE_BENCH_LABEL`,
//! `GLUON_CACHE_BENCH_PASS`.

use std::env;
use std::hint::black_box;
use std::sync::{Arc, Barrier};
use std::time::Instant;

use gluon_storage::cache::{BlockCache, ENTRY_OVERHEAD, PAGE_CHARGE, shard_count};

fn var<T: std::str::FromStr>(name: &str, default: T) -> T {
    env::var(name)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default)
}

/// Key `i` of the resident set, as `page_key` makes key pages of two
/// tables.
fn key(i: u64) -> (u64, u64) {
    (5 + i % 2, (i / 2) << 2)
}

#[test]
#[ignore]
fn cache_bench_hits() {
    let label = env::var("GLUON_CACHE_BENCH_LABEL").unwrap_or_else(|_| "?".to_string());
    let pass: u32 = var("GLUON_CACHE_BENCH_PASS", 1);
    let gets: usize = var("GLUON_CACHE_BENCH_GETS", 4_000_000);
    let mb: u64 = var("GLUON_CACHE_BENCH_MB", 8);
    let threads: Vec<usize> = env::var("GLUON_CACHE_BENCH_THREADS")
        .unwrap_or_else(|_| "1,4,8".to_string())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let capacity = mb << 20;
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let shards = shard_count(cores, capacity);
    let c: BlockCache<u64> = BlockCache::with_shards(capacity, shards);
    // 98% of the pages each shard holds, spread by the shard hash: no
    // shard overfills, so nothing is evicted.
    let per_shard = capacity / shards as u64 / (PAGE_CHARGE + ENTRY_OVERHEAD);
    let pages = per_shard * shards as u64 * 98 / 100;
    let mut held = Vec::new();
    for i in 0..pages {
        let (f, k) = key(i);
        c.insert(f, k, Arc::new(i), PAGE_CHARGE);
    }
    for i in 0..pages {
        let (f, k) = key(i);
        if c.get(f, k).is_some() {
            held.push((f, k));
        }
    }
    assert!(
        held.len() as u64 * 100 >= pages * 90,
        "only {} of {pages} pages resident",
        held.len()
    );
    for &t in &threads {
        let seqs: Vec<Vec<(u64, u64)>> = (0..t)
            .map(|ti| {
                let mut x = 0x0055_CB00_u64 ^ (ti as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                (0..gets)
                    .map(|_| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        held[(x % held.len() as u64) as usize]
                    })
                    .collect()
            })
            .collect();
        let start = Barrier::new(t);
        let ns: Vec<f64> = std::thread::scope(|s| {
            let hs: Vec<_> = seqs
                .iter()
                .map(|seq| {
                    let (c, start) = (&c, &start);
                    s.spawn(move || {
                        // Warm this thread's path once over a slice.
                        for &(f, k) in seq.iter().take(gets / 10) {
                            black_box(c.get(f, k));
                        }
                        start.wait();
                        let t0 = Instant::now();
                        let mut sum = 0u64;
                        for &(f, k) in seq {
                            let v = c.get(f, k).expect("a hit");
                            sum = sum.wrapping_add(**black_box(&v));
                        }
                        black_box(sum);
                        t0.elapsed().as_nanos() as f64 / gets as f64
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("thread")).collect()
        });
        let mean = ns.iter().sum::<f64>() / ns.len() as f64;
        let max = ns.iter().copied().fold(0.0, f64::max);
        println!(
            "cache_bench row: label={label} pass={pass} threads={t} shards={shards} pages={} \
             gets_per_thread={gets} ns_per_hit_mean={mean:.2} ns_per_hit_max={max:.2}",
            held.len()
        );
    }
}
