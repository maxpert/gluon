//! Slice 024, acceptance 4: cached `readrandom`, ns per op, with
//! `GLUON_PREFETCH` on and off (`#[ignore]`).
//!
//! ```sh
//! # 1M keys:
//! scripts/heavy cargo test -p gluon-storage --release --test get_chain_bench -- --ignored --nocapture
//! # 1M and 10M keys (10M takes a few minutes and about 2 GiB of disk):
//! GLUON_GET_CHAIN_BENCH_10M=1 scripts/heavy cargo test -p gluon-storage --release --test get_chain_bench -- --ignored --nocapture
//! ```
//!
//! The store is the payoff doc's shape (`simd-payoff-2026-12-12.md`,
//! Method): 16-byte keys, 100-byte values, 4 KiB blocks, loaded in key
//! order and then fully compacted (`compact_all`). It is written with
//! `StdFs` to a scratch directory on the SSD, `$TMPDIR/gluon-024-<random>`
//! (or under `GLUON_GET_CHAIN_BENCH_DIR`), and removed afterwards.
//!
//! Each mode then runs in its own child process, as `GLUON_PREFETCH` is
//! read once per process: it opens the store with a 2.5 GiB block cache,
//! warms the cache with a full scan in chunks, checks that the timed gets
//! make no further cache fills, and times uniform random `Db::get` hits.
//! The figure is the median of 3 passes of `GLUON_GET_CHAIN_BENCH_GETS`
//! gets (default 2,000,000).
//!
//! It uses only the `Db` API, so the same test on the parent commit gives
//! the "before" figure (there `GLUON_PREFETCH` changes nothing). The target
//! (slice 024) is at least 20% below 814 ns at 10M; report what is
//! achieved.

mod get_chain_util;

use std::hash::{BuildHasher, RandomState};
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use get_chain_util::run_child;
use gluon_storage::db::Background;
use gluon_storage::fs::{SimRng, StdFs};
use gluon_storage::{Db, Options, WriteBatch};

const CACHE: u64 = 2560 << 20;
const STORE_VAR: &str = "GLUON_024_BENCH_STORE";
const KEYS_VAR: &str = "GLUON_024_BENCH_KEYS";
/// Marks a child's result line.
const ROW: &str = "get_chain_bench row: ";

fn key(i: u64) -> Vec<u8> {
    format!("key{i:013}").into_bytes()
}

fn value(i: u64) -> Vec<u8> {
    let mut v = format!("value{i:013}").into_bytes();
    v.resize(100, (i % 251) as u8);
    v
}

fn options(cache: u64) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 256 << 20;
        o.wal_segment_bytes = 256 << 20;
        o.block_bytes = 4096;
        o.table_bytes = 64 << 20;
        o.l0_compaction_trigger = 64;
        o.l0_stop_trigger = 64;
        o.sync_writes = false;
        o.block_cache_bytes = cache;
        o.background = Background::Inline;
        // Slice 028: these shares exceed the 256 MiB default budget.
        o.memory_budget = 1 << 40;
        o
    }
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default)
}

/// A fresh scratch directory, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let root = std::env::var_os("GLUON_GET_CHAIN_BENCH_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let r = RandomState::new().hash_one((std::process::id(), name));
        let p = root.join(format!("gluon-024-{name}-{r:016x}"));
        std::fs::create_dir_all(&p).unwrap();
        Scratch(p)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Loads `n` keys in order into a store at `dir`, fully compacted.
fn load(dir: &Path, n: u64) {
    let t = Instant::now();
    let db = Db::open(Arc::new(StdFs), dir, options(0)).unwrap();
    let mut b = WriteBatch::new();
    for i in 0..n {
        b.put(&key(i), &value(i));
        if b.len() >= 1000 {
            db.write(&b, false).unwrap();
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, false).unwrap();
    }
    db.compact_all().unwrap();
    let shape = db.shape();
    db.close().unwrap();
    println!(
        "loaded {n} keys in {:.1} s; tables per level {:?}",
        t.elapsed().as_secs_f64(),
        shape.tables
    );
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn cached_readrandom_prefetch_on_and_off() {
    let mut sizes = vec![1_000_000u64];
    if env_u64("GLUON_GET_CHAIN_BENCH_10M", 0) != 0 {
        sizes.push(10_000_000);
    }
    println!(
        "cached readrandom: 16 B keys, 100 B values, 4 KiB blocks, {} MiB cache, SIMD {}",
        CACHE >> 20,
        gluon_simd::kernels().level()
    );
    let mut rows = Vec::new();
    for n in sizes {
        let dir = Scratch::new(&format!("bench-{n}"));
        load(&dir.0, n);
        for prefetch in ["1", "0"] {
            let store = dir.0.to_string_lossy().into_owned();
            let keys = n.to_string();
            let out = run_child(
                "cached_readrandom_child",
                &[
                    ("GLUON_PREFETCH", Some(prefetch)),
                    (STORE_VAR, Some(store.as_str())),
                    (KEYS_VAR, Some(keys.as_str())),
                ],
            );
            // The harness may print the test's name on the same line.
            for line in out.lines() {
                if let Some(at) = line.find(ROW) {
                    rows.push(line[at + ROW.len()..].to_string());
                }
            }
        }
    }
    println!("| keys | GLUON_PREFETCH | ns/op (median of 3) | passes |");
    println!("|---|---|---|---|");
    for r in rows {
        println!("{r}");
    }
}

/// One mode of the benchmark; does nothing unless run by the parent.
#[test]
#[ignore = "benchmark child: run by cached_readrandom_prefetch_on_and_off"]
fn cached_readrandom_child() {
    let Some(store) = std::env::var_os(STORE_VAR) else {
        return;
    };
    let n = env_u64(KEYS_VAR, 0);
    assert!(n > 0, "{KEYS_VAR} unset");
    let prefetch = std::env::var("GLUON_PREFETCH").unwrap_or_default();
    let db = Db::open(Arc::new(StdFs), Path::new(&store), options(CACHE)).unwrap();

    // Warm: a full scan in chunks fills every block.
    let mut start = Vec::new();
    let mut seen = 0u64;
    loop {
        let chunk = db.scan(&start, None, 50_000).unwrap();
        let Some((last, _)) = chunk.last() else {
            break;
        };
        seen += chunk.len() as u64;
        start = last.clone();
        start.push(0);
    }
    assert_eq!(seen, n, "warm-up scan");
    let usage = db.cache_usage();
    assert!(usage < CACHE, "the store does not fit the cache: {usage} B");

    let gets = env_u64("GLUON_GET_CHAIN_BENCH_GETS", 2_000_000);
    let mut rng = SimRng::new(24);
    let probes: Vec<Vec<u8>> = (0..gets).map(|_| key(rng.below(n))).collect();
    let mut passes = Vec::new();
    for _ in 0..3 {
        let t = Instant::now();
        let mut sum = 0usize;
        for k in &probes {
            sum += db.get(black_box(k)).unwrap().map_or(0, |v| v.len());
        }
        black_box(sum);
        assert_eq!(sum, probes.len() * 100, "every probe hits");
        passes.push(t.elapsed().as_nanos() as f64 / probes.len() as f64);
    }
    assert_eq!(db.cache_usage(), usage, "timed gets filled the cache");
    let shown: Vec<String> = passes.iter().map(|p| format!("{p:.0}")).collect();
    println!(
        "{ROW}| {n} | {prefetch} | {:.1} | {} |",
        median(passes.clone()),
        shown.join(", ")
    );
}
