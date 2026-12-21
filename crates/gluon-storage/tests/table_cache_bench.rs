//! Slice 029, acceptance 4: speed unchanged when metadata fits
//! (`#[ignore]`; a before/after hook, not a pass/fail check).
//!
//! ```sh
//! scripts/heavy cargo test -p gluon-storage --release --test table_cache_bench -- --ignored --nocapture
//! # and the cached point-read chain, as slice 024 measured it:
//! scripts/heavy cargo test -p gluon-storage --release --test get_chain_bench -- --ignored --nocapture
//! ```
//!
//! It uses only the `Db` API of the parent commit (no `max_open_files`,
//! no table cache hooks), so this file and `tests/table_cache_util/`
//! copied onto the parent commit give the "before" figures. Run both on the same machine, idle, and
//! compare the medians.
//!
//! The store is `get_chain_bench`'s: 1M keys of 16 bytes, 100-byte
//! values, 4 KiB blocks, 64 MiB tables, loaded in key order and fully
//! compacted, on `StdFs` in `$TMPDIR/gluon-029-bench-<random>` (or under
//! `GLUON_TC_BENCH_DIR`), removed afterwards. Its metadata fits the
//! metadata share. Each cache size runs in its own child process: it opens
//! the store with that block cache, warms it with a full scan, and times
//! uniform random `Db::get` hits (`readrandom`), the median of 3 passes of
//! `GLUON_TC_BENCH_GETS` gets (default 1,000,000). Cache sizes: 8 MiB and
//! 256 MiB (acceptance 4's `readrandom`), and 2.5 GiB (every block
//! cached, `get_chain_bench`'s setting).

mod table_cache_util;

use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimRng, StdFs};
use gluon_storage::{Db, Options, WriteBatch};
use table_cache_util::{TempDir, run_child};

const STORE_VAR: &str = "GLUON_029_BENCH_STORE";
const CACHE_VAR: &str = "GLUON_029_BENCH_CACHE";
const KEYS: u64 = 1_000_000;
const ROW: &str = "table_cache_bench row: ";

fn key(i: u64) -> Vec<u8> {
    format!("key{i:013}").into_bytes()
}

fn value(i: u64) -> Vec<u8> {
    let mut v = format!("value{i:013}").into_bytes();
    v.resize(100, (i % 251) as u8);
    v
}

fn options(cache: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 256 << 20;
    o.wal_segment_bytes = 256 << 20;
    o.block_bytes = 4096;
    o.table_bytes = 64 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    o.memory_budget = 1 << 40;
    o
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default)
}

fn load(dir: &Path) {
    let t = Instant::now();
    let db = Db::open(Arc::new(StdFs), dir, options(0)).unwrap();
    let mut b = WriteBatch::new();
    for i in 0..KEYS {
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
        "loaded {KEYS} keys in {:.1} s; tables per level {:?}",
        t.elapsed().as_secs_f64(),
        shape.tables
    );
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn readrandom_1m_before_after() {
    let root = std::env::var_os("GLUON_TC_BENCH_DIR");
    let dir = match root {
        Some(r) => {
            let p = Path::new(&r).join(format!("gluon-029-bench-{}", std::process::id()));
            std::fs::create_dir_all(&p).unwrap();
            TempDir(p)
        }
        None => TempDir::new("bench"),
    };
    let store = dir.path().join("db");
    load(&store);
    let store_s = store.to_string_lossy().into_owned();
    let mut rows = Vec::new();
    for cache in [8u64 << 20, 256 << 20, 2560 << 20] {
        let c = cache.to_string();
        let out = run_child(
            "readrandom_child",
            &[(STORE_VAR, store_s.as_str()), (CACHE_VAR, c.as_str())],
        );
        for line in out.lines() {
            if let Some(at) = line.find(ROW) {
                rows.push(line[at + ROW.len()..].to_string());
            }
        }
    }
    println!(
        "readrandom, 1M keys, SIMD {}:",
        gluon_simd::kernels().level()
    );
    println!("| block cache | ns/op (median of 3) | passes | metadata live / share |");
    println!("|---|---|---|---|");
    for r in rows {
        println!("{r}");
    }
}

/// One cache size of the benchmark; does nothing unless run by the parent.
#[test]
#[ignore = "benchmark child: run by readrandom_1m_before_after"]
fn readrandom_child() {
    let Some(store) = std::env::var_os(STORE_VAR) else {
        return;
    };
    let cache = env_u64(CACHE_VAR, 8 << 20);
    let db = Db::open(Arc::new(StdFs), Path::new(&store), options(cache)).unwrap();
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
    assert_eq!(seen, KEYS, "warm-up scan");
    let gets = env_u64("GLUON_TC_BENCH_GETS", 1_000_000);
    let mut rng = SimRng::new(29);
    let probes: Vec<Vec<u8>> = (0..gets).map(|_| key(rng.below(KEYS))).collect();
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
    let u = db.memory_usage();
    let mut sorted = passes.clone();
    sorted.sort_by(f64::total_cmp);
    let shown: Vec<String> = passes.iter().map(|p| format!("{p:.0}")).collect();
    println!(
        "{ROW}| {} MiB | {:.1} | {} | {} / {} B |",
        cache >> 20,
        sorted[1],
        shown.join(", "),
        u.metadata.live,
        u.metadata.limit
    );
}
