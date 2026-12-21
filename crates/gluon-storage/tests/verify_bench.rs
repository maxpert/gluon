//! Slice 059, §4 "Speed" (report, not gated): the targeted measurement of
//! `Db::verify` (`#[ignore]`; not a red test; runs only with the
//! maintainer's approval token).
//!
//! The store is `GLUON_VERIFY_BENCH_KEYS` (default 1,000,000) × (16 + 100 B),
//! the `rdel_bench` shape, loaded once through `StdFs::uncached()` into
//! `$GLUON_BENCH_DIR/verify-<keys>` (a RAM disk), flushed and compacted.
//! Every cell opens it with `StdFs::uncached()`, a 64 MiB block cache and
//! `Background::Threads`.
//!
//! - **`load`**: builds the store (skipped when `LOADED` is there).
//! - **`verify`**: `GLUON_VERIFY_BENCH_RUNS` (default 3) verifies, each
//!   timed: MB/s = `bytes_read` / wall time. Every report must be clean.
//! - **`readrandom`**: readers of `GLUON_VERIFY_BENCH_READERS` (default 4)
//!   each run `GLUON_VERIFY_BENCH_GETS` (default 200,000) gets of random
//!   loaded keys; `verify=off`, then `verify=on` (one thread runs verify
//!   back to back until the readers finish; the verifies completed are
//!   reported), then `verify=off` again. ns per op is each reader's mean.
//!
//! ```sh
//! $BIN --ignored --nocapture --exact verify_bench_cells | grep 'verify_bench row:'
//! ```
//!
//! Row: `verify_bench row: pass=.. level=.. cell=.. <fields>`.

use std::hint::black_box;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use gluon_storage::db::Background;
use gluon_storage::fs::StdFs;
use gluon_storage::{Db, Options, WriteBatch};

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn keys() -> u64 {
    env_u64("GLUON_VERIFY_BENCH_KEYS", 1_000_000)
}

fn key(i: u64) -> Vec<u8> {
    format!("k{i:015}").into_bytes()
}

fn value(i: u64) -> Vec<u8> {
    let mut v = format!("v{i:015}").into_bytes();
    v.resize(100, b'.');
    v
}

fn options() -> Options {
    let mut o = Options::legacy_runs();
    o.background = Background::Threads;
    o.block_cache_bytes = 64 << 20;
    o.memory_budget = 1 << 30;
    o
}

fn base() -> PathBuf {
    std::env::var_os("GLUON_BENCH_DIR")
        .map(PathBuf::from)
        .expect("GLUON_BENCH_DIR must name a directory on a RAM disk (the guidelines)")
        .join(format!("verify-{}", keys()))
}

fn row(cell: &str, fields: &str) {
    let pass = std::env::var("GLUON_VERIFY_BENCH_PASS").unwrap_or_else(|_| "1".into());
    let level = std::env::var("GLUON_SIMD").unwrap_or_else(|_| "auto".into());
    println!("verify_bench row: pass={pass} level={level} cell={cell} {fields}");
}

fn load() -> PathBuf {
    let dir = base();
    if dir.join("LOADED").exists() {
        return dir;
    }
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let t = Instant::now();
    let db = Db::open(StdFs::uncached(), &dir, options()).unwrap();
    let mut b = WriteBatch::new();
    for i in 0..keys() {
        b.put(&key(i), &value(i));
        if b.len() >= 1000 {
            db.write(&b, false).unwrap();
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, false).unwrap();
    }
    db.flush().unwrap();
    db.compact_all().unwrap();
    db.close().unwrap();
    std::fs::write(dir.join("LOADED"), b"").unwrap();
    row(
        "load",
        &format!("keys={} secs={:.1}", keys(), t.elapsed().as_secs_f64()),
    );
    dir
}

fn verify_cell(db: &Db) {
    for run in 0..env_u64("GLUON_VERIFY_BENCH_RUNS", 3) {
        let t = Instant::now();
        let r = db.verify().unwrap();
        let s = t.elapsed().as_secs_f64();
        assert!(r.is_clean(), "{r:?}");
        row(
            "verify",
            &format!(
                "run={run} tables={} pages={} bytes_read={} wal_records={} ms={:.1} mb_per_s={:.0}",
                r.tables,
                r.pages,
                r.bytes_read,
                r.wal_records,
                s * 1e3,
                r.bytes_read as f64 / s / 1e6
            ),
        );
    }
}

/// xorshift64*: the key stream of reader `r`.
fn next(x: &mut u64) -> u64 {
    *x ^= *x >> 12;
    *x ^= *x << 25;
    *x ^= *x >> 27;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn readrandom(db: &Db, with_verify: bool) {
    let readers = env_u64("GLUON_VERIFY_BENCH_READERS", 4) as usize;
    let gets = env_u64("GLUON_VERIFY_BENCH_GETS", 200_000);
    let n = keys();
    let done = AtomicBool::new(false);
    let verifies = AtomicU64::new(0);
    let barrier = Barrier::new(readers + usize::from(with_verify));
    let ns: Vec<f64> = std::thread::scope(|sc| {
        if with_verify {
            let (done, verifies, barrier) = (&done, &verifies, &barrier);
            sc.spawn(move || {
                barrier.wait();
                while !done.load(Ordering::Acquire) {
                    let r = db.verify().unwrap();
                    assert!(r.is_clean(), "{r:?}");
                    verifies.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        let hs: Vec<_> = (0..readers)
            .map(|r| {
                let barrier = &barrier;
                sc.spawn(move || {
                    let mut x = 0x9e37_79b9_7f4a_7c15 ^ (r as u64 + 1);
                    let ks: Vec<Vec<u8>> = (0..gets).map(|_| key(next(&mut x) % n)).collect();
                    barrier.wait();
                    let t = Instant::now();
                    for k in &ks {
                        assert!(black_box(db.get(black_box(k)).unwrap()).is_some());
                    }
                    t.elapsed().as_nanos() as f64 / gets as f64
                })
            })
            .collect();
        let ns = hs.into_iter().map(|h| h.join().unwrap()).collect();
        done.store(true, Ordering::Release);
        ns
    });
    let mean = ns.iter().sum::<f64>() / ns.len() as f64;
    row(
        "readrandom",
        &format!(
            "verify={} readers={readers} ops={gets} ns_per_op={mean:.1} verifies={}",
            if with_verify { "on" } else { "off" },
            verifies.load(Ordering::Relaxed)
        ),
    );
}

#[test]
#[ignore = "slice 059 §4 measurement: maintainer approval only"]
fn verify_bench_cells() {
    let dir = load();
    let db = Arc::new(Db::open(StdFs::uncached(), &dir, options()).unwrap());
    verify_cell(&db);
    readrandom(&db, false);
    readrandom(&db, true);
    readrandom(&db, false);
    match Arc::try_unwrap(db) {
        Ok(db) => db.close().unwrap(),
        Err(_) => panic!("db still shared"),
    }
}
