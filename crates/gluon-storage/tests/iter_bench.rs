//! Slice 048a, §7 "Speed proof": the targeted microbenchmark of the
//! iterator and of the scan path it touches (`#[ignore]`; not a red test;
//! runs only with the maintainer's approval token).
//!
//! **Builds against the base's API too:** built with `RUSTFLAGS='--cfg
//! gluon_bench_a'` (A: `main` before the slice, with this file copied in)
//! the cells that need `Db::iter` compile out, and `scan_e`, `scan_full`
//! and `write` remain. B is the slice head, built plainly.
//!
//! Store: `GLUON_ITER_BENCH_KEYS` (default 1,000,000) keys of 16 B with
//! 100 B values, loaded once (cell `load`) through `StdFs::uncached()`
//! into `$GLUON_BENCH_DIR/iter-<keys>` (a RAM disk, `the guidelines`), flushed
//! and `compact_all`ed; marker `LOADED`. A cache of
//! `GLUON_ITER_BENCH_CACHE` bytes (default 8 MiB).
//!
//! Cells, each at the readers of `GLUON_ITER_BENCH_READERS` (default
//! `1,4,8`), a fresh open per cell and reader count, warmed by as many ops
//! as the timed pass (another seed):
//!
//! - **`scan_e`** (A and B): `Db::scan(random start, None, 100)`, ns/op,
//!   `StdFs::uncached()`. Pass: B/A <= 1.02 at every reader count.
//! - **`iter_e`** (B): `Db::iter` + `seek(random)` + 99 × `next`, ns/op,
//!   `StdFs::uncached()`. Pass: <= 1.05 × `scan_e` on B.
//! - **`iter_full`** (B): a full forward walk per reader, ns/entry, over
//!   buffered `StdFs` (the OS page cache: "cached"), after one warm walk.
//! - **`scan_full`** (A and B): `Db::scan(b"", None, usize::MAX)` per
//!   reader, ns/entry, as `iter_full`. Pass: `iter_full` <= 1.05 ×
//!   `scan_full` on B.
//! - **`write`** (A and B) and **`write_with_iter`** (B): one writer,
//!   `fillrandom` of `GLUON_ITER_BENCH_PUTS` (default 200,000) puts into a
//!   fresh store under the bench directory, without and with one parked
//!   iterator taken before the first put; ns/put. Readers are ignored
//!   (one writer). Pass: `write_with_iter` <= 1.05 × `write`, and the
//!   writer never stalls (the row reports `max_put_us`).
//!
//! ```sh
//! # A: main with this file copied in, built with RUSTFLAGS='--cfg gluon_bench_a'
//! # into its own target dir; B: this branch. Each built once (`--no-run`).
//! GLUON_ITER_BENCH_CELLS=load $B --ignored --nocapture --exact iter_bench_cells
//! for pass in 1 2 3 4 5; do
//!   GLUON_ITER_BENCH_LABEL=A GLUON_ITER_BENCH_PASS=$pass $A --ignored --nocapture --exact iter_bench_cells
//!   GLUON_ITER_BENCH_LABEL=B GLUON_ITER_BENCH_PASS=$pass $B --ignored --nocapture --exact iter_bench_cells
//! done | grep 'iter_bench row:'
//! ```
//!
//! Judge each comparison by the median of the per-pass ratios; profile
//! each timed cell once (`scripts/profile`, `the guidelines`).
//!
//! Knobs: `GLUON_ITER_BENCH_KEYS`, `GLUON_ITER_BENCH_OPS` (ops per reader
//! per cell for `scan_e` and `iter_e`, default 20,000),
//! `GLUON_ITER_BENCH_READERS`, `GLUON_ITER_BENCH_CELLS` (default every
//! cell the build has; `load` loads), `GLUON_ITER_BENCH_CACHE`,
//! `GLUON_ITER_BENCH_PUTS`, `GLUON_ITER_BENCH_LABEL`,
//! `GLUON_ITER_BENCH_PASS` (echoed).
//!
//! Each row: `iter_bench row: label=.. pass=.. cell=.. readers=.. keys=..
//! cache=.. ops=.. ns_per_op=..` (`ns_per_entry` for the full walks,
//! `ns_per_put` and `max_put_us` for the writes).

#![allow(unexpected_cfgs)]

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimRng, StdFs};
use gluon_storage::{Db, Options};

fn env_str(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_owned())
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .map(|s| {
            s.trim()
                .parse()
                .unwrap_or_else(|_| panic!("{name} must be a u64"))
        })
        .unwrap_or(default)
}

fn key(i: u64) -> Vec<u8> {
    format!("k{i:015}").into_bytes()
}

fn value(i: u64) -> Vec<u8> {
    let mut v = format!("value{i:013}").into_bytes();
    v.resize(100, (i % 251) as u8);
    v
}

#[cfg(not(gluon_bench_a))]
const DEFAULT_CELLS: &str = "scan_e,iter_e,iter_full,scan_full,write,write_with_iter";
#[cfg(gluon_bench_a)]
const DEFAULT_CELLS: &str = "scan_e,scan_full,write";

struct Cfg {
    label: String,
    pass: u64,
    keys: u64,
    ops: u64,
    puts: u64,
    cache: u64,
    readers: Vec<usize>,
    cells: Vec<String>,
    root: PathBuf,
}

impl Cfg {
    fn from_env() -> Cfg {
        let root = std::env::var_os("GLUON_BENCH_DIR")
            .map(PathBuf::from)
            .expect(
                "GLUON_BENCH_DIR must name a directory on a RAM disk (the guidelines: benchmark \
                 data never touches the SSD)",
            );
        Cfg {
            label: env_str("GLUON_ITER_BENCH_LABEL", "run"),
            pass: env_u64("GLUON_ITER_BENCH_PASS", 1),
            keys: env_u64("GLUON_ITER_BENCH_KEYS", 1_000_000),
            ops: env_u64("GLUON_ITER_BENCH_OPS", 20_000),
            puts: env_u64("GLUON_ITER_BENCH_PUTS", 200_000),
            cache: env_u64("GLUON_ITER_BENCH_CACHE", 8 << 20),
            readers: env_str("GLUON_ITER_BENCH_READERS", "1,4,8")
                .split(',')
                .map(|s| s.trim().parse().expect("GLUON_ITER_BENCH_READERS: numbers"))
                .collect(),
            cells: env_str("GLUON_ITER_BENCH_CELLS", DEFAULT_CELLS)
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect(),
            root,
        }
    }

    fn store(&self) -> PathBuf {
        self.root.join(format!("iter-{}", self.keys))
    }
}

fn options(cache: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 20;
    o.wal_segment_bytes = 64 << 20;
    o.table_bytes = 64 << 20;
    o.sync_writes = false;
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    o.memory_budget = (1 << 30) + cache;
    o
}

fn load(cfg: &Cfg) {
    let dir = cfg.store();
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut order: Vec<u64> = (0..cfg.keys).collect();
    let mut rng = SimRng::new(0x048A_BE7C);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let mut o = options(8 << 20);
    o.background = Background::Threads;
    let db = Db::open(StdFs::uncached(), &dir, o).unwrap();
    for &i in &order {
        db.put(&key(i), &value(i)).unwrap();
    }
    db.flush().unwrap();
    db.compact_all().unwrap();
    let shape = db.shape();
    db.close().unwrap();
    std::fs::write(dir.join("LOADED"), b"").unwrap();
    println!(
        "loaded {}: tables per level {:?}",
        dir.display(),
        shape.tables
    );
}

fn loaded(cfg: &Cfg) -> PathBuf {
    let dir = cfg.store();
    assert!(
        dir.join("LOADED").exists(),
        "no loaded store at {}: run the load cell first",
        dir.display()
    );
    dir
}

fn open(fs: Arc<dyn Fs>, dir: &Path, cache: u64) -> Db {
    Db::open(fs, dir, options(cache)).unwrap()
}

/// `readers` threads running `op(rng)` `ops` times each: seconds.
fn timed(readers: usize, ops: u64, seed: u64, op: &(dyn Fn(&mut SimRng) + Sync)) -> f64 {
    let t = Instant::now();
    std::thread::scope(|s| {
        for r in 0..readers {
            s.spawn(move || {
                let mut rng = SimRng::new(seed ^ (r as u64).wrapping_mul(0x9E37_79B9));
                for _ in 0..ops {
                    op(&mut rng);
                }
            });
        }
    });
    t.elapsed().as_secs_f64()
}

fn row(cfg: &Cfg, cell: &str, readers: usize, rest: &str) {
    println!(
        "iter_bench row: label={} pass={} cell={cell} readers={readers} keys={} cache={} {rest}",
        cfg.label, cfg.pass, cfg.keys, cfg.cache
    );
}

fn scan_e(cfg: &Cfg, readers: usize) {
    let db = open(StdFs::uncached(), &loaded(cfg), cfg.cache);
    let keys = cfg.keys;
    let op = |rng: &mut SimRng| {
        let r = db.scan(&key(rng.below(keys)), None, 100).unwrap();
        black_box(r.len());
    };
    timed(readers, cfg.ops, 0xA11, &op);
    let secs = timed(readers, cfg.ops, 0xB22, &op);
    row(
        cfg,
        "scan_e",
        readers,
        &format!(
            "ops={} ns_per_op={:.1}",
            cfg.ops,
            secs * 1e9 / cfg.ops as f64
        ),
    );
    db.close().unwrap();
}

#[cfg(not(gluon_bench_a))]
fn iter_e(cfg: &Cfg, readers: usize) {
    use gluon_storage::IterOptions;
    let db = open(StdFs::uncached(), &loaded(cfg), cfg.cache);
    let keys = cfg.keys;
    let op = |rng: &mut SimRng| {
        let mut it = db.iter(IterOptions::default()).unwrap();
        it.seek(&key(rng.below(keys))).unwrap();
        let mut n = 0usize;
        while it.valid() && n < 99 {
            black_box(it.value());
            it.next().unwrap();
            n += 1;
        }
        black_box(n);
    };
    timed(readers, cfg.ops, 0xA11, &op);
    let secs = timed(readers, cfg.ops, 0xB22, &op);
    row(
        cfg,
        "iter_e",
        readers,
        &format!(
            "ops={} ns_per_op={:.1}",
            cfg.ops,
            secs * 1e9 / cfg.ops as f64
        ),
    );
    db.close().unwrap();
}

fn full(cfg: &Cfg, readers: usize, cell: &str) {
    let db = open(Arc::new(StdFs), &loaded(cfg), cfg.cache);
    let walk = |_: &mut SimRng| match cell {
        "scan_full" => {
            let r = db.scan(b"", None, usize::MAX).unwrap();
            assert_eq!(r.len() as u64, cfg.keys);
        }
        _ => walk_iter(&db, cfg.keys),
    };
    timed(readers, 1, 0xA11, &walk);
    let secs = timed(readers, 1, 0xB22, &walk);
    row(
        cfg,
        cell,
        readers,
        &format!(
            "entries={} ns_per_entry={:.2}",
            cfg.keys,
            secs * 1e9 / cfg.keys as f64
        ),
    );
    db.close().unwrap();
}

#[cfg(not(gluon_bench_a))]
fn walk_iter(db: &Db, keys: u64) {
    let mut it = db.iter(gluon_storage::IterOptions::default()).unwrap();
    it.seek_to_first().unwrap();
    let mut n = 0u64;
    while it.valid() {
        black_box(it.value());
        it.next().unwrap();
        n += 1;
    }
    assert_eq!(n, keys);
}

#[cfg(gluon_bench_a)]
fn walk_iter(_: &Db, _: u64) {
    unreachable!("iter_full needs Db::iter (a B build)")
}

fn write(cfg: &Cfg, with_iter: bool) {
    let dir = cfg
        .root
        .join(format!("iter-write-{}-{}-{with_iter}", cfg.label, cfg.pass));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut o = options(cfg.cache);
    o.memtable_bytes = 4 << 20;
    let db = Db::open(StdFs::uncached(), &dir, o).unwrap();
    #[cfg(not(gluon_bench_a))]
    let parked = with_iter.then(|| {
        let mut it = db.iter(gluon_storage::IterOptions::default()).unwrap();
        it.seek_to_first().unwrap();
        it
    });
    #[cfg(gluon_bench_a)]
    assert!(!with_iter, "write_with_iter needs Db::iter (a B build)");
    let mut rng = SimRng::new(0x048A_F111);
    let mut max = 0f64;
    let t = Instant::now();
    for _ in 0..cfg.puts {
        let i = rng.below(cfg.keys.max(1));
        let p = Instant::now();
        db.put(&key(i), &value(i)).unwrap();
        max = max.max(p.elapsed().as_secs_f64());
    }
    let secs = t.elapsed().as_secs_f64();
    #[cfg(not(gluon_bench_a))]
    drop(parked);
    row(
        cfg,
        if with_iter {
            "write_with_iter"
        } else {
            "write"
        },
        1,
        &format!(
            "puts={} ns_per_put={:.1} max_put_us={:.0}",
            cfg.puts,
            secs * 1e9 / cfg.puts as f64,
            max * 1e6
        ),
    );
    db.close().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "benchmark: run with the maintainer's approval token"]
fn iter_bench_cells() {
    let cfg = Cfg::from_env();
    for cell in cfg.cells.clone() {
        match cell.as_str() {
            "load" => load(&cfg),
            "write" => write(&cfg, false),
            "write_with_iter" => write(&cfg, true),
            _ => {
                for &r in &cfg.readers {
                    match cell.as_str() {
                        "scan_e" => scan_e(&cfg, r),
                        #[cfg(not(gluon_bench_a))]
                        "iter_e" => iter_e(&cfg, r),
                        "iter_full" | "scan_full" => full(&cfg, r, &cell),
                        other => panic!("unknown cell {other}"),
                    }
                }
            }
        }
    }
}
