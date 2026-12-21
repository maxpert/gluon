//! Slice 040 (G3c), acceptance 6: engine microbenchmarks, table v2 against
//! v1 (`#[ignore]`; not a red test).
//!
//! Cells, each at readers 1, 4 and 8 (`fillrandom` has one writer):
//!
//! - `cached_get`: uniform random `Db::get` hits, block cache large enough
//!   for the whole store, warmed by a full scan;
//! - `uncached_get`: the same through `StdFs::uncached()` with the block
//!   cache off, so every `get` reads its pages from the file (on the RAM
//!   disk: this measures the read path, not a device);
//! - `scan100`: `Db::scan(random key, None, 100)`, cached and warm;
//! - `fillrandom`: `Db::put` of every key once in a random order
//!   (`sync = false`, `Background::Threads`), ns per op including the
//!   flushes and compactions it triggers, then `compact_all`.
//!
//! The file uses only the `Db` API and options that exist at `main`
//! `4503188` (v1), so the same file builds the baseline. Stores live under
//! `$GLUON_BENCH_DIR` (required: a RAM disk, see `the guidelines`), one per
//! label (`$GLUON_BENCH_DIR/g3c-<label>`), loaded once by `fillrandom`'s
//! first run and reused by the read cells (marker file `LOADED`). A v1
//! store and a v2 store are different directories: run each binary with
//! its own label.
//!
//! # Interleaved A/B
//!
//! ```sh
//! ram=$(scripts/ramdisk create 8G); trap 'scripts/ramdisk destroy "$ram"' EXIT
//! export CARGO_TARGET_DIR=$ram/target TMPDIR=$ram/tmp GLUON_BENCH_DIR=$ram/bench
//! mkdir -p $TMPDIR $GLUON_BENCH_DIR
//! # A: v1 at main 4503188, with this file copied in.
//! git worktree add $ram/v1 4503188 && cp crates/gluon-storage/tests/g3c_bench.rs $ram/v1/crates/gluon-storage/tests/
//! (cd $ram/v1 && scripts/heavy cargo test -p gluon-storage --release --test g3c_bench --no-run)
//! # B: this branch.
//! scripts/heavy cargo test -p gluon-storage --release --test g3c_bench --no-run
//! A=<path of the v1 test binary>; B=<path of the v2 test binary>
//! # Load each store once, then alternate the binaries pass by pass.
//! GLUON_G3C_BENCH_LABEL=v1 GLUON_G3C_BENCH_CELLS=fillrandom $A --ignored --nocapture --exact g3c_bench_cells
//! GLUON_G3C_BENCH_LABEL=v2 GLUON_G3C_BENCH_CELLS=fillrandom $B --ignored --nocapture --exact g3c_bench_cells
//! for pass in 1 2 3; do
//!   GLUON_G3C_BENCH_LABEL=v1 GLUON_G3C_BENCH_PASS=$pass $A --ignored --nocapture --exact g3c_bench_cells
//!   GLUON_G3C_BENCH_LABEL=v2 GLUON_G3C_BENCH_PASS=$pass $B --ignored --nocapture --exact g3c_bench_cells
//! done | grep 'g3c_bench row:'
//! ```
//!
//! Both binaries need the run token (`GLUON_RUN_APPROVAL`) through
//! `scripts/heavy` when run as `cargo test ... --ignored`; running the
//! built binaries directly as above is still a benchmark run and needs the
//! maintainer's approval first. Profile a cell by running one binary
//! under a sampling profiler with `GLUON_G3C_BENCH_CELLS=<cell>` and
//! `GLUON_G3C_BENCH_READERS=<n>`.
//!
//! Knobs: `GLUON_G3C_BENCH_KEYS` (default 1,000,000), `GLUON_G3C_BENCH_VALUE`
//! (bytes, default 100; 1,500 exercises run pages), `GLUON_G3C_BENCH_OPS`
//! (gets per reader per cell, default 500,000; scans are a tenth),
//! `GLUON_G3C_BENCH_READERS` (default `1,4,8`), `GLUON_G3C_BENCH_CELLS`
//! (default `cached_get,uncached_get,scan100`; add `fillrandom` to load),
//! `GLUON_G3C_BENCH_LABEL` (default `run`), `GLUON_G3C_BENCH_PASS` (a
//! number echoed in the rows).
//!
//! Each row: `g3c_bench row: label=.. pass=.. cell=.. readers=.. keys=..
//! value=.. ops=.. ns_per_op=.. mops=..`, where `ns_per_op` is wall time
//! per op per reader (the mean latency of one reader) and `mops` the
//! aggregate throughput.

use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimRng, StdFs};
use gluon_storage::{Db, Options};

const ROW: &str = "g3c_bench row:";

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
    format!("key{i:013}").into_bytes()
}

fn value(i: u64, len: usize) -> Vec<u8> {
    let mut v = format!("value{i:013}").into_bytes();
    v.resize(len, (i % 251) as u8);
    v
}

fn options(cache: u64, background: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 20;
    o.wal_segment_bytes = 64 << 20;
    o.table_bytes = 64 << 20;
    o.sync_writes = false;
    o.block_cache_bytes = cache;
    o.background = background;
    // The cached cells hold the whole store: larger than the 256 MiB
    // default budget.
    o.memory_budget = 1 << 40;
    o
}

struct Cfg {
    label: String,
    pass: u64,
    keys: u64,
    vlen: usize,
    ops: u64,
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
            label: env_str("GLUON_G3C_BENCH_LABEL", "run"),
            pass: env_u64("GLUON_G3C_BENCH_PASS", 1),
            keys: env_u64("GLUON_G3C_BENCH_KEYS", 1_000_000),
            vlen: env_u64("GLUON_G3C_BENCH_VALUE", 100) as usize,
            ops: env_u64("GLUON_G3C_BENCH_OPS", 500_000),
            readers: env_str("GLUON_G3C_BENCH_READERS", "1,4,8")
                .split(',')
                .map(|s| s.trim().parse().expect("GLUON_G3C_BENCH_READERS: numbers"))
                .collect(),
            cells: env_str("GLUON_G3C_BENCH_CELLS", "cached_get,uncached_get,scan100")
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect(),
            root,
        }
    }

    fn store(&self) -> PathBuf {
        self.root.join(format!("g3c-{}", self.label))
    }

    fn row(&self, cell: &str, readers: usize, ops: u64, secs: f64) {
        let total = ops * readers as u64;
        println!(
            "{ROW} label={} pass={} cell={cell} readers={readers} keys={} value={} ops={total} \
             ns_per_op={:.1} mops={:.3}",
            self.label,
            self.pass,
            self.keys,
            self.vlen,
            secs * 1e9 / ops as f64,
            total as f64 / secs / 1e6
        );
    }
}

/// `fillrandom`: every key once, in a random order; then `compact_all`.
/// Leaves a loaded store at `cfg.store()`.
fn fillrandom(cfg: &Cfg) {
    let dir = cfg.store();
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut order: Vec<u64> = (0..cfg.keys).collect();
    let mut rng = SimRng::new(0x6733_6366);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let kv: Vec<(Vec<u8>, Vec<u8>)> = order
        .iter()
        .map(|&i| (key(i), value(i, cfg.vlen)))
        .collect();
    let db = Db::open(Arc::new(StdFs), &dir, options(8 << 20, Background::Threads)).unwrap();
    let t = Instant::now();
    for (k, v) in &kv {
        db.put(k, v).unwrap();
    }
    db.flush().unwrap();
    let secs = t.elapsed().as_secs_f64();
    cfg.row("fillrandom", 1, cfg.keys, secs);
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
        "no loaded store at {}: run the fillrandom cell first with this label",
        dir.display()
    );
    dir
}

/// `readers` threads, each running `ops` calls of `f(i)` on random keys.
fn timed(
    db: &Db,
    cfg: &Cfg,
    readers: usize,
    ops: u64,
    seed: u64,
    f: impl Fn(&Db, u64) + Sync,
) -> f64 {
    let keys = cfg.keys;
    let t = Instant::now();
    std::thread::scope(|s| {
        for r in 0..readers {
            let f = &f;
            s.spawn(move || {
                let mut rng = SimRng::new(seed ^ r as u64);
                for _ in 0..ops {
                    f(db, rng.below(keys));
                }
            });
        }
    });
    t.elapsed().as_secs_f64()
}

fn warm(db: &Db) {
    let mut start = Vec::new();
    loop {
        let chunk = db.scan(&start, None, 10_000).unwrap();
        let Some((last, _)) = chunk.last() else { break };
        start = last.clone();
        start.push(0);
        black_box(chunk.len());
    }
}

fn read_cells(cfg: &Cfg) {
    let dir = loaded(cfg);
    let vlen = cfg.vlen;
    let get = |db: &Db, i: u64| {
        let v = db.get(&key(i)).unwrap();
        assert_eq!(v.as_ref().map(Vec::len), Some(vlen));
        black_box(v);
    };
    for cell in &cfg.cells {
        match cell.as_str() {
            "cached_get" | "scan100" => {
                let db =
                    Db::open(Arc::new(StdFs), &dir, options(4 << 30, Background::Inline)).unwrap();
                warm(&db);
                for &r in &cfg.readers {
                    let secs = if cell == "cached_get" {
                        timed(&db, cfg, r, cfg.ops, 1, get)
                    } else {
                        timed(&db, cfg, r, cfg.ops / 10, 2, |db, i| {
                            black_box(db.scan(&key(i), None, 100).unwrap());
                        })
                    };
                    let ops = if cell == "cached_get" {
                        cfg.ops
                    } else {
                        cfg.ops / 10
                    };
                    cfg.row(cell, r, ops, secs);
                }
                db.close().unwrap();
            }
            "uncached_get" => {
                let fs: Arc<dyn Fs> = StdFs::uncached();
                let db = Db::open(fs, &dir, options(0, Background::Inline)).unwrap();
                db.check_table_cache().unwrap();
                for &r in &cfg.readers {
                    let ops = cfg.ops / 10;
                    let secs = timed(&db, cfg, r, ops, 3, get);
                    cfg.row(cell, r, ops, secs);
                }
                db.close().unwrap();
            }
            "fillrandom" => {}
            other => panic!("unknown cell {other:?}"),
        }
    }
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture and an approval token"]
fn g3c_bench_cells() {
    let cfg = Cfg::from_env();
    if cfg.cells.iter().any(|c| c == "fillrandom") {
        fillrandom(&cfg);
    }
    if cfg.cells.iter().any(|c| c != "fillrandom") {
        read_cells(&cfg);
    }
}
