//! Slice 048b, §5 "Speed proof": the targeted microbenchmark of reverse
//! iteration and of the forward paths the slice touches (`#[ignore]`; not
//! a red test; runs only with the maintainer's approval token).
//!
//! **Builds against the base's API too:** built with `RUSTFLAGS='--cfg
//! gluon_bench_a'` (A: `main` after 048a, with this file copied in) the
//! cells that need reverse iteration compile out, and `scan_e`, `iter_e`,
//! `fwd_e`, `fwd_full`, `fwd_mem` and `seek` remain. B is the slice head,
//! built plainly.
//!
//! Stores, under `$GLUON_BENCH_DIR` (a RAM disk, `the guidelines`):
//!
//! - 048a's: `GLUON_REV_BENCH_KEYS` (default 1,000,000) keys of 16 B with
//!   100 B values, loaded once (cell `load`) through `StdFs::uncached()`
//!   into `rev-<keys>`, flushed and `compact_all`ed; marker `LOADED`;
//! - memtable-resident: `GLUON_REV_BENCH_MEM_KEYS` (default 200,000) of
//!   the same shape, put into a fresh store per `fwd_mem`/`rev_mem` cell
//!   with a memtable large enough to hold them (never flushed; the puts
//!   are not timed).
//!
//! A cache of `GLUON_REV_BENCH_CACHE` bytes (default 8 MiB).
//!
//! Cells, each at the readers of `GLUON_REV_BENCH_READERS` (default
//! `1,4,8`), a fresh open per cell and reader count, warmed by as many ops
//! as the timed pass (another seed):
//!
//! - **`fwd_e`** / **`rev_e`**: `seek(random)` + 99 × `next`, against
//!   `seek_for_prev(random)` + 99 × `prev`; ns/op; `StdFs::uncached()`.
//!   Pass: `rev_e` <= 1.3 × `fwd_e`.
//! - **`iter_e`**: 048a's cell (the same op as `fwd_e`, kept under its
//!   name). Pass: B/A <= 1.02. (R6 dropped the `<= 1.05 × scan_e` pass:
//!   the gap is read-ahead past the 100 entries a bounded walk takes,
//!   which only a caller's hint can avoid; the hint is a follow-up.)
//! - **`scan_e`**: `Db::scan(random, None, 100)`, ns/op. Pass: B/A <= 1.02.
//! - **`fwd_full`** / **`rev_full`**: a full walk per reader, ns/entry,
//!   over buffered `StdFs` (cached), after one warm walk. Pass: `rev_full`
//!   <= 1.3 × `fwd_full`.
//! - **`fwd_full_uncached`** / **`rev_full_uncached`**: the same over
//!   `StdFs::uncached()`, MB/s of keys and values. Pass: reverse >= 0.85 ×
//!   forward.
//! - **`fwd_mem`** / **`rev_mem`**: a full walk of the memtable-resident
//!   store, ns/entry. Pass: `rev_mem` <= 8 × `fwd_mem`.
//! - **`switch`**: `seek(random)`, then `next` and `prev` alternating
//!   1,000 times; ns/switch. **`seek`**: `seek(random)` alone, ns/op, with
//!   the store's source count in the row. Pass: `switch` <= 2 × `seek`
//!   (one seek per source per switch).
//!
//! ```sh
//! # A: main with this file copied in, built with RUSTFLAGS='--cfg gluon_bench_a'
//! # into its own target dir; B: this branch. Each built once (`--no-run`).
//! GLUON_REV_BENCH_CELLS=load $B --ignored --nocapture --exact rev_bench_cells
//! for pass in 1 2 3 4 5; do
//!   GLUON_REV_BENCH_LABEL=A GLUON_REV_BENCH_PASS=$pass $A --ignored --nocapture --exact rev_bench_cells
//!   GLUON_REV_BENCH_LABEL=B GLUON_REV_BENCH_PASS=$pass $B --ignored --nocapture --exact rev_bench_cells
//! done | grep 'rev_bench row:'
//! ```
//!
//! Judge each comparison by the median of the per-pass ratios; profile
//! each timed cell once (`scripts/profile`, `the guidelines`).
//!
//! Knobs: `GLUON_REV_BENCH_KEYS`, `GLUON_REV_BENCH_MEM_KEYS`,
//! `GLUON_REV_BENCH_OPS` (ops per reader per cell for the `_e` cells,
//! `seek` and `switch`, default 20,000; `switch` runs a tenth of them),
//! `GLUON_REV_BENCH_READERS`, `GLUON_REV_BENCH_CELLS` (default every cell
//! the build has; `load` loads), `GLUON_REV_BENCH_CACHE`,
//! `GLUON_REV_BENCH_LABEL`, `GLUON_REV_BENCH_PASS` (echoed).
//!
//! Each row: `rev_bench row: label=.. pass=.. cell=.. readers=.. keys=..
//! cache=.. ops=.. ns_per_op=..` (`ns_per_entry` for the full walks,
//! `mb_per_s` for the uncached ones, `ns_per_switch` for `switch`).

#![allow(unexpected_cfgs)]

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimRng, StdFs};
use gluon_storage::{Db, IterOptions, Options};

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

/// Bytes of one entry's key and value.
const ENTRY_BYTES: u64 = 16 + 100;

#[cfg(not(gluon_bench_a))]
const DEFAULT_CELLS: &str = "scan_e,iter_e,fwd_e,rev_e,fwd_full,rev_full,fwd_full_uncached,\
                             rev_full_uncached,fwd_mem,rev_mem,seek,switch";
#[cfg(gluon_bench_a)]
const DEFAULT_CELLS: &str = "scan_e,iter_e,fwd_e,fwd_full,fwd_full_uncached,fwd_mem,seek";

struct Cfg {
    label: String,
    pass: u64,
    keys: u64,
    mem_keys: u64,
    ops: u64,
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
            label: env_str("GLUON_REV_BENCH_LABEL", "run"),
            pass: env_u64("GLUON_REV_BENCH_PASS", 1),
            keys: env_u64("GLUON_REV_BENCH_KEYS", 1_000_000),
            mem_keys: env_u64("GLUON_REV_BENCH_MEM_KEYS", 200_000),
            ops: env_u64("GLUON_REV_BENCH_OPS", 20_000),
            cache: env_u64("GLUON_REV_BENCH_CACHE", 8 << 20),
            readers: env_str("GLUON_REV_BENCH_READERS", "1,4,8")
                .split(',')
                .map(|s| s.trim().parse().expect("GLUON_REV_BENCH_READERS: numbers"))
                .collect(),
            cells: env_str("GLUON_REV_BENCH_CELLS", DEFAULT_CELLS)
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect(),
            root,
        }
    }

    fn store(&self) -> PathBuf {
        self.root.join(format!("rev-{}", self.keys))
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
    let mut rng = SimRng::new(0x048B_BE7C);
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

fn row(cfg: &Cfg, cell: &str, readers: usize, keys: u64, rest: &str) {
    println!(
        "rev_bench row: label={} pass={} cell={cell} readers={readers} keys={keys} cache={} {rest}",
        cfg.label, cfg.pass, cfg.cache
    );
}

/// A cell of `ops` ops per reader: warmed, timed, a row in ns/op.
fn per_op(cfg: &Cfg, cell: &str, readers: usize, db: &Db, op: &(dyn Fn(&mut SimRng) + Sync)) {
    timed(readers, cfg.ops, 0xA11, op);
    let secs = timed(readers, cfg.ops, 0xB22, op);
    let sources = {
        let s = db.shape();
        1 + s.imms
            + s.tables.first().copied().unwrap_or(0)
            + s.tables.iter().skip(1).filter(|&&n| n > 0).count()
    };
    row(
        cfg,
        cell,
        readers,
        cfg.keys,
        &format!(
            "ops={} sources={sources} ns_per_op={:.1}",
            cfg.ops,
            secs * 1e9 / cfg.ops as f64
        ),
    );
}

fn scan_e(cfg: &Cfg, readers: usize) {
    let db = open(StdFs::uncached(), &loaded(cfg), cfg.cache);
    let keys = cfg.keys;
    per_op(cfg, "scan_e", readers, &db, &|rng: &mut SimRng| {
        let r = db.scan(&key(rng.below(keys)), None, 100).unwrap();
        black_box(r.len());
    });
    db.close().unwrap();
}

/// `seek(random)` + 99 × `next` (`fwd_e`, and 048a's `iter_e`).
fn fwd_e(cfg: &Cfg, readers: usize, cell: &str) {
    let db = open(StdFs::uncached(), &loaded(cfg), cfg.cache);
    let keys = cfg.keys;
    per_op(cfg, cell, readers, &db, &|rng: &mut SimRng| {
        let mut it = db.iter(IterOptions::default()).unwrap();
        it.seek(&key(rng.below(keys))).unwrap();
        let mut n = 0usize;
        while it.valid() && n < 99 {
            black_box(it.value());
            it.next().unwrap();
            n += 1;
        }
        black_box(n);
    });
    db.close().unwrap();
}

#[cfg(not(gluon_bench_a))]
fn rev_e(cfg: &Cfg, readers: usize) {
    let db = open(StdFs::uncached(), &loaded(cfg), cfg.cache);
    let keys = cfg.keys;
    per_op(cfg, "rev_e", readers, &db, &|rng: &mut SimRng| {
        let mut it = db.iter(IterOptions::default()).unwrap();
        it.seek_for_prev(&key(rng.below(keys))).unwrap();
        let mut n = 0usize;
        while it.valid() && n < 99 {
            black_box(it.value());
            it.prev().unwrap();
            n += 1;
        }
        black_box(n);
    });
    db.close().unwrap();
}

/// `seek(random)` alone: the cost one switch must stay within twice of.
fn seek(cfg: &Cfg, readers: usize) {
    let db = open(StdFs::uncached(), &loaded(cfg), cfg.cache);
    let keys = cfg.keys;
    per_op(cfg, "seek", readers, &db, &|rng: &mut SimRng| {
        let mut it = db.iter(IterOptions::default()).unwrap();
        it.seek(&key(rng.below(keys))).unwrap();
        black_box(it.value());
    });
    db.close().unwrap();
}

#[cfg(not(gluon_bench_a))]
fn switch(cfg: &Cfg, readers: usize) {
    let db = open(StdFs::uncached(), &loaded(cfg), cfg.cache);
    let keys = cfg.keys;
    let ops = (cfg.ops / 10).max(1);
    let op = |rng: &mut SimRng| {
        let mut it = db.iter(IterOptions::default()).unwrap();
        it.seek(&key(rng.below(keys))).unwrap();
        for i in 0..1000 {
            if !it.valid() {
                it.seek(&key(rng.below(keys))).unwrap();
            }
            if i % 2 == 0 {
                it.next().unwrap();
            } else {
                it.prev().unwrap();
            }
            black_box(it.key());
        }
    };
    timed(readers, ops, 0xA11, &op);
    let secs = timed(readers, ops, 0xB22, &op);
    row(
        cfg,
        "switch",
        readers,
        cfg.keys,
        &format!(
            "ops={ops} switches_per_op=1000 ns_per_switch={:.1}",
            secs * 1e9 / (ops * 1000) as f64
        ),
    );
    db.close().unwrap();
}

/// A full walk of `db` forward or back; asserts `keys` entries.
fn walk(db: &Db, keys: u64, rev: bool) {
    let mut it = db.iter(IterOptions::default()).unwrap();
    let mut n = 0u64;
    if rev {
        reverse_walk(&mut it, &mut n);
    } else {
        it.seek_to_first().unwrap();
        while it.valid() {
            black_box(it.value());
            it.next().unwrap();
            n += 1;
        }
    }
    assert_eq!(n, keys);
}

#[cfg(not(gluon_bench_a))]
fn reverse_walk(it: &mut gluon_storage::DbIter<'_>, n: &mut u64) {
    it.seek_to_last().unwrap();
    while it.valid() {
        black_box(it.value());
        it.prev().unwrap();
        *n += 1;
    }
}

#[cfg(gluon_bench_a)]
fn reverse_walk(_: &mut gluon_storage::DbIter<'_>, _: &mut u64) {
    unreachable!("a reverse walk needs DbIter::prev (a B build)")
}

/// `fwd_full`/`rev_full` (cached: buffered `StdFs`, ns/entry) and their
/// `_uncached` twins (`StdFs::uncached()`, MB/s).
fn full(cfg: &Cfg, readers: usize, cell: &str) {
    let uncached = cell.ends_with("_uncached");
    let rev = cell.starts_with("rev");
    let fs: Arc<dyn Fs> = if uncached {
        StdFs::uncached()
    } else {
        Arc::new(StdFs)
    };
    let db = open(fs, &loaded(cfg), cfg.cache);
    let keys = cfg.keys;
    let op = |_: &mut SimRng| walk(&db, keys, rev);
    timed(readers, 1, 0xA11, &op);
    let secs = timed(readers, 1, 0xB22, &op);
    let rest = if uncached {
        format!(
            "entries={keys} mb_per_s={:.1}",
            (keys * ENTRY_BYTES * readers as u64) as f64 / secs / 1e6
        )
    } else {
        format!(
            "entries={keys} ns_per_entry={:.2}",
            secs * 1e9 / keys as f64
        )
    };
    row(cfg, cell, readers, keys, &rest);
    db.close().unwrap();
}

/// `fwd_mem`/`rev_mem`: a fresh store whose `mem_keys` entries stay in
/// the memtable; a full walk per reader, ns/entry.
fn mem(cfg: &Cfg, readers: usize, cell: &str) {
    let rev = cell == "rev_mem";
    let dir = cfg
        .root
        .join(format!("rev-mem-{}-{}-{cell}", cfg.label, cfg.pass));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut o = options(cfg.cache);
    o.memtable_bytes = 128 << 20;
    let db = Db::open(StdFs::uncached(), &dir, o).unwrap();
    let mut rng = SimRng::new(0x048B_3E30);
    let mut order: Vec<u64> = (0..cfg.mem_keys).collect();
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    for &i in &order {
        db.put(&key(i), &value(i)).unwrap();
    }
    let s = db.shape();
    assert!(
        s.tables.iter().all(|&n| n == 0) && s.imms == 0,
        "{cell}: the store is not memtable-resident: {s:?}"
    );
    let keys = cfg.mem_keys;
    let op = |_: &mut SimRng| walk(&db, keys, rev);
    timed(readers, 1, 0xA11, &op);
    let secs = timed(readers, 1, 0xB22, &op);
    row(
        cfg,
        cell,
        readers,
        keys,
        &format!(
            "entries={keys} ns_per_entry={:.2}",
            secs * 1e9 / keys as f64
        ),
    );
    db.close().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "benchmark: run with the maintainer's approval token"]
fn rev_bench_cells() {
    let cfg = Cfg::from_env();
    for cell in cfg.cells.clone() {
        if cell == "load" {
            load(&cfg);
            continue;
        }
        for &r in &cfg.readers {
            match cell.as_str() {
                "scan_e" => scan_e(&cfg, r),
                "iter_e" | "fwd_e" => fwd_e(&cfg, r, &cell),
                #[cfg(not(gluon_bench_a))]
                "rev_e" => rev_e(&cfg, r),
                "seek" => seek(&cfg, r),
                #[cfg(not(gluon_bench_a))]
                "switch" => switch(&cfg, r),
                "fwd_full" | "fwd_full_uncached" => full(&cfg, r, &cell),
                #[cfg(not(gluon_bench_a))]
                "rev_full" | "rev_full_uncached" => full(&cfg, r, &cell),
                "fwd_mem" => mem(&cfg, r, &cell),
                #[cfg(not(gluon_bench_a))]
                "rev_mem" => mem(&cfg, r, &cell),
                other => panic!("unknown cell {other}"),
            }
        }
    }
}
