//! Slice 044a, §6 "A/B microbenchmark": `Db::get` through the block cache
//! (`#[ignore]`; not a red test). ns per `get`, table reads per `get` and
//! KiB read per `get`, A (`main`) against B (this slice), interleaved.
//!
//! **Builds against `main`'s API**, so the same file builds A and B. The
//! reader gap: A has none; B runs at its default, `g` = 1. The B-only
//! cells at `g` = 4 come from a **separate B build with the cfg
//! `gluon_g5_gap`**, which sets `Options::read_gap_pages` from
//! `GLUON_G5_BENCH_GAP` (A is never built with it; without it the file
//! does not name the field). Rows print `gap=default` or `gap=<g>`.
//!
//! Cells, each at the readers of `GLUON_G5_BENCH_READERS` (default
//! `1,4,8`):
//!
//! - `cached_get`: uniform random hits on a buffered `StdFs`, a block cache
//!   larger than the store, warmed by one full scan. Reads per op are 0.
//! - `uncached_get`: uniform random gets through `StdFs::uncached()` with a
//!   block cache of `GLUON_G5_BENCH_CACHE_PCT` (default 5) percent of the
//!   store's table bytes, warmed by as many gets as the timed pass (another
//!   seed); a fresh open per reader count. Reads per op and KiB per op are
//!   the cache's and the read path's effect.
//!
//! Values (`GLUON_G5_BENCH_VALUE`): `100`, `1500` or `mixed` (every fourth
//! value 700 B, the rest 100 B). One store per value shape, shared by A
//! and B (the slice changes no format at `g` = 1): `$GLUON_BENCH_DIR/g5-<value>-<keys>`
//! (a RAM disk, `the guidelines`), loaded once by the `fillrandom` cell (marker
//! `LOADED`), then compacted into one level.
//!
//! ```sh
//! # A: main with this file copied in; B: this branch; B4: this branch with the cfg.
//! git worktree add $ram/a main && cp crates/gluon-storage/tests/g5_bench.rs $ram/a/crates/gluon-storage/tests/
//! (cd $ram/a && scripts/heavy cargo test -p gluon-storage --release --test g5_bench --no-run)
//! scripts/heavy cargo test -p gluon-storage --release --test g5_bench --no-run
//! RUSTFLAGS='--cfg gluon_g5_gap' CARGO_TARGET_DIR=$ram/target-b4 \
//!   scripts/heavy cargo test -p gluon-storage --release --test g5_bench --no-run
//! for v in 100 1500 mixed; do
//!   GLUON_G5_BENCH_VALUE=$v GLUON_G5_BENCH_CELLS=fillrandom $B --ignored --nocapture --exact g5_bench_cells
//! done
//! for pass in 1 2 3 4 5; do for v in 100 1500 mixed; do
//!   GLUON_G5_BENCH_VALUE=$v GLUON_G5_BENCH_LABEL=A GLUON_G5_BENCH_PASS=$pass $A --ignored --nocapture --exact g5_bench_cells
//!   GLUON_G5_BENCH_VALUE=$v GLUON_G5_BENCH_LABEL=B GLUON_G5_BENCH_PASS=$pass $B --ignored --nocapture --exact g5_bench_cells
//!   GLUON_G5_BENCH_VALUE=$v GLUON_G5_BENCH_LABEL=B4 GLUON_G5_BENCH_GAP=4 GLUON_G5_BENCH_CELLS=uncached_get \
//!     GLUON_G5_BENCH_PASS=$pass $B4 --ignored --nocapture --exact g5_bench_cells
//! done; done | grep 'g5_bench row:'
//! ```
//!
//! Knobs: `GLUON_G5_BENCH_KEYS` (default 1,000,000), `GLUON_G5_BENCH_VALUE`,
//! `GLUON_G5_BENCH_OPS` (gets per reader per cell, default 500,000;
//! `uncached_get` runs a fifth), `GLUON_G5_BENCH_READERS`,
//! `GLUON_G5_BENCH_CELLS` (default `cached_get,uncached_get`; `fillrandom`
//! loads), `GLUON_G5_BENCH_CACHE_PCT`, `GLUON_G5_BENCH_LABEL`,
//! `GLUON_G5_BENCH_PASS` (echoed), and with the cfg `GLUON_G5_BENCH_GAP`.
//!
//! Each row: `g5_bench row: label=.. pass=.. gap=.. cell=.. readers=.. keys=..
//! value=.. cache=.. ops=.. ns_per_op=.. mops=.. reads_per_op=.. kib_per_op=..`,
//! where `ns_per_op` is wall time per op per reader, `mops` the aggregate
//! throughput, `reads_per_op` the table file reads (`read_exact_at` and
//! `read_block` calls on `*.gtb`) per `get`, and `kib_per_op` the bytes
//! they moved. Profile each timed cell separately (`the guidelines`).

#![allow(unexpected_cfgs)]

use std::hint::black_box;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use gluon_storage::db::Background;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimRng, StdFs, WritableFile};
use gluon_storage::{Db, Options};

const ROW: &str = "g5_bench row:";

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

/// The value shape: a fixed length, or `mixed`.
#[derive(Clone, Copy)]
enum Shape {
    Fixed(usize),
    Mixed,
}

impl Shape {
    fn parse(s: &str) -> Shape {
        match s {
            "mixed" => Shape::Mixed,
            n => Shape::Fixed(n.parse().expect("GLUON_G5_BENCH_VALUE: 100, 1500 or mixed")),
        }
    }

    fn len(self, i: u64) -> usize {
        match self {
            Shape::Fixed(n) => n,
            Shape::Mixed => {
                if i.is_multiple_of(4) {
                    700
                } else {
                    100
                }
            }
        }
    }

    fn name(self) -> String {
        match self {
            Shape::Fixed(n) => n.to_string(),
            Shape::Mixed => "mixed".to_owned(),
        }
    }
}

fn value(i: u64, len: usize) -> Vec<u8> {
    let mut v = format!("value{i:013}").into_bytes();
    v.resize(len, (i % 251) as u8);
    v
}

/// The reader gap this build sets: none without the cfg.
#[cfg(not(gluon_g5_gap))]
fn set_gap(_o: &mut Options) -> String {
    "default".to_owned()
}

/// The reader gap this build sets: `GLUON_G5_BENCH_GAP` (default 1).
#[cfg(gluon_g5_gap)]
fn set_gap(o: &mut Options) -> String {
    let g = env_u64("GLUON_G5_BENCH_GAP", 1);
    o.read_gap_pages = u8::try_from(g).expect("GLUON_G5_BENCH_GAP: 0..=63");
    g.to_string()
}

fn options(cache: u64, background: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 20;
    o.wal_segment_bytes = 64 << 20;
    o.table_bytes = 64 << 20;
    o.sync_writes = false;
    o.block_cache_bytes = cache;
    o.background = background;
    o.memory_budget = 1 << 40;
    o
}

// ---------------------------------------------------------------------------
// A wrapper `Fs` that counts table reads and bytes (relaxed adds).

#[derive(Debug, Clone)]
struct CountFs {
    inner: Arc<dyn Fs>,
    reads: Arc<AtomicU64>,
    bytes: Arc<AtomicU64>,
}

#[derive(Debug)]
struct CountReader {
    inner: Arc<dyn ReadableFile>,
    fs: Option<CountFs>,
}

impl CountReader {
    fn note(&self, len: usize) {
        if let Some(f) = &self.fs {
            f.reads.fetch_add(1, Ordering::Relaxed);
            f.bytes.fetch_add(len as u64, Ordering::Relaxed);
        }
    }
}

impl ReadableFile for CountReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.note(buf.len());
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.note(len);
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for CountFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let table = path.extension().is_some_and(|e| e == "gtb");
        Ok(Arc::new(CountReader {
            inner: self.inner.open(path)?,
            fs: table.then(|| self.clone()),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
}

// ---------------------------------------------------------------------------

struct Cfg {
    label: String,
    pass: u64,
    keys: u64,
    shape: Shape,
    ops: u64,
    cache_pct: u64,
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
            label: env_str("GLUON_G5_BENCH_LABEL", "run"),
            pass: env_u64("GLUON_G5_BENCH_PASS", 1),
            keys: env_u64("GLUON_G5_BENCH_KEYS", 1_000_000),
            shape: Shape::parse(&env_str("GLUON_G5_BENCH_VALUE", "100")),
            ops: env_u64("GLUON_G5_BENCH_OPS", 500_000),
            cache_pct: env_u64("GLUON_G5_BENCH_CACHE_PCT", 5),
            readers: env_str("GLUON_G5_BENCH_READERS", "1,4,8")
                .split(',')
                .map(|s| s.trim().parse().expect("GLUON_G5_BENCH_READERS: numbers"))
                .collect(),
            cells: env_str("GLUON_G5_BENCH_CELLS", "cached_get,uncached_get")
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect(),
            root,
        }
    }

    fn store(&self) -> PathBuf {
        self.root
            .join(format!("g5-{}-{}", self.shape.name(), self.keys))
    }

    #[allow(clippy::too_many_arguments)]
    fn row(
        &self,
        gap: &str,
        cell: &str,
        readers: usize,
        cache: u64,
        ops: u64,
        secs: f64,
        reads: u64,
        bytes: u64,
    ) {
        let total = ops * readers as u64;
        println!(
            "{ROW} label={} pass={} gap={gap} cell={cell} readers={readers} keys={} value={} \
             cache={cache} ops={total} ns_per_op={:.1} mops={:.3} reads_per_op={:.4} \
             kib_per_op={:.3}",
            self.label,
            self.pass,
            self.keys,
            self.shape.name(),
            secs * 1e9 / ops as f64,
            total as f64 / secs / 1e6,
            reads as f64 / total as f64,
            bytes as f64 / 1024.0 / total as f64
        );
    }
}

/// Every key once, in a random order; then `compact_all`.
fn fillrandom(cfg: &Cfg) {
    let dir = cfg.store();
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut order: Vec<u64> = (0..cfg.keys).collect();
    let mut rng = SimRng::new(0x6735_6265);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let db = Db::open(Arc::new(StdFs), &dir, options(8 << 20, Background::Threads)).unwrap();
    for &i in &order {
        db.put(&key(i), &value(i, cfg.shape.len(i))).unwrap();
    }
    db.flush().unwrap();
    db.compact_all().unwrap();
    let shape = db.shape();
    db.close().unwrap();
    std::fs::write(dir.join("LOADED"), b"").unwrap();
    println!(
        "loaded {}: tables per level {:?}, {} table bytes",
        dir.display(),
        shape.tables,
        table_bytes(&dir)
    );
}

fn table_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "gtb"))
        .map(|e| e.metadata().unwrap().len())
        .sum()
}

fn loaded(cfg: &Cfg) -> PathBuf {
    let dir = cfg.store();
    assert!(
        dir.join("LOADED").exists(),
        "no loaded store at {}: run the fillrandom cell first",
        dir.display()
    );
    dir
}

/// `readers` threads, each running `ops` gets of uniform random keys.
fn gets(db: &Db, cfg: &Cfg, readers: usize, ops: u64, seed: u64) -> f64 {
    let (keys, shape) = (cfg.keys, cfg.shape);
    let t = Instant::now();
    std::thread::scope(|s| {
        for r in 0..readers {
            s.spawn(move || {
                let mut rng = SimRng::new(seed ^ (r as u64).wrapping_mul(0x9E37_79B9));
                for _ in 0..ops {
                    let i = rng.below(keys);
                    let v = db.get(&key(i)).unwrap();
                    assert_eq!(v.as_ref().map(Vec::len), Some(shape.len(i)));
                    black_box(v);
                }
            });
        }
    });
    t.elapsed().as_secs_f64()
}

fn warm_scan(db: &Db) {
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
    for cell in &cfg.cells {
        let reads = Arc::new(AtomicU64::new(0));
        let bytes = Arc::new(AtomicU64::new(0));
        let count_fs = |inner: Arc<dyn Fs>| CountFs {
            inner,
            reads: Arc::clone(&reads),
            bytes: Arc::clone(&bytes),
        };
        let reset = || {
            reads.store(0, Ordering::Relaxed);
            bytes.store(0, Ordering::Relaxed);
        };
        match cell.as_str() {
            "cached_get" => {
                let cache = 4u64 << 30;
                let mut o = options(cache, Background::Inline);
                let gap = set_gap(&mut o);
                let db = Db::open(Arc::new(count_fs(Arc::new(StdFs))), &dir, o).unwrap();
                warm_scan(&db);
                for &r in &cfg.readers {
                    reset();
                    let secs = gets(&db, cfg, r, cfg.ops, 1);
                    cfg.row(
                        &gap,
                        cell,
                        r,
                        cache,
                        cfg.ops,
                        secs,
                        reads.load(Ordering::Relaxed),
                        bytes.load(Ordering::Relaxed),
                    );
                }
                db.close().unwrap();
            }
            "uncached_get" => {
                let cache = table_bytes(&dir) * cfg.cache_pct / 100;
                let ops = cfg.ops / 5;
                for &r in &cfg.readers {
                    let mut o = options(cache, Background::Inline);
                    let gap = set_gap(&mut o);
                    let db = Db::open(Arc::new(count_fs(StdFs::uncached())), &dir, o).unwrap();
                    db.check_table_cache().unwrap();
                    gets(&db, cfg, r, ops, 7);
                    reset();
                    let secs = gets(&db, cfg, r, ops, 3);
                    cfg.row(
                        &gap,
                        cell,
                        r,
                        cache,
                        ops,
                        secs,
                        reads.load(Ordering::Relaxed),
                        bytes.load(Ordering::Relaxed),
                    );
                    db.close().unwrap();
                }
            }
            "fillrandom" => {}
            other => panic!("unknown cell {other:?}"),
        }
    }
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture and an approval token"]
fn g5_bench_cells() {
    let cfg = Cfg::from_env();
    if cfg.cells.iter().any(|c| c == "fillrandom") {
        fillrandom(&cfg);
    }
    if cfg.cells.iter().any(|c| c != "fillrandom") {
        read_cells(&cfg);
    }
}
