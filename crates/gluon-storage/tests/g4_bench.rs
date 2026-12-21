//! Slice 043, acceptance 8: the targeted microbenchmark of `Db::get`
//! through the block cache (`#[ignore]`; not a red test). ns per `get` and
//! table reads per `get`, A (`main`) against B (this slice), interleaved.
//!
//! Cells, each at the readers of `GLUON_G4_BENCH_READERS` (default `1,8`):
//!
//! - `cached_get`: uniform random hits on a buffered `StdFs`, block cache
//!   larger than the store, warmed by one full scan (every page admitted:
//!   key pages `Protected`, run pages `Low` on B). Reads per op are 0; this
//!   measures the hit path and what the priorities cost it.
//! - `uncached_get`: uniform random gets through `StdFs::uncached()` with a
//!   block cache of `GLUON_G4_BENCH_CACHE_PCT` (default 5) percent of the
//!   store's table bytes, warmed by the same number of gets as the timed
//!   pass (another seed): misses read and verify pages and insert them,
//!   evicting (B: by priority). On the RAM disk this measures the read and
//!   insert path, not a device; reads per op is the cache's effect.
//! - `scan100_cold` (not in the default cells): `Db::scan` of 100 entries
//!   from a uniform random key, through the same uncached store and cache
//!   as `uncached_get`, warmed by as many scans; ops are a fiftieth of
//!   `GLUON_G4_BENCH_OPS` per reader. Reads per op are per scan.
//!
//! Uses only the `Db` API and options that exist at `main` `434e670`, so
//! the same file builds A. One store per value size, shared by A and B (the
//! slice changes no format): `$GLUON_BENCH_DIR/g4-<value>` (required: a RAM
//! disk, `the guidelines`), loaded once by the `fillrandom` cell (marker
//! `LOADED`), then compacted into one level.
//!
//! ```sh
//! # A: main 434e670 with this file copied in; B: this branch.
//! git worktree add $ram/a 434e670 && cp crates/gluon-storage/tests/g4_bench.rs $ram/a/crates/gluon-storage/tests/
//! (cd $ram/a && scripts/heavy cargo test -p gluon-storage --release --test g4_bench --no-run)
//! scripts/heavy cargo test -p gluon-storage --release --test g4_bench --no-run
//! for v in 100 1500; do
//!   GLUON_G4_BENCH_VALUE=$v GLUON_G4_BENCH_CELLS=fillrandom $B --ignored --nocapture --exact g4_bench_cells
//! done
//! for pass in 1 2 3; do for v in 100 1500; do
//!   GLUON_G4_BENCH_VALUE=$v GLUON_G4_BENCH_LABEL=A GLUON_G4_BENCH_PASS=$pass $A --ignored --nocapture --exact g4_bench_cells
//!   GLUON_G4_BENCH_VALUE=$v GLUON_G4_BENCH_LABEL=B GLUON_G4_BENCH_PASS=$pass $B --ignored --nocapture --exact g4_bench_cells
//! done; done | grep 'g4_bench row:'
//! ```
//!
//! Knobs: `GLUON_G4_BENCH_KEYS` (default 1,000,000), `GLUON_G4_BENCH_VALUE`
//! (bytes, default 100), `GLUON_G4_BENCH_OPS` (gets per reader per cell,
//! default 500,000; `uncached_get` runs a fifth), `GLUON_G4_BENCH_READERS`,
//! `GLUON_G4_BENCH_CELLS` (default `cached_get,uncached_get`; `fillrandom`
//! loads), `GLUON_G4_BENCH_CACHE_PCT`, `GLUON_G4_BENCH_LABEL` and
//! `GLUON_G4_BENCH_PASS` (echoed in the rows).
//!
//! Each row: `g4_bench row: label=.. pass=.. cell=.. readers=.. keys=..
//! value=.. cache=.. ops=.. ns_per_op=.. mops=.. reads_per_op=..`, where
//! `ns_per_op` is wall time per op per reader (one reader's mean latency),
//! `mops` the aggregate throughput, and `reads_per_op` the table file reads
//! (`read_exact_at` and `read_block` calls on `*.gtb`) per `get`.

use std::hint::black_box;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use gluon_storage::db::Background;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimRng, StdFs, WritableFile};
use gluon_storage::{Db, Options};

const ROW: &str = "g4_bench row:";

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
    // The cached cell holds the whole store: above the default budget.
    o.memory_budget = 1 << 40;
    o
}

// ---------------------------------------------------------------------------
// A wrapper `Fs` that counts table reads (one relaxed add per read).

#[derive(Debug, Clone)]
struct CountFs {
    inner: Arc<dyn Fs>,
    reads: Arc<AtomicU64>,
}

#[derive(Debug)]
struct CountReader {
    inner: Arc<dyn ReadableFile>,
    reads: Option<Arc<AtomicU64>>,
}

impl CountReader {
    fn note(&self) {
        if let Some(r) = &self.reads {
            r.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl ReadableFile for CountReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.note();
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.note();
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
            reads: table.then(|| Arc::clone(&self.reads)),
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
    vlen: usize,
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
            label: env_str("GLUON_G4_BENCH_LABEL", "run"),
            pass: env_u64("GLUON_G4_BENCH_PASS", 1),
            keys: env_u64("GLUON_G4_BENCH_KEYS", 1_000_000),
            vlen: env_u64("GLUON_G4_BENCH_VALUE", 100) as usize,
            ops: env_u64("GLUON_G4_BENCH_OPS", 500_000),
            cache_pct: env_u64("GLUON_G4_BENCH_CACHE_PCT", 5),
            readers: env_str("GLUON_G4_BENCH_READERS", "1,8")
                .split(',')
                .map(|s| s.trim().parse().expect("GLUON_G4_BENCH_READERS: numbers"))
                .collect(),
            cells: env_str("GLUON_G4_BENCH_CELLS", "cached_get,uncached_get")
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect(),
            root,
        }
    }

    fn store(&self) -> PathBuf {
        self.root.join(format!("g4-{}-{}", self.vlen, self.keys))
    }

    #[allow(clippy::too_many_arguments)]
    fn row(&self, cell: &str, readers: usize, cache: u64, ops: u64, secs: f64, reads: u64) {
        let total = ops * readers as u64;
        println!(
            "{ROW} label={} pass={} cell={cell} readers={readers} keys={} value={} cache={cache} \
             ops={total} ns_per_op={:.1} mops={:.3} reads_per_op={:.4}",
            self.label,
            self.pass,
            self.keys,
            self.vlen,
            secs * 1e9 / ops as f64,
            total as f64 / secs / 1e6,
            reads as f64 / total as f64
        );
    }
}

/// Every key once, in a random order; then `compact_all`.
fn fillrandom(cfg: &Cfg) {
    let dir = cfg.store();
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut order: Vec<u64> = (0..cfg.keys).collect();
    let mut rng = SimRng::new(0x6734_6265);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let db = Db::open(Arc::new(StdFs), &dir, options(8 << 20, Background::Threads)).unwrap();
    for &i in &order {
        db.put(&key(i), &value(i, cfg.vlen)).unwrap();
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

/// Bytes of the store's table files.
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
    let (keys, vlen) = (cfg.keys, cfg.vlen);
    let t = Instant::now();
    std::thread::scope(|s| {
        for r in 0..readers {
            s.spawn(move || {
                let mut rng = SimRng::new(seed ^ (r as u64).wrapping_mul(0x9E37_79B9));
                for _ in 0..ops {
                    let v = db.get(&key(rng.below(keys))).unwrap();
                    assert_eq!(v.as_ref().map(Vec::len), Some(vlen));
                    black_box(v);
                }
            });
        }
    });
    t.elapsed().as_secs_f64()
}

/// `readers` threads, each running `ops` scans of 100 entries from uniform
/// random keys.
fn scans(db: &Db, cfg: &Cfg, readers: usize, ops: u64, seed: u64) -> f64 {
    let keys = cfg.keys;
    let t = Instant::now();
    std::thread::scope(|s| {
        for r in 0..readers {
            s.spawn(move || {
                let mut rng = SimRng::new(seed ^ (r as u64).wrapping_mul(0x9E37_79B9));
                for _ in 0..ops {
                    let got = db.scan(&key(rng.below(keys)), None, 100).unwrap();
                    assert!(!got.is_empty());
                    black_box(got);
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
        match cell.as_str() {
            "cached_get" => {
                let cache = 4u64 << 30;
                let fs = CountFs {
                    inner: Arc::new(StdFs),
                    reads: Arc::clone(&reads),
                };
                let db = Db::open(Arc::new(fs), &dir, options(cache, Background::Inline)).unwrap();
                warm_scan(&db);
                for &r in &cfg.readers {
                    reads.store(0, Ordering::Relaxed);
                    let secs = gets(&db, cfg, r, cfg.ops, 1);
                    cfg.row(cell, r, cache, cfg.ops, secs, reads.load(Ordering::Relaxed));
                }
                db.close().unwrap();
            }
            "uncached_get" => {
                let cache = table_bytes(&dir) * cfg.cache_pct / 100;
                let ops = cfg.ops / 5;
                for &r in &cfg.readers {
                    // A fresh store per reader count, warmed by its own
                    // gets: the cache's steady state for this shape.
                    let fs = CountFs {
                        inner: StdFs::uncached(),
                        reads: Arc::clone(&reads),
                    };
                    let db =
                        Db::open(Arc::new(fs), &dir, options(cache, Background::Inline)).unwrap();
                    db.check_table_cache().unwrap();
                    gets(&db, cfg, r, ops, 7);
                    reads.store(0, Ordering::Relaxed);
                    let secs = gets(&db, cfg, r, ops, 3);
                    cfg.row(cell, r, cache, ops, secs, reads.load(Ordering::Relaxed));
                    db.close().unwrap();
                }
            }
            "scan100_cold" => {
                // maintainer ruling 3: a seek to a random key plus 100
                // entries through the same uncached store and 5% cache as
                // `uncached_get` (scans admit run pages `Low` on B).
                let cache = table_bytes(&dir) * cfg.cache_pct / 100;
                let ops = cfg.ops / 50;
                for &r in &cfg.readers {
                    let fs = CountFs {
                        inner: StdFs::uncached(),
                        reads: Arc::clone(&reads),
                    };
                    let db =
                        Db::open(Arc::new(fs), &dir, options(cache, Background::Inline)).unwrap();
                    db.check_table_cache().unwrap();
                    scans(&db, cfg, r, ops, 11);
                    reads.store(0, Ordering::Relaxed);
                    let secs = scans(&db, cfg, r, ops, 13);
                    cfg.row(cell, r, cache, ops, secs, reads.load(Ordering::Relaxed));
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
fn g4_bench_cells() {
    let cfg = Cfg::from_env();
    if cfg.cells.iter().any(|c| c == "fillrandom") {
        fillrandom(&cfg);
    }
    if cfg.cells.iter().any(|c| c != "fillrandom") {
        read_cells(&cfg);
    }
}
