//! Slice 047, "Speed proof" 1: the targeted microbenchmark of the get
//! path (`#[ignore]`; not a red test). **Builds against `52377eb`'s API**,
//! so the same file builds A (`52377eb`) and B (the slice head).
//!
//! Store: `GLUON_GETPATH_BENCH_KEYS` (default 1,000,000) keys of 16 B with
//! 100 B values, loaded once (cell `load`) through `StdFs::uncached()`
//! into `$GLUON_BENCH_DIR/getpath-<keys>` (a RAM disk, `the guidelines`),
//! flushed and compacted; marker `LOADED`.
//!
//! Cells, each at the readers of `GLUON_GETPATH_BENCH_READERS` (default
//! `1,4,8`), uniform random gets of present keys, a fresh open per reader
//! count, warmed by as many gets as the timed pass (another seed):
//!
//! - **`miss_cpu`** (the judge of every item): `Db` over [`MemReadFs`]:
//!   `StdFs` for everything, table reads served from an in-memory copy of
//!   each table file (no syscall), `io_clock` forwarded so the adaptive
//!   gate runs. An 8 MiB cache.
//! - **`miss_dev`**: `StdFs::uncached()`, an 8 MiB cache. With
//!   `GLUON_GETPATH_BENCH_PREAD_NS` set to `read_cost_bench`'s `4096x1`
//!   ns/read of the same pass, the row adds `non_pread_ns_per_op`:
//!   ns/get minus reads/get times that.
//! - **`hit`**: `StdFs` (buffered), a cache larger than the store's table
//!   bytes (the budget raised to hold it), warmed by a full scan and by
//!   one get of every key.
//!
//! ```sh
//! # A: 52377eb with this file copied in; B: this branch. Each built once.
//! A=...; B=...   # the test binaries, from `--no-run`
//! GLUON_GETPATH_BENCH_CELLS=load $B --ignored --nocapture --exact getpath_bench_cells
//! for pass in 1 2 3 4 5; do
//!   GLUON_GETPATH_BENCH_LABEL=A GLUON_GETPATH_BENCH_PASS=$pass $A --ignored --nocapture --exact getpath_bench_cells
//!   GLUON_GETPATH_BENCH_LABEL=B GLUON_GETPATH_BENCH_PASS=$pass $B --ignored --nocapture --exact getpath_bench_cells
//! done | grep 'getpath_bench row:'
//! ```
//!
//! Knobs: `GLUON_GETPATH_BENCH_KEYS`, `GLUON_GETPATH_BENCH_OPS` (gets per
//! reader per cell, default 200,000), `GLUON_GETPATH_BENCH_READERS`,
//! `GLUON_GETPATH_BENCH_CELLS` (default `miss_cpu,miss_dev,hit`; `load`
//! loads), `GLUON_GETPATH_BENCH_CACHE` (bytes, default 8 MiB),
//! `GLUON_GETPATH_BENCH_PREAD_NS`, `GLUON_GETPATH_BENCH_LABEL`,
//! `GLUON_GETPATH_BENCH_PASS` (echoed).
//!
//! Each row: `getpath_bench row: label=.. pass=.. cell=.. readers=..
//! keys=.. cache=.. ops=.. ns_per_op=.. mops=.. misses_per_op=..
//! allocs_per_op=.. [non_pread_ns_per_op=..]`: `ns_per_op` is wall time
//! per get per reader, `misses_per_op` the table file reads per get,
//! `allocs_per_op` the readers' heap allocations per get (the result is
//! one). Profile each timed cell separately (`the guidelines`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashMap;
use std::hint::black_box;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gluon_storage::db::Background;
use gluon_storage::fs::{
    BlockBuf, FileLock, Fs, IoClock, ReadableFile, SimRng, StdFs, WritableFile,
};
use gluon_storage::{Db, Options};

// ---------------------------------------------------------------------------
// Allocations per thread

struct Counting;

thread_local! {
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

fn count() {
    let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counter is a
// thread-local with a `const` initialiser, which never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocs() -> u64 {
    ALLOCS.with(Cell::get)
}

// ---------------------------------------------------------------------------
// Configuration

const ROW: &str = "getpath_bench row:";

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

struct Cfg {
    label: String,
    pass: u64,
    keys: u64,
    ops: u64,
    cache: u64,
    pread_ns: Option<f64>,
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
            label: env_str("GLUON_GETPATH_BENCH_LABEL", "run"),
            pass: env_u64("GLUON_GETPATH_BENCH_PASS", 1),
            keys: env_u64("GLUON_GETPATH_BENCH_KEYS", 1_000_000),
            ops: env_u64("GLUON_GETPATH_BENCH_OPS", 200_000),
            cache: env_u64("GLUON_GETPATH_BENCH_CACHE", 8 << 20),
            pread_ns: std::env::var("GLUON_GETPATH_BENCH_PREAD_NS").ok().map(|s| {
                s.trim()
                    .parse()
                    .expect("GLUON_GETPATH_BENCH_PREAD_NS: a number")
            }),
            readers: env_str("GLUON_GETPATH_BENCH_READERS", "1,4,8")
                .split(',')
                .map(|s| {
                    s.trim()
                        .parse()
                        .expect("GLUON_GETPATH_BENCH_READERS: numbers")
                })
                .collect(),
            cells: env_str("GLUON_GETPATH_BENCH_CELLS", "miss_cpu,miss_dev,hit")
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect(),
            root,
        }
    }

    fn store(&self) -> PathBuf {
        self.root.join(format!("getpath-{}", self.keys))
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

// ---------------------------------------------------------------------------
// MemReadFs and the read counter

/// `StdFs` for everything; table files (`*.gtb`) are read once at open
/// into memory and served from there. `io_clock` is the inner one's.
#[derive(Debug, Clone)]
struct MemReadFs {
    inner: Arc<dyn Fs>,
    files: Arc<Mutex<HashMap<PathBuf, Arc<Vec<u8>>>>>,
    reads: Arc<AtomicU64>,
}

impl MemReadFs {
    fn new(inner: Arc<dyn Fs>) -> MemReadFs {
        MemReadFs {
            inner,
            files: Arc::default(),
            reads: Arc::default(),
        }
    }
}

#[derive(Debug)]
struct MemFile {
    bytes: Arc<Vec<u8>>,
    reads: Arc<AtomicU64>,
}

impl ReadableFile for MemFile {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        let at = usize::try_from(offset).map_err(io::Error::other)?;
        let src = at
            .checked_add(buf.len())
            .and_then(|end| self.bytes.get(at..end))
            .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
        buf.copy_from_slice(src);
        Ok(())
    }
    // `read_block`: the trait's default, into the caller's spare.
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }
}

/// Counts table reads through `inner`.
#[derive(Debug)]
struct CountReader {
    inner: Arc<dyn ReadableFile>,
    reads: Arc<AtomicU64>,
}

impl ReadableFile for CountReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

/// How a cell's file system serves table files.
#[derive(Debug, Clone)]
struct BenchFs {
    inner: Arc<dyn Fs>,
    mem: Option<MemReadFs>,
    reads: Arc<AtomicU64>,
}

impl BenchFs {
    fn std(inner: Arc<dyn Fs>) -> BenchFs {
        BenchFs {
            inner,
            mem: None,
            reads: Arc::default(),
        }
    }
    fn mem() -> BenchFs {
        let inner: Arc<dyn Fs> = Arc::new(StdFs);
        let mem = MemReadFs::new(Arc::clone(&inner));
        let reads = Arc::clone(&mem.reads);
        BenchFs {
            inner,
            mem: Some(mem),
            reads,
        }
    }
}

impl Fs for BenchFs {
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
        if !table {
            return self.inner.open(path);
        }
        if let Some(m) = &self.mem {
            let bytes = {
                let mut files = m.files.lock().unwrap();
                match files.get(path) {
                    Some(b) => Arc::clone(b),
                    None => {
                        let b = Arc::new(m.inner.read_all(path)?);
                        files.insert(path.to_path_buf(), Arc::clone(&b));
                        b
                    }
                }
            };
            return Ok(Arc::new(MemFile {
                bytes,
                reads: Arc::clone(&m.reads),
            }));
        }
        Ok(Arc::new(CountReader {
            inner: self.inner.open(path)?,
            reads: Arc::clone(&self.reads),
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
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        self.inner.io_clock()
    }
}

// ---------------------------------------------------------------------------
// Cells

fn load(cfg: &Cfg) {
    let dir = cfg.store();
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut order: Vec<u64> = (0..cfg.keys).collect();
    let mut rng = SimRng::new(0x0047_BE7C);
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
        "no loaded store at {}: run the load cell first",
        dir.display()
    );
    dir
}

/// `readers` threads, `ops` uniform gets each: (seconds, allocations).
fn gets(db: &Db, keys: u64, readers: usize, ops: u64, seed: u64) -> (f64, u64) {
    let total = AtomicU64::new(0);
    let t = Instant::now();
    std::thread::scope(|s| {
        for r in 0..readers {
            let total = &total;
            s.spawn(move || {
                let mut rng = SimRng::new(seed ^ (r as u64).wrapping_mul(0x9E37_79B9));
                let mut k = Vec::with_capacity(16);
                let a0 = allocs();
                for _ in 0..ops {
                    let i = rng.below(keys);
                    k.clear();
                    std::io::Write::write_fmt(&mut k, format_args!("k{i:015}")).unwrap();
                    let v = db.get(&k).unwrap();
                    assert_eq!(v.as_ref().map(Vec::len), Some(100), "key {i}");
                    black_box(v);
                }
                total.fetch_add(allocs() - a0, Ordering::Relaxed);
            });
        }
    });
    (t.elapsed().as_secs_f64(), total.load(Ordering::Relaxed))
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

#[allow(clippy::too_many_arguments)]
fn row(cfg: &Cfg, cell: &str, readers: usize, cache: u64, secs: f64, reads: u64, allocs: u64) {
    let total = cfg.ops * readers as u64;
    let ns = secs * 1e9 / cfg.ops as f64;
    let rpo = reads as f64 / total as f64;
    let extra = match (cell, cfg.pread_ns) {
        ("miss_dev", Some(p)) => format!(" non_pread_ns_per_op={:.1}", ns - rpo * p),
        _ => String::new(),
    };
    println!(
        "{ROW} label={} pass={} cell={cell} readers={readers} keys={} cache={cache} ops={total} \
         ns_per_op={ns:.1} mops={:.3} misses_per_op={rpo:.4} allocs_per_op={:.3}{extra}",
        cfg.label,
        cfg.pass,
        cfg.keys,
        total as f64 / secs / 1e6,
        allocs as f64 / total as f64,
    );
}

fn read_cells(cfg: &Cfg) {
    let dir = loaded(cfg);
    for cell in &cfg.cells {
        for &r in &cfg.readers {
            let (fs, cache) = match cell.as_str() {
                "miss_cpu" => (BenchFs::mem(), cfg.cache),
                "miss_dev" => (BenchFs::std(StdFs::uncached()), cfg.cache),
                "hit" => (
                    BenchFs::std(Arc::new(StdFs)),
                    table_bytes(&dir) * 2 + (64 << 20),
                ),
                "load" => continue,
                other => panic!("unknown cell {other:?}"),
            };
            let reads = Arc::clone(&fs.reads);
            let db = Db::open(Arc::new(fs), &dir, options(cache)).unwrap();
            db.check_table_cache().unwrap();
            if cell == "hit" {
                warm_scan(&db);
                for i in 0..cfg.keys {
                    black_box(db.get(&key(i)).unwrap());
                }
            }
            gets(&db, cfg.keys, r, cfg.ops, 7);
            reads.store(0, Ordering::Relaxed);
            let (secs, allocs) = gets(&db, cfg.keys, r, cfg.ops, 3);
            row(
                cfg,
                cell,
                r,
                cache,
                secs,
                reads.load(Ordering::Relaxed),
                allocs,
            );
            db.close().unwrap();
        }
    }
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture and an approval token"]
fn getpath_bench_cells() {
    let cfg = Cfg::from_env();
    if cfg.cells.iter().any(|c| c == "load") {
        load(&cfg);
    }
    if cfg.cells.iter().any(|c| c != "load") {
        read_cells(&cfg);
    }
}
