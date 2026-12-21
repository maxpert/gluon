//! Slice 050, "Speed and memory proof" 1: the targeted microbenchmark of
//! paged metadata (`#[ignore]`; not a red test; run only with an approval
//! token). Builds against `main`'s API plus the red commit's
//! `Options::metadata_limit` and `meta_page_share`, so the `resident` cells
//! build A (`main` with the red commit's stubs) and B (the slice head).
//!
//! Store: `GLUON_META_BENCH_KEYS` (default 1,000,000) keys of 16 B with
//! 100 B values, `table_bytes` 16 MiB, `compact_all` (about 8 tables in
//! one level, `index_levels` 2), loaded once (cell `load`) through
//! `StdFs::uncached()` into `$GLUON_BENCH_DIR/meta-<keys>` (a RAM disk).
//!
//! Cells, each at the readers of `GLUON_META_BENCH_READERS` (default
//! `1,4,8`), uniform gets of present keys, a fresh open per reader count,
//! warmed by as many gets as the timed pass (another seed); an 8 MiB cache,
//! `meta_page_share` 50, entry cache off. `M` is `metadata.live` of the
//! store opened at an unlimited share; `S` the sum of the shell charges
//! (`Db::table_charges` at `M / 2`).
//!
//! | Cell | File system | Metadata limit | Cache |
//! |---|---|---|---|
//! | `resident_cpu` | `MemReadFs` (047's: tables in memory, CPU only) | unlimited | 8 MiB |
//! | `resident_dev` | `StdFs::uncached()` | unlimited | 8 MiB |
//! | `paged_2x` | `MemReadFs` | `M / 2` | 8 MiB |
//! | `paged_shells` | `MemReadFs` | `S + 64 KiB` | 8 MiB |
//! | `paged_cold` | `MemReadFs` | `M / 2` | 64 pages |
//!
//! (`paged_2x_dev`, `paged_shells_dev`, `paged_cold_dev`: the same on
//! `StdFs::uncached()`.)
//!
//! Each row: `meta_bench row: label=.. pass=.. cell=.. readers=.. keys=..
//! limit=.. cache=.. ops=.. ns_per_op=.. mops=.. reads_per_op=..
//! bytes_per_op=.. meta_page_reads_per_op=.. full_loads=.. promotions=..
//! demotions=.. allocs_per_op=..`: the `TableCacheStats` deltas over the
//! timed pass. Peak RSS: run each cell alone under `/usr/bin/time -l`
//! (the test binary holds no other store).
//!
//! The open time of `g3a_open`-style opens (item T's keep rule) is cell
//! `open`: `Db::open` plus `check_table_cache` of the store at an unlimited
//! share, `GLUON_META_BENCH_OPS / 1000` times (at least 5), median ns.
//!
//! ```sh
//! GLUON_META_BENCH_CELLS=load $B --ignored --nocapture --exact meta_bench_cells
//! for pass in 1 2 3 4 5; do
//!   GLUON_META_BENCH_LABEL=A GLUON_META_BENCH_PASS=$pass GLUON_META_BENCH_CELLS=resident_cpu,open $A --ignored --nocapture --exact meta_bench_cells
//!   GLUON_META_BENCH_LABEL=B GLUON_META_BENCH_PASS=$pass $B --ignored --nocapture --exact meta_bench_cells
//! done | grep 'meta_bench row:'
//! ```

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

const ROW: &str = "meta_bench row:";

/// Bytes the table reads returned, every reader.
static BYTES: AtomicU64 = AtomicU64::new(0);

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
    readers: Vec<usize>,
    cells: Vec<String>,
    root: PathBuf,
}

impl Cfg {
    fn from_env() -> Cfg {
        let root = std::env::var_os("GLUON_BENCH_DIR")
            .map(PathBuf::from)
            .expect(
                "GLUON_BENCH_DIR must name a directory on a RAM disk (the guidelines: benchmark data \
             never touches the SSD)",
            );
        let list = |name: &str, default: &str| -> Vec<String> {
            env_str(name, default)
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect()
        };
        Cfg {
            label: env_str("GLUON_META_BENCH_LABEL", "run"),
            pass: env_u64("GLUON_META_BENCH_PASS", 1),
            keys: env_u64("GLUON_META_BENCH_KEYS", 1_000_000),
            ops: env_u64("GLUON_META_BENCH_OPS", 200_000),
            readers: list("GLUON_META_BENCH_READERS", "1,4,8")
                .iter()
                .map(|s| s.parse().expect("GLUON_META_BENCH_READERS: numbers"))
                .collect(),
            cells: list(
                "GLUON_META_BENCH_CELLS",
                "resident_cpu,resident_dev,paged_2x,paged_shells,paged_cold",
            ),
            root,
        }
    }

    fn store(&self) -> PathBuf {
        self.root.join(format!("meta-{}", self.keys))
    }
}

/// The spec's store: 16 MiB tables, an 8 MiB cache (or `cache`),
/// `meta_page_share` 50, entry cache off; the metadata share capped at
/// `limit` (`Options::metadata_limit`, slice 050).
fn options(cache: u64, limit: Option<u64>) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 20;
    o.wal_segment_bytes = 64 << 20;
    o.table_bytes = 16 << 20;
    o.sync_writes = false;
    o.block_cache_bytes = cache;
    o.entry_cache_share = 0;
    o.background = Background::Inline;
    o.memory_budget = 1 << 30;
    o.meta_page_share = 50;
    o.metadata_limit = limit;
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
        BYTES.fetch_add(buf.len() as u64, Ordering::Relaxed);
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
        BYTES.fetch_add(buf.len() as u64, Ordering::Relaxed);
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(len as u64, Ordering::Relaxed);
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
    fn mem_arc() -> Arc<dyn Fs> {
        Arc::new(BenchFs::mem())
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
    let mut rng = SimRng::new(0x0050_BE7C);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let mut o = options(8 << 20, None);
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

/// `M` and `S` of the store (see the module documentation).
fn shares(dir: &Path) -> (u64, u64) {
    let db = Db::open(BenchFs::mem_arc(), dir, options(8 << 20, None)).unwrap();
    db.check_table_cache().unwrap();
    let m = db.memory_usage().metadata.live;
    db.close().unwrap();
    let db = Db::open(BenchFs::mem_arc(), dir, options(8 << 20, Some(m / 2))).unwrap();
    db.check_table_cache().unwrap();
    let n = db.table_charges().len() as u64;
    let shell = db
        .table_charges()
        .iter()
        .filter(|c| c.form == gluon_storage::table_cache::TableForm::Shell)
        .map(|c| c.charge)
        .max()
        .expect("no shell at M / 2");
    db.close().unwrap();
    (m, shell * n)
}

fn open_cell(cfg: &Cfg, dir: &Path) {
    let n = (cfg.ops / 1000).max(5);
    let mut ns: Vec<u128> = (0..n)
        .map(|_| {
            let t = Instant::now();
            let db = Db::open(BenchFs::mem_arc(), dir, options(8 << 20, None)).unwrap();
            db.check_table_cache().unwrap();
            let e = t.elapsed().as_nanos();
            db.close().unwrap();
            e
        })
        .collect();
    ns.sort_unstable();
    println!(
        "{ROW} label={} pass={} cell=open keys={} opens={n} median_open_ns={}",
        cfg.label,
        cfg.pass,
        cfg.keys,
        ns[ns.len() / 2]
    );
}

fn read_cells(cfg: &Cfg) {
    let dir = loaded(cfg);
    let paged = cfg.cells.iter().any(|c| c.starts_with("paged"));
    let (m, s) = if paged { shares(&dir) } else { (0, 0) };
    let cold = 64 * (gluon_storage::cache::PAGE_CHARGE + gluon_storage::cache::ENTRY_OVERHEAD);
    for cell in &cfg.cells {
        if cell == "load" {
            continue;
        }
        if cell == "open" {
            open_cell(cfg, &dir);
            continue;
        }
        let (base, dev) = match cell.strip_suffix("_dev") {
            Some(b) => (b, true),
            None => (cell.strip_suffix("_cpu").unwrap_or(cell), false),
        };
        let (limit, cache) = match base {
            "resident" => (None, 8 << 20),
            "paged_2x" => (Some(m / 2), 8 << 20),
            "paged_shells" => (Some(s + (64 << 10)), 8 << 20),
            "paged_cold" => (Some(m / 2), cold),
            other => panic!("unknown cell {other:?}"),
        };
        for &r in &cfg.readers {
            let fs = if dev {
                BenchFs::std(StdFs::uncached())
            } else {
                BenchFs::mem()
            };
            let reads = Arc::clone(&fs.reads);
            let db = Db::open(Arc::new(fs), &dir, options(cache, limit)).unwrap();
            db.check_table_cache().unwrap();
            gets(&db, cfg.keys, r, cfg.ops, 7);
            reads.store(0, Ordering::Relaxed);
            BYTES.store(0, Ordering::Relaxed);
            let a = db.table_cache_stats();
            let (secs, allocs) = gets(&db, cfg.keys, r, cfg.ops, 3);
            let b = db.table_cache_stats();
            let total = cfg.ops * r as u64;
            let per = |x: u64| x as f64 / total as f64;
            println!(
                "{ROW} label={} pass={} cell={cell} readers={r} keys={} limit={} cache={cache} \
                 ops={total} ns_per_op={:.1} mops={:.3} reads_per_op={:.4} bytes_per_op={:.1} \
                 meta_page_reads_per_op={:.4} full_loads={} promotions={} demotions={} \
                 allocs_per_op={:.3}",
                cfg.label,
                cfg.pass,
                cfg.keys,
                limit.map_or("none".to_string(), |l| l.to_string()),
                secs * 1e9 / cfg.ops as f64,
                total as f64 / secs / 1e6,
                per(reads.load(Ordering::Relaxed)),
                per(BYTES.load(Ordering::Relaxed)),
                per(b.meta_page_reads - a.meta_page_reads),
                b.full_loads - a.full_loads,
                b.promotions - a.promotions,
                b.demotions - a.demotions,
                per(allocs),
            );
            db.close().unwrap();
        }
    }
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture and an approval token"]
fn meta_bench_cells() {
    let cfg = Cfg::from_env();
    if cfg.cells.iter().any(|c| c == "load") {
        load(&cfg);
    }
    if cfg.cells.iter().any(|c| c != "load") {
        read_cells(&cfg);
    }
}
