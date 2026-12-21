//! Slice 054, "Speed proof" 1 (spec §5.1): the targeted microbenchmark of
//! the wired frame arena (`#[ignore]`; not a red test). `getpath_bench`'s
//! `miss_dev` cell (point misses through `StdFs::uncached()`, an 8 MiB
//! cache, uniform gets of present keys), run with `Options::wire_frames`
//! on and off on the same binary, interleaved, at 1/4/8 readers.
//! (`getpath_bench` builds against `52377eb`'s API, which has no
//! `wire_frames`, so the arms live here.)
//!
//! Store: `GLUON_WIRED_BENCH_KEYS` (default 1,000,000) keys of 16 B with
//! 100 B values, loaded once (cell `load`) through `StdFs::uncached()`
//! into `$GLUON_BENCH_DIR/wired-<keys>` (a RAM disk, `the guidelines`), flushed
//! and compacted; marker `LOADED`.
//!
//! ```sh
//! B=...   # the test binary, from `--no-run`
//! GLUON_WIRED_BENCH_CELLS=load $B --ignored --nocapture --exact wired_frames_bench_cells
//! for pass in 1 2 3; do
//!   GLUON_WIRED_BENCH_PASS=$pass $B --ignored --nocapture --exact wired_frames_bench_cells
//! done | grep 'wired_frames_bench row:'
//! ```
//!
//! Each pass runs every reader count, both arms back to back (the order
//! alternates with the pass), a fresh open each, warmed by as many gets as
//! the timed run (another seed). Knobs: `GLUON_WIRED_BENCH_KEYS`,
//! `GLUON_WIRED_BENCH_OPS` (gets per reader, default 200,000),
//! `GLUON_WIRED_BENCH_READERS` (default `1,4,8`), `GLUON_WIRED_BENCH_CACHE`
//! (bytes, default 8 MiB), `GLUON_WIRED_BENCH_CELLS` (`load`, `run`;
//! default `run`), `GLUON_WIRED_BENCH_PASS` (echoed; its parity orders the
//! arms).
//!
//! Each row: `wired_frames_bench row: pass=.. wire=on|off readers=..
//! keys=.. cache=.. ops=.. ns_per_op=.. kops=.. reads_per_s=..
//! misses_per_op=.. wired=.. wired_bytes=.. fallbacks=..`: `ns_per_op` is
//! wall time per get per reader, `reads_per_s` the table file reads per
//! second of the timed run (the device-read rate the gate judges).

use std::hint::black_box;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use gluon_storage::db::Background;
use gluon_storage::fs::{
    BlockBuf, FileLock, Fs, IoClock, ReadableFile, SimRng, StdFs, WritableFile,
};
use gluon_storage::{Db, Options};

const ROW: &str = "wired_frames_bench row:";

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
    pass: u64,
    keys: u64,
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
            pass: env_u64("GLUON_WIRED_BENCH_PASS", 1),
            keys: env_u64("GLUON_WIRED_BENCH_KEYS", 1_000_000),
            ops: env_u64("GLUON_WIRED_BENCH_OPS", 200_000),
            cache: env_u64("GLUON_WIRED_BENCH_CACHE", 8 << 20),
            readers: env_str("GLUON_WIRED_BENCH_READERS", "1,4,8")
                .split(',')
                .map(|s| {
                    s.trim()
                        .parse()
                        .expect("GLUON_WIRED_BENCH_READERS: numbers")
                })
                .collect(),
            cells: env_str("GLUON_WIRED_BENCH_CELLS", "run")
                .split(',')
                .map(|s| s.trim().to_owned())
                .collect(),
            root,
        }
    }

    fn store(&self) -> PathBuf {
        self.root.join(format!("wired-{}", self.keys))
    }
}

fn options(cache: u64, wire: bool) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 20;
    o.wal_segment_bytes = 64 << 20;
    o.table_bytes = 64 << 20;
    o.sync_writes = false;
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    o.memory_budget = (1 << 30) + cache;
    o.wire_frames = wire;
    o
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

/// `inner`, counting the reads of table files (`*.gtb`).
#[derive(Debug, Clone)]
struct CountFs {
    inner: Arc<dyn Fs>,
    reads: Arc<AtomicU64>,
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
        let f = self.inner.open(path)?;
        if !path.extension().is_some_and(|e| e == "gtb") {
            return Ok(f);
        }
        Ok(Arc::new(CountReader {
            inner: f,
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

fn load(cfg: &Cfg) {
    let dir = cfg.store();
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut order: Vec<u64> = (0..cfg.keys).collect();
    let mut rng = SimRng::new(0x0054_BE7C);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let mut o = options(8 << 20, true);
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

/// `readers` threads, `ops` uniform gets each: seconds.
fn gets(db: &Db, keys: u64, readers: usize, ops: u64, seed: u64) -> f64 {
    let t = Instant::now();
    std::thread::scope(|s| {
        for r in 0..readers {
            s.spawn(move || {
                let mut rng = SimRng::new(seed ^ (r as u64).wrapping_mul(0x9E37_79B9));
                let mut k = Vec::with_capacity(16);
                for _ in 0..ops {
                    let i = rng.below(keys);
                    k.clear();
                    std::io::Write::write_fmt(&mut k, format_args!("k{i:015}")).unwrap();
                    let v = db.get(&k).unwrap();
                    assert_eq!(v.as_ref().map(Vec::len), Some(100), "key {i}");
                    black_box(v);
                }
            });
        }
    });
    t.elapsed().as_secs_f64()
}

fn run(cfg: &Cfg) {
    let dir = cfg.store();
    assert!(
        dir.join("LOADED").exists(),
        "no loaded store at {}: run the load cell first",
        dir.display()
    );
    let arms: [bool; 2] = if cfg.pass % 2 == 1 {
        [true, false]
    } else {
        [false, true]
    };
    for &r in &cfg.readers {
        for wire in arms {
            let fs = CountFs {
                inner: StdFs::uncached(),
                reads: Arc::default(),
            };
            let reads = Arc::clone(&fs.reads);
            let db = Db::open(Arc::new(fs), &dir, options(cfg.cache, wire)).unwrap();
            db.check_table_cache().unwrap();
            gets(&db, cfg.keys, r, cfg.ops, 7);
            reads.store(0, Ordering::Relaxed);
            let secs = gets(&db, cfg.keys, r, cfg.ops, 3);
            let n = reads.load(Ordering::Relaxed);
            let st = db.frame_stats();
            let total = cfg.ops * r as u64;
            println!(
                "{ROW} pass={} wire={} readers={r} keys={} cache={} ops={total} \
                 ns_per_op={:.1} kops={:.1} reads_per_s={:.0} misses_per_op={:.4} wired={} \
                 wired_bytes={} fallbacks={}",
                cfg.pass,
                if wire { "on" } else { "off" },
                cfg.keys,
                cfg.cache,
                secs * 1e9 / cfg.ops as f64,
                total as f64 / secs / 1e3,
                n as f64 / secs,
                n as f64 / total as f64,
                st.wired,
                st.wired_bytes,
                st.fallbacks,
            );
            db.close().unwrap();
        }
    }
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture and an approval token"]
fn wired_frames_bench_cells() {
    let cfg = Cfg::from_env();
    if cfg.cells.iter().any(|c| c == "load") {
        load(&cfg);
    }
    if cfg.cells.iter().any(|c| c == "run") {
        run(&cfg);
    }
}
