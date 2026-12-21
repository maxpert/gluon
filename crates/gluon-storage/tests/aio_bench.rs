//! Slice 046, §9 "Targeted microbenchmark" (`#[ignore]`; not a red test):
//! the adaptive I/O gate, `adaptive_io` off (A) against on (B),
//! interleaved in one process, at least 5 passes, judged by the per-pass
//! ratio B / A. 1M keys on the RAM disk; every store is loaded once,
//! through `StdFs::uncached()` (§14: a buffered load leaves table pages in
//! the macOS file cache, and `F_NOCACHE` reads of them then cost about
//! 1 µs instead of the device's 9.3 to 10 µs).
//!
//! Cells (`GLUON_AIO_BENCH_CELLS`, default all but `load`):
//!
//! - `gate_cost`: ns per uncontended acquire and release, the two clock
//!   reads included: one thread reading through a `GatedFs` over a file
//!   system whose reads do nothing (with `StdFs`'s clock), against the same
//!   reads ungated. Then `H` (the hand-off, `IoStats::handoff_ns`) under
//!   contention: 8 threads at `force_limits(4, 4)`, and 8 threads adaptive.
//! - `uncached_get`: uniform random `get`s through `StdFs::uncached()`,
//!   block cache at `GLUON_AIO_BENCH_CACHE_PCT` (default 5) percent of the
//!   store's table bytes, at readers `GLUON_AIO_BENCH_READERS` (default
//!   `1,4,8`), values `GLUON_AIO_BENCH_VALUES` (default `100,1500`). Rows:
//!   ns/op (wall time per op per reader), p99, table reads per op, and the
//!   gate's `T`, `B`, `g`, `P_c`, waits/op and time-averaged in flight. For
//!   1.5 KB values also static `g` = 1 and `g` = 4 (`adaptive_io = false`,
//!   `read_gap_pages` 1 and 4) against adaptive `g`.
//! - `compact_all`: uncached `get`s at 4 readers while a `compact_all` runs
//!   (each pass first overwrites a fifth of the keys and flushes, so there
//!   is work): foreground ops/s and p99, and compaction MB/s (table bytes
//!   written during the call).
//! - `load`: loads the stores that are missing (marker file `LOADED`).
//!
//! Stores: `$GLUON_BENCH_DIR/aio-<value>-<keys>` (and `-compact` for the
//! `compact_all` cell, which rewrites it), 16-byte keys, random order,
//! settled by one `compact_all`.
//!
//! ```sh
//! scripts/heavy cargo test -p gluon-storage --release --test aio_bench --no-run
//! GLUON_AIO_BENCH_CELLS=load $BIN --ignored --nocapture --exact aio_bench_cells
//! $BIN --ignored --nocapture --exact aio_bench_cells | grep 'aio_bench '
//! ```
//!
//! Every run of this file is a benchmark run and needs the maintainer's
//! token (`GLUON_RUN_APPROVAL`), built binary or not. Profile each timed
//! cell: run the binary under a sampling profiler (`sample`, or `samply`
//! where installed) with `GLUON_AIO_BENCH_CELLS=<cell>`,
//! `GLUON_AIO_BENCH_READERS=<n>`, `GLUON_AIO_BENCH_VALUES=<v>` and
//! `GLUON_AIO_BENCH_MODES=off` or `on`.
//!
//! Knobs: `GLUON_AIO_BENCH_KEYS` (default 1,000,000),
//! `GLUON_AIO_BENCH_OPS` (gets per reader per cell, default 200,000),
//! `GLUON_AIO_BENCH_PASSES` (default 5), `GLUON_AIO_BENCH_MODES` (default
//! `off,on`; each pass alternates which runs first).
//!
//! Rows: `aio_bench row: pass=.. cell=.. mode=.. value=.. readers=.. ops=..
//! ns_per_op=.. p99_ns=.. kops=.. reads_per_op=.. T=.. B=.. g=.. Pc=..
//! waits_per_op=.. in_flight_avg=..`; then `aio_bench ratio: cell=..
//! value=.. readers=.. pass=.. on_over_off=..` per pass; at the end
//! `aio_bench check15: value=1500 readers=.. median_on_over_off=..
//! verdict=..` for readers 1, 4 and 8 (§15: no slower than `off`; the test
//! fails if a cell's median ratio is below 0.98).

mod aio_util;

use std::collections::BTreeMap;
use std::hint::black_box;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Instant;

use gluon_storage::db::Background;
use gluon_storage::fs::gate::{ControlConfig, GatedFs, IoStats};
use gluon_storage::fs::{
    BlockBuf, FileLock, Fs, IoClock, ReadableFile, SimRng, StdFs, WritableFile,
};
use gluon_storage::{Db, Options};

use aio_util::{CountingFs, knob};

fn list(name: &str, default: &str) -> Vec<String> {
    std::env::var(name)
        .unwrap_or_else(|_| default.to_string())
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn bench_dir() -> PathBuf {
    std::env::var("GLUON_BENCH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("gluon-bench"))
}

fn key(i: u64) -> [u8; 16] {
    let mut k = [0u8; 16];
    k[..8].copy_from_slice(&i.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    k[8..].copy_from_slice(&i.to_be_bytes());
    k
}

fn value(i: u64, len: usize, tag: u64) -> Vec<u8> {
    let mut v = vec![0u8; len];
    let mut x = (i ^ tag.rotate_left(17)).wrapping_mul(0xBF58_476D_1CE4_E5B9) | 1;
    for b in v.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = x as u8;
    }
    v
}

fn store_path(value: usize, keys: u64, suffix: &str) -> PathBuf {
    bench_dir().join(format!("aio-{value}-{keys}{suffix}"))
}

/// §15: the budget holds the cache. The default 256 MiB budget fits its
/// default 8 MiB cache; the bench's cache (5% of the 1.5 KB store is about
/// 78 MB) is added on top, so every other share keeps its default size.
fn opts(adaptive: bool, gap: u8, cache: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.background = Background::Threads;
    o.memory_budget += cache;
    o.block_cache_bytes = cache;
    o.adaptive_io = adaptive;
    o.read_gap_pages = gap;
    o
}

/// Loads `keys` keys of `value` bytes in random order through
/// `StdFs::uncached()`, settles with `compact_all`, and marks it.
fn load(path: &Path, keys: u64, value_len: usize) {
    if path.join("LOADED").exists() {
        return;
    }
    let _ = std::fs::remove_dir_all(path);
    let t = Instant::now();
    let db = Db::open(StdFs::uncached(), path, opts(true, 1, 8 << 20)).unwrap();
    let mut order: Vec<u64> = (0..keys).collect();
    let mut rng = SimRng::new(1);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    for &i in &order {
        db.put(&key(i), &value(i, value_len, 0)).unwrap();
    }
    db.compact_all().unwrap();
    db.close().unwrap();
    std::fs::write(path.join("LOADED"), b"").unwrap();
    eprintln!(
        "aio_bench load: {} keys of {value_len} B in {:.1} s",
        keys,
        t.elapsed().as_secs_f64()
    );
}

fn table_bytes(path: &Path) -> u64 {
    std::fs::read_dir(path)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".gtb"))
        .map(|e| e.metadata().unwrap().len())
        .sum()
}

fn p99(mut v: Vec<u64>) -> u64 {
    if v.is_empty() {
        return 0;
    }
    v.sort_unstable();
    v[(v.len() * 99).div_ceil(100).max(1) - 1]
}

struct Row {
    ns_per_op: f64,
    p99_ns: u64,
    kops: f64,
    reads_per_op: f64,
    io: IoStats,
    ops: u64,
}

fn print_row(pass: u64, cell: &str, mode: &str, value: usize, readers: usize, r: &Row) {
    let s = &r.io;
    let waits = (s.fg.waits + s.bg.waits) as f64 / r.ops.max(1) as f64;
    println!(
        "aio_bench row: pass={pass} cell={cell} mode={mode} value={value} readers={readers} \
         ops={} ns_per_op={:.0} p99_ns={} kops={:.1} reads_per_op={:.3} T={} B={} g={} Pc={} \
         waits_per_op={waits:.4} in_flight_avg={:.2} mode_now={:?} xmax={:.0} lmin={}",
        r.ops,
        r.ns_per_op,
        r.p99_ns,
        r.kops,
        r.reads_per_op,
        s.target,
        s.bg_cap,
        s.gap,
        s.compaction_read_pages,
        s.fg.in_flight_avg,
        s.mode,
        s.xmax_per_s,
        s.lmin_ns[0],
    );
}

/// `readers` threads of uniform random gets on `db`, `ops` each.
fn gets(db: &Arc<Db>, keys: u64, readers: usize, ops: u64, seed: u64) -> (f64, u64, f64) {
    let t = Instant::now();
    let hs: Vec<_> = (0..readers)
        .map(|r| {
            let db = Arc::clone(db);
            thread::spawn(move || {
                let mut rng = SimRng::new(seed ^ ((r as u64 + 1) * 0x1234_5678));
                let mut lat = Vec::with_capacity(ops as usize);
                let t0 = Instant::now();
                for _ in 0..ops {
                    let i = rng.below(keys);
                    let s = Instant::now();
                    black_box(db.get(&key(i)).unwrap());
                    lat.push(s.elapsed().as_nanos() as u64);
                }
                (t0.elapsed().as_nanos() as f64 / ops as f64, lat)
            })
        })
        .collect();
    let mut ns = 0.0;
    let mut all = Vec::new();
    for h in hs {
        let (n, lat) = h.join().unwrap();
        ns += n;
        all.extend(lat);
    }
    let total = (readers as u64 * ops) as f64;
    let kops = total / t.elapsed().as_secs_f64() / 1e3;
    (ns / readers as f64, p99(all), kops)
}

/// Returns the pass's `on / off` throughput ratio when both ran.
fn uncached_get(pass: u64, value_len: usize, readers: usize, modes: &[String]) -> Option<f64> {
    let keys = knob("GLUON_AIO_BENCH_KEYS", 1_000_000);
    let ops = knob("GLUON_AIO_BENCH_OPS", 200_000);
    let path = store_path(value_len, keys, "");
    assert!(
        path.join("LOADED").exists(),
        "{}: not loaded",
        path.display()
    );
    let cache = table_bytes(&path) * knob("GLUON_AIO_BENCH_CACHE_PCT", 5) / 100;
    let mut cases: Vec<(&str, bool, u8)> = vec![("off", false, 1), ("on", true, 1)];
    if value_len >= 1500 {
        cases.push(("off-g4", false, 4));
    }
    if pass.is_multiple_of(2) {
        cases.reverse();
    }
    let mut kops = BTreeMap::new();
    for (mode, adaptive, gap) in cases {
        if !modes.iter().any(|m| mode.starts_with(m.as_str())) {
            continue;
        }
        let cfs = CountingFs::new(StdFs::uncached());
        let db = Arc::new(Db::open(cfs.arc(), &path, opts(adaptive, gap, cache)).unwrap());
        // Warm-up: as many gets as the timed pass, another seed.
        gets(&db, keys, readers, ops, 0xA0 + pass);
        let before = cfs.counts.snap();
        let (ns, p, k) = gets(&db, keys, readers, ops, 0xB0 + pass);
        let reads = cfs.counts.snap().minus(&before).table_reads;
        let total = readers as u64 * ops;
        let row = Row {
            ns_per_op: ns,
            p99_ns: p,
            kops: k,
            reads_per_op: reads as f64 / total as f64,
            io: db.io_stats(),
            ops: total,
        };
        let label = if mode == "off" && value_len >= 1500 {
            "off-g1"
        } else {
            mode
        };
        print_row(pass, "uncached_get", label, value_len, readers, &row);
        kops.insert(mode, k);
        Arc::try_unwrap(db).unwrap().close().unwrap();
    }
    let (a, b) = (kops.get("off")?, kops.get("on")?);
    println!(
        "aio_bench ratio: cell=uncached_get value={value_len} readers={readers} pass={pass} \
         on_over_off={:.4}",
        b / a
    );
    Some(b / a)
}

/// §15's check: the 1.5 KB `uncached_get` cells at readers 1, 4 and 8 are
/// no slower with the controller on than off. Judged on the median of the
/// per-pass ratios, at 0.98 or more (the 2% §15 allows the other cells;
/// one pass's noise does not decide). Prints one row per cell, then fails
/// if any cell is slower.
fn check_15(ratios: &BTreeMap<(usize, usize), Vec<f64>>) {
    let mut slower = Vec::new();
    for readers in [1usize, 4, 8] {
        let Some(r) = ratios.get(&(1500, readers)) else {
            println!("aio_bench check15: value=1500 readers={readers} not run");
            continue;
        };
        let mut v = r.clone();
        v.sort_by(f64::total_cmp);
        let median = v[v.len() / 2];
        let ok = median >= 0.98;
        println!(
            "aio_bench check15: value=1500 readers={readers} passes={} median_on_over_off={median:.4} \
             min={:.4} max={:.4} verdict={}",
            v.len(),
            v[0],
            v[v.len() - 1],
            if ok { "ok" } else { "SLOWER" }
        );
        if !ok {
            slower.push((readers, median));
        }
    }
    assert!(
        slower.is_empty(),
        "§15: 1.5 KB uncached_get is slower with adaptive_io on: {slower:?} (readers, median on/off)"
    );
}

fn compact_cell(pass: u64, value_len: usize, modes: &[String]) {
    let keys = knob("GLUON_AIO_BENCH_KEYS", 1_000_000);
    let path = store_path(value_len, keys, "-compact");
    assert!(
        path.join("LOADED").exists(),
        "{}: not loaded",
        path.display()
    );
    let cache = table_bytes(&path) / 20;
    let readers = 4;
    let mut order = vec![("off", false), ("on", true)];
    if pass.is_multiple_of(2) {
        order.reverse();
    }
    let mut kops = BTreeMap::new();
    for (mode, adaptive) in order {
        if !modes.iter().any(|m| m == mode) {
            continue;
        }
        let cfs = CountingFs::new(StdFs::uncached());
        let db = Arc::new(Db::open(cfs.arc(), &path, opts(adaptive, 1, cache)).unwrap());
        let mut rng = SimRng::new(0xC0 + pass);
        for _ in 0..keys / 5 {
            let i = rng.below(keys);
            db.put(&key(i), &value(i, value_len, pass)).unwrap();
        }
        db.flush().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let hs: Vec<_> = (0..readers)
            .map(|r| {
                let (db, stop) = (Arc::clone(&db), Arc::clone(&stop));
                thread::spawn(move || {
                    let mut rng = SimRng::new(0xD0 ^ r as u64);
                    let mut lat = Vec::new();
                    while !stop.load(Ordering::Relaxed) {
                        let i = rng.below(keys);
                        let s = Instant::now();
                        black_box(db.get(&key(i)).unwrap());
                        lat.push(s.elapsed().as_nanos() as u64);
                    }
                    lat
                })
            })
            .collect();
        let before = cfs.counts.table_append_bytes.load(Ordering::SeqCst);
        let t = Instant::now();
        db.compact_all().unwrap();
        let secs = t.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        let mut all = Vec::new();
        for h in hs {
            all.extend(h.join().unwrap());
        }
        let n = all.len() as u64;
        let written = cfs.counts.table_append_bytes.load(Ordering::SeqCst) - before;
        let k = n as f64 / secs / 1e3;
        let s = db.io_stats();
        println!(
            "aio_bench row: pass={pass} cell=compact_all mode={mode} value={value_len} \
             readers={readers} ops={n} kops={k:.1} p99_ns={} compact_s={secs:.2} \
             compact_mb_s={:.1} written_mb={:.1} T={} B={} g={} Pc={} waits_per_op={:.4} \
             promotions={}",
            p99(all),
            written as f64 / secs / 1e6,
            written as f64 / 1e6,
            s.target,
            s.bg_cap,
            s.gap,
            s.compaction_read_pages,
            (s.fg.waits + s.bg.waits) as f64 / n.max(1) as f64,
            s.promotions,
        );
        for r in db.io_trace() {
            println!("aio_bench trace: pass={pass} mode={mode} {r:?}");
        }
        kops.insert(mode, k);
        Arc::try_unwrap(db).unwrap().close().unwrap();
    }
    if let (Some(a), Some(b)) = (kops.get("off"), kops.get("on")) {
        println!(
            "aio_bench ratio: cell=compact_all value={value_len} readers={readers} pass={pass} \
             on_over_off={:.4}",
            b / a
        );
    }
}

// ---------------------------------------------------------------------------
// gate_cost

/// A file system whose reads do nothing, with `StdFs`'s clock.
#[derive(Debug)]
struct NullFs {
    clock: Option<Arc<dyn IoClock>>,
}

#[derive(Debug)]
struct NullRead;

impl ReadableFile for NullRead {
    fn read_exact_at(&self, _offset: u64, buf: &mut [u8]) -> io::Result<()> {
        black_box(buf);
        Ok(())
    }
    fn read_block(
        &self,
        _offset: u64,
        _len: usize,
        spare: Option<BlockBuf>,
    ) -> io::Result<BlockBuf> {
        spare.ok_or_else(|| io::Error::other("no spare"))
    }
    fn len(&self) -> u64 {
        1 << 30
    }
}

impl Fs for NullFs {
    fn create_dir_all(&self, _: &Path) -> io::Result<()> {
        Ok(())
    }
    fn create(&self, _: &Path) -> io::Result<Box<dyn WritableFile>> {
        Err(io::Error::other("read-only"))
    }
    fn open(&self, _: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(Arc::new(NullRead))
    }
    fn rename(&self, _: &Path, _: &Path) -> io::Result<()> {
        Ok(())
    }
    fn remove(&self, _: &Path) -> io::Result<()> {
        Ok(())
    }
    fn list(&self, _: &Path) -> io::Result<Vec<String>> {
        Ok(Vec::new())
    }
    fn sync_dir(&self, _: &Path) -> io::Result<()> {
        Ok(())
    }
    fn exists(&self, _: &Path) -> bool {
        true
    }
    fn nonce(&self) -> u64 {
        0
    }
    fn lock(&self, _: &Path) -> io::Result<Box<dyn FileLock>> {
        Err(io::Error::other("no lock"))
    }
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        self.clock.clone()
    }
}

fn gate_cost(pass: u64) {
    let n = knob("GLUON_AIO_BENCH_GATE_OPS", 10_000_000);
    let null = Arc::new(NullFs {
        clock: StdFs.io_clock(),
    });
    let path = Path::new("/x/000001.gtb");
    let raw = null.open(path).unwrap();
    let g = Arc::new(GatedFs::new(null.clone(), ControlConfig::default()));
    let gated = g.open(path).unwrap();
    let mut buf = [0u8; 64];
    let time = |f: &dyn ReadableFile, buf: &mut [u8]| {
        let t = Instant::now();
        for i in 0..n {
            f.read_exact_at(i, buf).unwrap();
        }
        t.elapsed().as_nanos() as f64 / n as f64
    };
    let (a, b) = if pass.is_multiple_of(2) {
        let b = time(&*gated, &mut buf);
        (time(&*raw, &mut buf), b)
    } else {
        let a = time(&*raw, &mut buf);
        (a, time(&*gated, &mut buf))
    };
    println!(
        "aio_bench row: pass={pass} cell=gate_cost ungated_ns={a:.2} gated_ns={b:.2} \
         acquire_release_ns={:.2}",
        b - a
    );
    for (label, limits) in [("forced-4-4", Some((4, 4))), ("adaptive", None)] {
        let g = Arc::new(GatedFs::new(null.clone(), ControlConfig::default()));
        g.force_limits(limits);
        let per = n / 8;
        let t = Instant::now();
        let hs: Vec<_> = (0..8)
            .map(|_| {
                let g = Arc::clone(&g);
                thread::spawn(move || {
                    let f = g.open(path).unwrap();
                    let mut buf = [0u8; 64];
                    for i in 0..per {
                        f.read_exact_at(i, &mut buf).unwrap();
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        let ns = t.elapsed().as_nanos() as f64 / per as f64;
        let s = g.stats();
        println!(
            "aio_bench row: pass={pass} cell=gate_contended limits={label} threads=8 \
             ns_per_op={ns:.1} handoff_ns={} waits={} T={} B={} mode={:?}",
            s.handoff_ns, s.fg.waits, s.target, s.bg_cap, s.mode
        );
    }
}

#[test]
#[ignore = "benchmark: needs the maintainer's run token"]
fn aio_bench_cells() {
    let cells = list(
        "GLUON_AIO_BENCH_CELLS",
        "gate_cost,uncached_get,compact_all",
    );
    let values: Vec<usize> = list("GLUON_AIO_BENCH_VALUES", "100,1500")
        .iter()
        .map(|v| v.parse().unwrap())
        .collect();
    let readers: Vec<usize> = list("GLUON_AIO_BENCH_READERS", "1,4,8")
        .iter()
        .map(|v| v.parse().unwrap())
        .collect();
    let modes = list("GLUON_AIO_BENCH_MODES", "off,on");
    let passes = knob("GLUON_AIO_BENCH_PASSES", 5);
    let keys = knob("GLUON_AIO_BENCH_KEYS", 1_000_000);
    println!(
        "aio_bench meta: keys={keys} values={values:?} readers={readers:?} passes={passes} \
         dir={}",
        bench_dir().display()
    );
    if cells.iter().any(|c| c == "load") {
        for &v in &values {
            load(&store_path(v, keys, ""), keys, v);
            load(&store_path(v, keys, "-compact"), keys, v);
        }
        return;
    }
    let mut ratios: BTreeMap<(usize, usize), Vec<f64>> = BTreeMap::new();
    for pass in 1..=passes {
        if cells.iter().any(|c| c == "gate_cost") {
            gate_cost(pass);
        }
        for &v in &values {
            if cells.iter().any(|c| c == "uncached_get") {
                for &r in &readers {
                    if let Some(x) = uncached_get(pass, v, r, &modes) {
                        ratios.entry((v, r)).or_default().push(x);
                    }
                }
            }
            if cells.iter().any(|c| c == "compact_all") {
                compact_cell(pass, v, &modes);
            }
        }
    }
    if cells.iter().any(|c| c == "uncached_get") && values.contains(&1500) {
        check_15(&ratios);
    }
}
