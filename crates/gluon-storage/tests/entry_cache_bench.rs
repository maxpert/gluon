//! Slice 025, acceptance 5 (measurement; reports only, not a gate), as
//! the slice's "Resume" section sets it: 1M keys first, the same total
//! cache bytes with the entry cache's share at 0% and at 20%.
//!
//! - **Device reads per op** on a YCSB C-like workload: zipfian reads
//!   (constant 0.99, ranks scrambled over the key space as YCSB's
//!   `ScrambledZipfianGenerator` does) over 1M keys of 100-byte values.
//!   A device read is one table read through the `Fs` on an uncached
//!   `StdFs` (direct I/O), counted by a wrapper.
//! - **Cached hot `get` ns/op**: gets cycling over the 1,000 hottest keys,
//!   after warming them, at each share.
//!
//! The total cache defaults to 20 MiB, not the Resume's 8 MiB: 20% of
//! 8 MiB is 1.6 MiB, under the 4 MiB floor of design 04 §4.6, which open
//! refuses. 20 MiB at 20% is the smallest total that keeps the 20% share
//! legal (open question in the slice report). The Resume also names
//! `gluon-bench` YCSB C as the harness, with readers 1, 4 and 8 and a
//! profiled run; this file is the slice-owned fallback, single reader.
//!
//! ```sh
//! GLUON_RUN_APPROVAL=<token> GLUON_EC_BENCH=1 GLUON_BENCH_DIR=$ram/bench \
//!   scripts/heavy cargo test -p gluon-storage --release --test entry_cache_bench -- --ignored --nocapture
//! ```
//!
//! Opt-in twice: `#[ignore]`, and `GLUON_EC_BENCH=1`. The store lives under
//! `$GLUON_BENCH_DIR` (required: a RAM disk, `the guidelines`), in
//! `entry-cache-<keys>`, loaded once (marker file `LOADED`) and kept.
//! Knobs: `GLUON_EC_BENCH_KEYS` (1,000,000), `GLUON_EC_BENCH_OPS`
//! (1,000,000 measured, after as many warm-up ops),
//! `GLUON_EC_BENCH_CACHE_MIB` (20), `GLUON_EC_BENCH_SHARES` (`0,20`).
//!
//! Wall-clock time is used only for the ns/op figures, which nothing
//! asserts.

mod entry_cache_util;

use std::fmt;
use std::hint::black_box;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use entry_cache_util::env_u64;
use gluon_storage::db::Background;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimRng, StdFs, WritableFile};
use gluon_storage::{Db, Options, WriteBatch};

const VALUE: usize = 100;
const HOT: u64 = 1000;

// ---------------------------------------------------------------------------
// A counting Fs

struct CountFs {
    inner: Arc<dyn Fs>,
    reads: Arc<AtomicU64>,
}

impl fmt::Debug for CountFs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CountFs")
    }
}

struct CountFile {
    inner: Arc<dyn ReadableFile>,
    reads: Option<Arc<AtomicU64>>,
}

impl fmt::Debug for CountFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CountFile")
    }
}

impl CountFile {
    fn count(&self) {
        if let Some(r) = &self.reads {
            r.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl ReadableFile for CountFile {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.count();
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.count();
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

impl Fs for CountFs {
    fn create_dir_all(&self, p: &Path) -> io::Result<()> {
        self.inner.create_dir_all(p)
    }
    fn create_dir(&self, p: &Path) -> io::Result<()> {
        self.inner.create_dir(p)
    }
    fn remove_dir(&self, p: &Path) -> io::Result<()> {
        self.inner.remove_dir(p)
    }
    fn create(&self, p: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(p)
    }
    fn open(&self, p: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let table = p.extension().is_some_and(|e| e == "gtb");
        Ok(Arc::new(CountFile {
            inner: self.inner.open(p)?,
            reads: table.then(|| Arc::clone(&self.reads)),
        }))
    }
    fn rename(&self, a: &Path, b: &Path) -> io::Result<()> {
        self.inner.rename(a, b)
    }
    fn remove(&self, p: &Path) -> io::Result<()> {
        self.inner.remove(p)
    }
    fn list(&self, d: &Path) -> io::Result<Vec<String>> {
        self.inner.list(d)
    }
    fn sync_dir(&self, d: &Path) -> io::Result<()> {
        self.inner.sync_dir(d)
    }
    fn exists(&self, p: &Path) -> bool {
        self.inner.exists(p)
    }
    fn sync_file(&self, p: &Path) -> io::Result<()> {
        self.inner.sync_file(p)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, p: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(p)
    }
    fn lock_existing(&self, p: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(p)
    }
}

// ---------------------------------------------------------------------------
// YCSB's scrambled zipfian

/// YCSB's `ZipfianGenerator` over `0..n` with constant `theta`.
struct Zipf {
    n: u64,
    theta: f64,
    alpha: f64,
    zetan: f64,
    eta: f64,
}

fn zeta(n: u64, theta: f64) -> f64 {
    (1..=n).map(|i| 1.0 / (i as f64).powf(theta)).sum()
}

impl Zipf {
    fn new(n: u64, theta: f64) -> Zipf {
        let zetan = zeta(n, theta);
        let zeta2 = zeta(2, theta);
        Zipf {
            n,
            theta,
            alpha: 1.0 / (1.0 - theta),
            zetan,
            eta: (1.0 - (2.0 / n as f64).powf(1.0 - theta)) / (1.0 - zeta2 / zetan),
        }
    }

    fn next(&self, rng: &mut SimRng) -> u64 {
        let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let uz = u * self.zetan;
        if uz < 1.0 {
            return 0;
        }
        if uz < 1.0 + 0.5f64.powf(self.theta) {
            return 1;
        }
        let r = (self.n as f64 * (self.eta * u - self.eta + 1.0).powf(self.alpha)) as u64;
        r.min(self.n - 1)
    }
}

/// FNV-1a 64 of `v`'s little-endian bytes: YCSB's scramble.
fn fnv(v: u64) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for b in v.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn key(i: u64) -> Vec<u8> {
    format!("user{i:012}").into_bytes()
}

fn val(i: u64) -> Vec<u8> {
    let mut v = i.to_le_bytes().to_vec();
    v.resize(VALUE, b'v');
    v
}

// ---------------------------------------------------------------------------

/// `$GLUON_BENCH_DIR/entry-cache-<n>`: a RAM disk, never the SSD.
fn store(n: u64) -> PathBuf {
    let root = std::env::var_os("GLUON_BENCH_DIR")
        .map(PathBuf::from)
        .expect(
            "GLUON_BENCH_DIR must name a directory on a RAM disk (the guidelines: benchmark data \
         never touches the SSD)",
        );
    root.join(format!("entry-cache-{n}"))
}

fn opts(cache: u64, share: u8) -> Options {
    let mut o = Options::legacy_runs();
    o.block_cache_bytes = cache;
    o.entry_cache_share = share;
    o.background = Background::Threads;
    o
}

/// Loads `n` keys into `dir` once; a later run reuses them.
fn load(dir: &Path, n: u64, cache: u64) {
    if dir.join("LOADED").exists() {
        eprintln!("reusing the store at {}", dir.display());
        return;
    }
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let db = Db::open(StdFs::uncached(), dir, opts(cache, 0)).unwrap();
    let t = Instant::now();
    let mut b = WriteBatch::new();
    for i in 0..n {
        b.put(&key(i), &val(i));
        if b.len() == 1000 {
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
    eprintln!("loaded {n} keys in {:.1} s", t.elapsed().as_secs_f64());
}

struct Row {
    share: u8,
    reads_per_op: f64,
    ns_per_op: f64,
    hot_ns_per_op: f64,
    fills: u64,
    promotions: u64,
}

fn measure(dir: &Path, n: u64, ops: u64, cache: u64, share: u8, z: &Zipf) -> Row {
    let reads = Arc::new(AtomicU64::new(0));
    let fs: Arc<dyn Fs> = Arc::new(CountFs {
        inner: StdFs::uncached(),
        reads: Arc::clone(&reads),
    });
    let db = Db::open(fs, dir, opts(cache, share)).unwrap();
    let mut rng = SimRng::new(0x0025_BE7C);
    let pick = |rng: &mut SimRng| fnv(z.next(rng)) % n;
    for _ in 0..ops {
        let i = pick(&mut rng);
        black_box(db.get(&key(i)).unwrap());
    }
    let r0 = reads.load(Ordering::Relaxed);
    let t = Instant::now();
    for _ in 0..ops {
        let i = pick(&mut rng);
        let v = db.get(&key(i)).unwrap();
        assert_eq!(v.as_deref(), Some(val(i).as_slice()));
    }
    let ns = t.elapsed().as_nanos() as f64 / ops as f64;
    let reads_per_op = (reads.load(Ordering::Relaxed) - r0) as f64 / ops as f64;
    // Hot gets: the 1,000 most popular keys.
    let hot: Vec<Vec<u8>> = (0..HOT).map(|r| key(fnv(r) % n)).collect();
    for _ in 0..3 {
        for k in &hot {
            black_box(db.get(k).unwrap());
        }
    }
    let t = Instant::now();
    for j in 0..ops {
        black_box(db.get(&hot[(j % HOT) as usize]).unwrap());
    }
    let hot_ns = t.elapsed().as_nanos() as f64 / ops as f64;
    let (fills, promotions) = db
        .entry_cache_stats()
        .map_or((0, 0), |s| (s.fills, s.promotions));
    db.close().unwrap();
    Row {
        share,
        reads_per_op,
        ns_per_op: ns,
        hot_ns_per_op: hot_ns,
        fills,
        promotions,
    }
}

#[test]
#[ignore = "benchmark: GLUON_EC_BENCH=1, run with --release --ignored --nocapture"]
fn ycsb_c_device_reads_per_op_and_hot_get_ns() {
    if std::env::var("GLUON_EC_BENCH").ok().as_deref() != Some("1") {
        eprintln!("skipped: set GLUON_EC_BENCH=1 and GLUON_BENCH_DIR (a RAM disk)");
        return;
    }
    let n = env_u64("GLUON_EC_BENCH_KEYS", 1_000_000);
    let ops = env_u64("GLUON_EC_BENCH_OPS", 1_000_000);
    let cache = env_u64("GLUON_EC_BENCH_CACHE_MIB", 20) << 20;
    let shares: Vec<u8> = std::env::var("GLUON_EC_BENCH_SHARES")
        .unwrap_or_else(|_| "0,20".into())
        .split(',')
        .map(|s| s.trim().parse().expect("shares are percentages"))
        .collect();
    let dir = store(n);
    eprintln!(
        "store {} ; {n} keys, {VALUE}-byte values, {} MiB cache, {ops} ops, simd {:?}",
        dir.display(),
        cache >> 20,
        gluon_simd::kernels().level()
    );
    load(&dir, n, cache);
    let z = Zipf::new(n, 0.99);
    let rows: Vec<Row> = shares
        .iter()
        .map(|&s| measure(&dir, n, ops, cache, s, &z))
        .collect();
    eprintln!("share | device reads/op | zipf get ns/op | hot get ns/op | fills | promotions");
    for r in &rows {
        eprintln!(
            "{:>4}% | {:>15.4} | {:>14.0} | {:>13.0} | {:>5} | {:>10}",
            r.share, r.reads_per_op, r.ns_per_op, r.hot_ns_per_op, r.fills, r.promotions
        );
    }
    if let (Some(a), Some(b)) = (rows.first(), rows.get(1))
        && a.reads_per_op > 0.0
    {
        eprintln!(
            "reads/op at {}% vs {}%: {:+.1}%",
            b.share,
            a.share,
            (b.reads_per_op / a.reads_per_op - 1.0) * 100.0
        );
    }
}
