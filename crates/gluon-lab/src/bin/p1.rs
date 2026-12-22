//! Point lookups over 4 KiB pages with SIMD, against the engine's tables.
//!
//! ```text
//! p1 run     --shape 1|2|3 --keys N --mode mem|file [--dir D] [--probes P]
//!            [--lat-probes Q] [--reps R] [--threads T] [--out FILE.jsonl]
//! p1 profile --shape S --keys N --mode mem|file --system NAME --seconds S [--dir D]
//! ```
//!
//! `run` builds one data set (key shape, key count, 100-byte values, one
//! version per key), the `GB2` page set and an engine table with the same
//! entries, then measures point lookups for every system, for uniform and Zipf
//! (0.99, scrambled) probe orders with 50% hits and 50% misses:
//!
//! - one thread: ns per lookup from the whole loop (no per-op timer), and
//!   p50 and p99 from a second pass that times every lookup;
//! - N threads (N = `available_parallelism`): lookups per second.
//!
//! Systems:
//! - `page-simd`, `page-scalar`: the page path (fence search, then in-page
//!   search) at the detected SIMD level and at scalar. In `mem` mode the
//!   pages are held in memory (as cached frames: no copy, no re-verify); in
//!   `file` mode every lookup first probes an in-memory `GF1` filter (the
//!   engine's code, 10 bits per key, probed where `Table::get` probes it),
//!   then reads its page through `Fs` and verifies it.
//! - `m0-simd`, `m0-scalar`: the engine's `Table::get` (filter, index binary
//!   search, 8 KiB block read and verify, block search) at the same levels. In
//!   `mem` mode the table is on [`MemFs`], an in-memory `Fs` whose reads do
//!   not lock (`SimFs` takes a mutex per read, which would serialise the
//!   N-thread run); in `file` mode it is on `StdFs`.
//! - `pagefs-simd` (`mem` mode only, diagnostic): the page path reading each
//!   page through `MemFs` with copy and verify, as the engine does. It
//!   separates the gain of the layout from the gain of not copying and
//!   re-verifying.
//!
//! Cache state: in `mem` mode both data sets are in DRAM. In `file` mode the
//! files are on the SSD and in the OS cache: both files are read end to end
//! once before measuring (labelled "OS-cached SSD file"; no RAM disk). Each
//! timed pass is preceded by a warm-up pass over the first probes.
//!
//! Before each timed pass `p1` waits until no other benchmark process
//! (`target/release/(gluon-bench|p1|p2)`, other than itself) is running.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use gluon_bench::LatencyHistogram;
use gluon_lab::page::{FilePages, Page, PageBuilder, PageSet};
use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::fs::{Fs, ReadableFile, StdFs, WritableFile};
use gluon_storage::key::{Kind, MAX_SEQ};
use gluon_storage::testing::{Table, TableBuilder, TableOptions, table_path};

const VALUE_LEN: usize = 100;

// ───────────────────────────── MemFs ─────────────────────────────

/// An in-memory `Fs` with lock-free reads: a finished file is an
/// `Arc<[u8]>`, and `open` hands out a reader over it.
#[derive(Debug, Default)]
struct MemFs {
    files: Mutex<HashMap<PathBuf, Arc<Mutex<Vec<u8>>>>>,
}

#[derive(Debug)]
struct MemWritable(Arc<Mutex<Vec<u8>>>);

impl WritableFile for MemWritable {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.0.lock().unwrap().extend_from_slice(data);
        Ok(())
    }
    /// A no-op: `append` already reaches this file's "OS" (there is no
    /// user-space buffer to hand over).
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
    fn sync(&mut self) -> io::Result<()> {
        Ok(())
    }
    fn len(&self) -> u64 {
        self.0.lock().unwrap().len() as u64
    }
}

#[derive(Debug)]
struct MemReadable(Arc<[u8]>);

impl ReadableFile for MemReadable {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let lo = usize::try_from(offset).map_err(io::Error::other)?;
        let src = lo
            .checked_add(buf.len())
            .and_then(|hi| self.0.get(lo..hi))
            .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
        buf.copy_from_slice(src);
        Ok(())
    }
    fn len(&self) -> u64 {
        self.0.len() as u64
    }
}

impl Fs for MemFs {
    fn create_dir_all(&self, _: &Path) -> io::Result<()> {
        Ok(())
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        let mut files = self.files.lock().unwrap();
        if files.contains_key(path) {
            return Err(io::ErrorKind::AlreadyExists.into());
        }
        let f = Arc::new(Mutex::new(Vec::new()));
        files.insert(path.to_path_buf(), Arc::clone(&f));
        Ok(Box::new(MemWritable(f)))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let files = self.files.lock().unwrap();
        let f = files.get(path).ok_or(io::ErrorKind::NotFound)?;
        let bytes: Arc<[u8]> = f.lock().unwrap().as_slice().into();
        Ok(Arc::new(MemReadable(bytes)))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let mut files = self.files.lock().unwrap();
        let f = files.remove(from).ok_or(io::ErrorKind::NotFound)?;
        files.insert(to.to_path_buf(), f);
        Ok(())
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.files.lock().unwrap().remove(path);
        Ok(())
    }
    fn list(&self, _: &Path) -> io::Result<Vec<String>> {
        Ok(Vec::new())
    }
    fn sync_dir(&self, _: &Path) -> io::Result<()> {
        Ok(())
    }
    fn exists(&self, path: &Path) -> bool {
        self.files.lock().unwrap().contains_key(path)
    }
    fn sync_file(&self, _: &Path) -> io::Result<()> {
        Ok(())
    }
    fn nonce(&self) -> u64 {
        0x5031
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        todo!("MemFs::lock {}", path.display())
    }
}

// ───────────────────────────── data ─────────────────────────────

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix(self.0)
    }
    fn below(&mut self, n: u64) -> u64 {
        ((u128::from(self.next_u64()) * u128::from(n)) >> 64) as u64
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// YCSB's Zipfian generator (Gray et al.), theta 0.99, ranks scrambled over
/// the key space by a hash so hot keys are spread out.
struct Zipf {
    n: u64,
    theta: f64,
    zetan: f64,
    alpha: f64,
    eta: f64,
}

impl Zipf {
    fn new(n: u64, theta: f64) -> Zipf {
        let zetan: f64 = (1..=n).map(|i| 1.0 / (i as f64).powf(theta)).sum();
        let zeta2 = 1.0 + 0.5f64.powf(theta);
        Zipf {
            n,
            theta,
            zetan,
            alpha: 1.0 / (1.0 - theta),
            eta: (1.0 - (2.0 / n as f64).powf(1.0 - theta)) / (1.0 - zeta2 / zetan),
        }
    }
    fn pick(&self, rng: &mut Rng) -> u64 {
        let u = rng.unit();
        let uz = u * self.zetan;
        let rank = if uz < 1.0 {
            0
        } else if uz < 1.0 + 0.5f64.powf(self.theta) {
            1
        } else {
            ((self.n as f64 * (self.eta * u - self.eta + 1.0).powf(self.alpha)) as u64)
                .min(self.n - 1)
        };
        mix(rank) % self.n
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// 1: 16 random bytes.
    Random16,
    /// 2: big-endian `2 * i`, then 8 zero bytes (`gluon-bench`'s keys).
    Sequential,
    /// 3: `tenantTTT:entityEEEEE:IIIIIIII`, 30 bytes: 100 tenants, 16 ids
    /// per entity.
    TenantEntityId,
}

impl Shape {
    fn parse(s: &str) -> Option<Shape> {
        match s {
            "1" => Some(Shape::Random16),
            "2" => Some(Shape::Sequential),
            "3" => Some(Shape::TenantEntityId),
            _ => None,
        }
    }
    fn num(self) -> u32 {
        match self {
            Shape::Random16 => 1,
            Shape::Sequential => 2,
            Shape::TenantEntityId => 3,
        }
    }
    fn width(self) -> usize {
        match self {
            Shape::Random16 | Shape::Sequential => 16,
            Shape::TenantEntityId => 30,
        }
    }
}

/// The sorted keys of one data set, fixed width.
struct Keys {
    shape: Shape,
    width: usize,
    n: u64,
    /// Shape 1 only: the sorted keys.
    random: Vec<u128>,
    /// Shape 3: entities per tenant.
    entities: u64,
}

const TENANTS: u64 = 100;
const IDS_PER_ENTITY: u64 = 16;

impl Keys {
    fn new(shape: Shape, n: u64, seed: u64) -> Keys {
        let mut random = Vec::new();
        let mut n = n;
        if shape == Shape::Random16 {
            let mut rng = Rng(seed ^ 0x5031_0001);
            random = (0..n)
                .map(|_| (u128::from(rng.next_u64()) << 64) | u128::from(rng.next_u64()))
                .collect();
            random.sort_unstable();
            random.dedup();
            n = random.len() as u64;
        }
        Keys {
            shape,
            width: shape.width(),
            n,
            random,
            entities: n.div_ceil(TENANTS * IDS_PER_ENTITY),
        }
    }

    /// Key `i` (`hit = true`) or a key that sorts just after it and is not
    /// stored (`hit = false`), written into `out`.
    fn write(&self, i: u64, hit: bool, out: &mut Vec<u8>) {
        match self.shape {
            Shape::Random16 => {
                let k = self.random[i as usize];
                let k = if hit { k } else { k.wrapping_add(1) };
                out.extend_from_slice(&k.to_be_bytes());
            }
            Shape::Sequential => {
                out.extend_from_slice(&(2 * i + u64::from(!hit)).to_be_bytes());
                out.extend_from_slice(&[0u8; 8]);
            }
            Shape::TenantEntityId => {
                let per_tenant = self.entities * IDS_PER_ENTITY;
                let (t, r) = (i / per_tenant, i % per_tenant);
                let (e, j) = (r / IDS_PER_ENTITY, r % IDS_PER_ENTITY);
                let id =
                    2 * (j * 3_000_000 + mix(t * self.entities + e) % 3_000_000) + u64::from(!hit);
                let s = format!("tenant{t:03}:entity{e:05}:{id:08}");
                debug_assert_eq!(s.len(), 30);
                out.extend_from_slice(s.as_bytes());
            }
        }
    }
}

fn value(i: u64, out: &mut [u8; VALUE_LEN]) {
    let mut rng = Rng(i ^ 0xA11CE);
    for c in out.chunks_mut(8) {
        let v = rng.next_u64().to_le_bytes();
        c.copy_from_slice(&v[..c.len()]);
    }
}

/// Probes: fixed-width keys, half hits and half misses, in uniform or Zipf
/// order.
struct Probes {
    width: usize,
    bytes: Vec<u8>,
    hits: u64,
    /// Whether probe `i` names a stored key.
    is_hit: Vec<bool>,
}

impl Probes {
    fn new(keys: &Keys, count: usize, zipf: Option<&Zipf>, seed: u64) -> Probes {
        let mut rng = Rng(seed);
        let mut bytes = Vec::with_capacity(count * keys.width);
        let mut hits = 0;
        let mut is_hit = Vec::with_capacity(count);
        for _ in 0..count {
            let i = match zipf {
                Some(z) => z.pick(&mut rng),
                None => rng.below(keys.n),
            };
            let hit = rng.next_u64() & 1 == 0;
            hits += u64::from(hit);
            is_hit.push(hit);
            keys.write(i, hit, &mut bytes);
        }
        Probes {
            width: keys.width,
            bytes,
            hits,
            is_hit,
        }
    }
    fn len(&self) -> usize {
        self.bytes.len() / self.width
    }
    fn iter(&self) -> std::slice::ChunksExact<'_, u8> {
        self.bytes.chunks_exact(self.width)
    }
    /// The probes starting at `start`, wrapping around.
    fn rotated(&self, start: usize) -> impl Iterator<Item = &[u8]> {
        let n = self.len();
        let s = start % n.max(1);
        self.bytes[s * self.width..]
            .chunks_exact(self.width)
            .chain(self.bytes[..s * self.width].chunks_exact(self.width))
    }
}

// ───────────────────────────── systems ─────────────────────────────

enum System<'a> {
    PageMem(&'a PageSet, &'static Kernels),
    PageFile(&'a FilePages, &'static Kernels),
    M0(&'a Table),
}

impl System<'_> {
    /// One lookup; folds the result into a `u64` so it cannot be elided.
    #[inline(always)]
    fn lookup(&self, key: &[u8], frame: &mut Page) -> u64 {
        match self {
            System::PageMem(set, k) => match set.get(key, MAX_SEQ, k) {
                Some(f) => f.seq ^ fold(f.kind, f.value),
                None => 1,
            },
            System::PageFile(fp, k) => match fp.get(key, MAX_SEQ, k, frame) {
                Ok(Some(f)) => f.seq ^ fold(f.kind, f.value),
                Ok(None) => 1,
                Err(e) => panic!("page file lookup: {e}"),
            },
            System::M0(t) => match t.get(key, MAX_SEQ) {
                Ok(Some((s, kind, v))) => s ^ fold(kind, &v),
                Ok(None) => 1,
                Err(e) => panic!("M0 lookup: {e}"),
            },
        }
    }
}

#[inline(always)]
fn fold(kind: Kind, v: &[u8]) -> u64 {
    (kind as u64) << 60 ^ (v.len() as u64) ^ u64::from(v.first().copied().unwrap_or(0)) << 8
}

/// Single-thread loop over `probes`; returns (elapsed, checksum).
fn run_loop<'p>(sys: &System<'_>, probes: impl Iterator<Item = &'p [u8]>) -> (Duration, u64) {
    let mut frame = Page::boxed();
    let mut acc = 0u64;
    let t0 = Instant::now();
    for key in probes {
        acc = acc.wrapping_add(sys.lookup(black_box(key), &mut frame));
    }
    (t0.elapsed(), black_box(acc))
}

/// Times every lookup. Returns the histogram over all probes and the mean
/// timed latency of hits and of misses (each includes the timer's cost).
fn run_latency(sys: &System<'_>, probes: &Probes, count: usize) -> (LatencyHistogram, f64, f64) {
    let mut frame = Page::boxed();
    let mut h = LatencyHistogram::new();
    let mut acc = 0u64;
    let (mut hit_ns, mut hit_n, mut miss_ns, mut miss_n) = (0u64, 0u64, 0u64, 0u64);
    for (key, &hit) in probes.iter().zip(&probes.is_hit).take(count) {
        let t0 = Instant::now();
        acc = acc.wrapping_add(sys.lookup(black_box(key), &mut frame));
        let ns = t0.elapsed().as_nanos() as u64;
        h.record(ns);
        if hit {
            (hit_ns, hit_n) = (hit_ns + ns, hit_n + 1);
        } else {
            (miss_ns, miss_n) = (miss_ns + ns, miss_n + 1);
        }
    }
    black_box(acc);
    (
        h,
        hit_ns as f64 / hit_n.max(1) as f64,
        miss_ns as f64 / miss_n.max(1) as f64,
    )
}

fn run_threads(sys: &System<'_>, probes: &Probes, threads: usize, per_thread: usize) -> Duration {
    let barrier = Barrier::new(threads + 1);
    let n = probes.len();
    std::thread::scope(|s| {
        for t in 0..threads {
            let barrier = &barrier;
            s.spawn(move || {
                barrier.wait();
                let (_, acc) = run_loop(sys, probes.rotated(t * n / threads).take(per_thread));
                black_box(acc);
                barrier.wait();
            });
        }
        barrier.wait();
        let t0 = Instant::now();
        barrier.wait();
        t0.elapsed()
    })
}

// ───────────────────────────── environment ─────────────────────────────

/// Waits until no other benchmark process is running.
fn wait_quiet() {
    let me = std::process::id().to_string();
    let mut waited = 0u64;
    loop {
        let out = std::process::Command::new("pgrep")
            // Anchored at the start of the command line, so shells whose
            // command text merely mentions a benchmark do not match.
            .args(["-f", "^[^ ]*target/release/(gluon-bench|p1|p2)( |$)"])
            .output();
        let busy = match out {
            Ok(o) => String::from_utf8_lossy(&o.stdout)
                .lines()
                .any(|l| l.trim() != me && !l.trim().is_empty()),
            Err(_) => false,
        };
        if !busy {
            if waited > 0 {
                eprintln!("p1: other benchmarks finished after {waited} s");
            }
            return;
        }
        if waited.is_multiple_of(60) {
            eprintln!("p1: waiting for other benchmark processes");
        }
        std::thread::sleep(Duration::from_secs(5));
        waited += 5;
    }
}

fn load_avg() -> String {
    std::process::Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

// ───────────────────────────── build ─────────────────────────────

struct Built {
    keys: Keys,
    set: Option<PageSet>,
    /// `mem` mode: the engine table and the page file on `MemFs`.
    memfs: Option<Arc<dyn Fs>>,
    m0_fs: Arc<dyn Fs>,
    m0_path: PathBuf,
    pages_fs: Arc<dyn Fs>,
    pages_path: PathBuf,
}

fn build(shape: Shape, n: u64, mode: &str, dir: &Path) -> Built {
    let t0 = Instant::now();
    let keys = Keys::new(shape, n, 0x5031);
    eprintln!(
        "p1: {} keys of shape {} generated in {:.1?}",
        keys.n,
        shape.num(),
        t0.elapsed()
    );

    let (fs, dir): (Arc<dyn Fs>, PathBuf) = if mode == "mem" {
        (Arc::new(MemFs::default()), PathBuf::from("mem"))
    } else {
        let d = dir.join(format!("shape{}-{}", shape.num(), n));
        std::fs::create_dir_all(&d).expect("create bench dir");
        (Arc::new(StdFs), d)
    };
    let m0_path = table_path(&dir, 1);
    let pages_path = dir.join("pages.gp2");
    for p in [&m0_path, &pages_path] {
        if mode != "mem" && p.exists() {
            std::fs::remove_file(p).expect("remove old bench file");
        }
    }

    let t0 = Instant::now();
    let mut pb = PageBuilder::new();
    let mut tb = TableBuilder::new(&fs, &m0_path, 1, TableOptions::default()).expect("M0 builder");
    let mut v = [0u8; VALUE_LEN];
    let mut k = Vec::with_capacity(keys.width);
    for i in 0..keys.n {
        k.clear();
        keys.write(i, true, &mut k);
        value(i, &mut v);
        // One version per key; seqs as a load in key order would assign.
        pb.add(&k, i + 1, Kind::Value, &v).expect("page add");
        tb.add(&k, i + 1, Kind::Value, &v).expect("M0 add");
    }
    let set = pb.finish().expect("pages finish");
    tb.finish().expect("M0 finish");
    FilePages::write(&fs, &pages_path, &set).expect("write page file");
    eprintln!(
        "p1: built {} pages and the M0 table in {:.1?}",
        set.pages().len(),
        t0.elapsed()
    );
    Built {
        keys,
        set: Some(set),
        memfs: (mode == "mem").then(|| Arc::clone(&fs)),
        m0_fs: Arc::clone(&fs),
        m0_path,
        pages_fs: fs,
        pages_path,
    }
}

/// Reads a whole file through `Fs` in 1 MiB pieces (warms the OS cache).
fn warm_file(fs: &Arc<dyn Fs>, path: &Path) -> u64 {
    let f = fs.open(path).expect("open for warm-up");
    let mut buf = vec![0u8; 1 << 20];
    let mut off = 0u64;
    let mut acc = 0u64;
    while off < f.len() {
        let n = (f.len() - off).min(buf.len() as u64) as usize;
        f.read_exact_at(off, &mut buf[..n]).expect("warm read");
        acc = acc.wrapping_add(u64::from(buf[0]));
        off += n as u64;
    }
    black_box(acc);
    f.len()
}

/// The engine table's resident index and filter sizes, from the table footer.
fn m0_index_bytes(fs: &Arc<dyn Fs>, path: &Path) -> (u64, u64) {
    let f = fs.open(path).expect("open M0 table");
    let mut footer = [0u8; 64];
    f.read_exact_at(f.len() - 64, &mut footer)
        .expect("read footer");
    let le = |at: usize| u64::from_le_bytes(footer[at..at + 8].try_into().unwrap());
    (le(0x28), le(0x18))
}

// ───────────────────────────── run ─────────────────────────────

struct Args {
    map: HashMap<String, String>,
}

impl Args {
    fn parse(rest: &[String]) -> Args {
        let mut map = HashMap::new();
        let mut it = rest.iter();
        while let Some(a) = it.next() {
            let key = a.trim_start_matches("--").to_string();
            let val = it.next().cloned().unwrap_or_default();
            map.insert(key, val);
        }
        Args { map }
    }
    fn get(&self, k: &str, default: &str) -> String {
        self.map
            .get(k)
            .cloned()
            .unwrap_or_else(|| default.to_string())
    }
    fn num(&self, k: &str, default: u64) -> u64 {
        self.map
            .get(k)
            .map(|v| v.replace('_', "").parse().expect("number"))
            .unwrap_or(default)
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() { 0.0 } else { v[v.len() / 2] }
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let cmd = argv.get(1).map(String::as_str).unwrap_or("");
    let args = Args::parse(argv.get(2..).unwrap_or_default());
    match cmd {
        "run" => run(&args),
        "profile" => profile(&args),
        _ => {
            eprintln!("usage: p1 run|profile --shape 1|2|3 --keys N --mode mem|file ...");
            std::process::exit(2);
        }
    }
}

struct Ctx {
    built: Built,
    file_pages: FilePages,
    m0_simd: Arc<Table>,
    m0_scalar: Arc<Table>,
    simd: &'static Kernels,
    scalar: &'static Kernels,
}

fn setup(args: &Args) -> (Ctx, Shape, u64, String) {
    let shape = Shape::parse(&args.get("shape", "2")).expect("--shape 1|2|3");
    let n = args.num("keys", 1_000_000);
    let mode = args.get("mode", "mem");
    assert!(mode == "mem" || mode == "file", "--mode mem|file");
    let dir = PathBuf::from(args.get("dir", "/tmp/p1"));
    let built = build(shape, n, &mode, &dir);
    let simd = Kernels::for_level(SimdLevel::detect()).expect("detected level");
    let scalar = Kernels::for_level(SimdLevel::Scalar).expect("scalar");
    if mode == "file" {
        let t0 = Instant::now();
        let a = warm_file(&built.m0_fs, &built.m0_path);
        let b = warm_file(&built.pages_fs, &built.pages_path);
        eprintln!(
            "p1: warmed the OS cache: read {a} + {b} bytes in {:.1?}",
            t0.elapsed()
        );
    }
    let file_pages = FilePages::open(&built.pages_fs, &built.pages_path).expect("open page file");
    let m0_simd = Table::open_with_kernels(&built.m0_fs, &built.m0_path, 1, simd).expect("M0 open");
    let m0_scalar =
        Table::open_with_kernels(&built.m0_fs, &built.m0_path, 1, scalar).expect("M0 open");
    let _ = &built.memfs;
    (
        Ctx {
            built,
            file_pages,
            m0_simd,
            m0_scalar,
            simd,
            scalar,
        },
        shape,
        n,
        mode,
    )
}

impl Ctx {
    fn systems(&self, mode: &str) -> Vec<(&'static str, System<'_>)> {
        let set = self.built.set.as_ref().expect("page set");
        let mut v = Vec::new();
        if mode == "mem" {
            v.push(("page-simd", System::PageMem(set, self.simd)));
            v.push(("page-scalar", System::PageMem(set, self.scalar)));
        } else {
            v.push(("page-simd", System::PageFile(&self.file_pages, self.simd)));
            v.push((
                "page-scalar",
                System::PageFile(&self.file_pages, self.scalar),
            ));
        }
        v.push(("m0-simd", System::M0(&self.m0_simd)));
        v.push(("m0-scalar", System::M0(&self.m0_scalar)));
        if mode == "mem" {
            v.push(("pagefs-simd", System::PageFile(&self.file_pages, self.simd)));
        }
        v
    }
}

fn run(args: &Args) {
    let (ctx, shape, n, mode) = setup(args);
    let keys = &ctx.built.keys;
    let set = ctx.built.set.as_ref().expect("page set");
    let default_probes = if mode == "mem" { 1_000_000 } else { 400_000 };
    let probes_n = args.num("probes", default_probes) as usize;
    let lat_n = args.num("lat-probes", (probes_n / 4) as u64) as usize;
    let reps = args.num("reps", 3) as usize;
    let threads = args.num(
        "threads",
        std::thread::available_parallelism().map_or(1, |n| n.get()) as u64,
    ) as usize;
    let out_path = args.get("out", "");
    let mut out = String::new();

    // Correctness spot check: every system agrees on a sample of probes.
    let check = Probes::new(keys, 20_000, None, 77);
    let sys = ctx.systems(&mode);
    let mut frame = Page::boxed();
    for key in check.iter() {
        let want = sys[0].1.lookup(key, &mut frame);
        for (name, s) in &sys[1..] {
            assert_eq!(s.lookup(key, &mut frame), want, "{name} disagrees");
        }
    }

    // Static facts.
    let pages = set.pages().len();
    let fence_bytes = set.fences().index_bytes();
    let sep_bytes = ctx.file_pages.separators().bytes();
    let page_filter_bytes = ctx.file_pages.filter_bytes();
    let (m0_index, m0_filter) = m0_index_bytes(&ctx.built.m0_fs, &ctx.built.m0_path);
    let facts = format!(
        "{{\"kind\":\"facts\",\"shape\":{},\"keys\":{},\"mode\":\"{mode}\",\"pages\":{pages},\
         \"keys_per_page\":{:.2},\"fence_depth\":{},\"fence_bytes\":{fence_bytes},\
         \"fence_bytes_per_key\":{:.4},\"separator_bytes_per_key\":{:.4},\
         \"page_filter_bytes_per_key\":{:.4},\"m0_index_bytes_per_key\":{:.4},\"m0_filter_bytes_per_key\":{:.4},\
         \"threads\":{threads},\"simd\":\"{}\"}}",
        shape.num(),
        keys.n,
        keys.n as f64 / pages as f64,
        set.fences().depth(),
        fence_bytes as f64 / keys.n as f64,
        sep_bytes as f64 / keys.n as f64,
        page_filter_bytes as f64 / keys.n as f64,
        m0_index as f64 / keys.n as f64,
        m0_filter as f64 / keys.n as f64,
        ctx.simd.level()
    );
    println!("{facts}");
    writeln!(out, "{facts}").unwrap();

    let zipf = Zipf::new(keys.n, 0.99);
    // (dist, system) -> per-rep [ns_per_op, p50, p99, mops_n, hit mean, miss mean]
    let mut results: Vec<(String, String, Vec<[f64; 6]>)> = Vec::new();
    for dist in ["uniform", "zipf"] {
        let probes = Probes::new(
            keys,
            probes_n,
            (dist == "zipf").then_some(&zipf),
            0xD157 ^ n ^ u64::from(shape.num()),
        );
        let mut ties = 0u64;
        for key in probes.iter().take(100_000) {
            black_box(set.get_counting_ties(key, MAX_SEQ, ctx.simd, &mut ties));
        }
        let tie_line = format!(
            "{{\"kind\":\"ties\",\"shape\":{},\"keys\":{},\"mode\":\"{mode}\",\"dist\":\"{dist}\",\
             \"full_key_compares_per_lookup\":{:.4},\"hit_fraction\":{:.3}}}",
            shape.num(),
            keys.n,
            ties as f64 / 100_000f64.min(probes.len() as f64),
            probes.hits as f64 / probes.len() as f64
        );
        println!("{tie_line}");
        writeln!(out, "{tie_line}").unwrap();

        for rep in 0..reps {
            for (name, s) in ctx.systems(&mode) {
                let multi = !name.starts_with("pagefs");
                wait_quiet();
                let load = load_avg();
                let warm = probes_n.min(100_000);
                black_box(run_loop(&s, probes.iter().take(warm)));
                let (el, _) = run_loop(&s, probes.iter());
                let ns = el.as_nanos() as f64 / probes.len() as f64;
                let (h, hit_mean, miss_mean) = run_latency(&s, &probes, lat_n);
                let sum = h.summary();
                let mops = if multi {
                    let per = probes_n;
                    let el = run_threads(&s, &probes, threads, per);
                    (threads * per) as f64 / el.as_secs_f64() / 1e6
                } else {
                    0.0
                };
                let line = format!(
                    "{{\"kind\":\"run\",\"shape\":{},\"keys\":{},\"mode\":\"{mode}\",\"dist\":\"{dist}\",\
                     \"system\":\"{name}\",\"rep\":{rep},\"ns_per_op\":{ns:.1},\
                     \"mops_1t\":{:.3},\"p50_ns\":{},\"p99_ns\":{},\"threads\":{threads},\
                     \"mops_nt\":{mops:.3},\"hit_mean_ns\":{hit_mean:.1},\
                     \"miss_mean_ns\":{miss_mean:.1},\"loadavg\":\"{load}\"}}",
                    shape.num(),
                    keys.n,
                    1e3 / ns,
                    sum.p50_ns,
                    sum.p99_ns
                );
                println!("{line}");
                writeln!(out, "{line}").unwrap();
                let row = [
                    ns,
                    sum.p50_ns as f64,
                    sum.p99_ns as f64,
                    mops,
                    hit_mean,
                    miss_mean,
                ];
                match results.iter_mut().find(|(d, s, _)| d == dist && s == name) {
                    Some((_, _, v)) => v.push(row),
                    None => results.push((dist.into(), name.into(), vec![row])),
                }
            }
        }
    }

    // Summary: medians, ratios to the engine at the same level, SIMD over
    // scalar.
    let med = |dist: &str, sys: &str, col: usize| -> f64 {
        let mut v: Vec<f64> = results
            .iter()
            .find(|(d, s, _)| d == dist && s == sys)
            .map(|(_, _, r)| r.iter().map(|x| x[col]).collect())
            .unwrap_or_default();
        median(&mut v)
    };
    eprintln!(
        "\nshape {} keys {} mode {mode} ({} pages, fences {:.3} B/key)",
        shape.num(),
        keys.n,
        pages,
        fence_bytes as f64 / keys.n as f64
    );
    eprintln!(
        "{:8} {:12} {:>9} {:>8} {:>8} {:>9} {:>10} {:>10} {:>8} {:>8}",
        "dist", "system", "ns/op", "p50", "p99", "Mops 1t", "Mops Nt", "vs M0 1t", "hit", "miss"
    );
    for dist in ["uniform", "zipf"] {
        for (name, _) in ctx.systems(&mode) {
            let ns = med(dist, name, 0);
            let m0 = if name.ends_with("scalar") {
                "m0-scalar"
            } else {
                "m0-simd"
            };
            let line = format!(
                "{dist:8} {name:12} {ns:>9.1} {:>8} {:>8} {:>9.3} {:>10.3} {:>9.2}x {:>8.0} {:>8.0}",
                med(dist, name, 1),
                med(dist, name, 2),
                1e3 / ns,
                med(dist, name, 3),
                med(dist, m0, 0) / ns,
                med(dist, name, 4),
                med(dist, name, 5)
            );
            eprintln!("{line}");
            let mline = format!(
                "{{\"kind\":\"median\",\"shape\":{},\"keys\":{},\"mode\":\"{mode}\",\"dist\":\"{dist}\",\
                 \"system\":\"{name}\",\"ns_per_op\":{ns:.1},\"p50_ns\":{},\"p99_ns\":{},\
                 \"mops_nt\":{:.3},\"hit_mean_ns\":{:.1},\"miss_mean_ns\":{:.1},\
                 \"speedup_vs_m0_same_level_1t\":{:.3},\
                 \"speedup_vs_m0_same_level_nt\":{:.3},\"simd_over_scalar_1t\":{:.3}}}",
                shape.num(),
                keys.n,
                med(dist, name, 1),
                med(dist, name, 2),
                med(dist, name, 3),
                med(dist, name, 4),
                med(dist, name, 5),
                med(dist, m0, 0) / ns,
                if med(dist, m0, 3) > 0.0 {
                    med(dist, name, 3) / med(dist, m0, 3)
                } else {
                    0.0
                },
                if name.ends_with("simd") {
                    med(dist, &name.replace("simd", "scalar"), 0) / ns
                } else {
                    1.0
                }
            );
            println!("{mline}");
            writeln!(out, "{mline}").unwrap();
        }
    }
    if !out_path.is_empty() {
        use std::io::Write as _;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&out_path)
            .expect("open --out");
        f.write_all(out.as_bytes()).expect("write --out");
    }
}

/// Loops one system for `--seconds` so `sample` can attach.
fn profile(args: &Args) {
    let (ctx, _, _, mode) = setup(args);
    let want = args.get("system", "page-simd");
    let secs = args.num("seconds", 20);
    let probes = Probes::new(&ctx.built.keys, 1_000_000, None, 0xBEEF);
    let sys = ctx.systems(&mode);
    let (_, s) = sys
        .iter()
        .find(|(n, _)| *n == want)
        .expect("--system names a system");
    eprintln!("p1: profiling {want}, pid {}", std::process::id());
    let t0 = Instant::now();
    let mut ops = 0u64;
    while t0.elapsed() < Duration::from_secs(secs) {
        let (_, acc) = run_loop(s, probes.iter());
        black_box(acc);
        ops += probes.len() as u64;
    }
    eprintln!(
        "p1: {ops} lookups in {:.1?}: {:.1} ns/op",
        t0.elapsed(),
        t0.elapsed().as_nanos() as f64 / ops as f64
    );
}
