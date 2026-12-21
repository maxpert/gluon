//! Hit-path contention diagnosis (`#[ignore]`; a measurement, not a red
//! test): ns per cached `Db::get` at 1, 2, 4 and 6 threads, and the same
//! accesses through each inner layer alone, so the layer whose cost per op
//! rises with threads is named.
//!
//! The store is the h2h cached cell's shape: 1M keys of 16 bytes (as
//! `gluon-bench` makes them), 100-byte values, fully compacted
//! (`compact_all`), reopened with a 256 MiB block cache (`StdFs::uncached`,
//! background threads, entry cache off) and warmed by one `get` of every
//! key, so every timed `get` is a block cache hit with no I/O.
//!
//! Each thread has its own key sequence (uniform, or YCSB's scrambled Zipf
//! with theta 0.99, as `gluon-bench --dist zipf` draws it). The page-cache
//! keys each `get` hits are recorded once, single-threaded, with
//! `BlockCache::trace_start`, so the inner layers replay exactly the
//! engine's accesses:
//!
//! - `db_get`: `Db::get` (the whole path).
//! - `pages_get`: `Pages::get` of the recorded page (the shard's read lock,
//!   the map probe, the `Arc<CachedPage>` clone, the S3-FIFO frequency
//!   touch, the drop), plus one read of the frame.
//! - `mimic_*`: a scratch copy of the shard structure (`repr(align(128))`
//!   shards, the engine's shard choice, `RwLock<HashMap>`, an `Arc` page
//!   handle with a separate 4 KiB frame), over the same pages:
//!   - `mimic_lock_clone`: read lock + `Arc` clone + drop (the engine's
//!     shape; its calibration against `pages_get`);
//!   - `mimic_nolock_clone`: no lock (an immutable map), `Arc` clone + drop:
//!     removes the lock word's two RMWs;
//!   - `mimic_lock_borrow`: read lock, the page read under it, no clone:
//!     removes the reference count's two RMWs;
//!   - `mimic_nolock_borrow`: neither: the floor (map probe and reads).
//! - `epoch_pin`: `crossbeam_epoch::pin()` and its drop (what
//!   `Memtable::get` does per call).
//! - `arcswap_load`: one `ArcSwap` load and drop and one `Acquire` load of
//!   a shared `AtomicU64` (`Core::pin`).
//!
//! Then the store is reopened with `adaptive_io = false` and `db_get` rerun
//! as `db_get_adaptive_off` (`GatedFs::op_done` returns at once): the gate's
//! per-op counting A/B.
//!
//! Rows are printed as `hitpath row: ...`. Run (needs the maintainer's
//! token; on a RAM disk, see the guidelines):
//!
//! ```sh
//! GLUON_RUN_APPROVAL=<token> scripts/heavy cargo test -p gluon-storage --release \
//!   --test hitpath_contention_bench -- --ignored --nocapture --test-threads 1
//! ```
//!
//! Environment: `GLUON_HITPATH_THREADS` (default `1,2,4,6`; stay at or
//! below the performance cores), `GLUON_HITPATH_OPS` (per thread, default
//! 1,000,000), `GLUON_HITPATH_PASSES` (default 3, interleaved),
//! `GLUON_HITPATH_KEYS` (default 1,000,000), `GLUON_HITPATH_LAYERS`
//! (comma list, default all), `GLUON_HITPATH_DIR` (default `$TMPDIR`).

use std::collections::HashMap;
use std::env;
use std::hash::{BuildHasherDefault, Hasher};
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, RwLock};
use std::time::Instant;

use arc_swap::ArcSwap;
use gluon_storage::cache::{Pages, TraceKind};
use gluon_storage::db::Background;
use gluon_storage::fs::StdFs;
use gluon_storage::{Db, Options, WriteBatch};

const ROW: &str = "hitpath row:";
const KEY_SIZE: usize = 16;
const VALUE_SIZE: usize = 100;
const CACHE: u64 = 256 << 20;
/// The budget `gluon-bench` derived for this cache in the h2h cached cell,
/// before slice CC; [`options`] adds the decoder pool (C7, m5: taken from
/// the metadata share), as `gluon-bench`'s `default_budget` now does.
const BUDGET: u64 = 501_094_576;

fn var<T: std::str::FromStr>(name: &str, default: T) -> T {
    env::var(name)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default)
}

// ---------------------------------------------------------------------------
// Keys and draws, as gluon-bench makes them

/// `gluon_bench::workload::key(i, 16)`: `2i` big-endian, zero padded.
fn key(i: u64) -> [u8; KEY_SIZE] {
    let mut k = [0u8; KEY_SIZE];
    k[..8].copy_from_slice(&(i * 2).to_be_bytes());
    k
}

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix(self.0)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: u64) -> u64 {
        ((u128::from(self.next()) * u128::from(n)) >> 64) as u64
    }
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Gray et al.'s Zipf ranks over `0..n` (YCSB), as `gluon-bench`.
struct Zipf {
    n: u64,
    theta: f64,
    zetan: f64,
    alpha: f64,
    eta: f64,
}

impl Zipf {
    fn new(n: u64, theta: f64) -> Zipf {
        let zeta2 = 1.0 + 0.5f64.powf(theta);
        let zetan: f64 = (1..=n).map(|i| 1.0 / (i as f64).powf(theta)).sum();
        let eta = (1.0 - (2.0 / n as f64).powf(1.0 - theta)) / (1.0 - zeta2 / zetan);
        Zipf {
            n,
            theta,
            zetan,
            alpha: 1.0 / (1.0 - theta),
            eta,
        }
    }

    fn rank(&self, rng: &mut Rng) -> u64 {
        let u = rng.unit();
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

    /// YCSB's scrambled pick, with `gluon-bench`'s salt.
    fn pick(&self, rng: &mut Rng) -> u64 {
        mix(self.rank(rng).wrapping_add(0xA076_1D64_78BD_642F)) % self.n
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Dist {
    Uniform,
    Zipf,
}

impl Dist {
    fn name(self) -> &'static str {
        match self {
            Dist::Uniform => "uniform",
            Dist::Zipf => "zipf",
        }
    }
}

/// Thread `t`'s `ops` key indexes.
fn sequence(dist: Dist, zipf: &Zipf, keys: u64, t: usize, ops: usize) -> Vec<u32> {
    let mut rng = Rng(0x00C0_FFEE ^ (t as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    (0..ops)
        .map(|_| match dist {
            Dist::Uniform => rng.below(keys) as u32,
            Dist::Zipf => zipf.pick(&mut rng) as u32,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The store

fn options(adaptive: bool) -> Options {
    let mut o = Options::legacy_runs();
    o.block_cache_bytes = CACHE;
    o.memory_budget = BUDGET + gluon_storage::budget::decoder_pool_bytes(&o);
    o.background = Background::Threads;
    o.adaptive_io = adaptive;
    o
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn load(dir: &Path, n: u64) {
    let t = Instant::now();
    let db = Db::open(StdFs::uncached(), dir, options(true)).unwrap();
    let mut rng = Rng(1);
    let mut b = WriteBatch::new();
    let mut v = vec![0u8; VALUE_SIZE];
    for i in 0..n {
        for c in v.chunks_mut(8) {
            let w = rng.next().to_le_bytes();
            c.copy_from_slice(&w[..c.len()]);
        }
        b.put(&key(i), &v);
        if b.len() >= 1000 {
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
    println!("loaded {n} keys in {:.1} s", t.elapsed().as_secs_f64());
}

/// Opens the store and gets every key once, so every page is cached.
fn open_warm(dir: &Path, n: u64, adaptive: bool) -> Db {
    let db = Db::open(StdFs::uncached(), dir, options(adaptive)).unwrap();
    for i in 0..n {
        assert!(db.get(&key(i)).unwrap().is_some(), "key {i} missing");
    }
    let shape = db.shape();
    let pinned = db.table_charges().iter().filter(|c| c.pinned).count();
    println!(
        "opened (adaptive_io={adaptive}): tables per level {:?}, imms {}, tables pinned {pinned} of {}, \
         cache usage {} B, entries {}",
        shape.tables,
        shape.imms,
        db.table_charges().len(),
        db.cache_usage(),
        db.cache_entries()
    );
    db
}

/// Thread `t`'s page accesses: the `(file, index)` of every page-cache hit
/// its `get`s make, in order, recorded single-threaded.
fn record(db: &Db, seq: &[u32]) -> Vec<(u64, u64)> {
    let pages = db.page_cache().expect("a page cache");
    pages.trace_start();
    for &i in seq {
        black_box(db.get(&key(u64::from(i))).unwrap());
    }
    let ev = pages.trace_take();
    let misses = ev.iter().filter(|e| e.kind == TraceKind::Miss).count();
    let hits: Vec<(u64, u64)> = ev
        .iter()
        .filter(|e| e.kind == TraceKind::Hit)
        .map(|e| (e.file, e.index))
        .collect();
    assert_eq!(misses, 0, "a timed get missed the page cache");
    assert_eq!(
        hits.len(),
        seq.len(),
        "expected one page hit per get (a key page; tables Full)"
    );
    hits
}

// ---------------------------------------------------------------------------
// The scratch copy of a shard

/// The map's hasher: one multiply-mix of the two key words.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        mix(self.0)
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(*b);
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = mix(self.0 ^ n);
    }
}

/// A page handle: a header the size of `CachedPage`'s derived layout and a
/// separate 4 KiB frame, as the engine's `Arc<CachedPage>`.
struct MPage {
    meta: [u64; 8],
    frame: Box<[u8; 4096]>,
}

type MMap = HashMap<(u64, u64), (Arc<MPage>, u32), BuildHasherDefault<KeyHasher>>;

#[repr(align(128))]
struct LockedShard(RwLock<MMap>);

#[repr(align(128))]
struct PlainShard(MMap);

struct Mimic {
    bits: u32,
    locked: Box<[LockedShard]>,
    plain: Box<[PlainShard]>,
}

impl Mimic {
    /// The pages `traces` hit, sharded as `pages` shards them.
    fn new(pages: &Pages, traces: &[&[(u64, u64)]]) -> Mimic {
        let n = pages.shards();
        let bits = n.trailing_zeros();
        let mut maps: Vec<MMap> = (0..n).map(|_| MMap::default()).collect();
        for t in traces {
            for &(f, i) in t.iter() {
                let s = pages.shard_of(f, i);
                let len = maps[s].len() as u32;
                maps[s].entry((f, i)).or_insert_with(|| {
                    let mut frame = Box::new([0u8; 4096]);
                    frame[0] = (f ^ i) as u8;
                    (
                        Arc::new(MPage {
                            meta: [f, i, 0, 0, 0, 0, 0, 0],
                            frame,
                        }),
                        len,
                    )
                });
            }
        }
        let plain: Box<[PlainShard]> = maps.iter().map(|m| PlainShard(m.clone())).collect();
        let locked: Box<[LockedShard]> = maps
            .into_iter()
            .map(|m| LockedShard(RwLock::new(m)))
            .collect();
        assert_eq!(1usize << bits, n);
        Mimic {
            bits,
            locked,
            plain,
        }
    }
}

// ---------------------------------------------------------------------------
// Layers

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Layer {
    DbGet,
    PagesGet,
    MimicLockClone,
    MimicNolockClone,
    MimicLockBorrow,
    MimicNolockBorrow,
    EpochPin,
    ArcswapLoad,
    DbGetAdaptiveOff,
}

impl Layer {
    fn name(self) -> &'static str {
        match self {
            Layer::DbGet => "db_get",
            Layer::PagesGet => "pages_get",
            Layer::MimicLockClone => "mimic_lock_clone",
            Layer::MimicNolockClone => "mimic_nolock_clone",
            Layer::MimicLockBorrow => "mimic_lock_borrow",
            Layer::MimicNolockBorrow => "mimic_nolock_borrow",
            Layer::EpochPin => "epoch_pin",
            Layer::ArcswapLoad => "arcswap_load",
            Layer::DbGetAdaptiveOff => "db_get_adaptive_off",
        }
    }
}

const MAIN_LAYERS: [Layer; 8] = [
    Layer::DbGet,
    Layer::PagesGet,
    Layer::MimicLockClone,
    Layer::MimicNolockClone,
    Layer::MimicLockBorrow,
    Layer::MimicNolockBorrow,
    Layer::EpochPin,
    Layer::ArcswapLoad,
];

struct World<'a> {
    db: &'a Db,
    pages: &'a Pages,
    mimic: &'a Mimic,
    shared: &'a ArcSwap<u64>,
    visible: &'a AtomicU64,
}

/// One thread's pass of `layer` over its sequence; returns a checksum.
#[inline(never)]
fn run_one(w: &World<'_>, layer: Layer, keys: &[u32], trace: &[(u64, u64)]) -> u64 {
    let mut sum = 0u64;
    match layer {
        Layer::DbGet | Layer::DbGetAdaptiveOff => {
            for &i in keys {
                let v = w.db.get(&key(u64::from(i))).unwrap().expect("a hit");
                sum = sum.wrapping_add(u64::from(v[0]));
            }
        }
        Layer::PagesGet => {
            for &(f, i) in trace {
                let p = w.pages.get(f, i).expect("a hit");
                sum = sum.wrapping_add(u64::from(p.bytes()[0]));
            }
        }
        Layer::MimicLockClone => {
            for &(f, i) in trace {
                let s = &w.mimic.locked[shard(w.mimic, w.pages, f, i)];
                let p = {
                    let g = s.0.read().unwrap();
                    Arc::clone(&g.get(&(f, i)).expect("a hit").0)
                };
                sum = sum.wrapping_add(p.meta[0] ^ u64::from(p.frame[0]));
            }
        }
        Layer::MimicNolockClone => {
            for &(f, i) in trace {
                let s = &w.mimic.plain[shard(w.mimic, w.pages, f, i)];
                let p = Arc::clone(&s.0.get(&(f, i)).expect("a hit").0);
                sum = sum.wrapping_add(p.meta[0] ^ u64::from(p.frame[0]));
            }
        }
        Layer::MimicLockBorrow => {
            for &(f, i) in trace {
                let s = &w.mimic.locked[shard(w.mimic, w.pages, f, i)];
                let g = s.0.read().unwrap();
                let p = &g.get(&(f, i)).expect("a hit").0;
                sum = sum.wrapping_add(p.meta[0] ^ u64::from(p.frame[0]));
            }
        }
        Layer::MimicNolockBorrow => {
            for &(f, i) in trace {
                let s = &w.mimic.plain[shard(w.mimic, w.pages, f, i)];
                let p = &s.0.get(&(f, i)).expect("a hit").0;
                sum = sum.wrapping_add(p.meta[0] ^ u64::from(p.frame[0]));
            }
        }
        Layer::EpochPin => {
            for &i in keys {
                let g = crossbeam_epoch::pin();
                black_box(&g);
                drop(g);
                sum = sum.wrapping_add(u64::from(i));
            }
        }
        Layer::ArcswapLoad => {
            for &i in keys {
                let g = w.shared.load();
                let seq = w.visible.load(Ordering::Acquire);
                sum = sum.wrapping_add(**g ^ seq ^ u64::from(i));
            }
        }
    }
    sum
}

#[inline(always)]
fn shard(m: &Mimic, pages: &Pages, f: u64, i: u64) -> usize {
    debug_assert_eq!(1usize << m.bits, m.locked.len());
    pages.shard_of(f, i)
}

/// `layer` at `threads` threads; thread `t` runs `keys[t]` / `traces[t]`.
/// Per-thread ns/op, in thread order.
fn timed(
    w: &World<'_>,
    layer: Layer,
    threads: usize,
    keys: &[Vec<u32>],
    traces: &[Vec<(u64, u64)>],
) -> Vec<f64> {
    let start = Barrier::new(threads);
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let (start, k, tr) = (&start, &keys[t][..], &traces[t][..]);
                s.spawn(move || {
                    // Warm this thread's path on a tenth of its sequence.
                    let n = k.len() / 10;
                    black_box(run_one(w, layer, &k[..n], &tr[..n]));
                    start.wait();
                    let t0 = Instant::now();
                    black_box(run_one(w, layer, k, tr));
                    t0.elapsed().as_nanos() as f64 / k.len() as f64
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("thread")).collect()
    })
}

fn loadavg() -> String {
    std::process::Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

#[allow(clippy::too_many_arguments)]
fn emit(
    pass: u32,
    dist: Dist,
    layer: Layer,
    threads: usize,
    ops: usize,
    ns: &[f64],
    agg_mops: f64,
) {
    let mean = ns.iter().sum::<f64>() / ns.len() as f64;
    let max = ns.iter().copied().fold(0.0, f64::max);
    let min = ns.iter().copied().fold(f64::MAX, f64::min);
    println!(
        "{ROW} pass={pass} dist={} layer={} threads={threads} ops_per_thread={ops} \
         ns_per_op_mean={mean:.2} ns_per_op_min={min:.2} ns_per_op_max={max:.2} agg_mops={agg_mops:.3}",
        dist.name(),
        layer.name()
    );
}

#[test]
#[ignore = "measurement: run with --release --ignored --nocapture"]
fn hitpath_contention() {
    let threads: Vec<usize> = env::var("GLUON_HITPATH_THREADS")
        .unwrap_or_else(|_| "1,2,4,6".to_string())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let ops: usize = var("GLUON_HITPATH_OPS", 1_000_000);
    let passes: u32 = var("GLUON_HITPATH_PASSES", 3);
    let n: u64 = var("GLUON_HITPATH_KEYS", 1_000_000);
    let wanted: Option<Vec<String>> = env::var("GLUON_HITPATH_LAYERS")
        .ok()
        .map(|s| s.split(',').map(|x| x.trim().to_string()).collect());
    let on = |l: Layer| {
        wanted
            .as_ref()
            .is_none_or(|w| w.iter().any(|x| x == l.name()))
    };
    let tmax = threads.iter().copied().max().unwrap_or(1);
    let root = env::var_os("GLUON_HITPATH_DIR").map_or_else(env::temp_dir, PathBuf::from);
    let dir = Scratch(root.join(format!("gluon-hitpath-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    println!(
        "hitpath: {n} keys, {KEY_SIZE}+{VALUE_SIZE} B, {} MiB cache, threads {threads:?}, \
         {ops} ops/thread, {passes} passes, SIMD {}, cores {}, loadavg {}",
        CACHE >> 20,
        gluon_simd::kernels().level(),
        std::thread::available_parallelism().map_or(0, |c| c.get()),
        loadavg()
    );
    load(&dir.0, n);

    let zipf = Zipf::new(n, 0.99);
    let dists = [Dist::Uniform, Dist::Zipf];
    let keys: Vec<Vec<Vec<u32>>> = dists
        .iter()
        .map(|&d| (0..tmax).map(|t| sequence(d, &zipf, n, t, ops)).collect())
        .collect();

    let db = open_warm(&dir.0, n, true);
    let pages = db.page_cache().expect("a page cache");
    let t0 = Instant::now();
    let traces: Vec<Vec<Vec<(u64, u64)>>> = keys
        .iter()
        .map(|per| per.iter().map(|s| record(&db, s)).collect())
        .collect();
    let all: Vec<&[(u64, u64)]> = traces.iter().flatten().map(|v| &v[..]).collect();
    let mimic = Mimic::new(pages, &all);
    for (d, tr) in dists.iter().zip(&traces) {
        let mut count: HashMap<(u64, u64), u64> = HashMap::new();
        for &p in tr.iter().flatten() {
            *count.entry(p).or_default() += 1;
        }
        let mut c: Vec<u64> = count.values().copied().collect();
        c.sort_unstable_by(|a, b| b.cmp(a));
        let total: u64 = c.iter().sum();
        let top = |k: usize| 100.0 * c.iter().take(k).sum::<u64>() as f64 / total as f64;
        println!(
            "pages hit ({}): {} distinct; hottest page {:.2}% of hits, top 10 {:.2}%, top 100 {:.2}%",
            d.name(),
            c.len(),
            top(1),
            top(10),
            top(100)
        );
    }
    println!(
        "recorded traces in {:.1} s; cache shards {}",
        t0.elapsed().as_secs_f64(),
        pages.shards()
    );
    let entries = db.cache_entries();
    let shared = ArcSwap::from_pointee(7u64);
    let visible = AtomicU64::new(1);
    let w = World {
        db: &db,
        pages,
        mimic: &mimic,
        shared: &shared,
        visible: &visible,
    };
    for pass in 1..=passes {
        println!("pass {pass}: loadavg {}", loadavg());
        for (di, &d) in dists.iter().enumerate() {
            for layer in MAIN_LAYERS.into_iter().filter(|&l| on(l)) {
                for &t in &threads {
                    let ns = timed(&w, layer, t, &keys[di], &traces[di]);
                    let wall = ns.iter().copied().fold(0.0, f64::max);
                    emit(pass, d, layer, t, ops, &ns, t as f64 * 1e3 / wall);
                }
            }
        }
    }
    assert_eq!(
        db.cache_entries(),
        entries,
        "the timed gets changed the cache"
    );
    db.close().unwrap();

    if on(Layer::DbGetAdaptiveOff) {
        let db = open_warm(&dir.0, n, false);
        let w = World {
            db: &db,
            pages: db.page_cache().expect("a page cache"),
            mimic: &mimic,
            shared: &shared,
            visible: &visible,
        };
        for pass in 1..=passes {
            for (di, &d) in dists.iter().enumerate() {
                for &t in &threads {
                    let ns = timed(&w, Layer::DbGetAdaptiveOff, t, &keys[di], &traces[di]);
                    let wall = ns.iter().copied().fold(0.0, f64::max);
                    emit(
                        pass,
                        d,
                        Layer::DbGetAdaptiveOff,
                        t,
                        ops,
                        &ns,
                        t as f64 * 1e3 / wall,
                    );
                }
            }
        }
        db.close().unwrap();
    }
    println!("loadavg at end {}", loadavg());
}
