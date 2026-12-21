//! Slice 051, "Performance and memory proof": the targeted
//! microbenchmarks (measurement; reports only, not a gate). Run once on
//! `main` and once on the slice's branch, and compare:
//!
//! - **Absent `Db::get` ns/op with the entry cache on** (expect about -20%
//!   after the slice: a first absent miss no longer fills, B2). Uniform
//!   gets of keys never written, between the written ones, so each is
//!   decided by a filter. Also prints table reads per get and the entry
//!   cache's counters.
//! - **Filter probe ns at 10 and 11 bits per key** (expect no change, B1):
//!   `GF1` filters over the same keys at explicit densities 10,000 and
//!   11,000, probed with precomputed absent hashes; also prints the
//!   false-positive rate of each.
//! - **Cached-hit `get` ns/op** (expect within 2% of `main`): gets cycling
//!   over 1,000 keys, after warming them into the entry cache.
//!
//! ```sh
//! GLUON_RUN_APPROVAL=<token> GLUON_EC_POLICY_BENCH=1 GLUON_BENCH_DIR=$ram/bench \
//!   scripts/heavy cargo test -p gluon-storage --release --test entry_cache_policy_bench \
//!   -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Opt-in twice: `#[ignore]`, and `GLUON_EC_POLICY_BENCH=1`. The store
//! lives under `$GLUON_BENCH_DIR` (required: a RAM disk, `the guidelines`), in
//! `ec-policy-<keys>`, loaded once (marker file `LOADED`) and kept. Its
//! tables keep the filter density of the build that loaded them, so with
//! one store for both builds the absent-get comparison isolates the entry
//! cache (B2); remove the store before each build's run to include B1.
//! Knobs: `GLUON_EC_POLICY_BENCH_KEYS` (1,000,000 written),
//! `GLUON_EC_POLICY_BENCH_OPS` (1,000,000 measured, after as many warm-up
//! ops), `GLUON_EC_POLICY_BENCH_CACHE_MIB` (32),
//! `GLUON_EC_POLICY_BENCH_SHARE` (20, percent).
//!
//! Wall-clock time is used only for the ns figures, which nothing asserts.

mod entry_cache_util;

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use entry_cache_util::env_u64;
use gluon_storage::db::Background;
use gluon_storage::fs::{SimRng, StdFs};
use gluon_storage::key::key_hash;
use gluon_storage::testing::{FilterReader, build_filter};
use gluon_storage::{Db, Options, WriteBatch};

const VALUE: usize = 100;
const HOT: u64 = 1000;

fn enabled() -> bool {
    if std::env::var("GLUON_EC_POLICY_BENCH").ok().as_deref() == Some("1") {
        return true;
    }
    eprintln!("skipped: set GLUON_EC_POLICY_BENCH=1 and GLUON_BENCH_DIR (a RAM disk)");
    false
}

/// Key `i`, 16 bytes. The store holds the even ones.
fn key(i: u64) -> Vec<u8> {
    format!("user{i:012}").into_bytes()
}

fn val(i: u64) -> Vec<u8> {
    let mut v = i.to_le_bytes().to_vec();
    v.resize(VALUE, b'v');
    v
}

/// `$GLUON_BENCH_DIR/ec-policy-<n>`: a RAM disk, never the SSD.
fn store(n: u64) -> PathBuf {
    let root = std::env::var_os("GLUON_BENCH_DIR")
        .map(PathBuf::from)
        .expect(
            "GLUON_BENCH_DIR must name a directory on a RAM disk (the guidelines: benchmark data \
             never touches the SSD)",
        );
    root.join(format!("ec-policy-{n}"))
}

fn opts(cache: u64, share: u8) -> Options {
    let mut o = Options::legacy_runs();
    o.block_cache_bytes = cache;
    o.entry_cache_share = share;
    o.background = Background::Inline;
    o
}

/// Loads the even keys below `2n` into `dir` once; a later run reuses them.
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
    for j in 0..n {
        b.put(&key(2 * j), &val(2 * j));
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

struct Setup {
    dir: PathBuf,
    n: u64,
    ops: u64,
    cache: u64,
    share: u8,
}

fn setup() -> Setup {
    let n = env_u64("GLUON_EC_POLICY_BENCH_KEYS", 1_000_000);
    let ops = env_u64("GLUON_EC_POLICY_BENCH_OPS", 1_000_000);
    let cache = env_u64("GLUON_EC_POLICY_BENCH_CACHE_MIB", 32) << 20;
    let share = env_u64("GLUON_EC_POLICY_BENCH_SHARE", 20) as u8;
    let dir = store(n);
    eprintln!(
        "store {} ; {n} keys, {VALUE}-byte values, {} MiB cache at {share}% entry cache, \
         {ops} ops, simd {:?}",
        dir.display(),
        cache >> 20,
        gluon_simd::kernels().level()
    );
    load(&dir, n, cache);
    Setup {
        dir,
        n,
        ops,
        cache,
        share,
    }
}

/// Table reads through the `Fs`, counted.
mod counting {
    use std::fmt;
    use std::io;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, WritableFile};

    pub struct CountFs {
        pub inner: Arc<dyn Fs>,
        pub reads: Arc<AtomicU64>,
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
        fn read_block(
            &self,
            offset: u64,
            len: usize,
            spare: Option<BlockBuf>,
        ) -> io::Result<BlockBuf> {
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
}

fn open_counted(s: &Setup) -> (Db, Arc<AtomicU64>) {
    let reads = Arc::new(AtomicU64::new(0));
    let fs = Arc::new(counting::CountFs {
        inner: StdFs::uncached(),
        reads: Arc::clone(&reads),
    });
    let db = Db::open(fs, &s.dir, opts(s.cache, s.share)).unwrap();
    (db, reads)
}

#[test]
#[ignore = "benchmark: GLUON_EC_POLICY_BENCH=1, run with --release --ignored --nocapture"]
fn absent_get_ns_with_the_entry_cache_on() {
    if !enabled() {
        return;
    }
    let s = setup();
    let (db, reads) = open_counted(&s);
    let mut rng = SimRng::new(0x0051_AB5E);
    let pick = |rng: &mut SimRng| 2 * rng.below(s.n) + 1;
    for _ in 0..s.ops {
        let i = pick(&mut rng);
        black_box(db.get(&key(i)).unwrap());
    }
    let r0 = reads.load(Ordering::Relaxed);
    let st0 = db.entry_cache_stats().unwrap_or_default();
    let t = Instant::now();
    for _ in 0..s.ops {
        let i = pick(&mut rng);
        let v = db.get(&key(i)).unwrap();
        assert!(v.is_none(), "key {i} was never written");
    }
    let ns = t.elapsed().as_nanos() as f64 / s.ops as f64;
    let rpo = (reads.load(Ordering::Relaxed) - r0) as f64 / s.ops as f64;
    let st = db.entry_cache_stats().unwrap_or_default();
    eprintln!(
        "absent get: {ns:.0} ns/op, {rpo:.5} table reads/op; entry cache during the run: \
         fills {}, ghost hits {}, evictions {}; at the end: entries {}, share {} B",
        st.fills - st0.fills,
        st.ghost_hits - st0.ghost_hits,
        st.evictions - st0.evictions,
        st.entries,
        st.share_bytes
    );
    db.close().unwrap();
}

#[test]
#[ignore = "benchmark: GLUON_EC_POLICY_BENCH=1, run with --release --ignored --nocapture"]
fn cached_hit_get_ns() {
    if !enabled() {
        return;
    }
    let s = setup();
    let (db, _reads) = open_counted(&s);
    let hot: Vec<(Vec<u8>, u64)> = (0..HOT)
        .map(|j| {
            let i = 2 * ((j * 7919) % s.n);
            (key(i), i)
        })
        .collect();
    for _ in 0..3 {
        for (k, _) in &hot {
            black_box(db.get(k).unwrap());
        }
    }
    let cached = hot
        .iter()
        .filter(|(k, _)| db.entry_cache_peek(k).is_some())
        .count();
    let t = Instant::now();
    for j in 0..s.ops {
        let (k, i) = &hot[(j % HOT) as usize];
        let v = db.get(k).unwrap();
        debug_assert_eq!(v.as_deref(), Some(val(*i).as_slice()));
        black_box(v);
    }
    let ns = t.elapsed().as_nanos() as f64 / s.ops as f64;
    eprintln!("cached hit get: {ns:.0} ns/op over {HOT} keys ({cached} of them cached)");
    db.close().unwrap();
}

#[test]
#[ignore = "benchmark: GLUON_EC_POLICY_BENCH=1, run with --release --ignored --nocapture"]
fn filter_probe_ns_at_10_and_11_bits_per_key() {
    if !enabled() {
        return;
    }
    let n = env_u64("GLUON_EC_POLICY_BENCH_KEYS", 1_000_000);
    let probes = env_u64("GLUON_EC_POLICY_BENCH_OPS", 1_000_000) * 10;
    let hashes: Vec<u64> = (0..n).map(|j| key_hash(&key(2 * j))).collect();
    let absent: Vec<u64> = (0..probes).map(|j| key_hash(&key(2 * j + 1))).collect();
    eprintln!("{n} keys, {probes} absent probes (hashes precomputed)");
    for mb in [10_000u32, 11_000] {
        let f = build_filter(&hashes, mb);
        let r = FilterReader::parse(&f).unwrap();
        // Warm the filter's lines.
        let mut fp = absent.iter().filter(|&&h| r.may_contain(h)).count();
        let t = Instant::now();
        let mut hits = 0usize;
        for &h in &absent {
            hits += usize::from(black_box(r.may_contain(black_box(h))));
        }
        let ns = t.elapsed().as_nanos() as f64 / probes as f64;
        fp = fp.max(hits);
        eprintln!(
            "{mb} millibits per key: {} filter bytes, {ns:.2} ns/probe, FP {:.4}%",
            f.len(),
            fp as f64 * 100.0 / probes as f64
        );
    }
}
