//! Slice 012 (block cache), acceptance 3: the cache inside the engine, over
//! `SimFs` wrapped in a counter of `ReadableFile::read_exact_at` calls.
//!
//! - Results are identical with `block_cache_bytes` 0, 8 KiB and 64 MiB on
//!   a differential workload with flushes and compactions, and match a
//!   `BTreeMap` model. Seeds: `GLUON_CACHE_SEEDS` (default 8),
//!   `GLUON_CACHE_SEED=n` replays one. 256 KiB is added as a size that
//!   holds many 256 B blocks and still evicts.
//! - A second `get` of the same key makes no `Fs` read; with
//!   `block_cache_bytes = 0` every `get` of a table key reads.
//! - Stale keys: after compaction deletes tables, reads stay correct.
//! - `cache_usage()` stays within the capacity and charges block bytes.
//! - A block that fails verification is an error and is not cached.
//! - Crash and recover cycles (`PowerLoss` and `Process`) with the cache
//!   on. Seeds: `GLUON_CACHE_CRASH_SEEDS` (default 6), same replay variable.
//! - Concurrent readers during writes, flushes and compactions see only
//!   values of the key they asked for.
//!
//! Readings of the slice these tests rely on (see the red-commit report):
//!
//! - **Bound.** With no read in flight, `cache_usage() <= block_cache_bytes`
//!   (the excess of one entry per shard is transient, during an insert).
//! - **Fill** (maintainer ruling). Point reads and user scans fill the
//!   cache; flush and compaction reads do not: after flushes and
//!   compactions but no read, `cache_usage()` is 0. Index and filter blocks
//!   stay outside the cache, so flushing and opening tables charge nothing
//!   either.
//! - **Probe.** The table iterator probes the cache (requirement 4), so a
//!   scan over blocks that point reads cached makes no `Fs` read.

use std::collections::BTreeMap;
use std::env;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use gluon_storage::cache::ENTRY_OVERHEAD;
use gluon_storage::fs::{CrashKind, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::{Db, Error, Options, Snapshot};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

const DIR: &str = "/db";
const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;

// ---------------------------------------------------------------------------
// A counting `Fs`

/// Forwards every call to a `SimFs` and counts `read_exact_at` calls on the
/// files it opens (successful or not).
#[derive(Debug, Clone)]
struct CountingFs {
    inner: SimFs,
    reads: Arc<AtomicU64>,
}

#[derive(Debug)]
struct CountingReader {
    inner: Arc<dyn ReadableFile>,
    reads: Arc<AtomicU64>,
}

impl ReadableFile for CountingReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.read_exact_at(offset, buf)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for CountingFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(Arc::new(CountingReader {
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
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

/// A store on `sim`, through a fresh counter.
struct Store {
    db: Db,
    reads: Arc<AtomicU64>,
}

impl Store {
    fn open(sim: &SimFs, opts: Options) -> Result<Store, Error> {
        let reads = Arc::new(AtomicU64::new(0));
        let fs = CountingFs {
            inner: sim.clone(),
            reads: Arc::clone(&reads),
        };
        let db = Db::open(Arc::new(fs), Path::new(DIR), opts)?;
        Ok(Store { db, reads })
    }

    fn reads(&self) -> u64 {
        self.reads.load(Ordering::SeqCst)
    }

    /// `Fs` reads `f` made, and its result.
    fn counted<T>(&self, f: impl FnOnce(&Db) -> T) -> (u64, T) {
        let before = self.reads();
        let r = f(&self.db);
        (self.reads() - before, r)
    }
}

// ---------------------------------------------------------------------------
// Options and helpers

/// Small sizes, so that flush, WAL rollover and compaction happen often.
fn small(cache: u64) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 2048;
        o.wal_segment_bytes = 4096;
        o.block_bytes = 256;
        o.table_bytes = 2048;
        o.l0_compaction_trigger = 2;
        o.level_base_bytes = 8192;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o.block_cache_bytes = cache;
        o
    }
}

/// Sizes large enough that nothing flushes or compacts on its own.
fn roomy(cache: u64) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 64 << 20;
        o.wal_segment_bytes = 64 << 20;
        o.block_bytes = 4096;
        o.table_bytes = 8 << 20;
        o.l0_compaction_trigger = 64;
        o.level_base_bytes = 64 << 20;
        o.level_multiplier = 10;
        o.sync_writes = false;
        o.block_cache_bytes = cache;
        // Slice 028: these shares exceed the 256 MiB default budget.
        o.memory_budget = 1 << 40;
        o
    }
}

fn env_u64(name: &str) -> Option<u64> {
    env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

fn seeds(count_var: &str, default: u64) -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_CACHE_SEED") {
        return vec![s];
    }
    (0..env_u64(count_var).unwrap_or(default)).collect()
}

fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{:02x?}..({} B)", &k[..24], k.len())
    } else {
        format!("{k:02x?}")
    }
}

/// Keys that stress ordering: empty, NUL bytes, `FF` bytes, a long key.
fn universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"\x00".to_vec(),
        b"a".to_vec(),
        b"a\x00".to_vec(),
        b"\x7f\xff".to_vec(),
        b"\xff".to_vec(),
        b"\xff\xff".to_vec(),
        vec![0xFF; 8],
        vec![b'm'; 300],
    ];
    for i in 0..48 {
        u.push(format!("key{i:03}").into_bytes());
    }
    u
}

fn key(i: u32) -> Vec<u8> {
    format!("key{i:06}").into_bytes()
}

fn rand_value(rng: &mut SimRng) -> Vec<u8> {
    let n = match rng.below(16) {
        0 => 0,
        1 => 300 + rng.below(1800),
        _ => 1 + rng.below(60),
    };
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

/// Table numbers in the store directory.
fn tables(sim: &SimFs) -> Vec<u64> {
    sim.list(Path::new(DIR))
        .unwrap()
        .iter()
        .filter_map(|n| n.strip_suffix(".gtb"))
        .map(|n| u64::from_str_radix(n, 16).unwrap())
        .collect()
}

/// Full scan, every `get` and one `multi_get` of `keys`, against `m`.
fn check(db: &Db, m: &Model, keys: &[Vec<u8>], ctx: &str) {
    let all = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    let want: Vec<(Vec<u8>, Vec<u8>)> = m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    assert!(all == want, "{ctx}: full scan differs from the model");
    for k in keys {
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
        assert_eq!(got.as_ref(), m.get(k), "{ctx}: get {}", show(k));
    }
    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let got = db
        .multi_get(&refs)
        .unwrap_or_else(|e| panic!("{ctx}: multi_get: {e}"));
    for (k, g) in keys.iter().zip(got) {
        assert_eq!(g.as_ref(), m.get(k), "{ctx}: multi_get {}", show(k));
    }
}

fn check_usage(db: &Db, cap: u64, ctx: &str) {
    let u = db.cache_usage();
    assert!(u <= cap, "{ctx}: cache_usage {u} above capacity {cap}");
}

// ---------------------------------------------------------------------------
// Options

/// Requirement 1: the default is 8 MiB.
#[test]
fn default_block_cache_is_8_mib() {
    assert_eq!(Options::default().block_cache_bytes, 8 * MIB);
}

// ---------------------------------------------------------------------------
// Hits make no `Fs` read

/// A second `get` of the same key makes no `Fs` read; nor does a
/// `multi_get` of keys whose blocks are cached. Holds for values,
/// tombstones, `FF` and empty keys, in L0 and after compaction to L1.
#[test]
fn second_get_makes_no_fs_read() {
    let sim = SimFs::new();
    let s = Store::open(&sim, roomy(64 * MIB)).unwrap();
    let mut m = Model::new();
    let mut keys: Vec<Vec<u8>> = (0..400).map(key).collect();
    keys.extend(universe());
    for (i, k) in keys.iter().enumerate() {
        let v = format!("value-{i}").into_bytes();
        s.db.put(k, &v).unwrap();
        m.insert(k.clone(), v);
    }
    for k in keys.iter().step_by(5) {
        s.db.delete(k).unwrap();
        m.remove(k);
    }
    s.db.flush().unwrap();

    for phase in ["L0", "after compaction"] {
        if phase != "L0" {
            s.db.compact().unwrap();
        }
        let (cold, got) = s.counted(|db| db.get(&keys[7]).unwrap());
        assert_eq!(got.as_ref(), m.get(&keys[7]), "{phase}");
        assert!(cold > 0, "{phase}: a cold get of a table key read nothing");
        let (warm, got) = s.counted(|db| db.get(&keys[7]).unwrap());
        assert_eq!(got.as_ref(), m.get(&keys[7]), "{phase}");
        assert_eq!(
            warm, 0,
            "{phase}: the second get of the same key read the Fs"
        );

        // Warm every block, then nothing reads.
        for k in &keys {
            assert_eq!(s.db.get(k).unwrap().as_ref(), m.get(k), "{phase}");
        }
        for k in &keys {
            let (n, got) = s.counted(|db| db.get(k).unwrap());
            assert_eq!(got.as_ref(), m.get(k), "{phase}: get {}", show(k));
            assert_eq!(n, 0, "{phase}: a repeated get of {} read the Fs", show(k));
        }
        let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
        let (n, got) = s.counted(|db| db.multi_get(&refs).unwrap());
        assert_eq!(n, 0, "{phase}: a multi_get of cached blocks read the Fs");
        for (k, g) in keys.iter().zip(got) {
            assert_eq!(g.as_ref(), m.get(k), "{phase}: multi_get {}", show(k));
        }
    }
}

/// With `block_cache_bytes = 0` every `get` of a table key reads the `Fs`,
/// and the usage stays 0.
#[test]
fn disabled_cache_reads_on_every_get() {
    let sim = SimFs::new();
    let s = Store::open(&sim, roomy(0)).unwrap();
    for i in 0..200 {
        s.db.put(&key(i), format!("v{i}").as_bytes()).unwrap();
    }
    s.db.flush().unwrap();
    for i in [0u32, 1, 99, 199] {
        for round in 0..5 {
            let (n, got) = s.counted(|db| db.get(&key(i)).unwrap());
            assert_eq!(got, Some(format!("v{i}").into_bytes()));
            assert!(
                n > 0,
                "get {i} round {round} read nothing with the cache off"
            );
        }
        let (n, _) = s.counted(|db| db.multi_get(&[&key(i)]).unwrap());
        assert!(n > 0, "multi_get {i} read nothing with the cache off");
    }
    assert_eq!(s.db.cache_usage(), 0);
}

// ---------------------------------------------------------------------------
// What fills the cache

/// Flushes and compactions read no data block into the cache, and opening
/// tables charges nothing (index and filter stay outside it).
#[test]
fn flush_and_compaction_do_not_fill_the_cache() {
    let sim = SimFs::new();
    let s = Store::open(&sim, small(64 * MIB)).unwrap();
    let mut rng = SimRng::new(12);
    let u = universe();
    for i in 0..3000 {
        let k = &u[rng.below(u.len() as u64) as usize];
        s.db.put(k, &rand_value(&mut rng)).unwrap();
        if i % 500 == 0 {
            s.db.flush().unwrap();
        }
    }
    s.db.flush().unwrap();
    s.db.compact().unwrap();
    assert!(tables(&sim).len() > 1, "the workload built tables");
    assert_eq!(
        s.db.cache_usage(),
        0,
        "flush or compaction filled the cache with no point read"
    );
    s.db.get(&u[3]).unwrap();
    s.db.get(&u[10]).unwrap();
    assert!(s.db.cache_usage() > 0, "point reads filled nothing");
}

/// User scans fill the cache (maintainer ruling, RocksDB parity:
/// `ReadOptions::fill_cache` defaults to true for iterators too): a second
/// scan over the same range reads nothing. The store has an L1 and an L0
/// table, so both the level and the L0 iterators are covered. A full scan
/// and a bounded scan with a limit each run on a fresh store.
#[test]
fn user_scans_fill_the_cache() {
    type Range = (&'static [u8], Option<Vec<u8>>, usize);
    let ranges: [Range; 2] = [(b"", None, usize::MAX), (b"key000500", Some(key(900)), 100)];
    for (start, end, limit) in ranges {
        let ctx = format!("scan from {} limit {limit}", show(start));
        let sim = SimFs::new();
        let s = Store::open(&sim, roomy(64 * MIB)).unwrap();
        let mut m = Model::new();
        for i in 0..2000 {
            let v = vec![b'x'; 40];
            s.db.put(&key(i), &v).unwrap();
            m.insert(key(i), v);
        }
        s.db.flush().unwrap();
        s.db.compact().unwrap();
        for i in (0..2000).step_by(3) {
            let v = format!("new-{i}").into_bytes();
            s.db.put(&key(i), &v).unwrap();
            m.insert(key(i), v);
        }
        s.db.flush().unwrap();
        assert_eq!(s.db.cache_usage(), 0, "{ctx}: filled before the scan");

        let want: Vec<(Vec<u8>, Vec<u8>)> = m
            .range(start.to_vec()..)
            .take_while(|(k, _)| end.as_ref().is_none_or(|e| *k < e))
            .take(limit)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert!(!want.is_empty());
        let (cold, got) = s.counted(|db| db.scan(start, end.as_deref(), limit).unwrap());
        assert!(got == want, "{ctx}: first scan differs from the model");
        assert!(cold > 0, "{ctx}: a cold scan read nothing");
        assert!(s.db.cache_usage() > 0, "{ctx}: a user scan filled nothing");
        let (warm, got) = s.counted(|db| db.scan(start, end.as_deref(), limit).unwrap());
        assert!(got == want, "{ctx}: second scan differs from the model");
        assert_eq!(
            warm, 0,
            "{ctx}: the second scan over the same range read the Fs"
        );
    }
}

/// Requirement 4: the table iterator probes the cache. Once point reads
/// have cached every block of a one-table store, a full scan reads nothing.
#[test]
fn scan_over_cached_blocks_reads_nothing() {
    let sim = SimFs::new();
    let s = Store::open(&sim, roomy(64 * MIB)).unwrap();
    let mut m = Model::new();
    for i in 0..2000 {
        let v = format!("value-{i:06}-{}", "y".repeat((i % 50) as usize)).into_bytes();
        s.db.put(&key(i), &v).unwrap();
        m.insert(key(i), v);
    }
    s.db.flush().unwrap();
    assert_eq!(tables(&sim).len(), 1);
    for i in 0..2000 {
        s.db.get(&key(i)).unwrap();
    }
    let (n, all) = s.counted(|db| db.scan(b"", None, usize::MAX).unwrap());
    let want: Vec<(Vec<u8>, Vec<u8>)> = m.into_iter().collect();
    assert!(all == want, "scan differs from the model");
    assert_eq!(n, 0, "a scan over cached blocks read the Fs");
}

// ---------------------------------------------------------------------------
// Usage

/// The charge counts the bytes the cache holds: a cached 3,000-byte value
/// charges at least that, plus `ENTRY_OVERHEAD`, and at most three 4 KiB
/// units with their overhead. Slice 040 re-baseline (format-neutral): v1
/// caches one block holding the value; v2 caches the key page and the run
/// page holding it. (The 50,000-byte value this test used is 13 run pages
/// in v2, past the old one-block upper bound.)
#[test]
fn usage_charges_the_block_bytes() {
    let sim = SimFs::new();
    let s = Store::open(&sim, roomy(64 * MIB)).unwrap();
    assert_eq!(s.db.cache_usage(), 0, "a new store's cache is empty");
    let big = 3_000u64;
    s.db.put(b"big1", &vec![1u8; big as usize]).unwrap();
    s.db.flush().unwrap();
    s.db.get(b"big1").unwrap().unwrap();
    let u1 = s.db.cache_usage();
    assert!(
        u1 >= big + ENTRY_OVERHEAD,
        "one cached block of a {big} B value charges {u1}"
    );
    assert!(
        u1 <= 3 * (4096 + ENTRY_OVERHEAD + 128),
        "the cached units of a {big} B value charge {u1}"
    );
    // A hit charges nothing more.
    s.db.get(b"big1").unwrap().unwrap();
    assert_eq!(s.db.cache_usage(), u1, "a hit changed the charge");

    s.db.put(b"big2", &vec![2u8; big as usize]).unwrap();
    s.db.flush().unwrap();
    s.db.get(b"big2").unwrap().unwrap();
    let u2 = s.db.cache_usage();
    assert!(
        u2 >= u1 + big + ENTRY_OVERHEAD,
        "two cached blocks charge {u2}, one charged {u1}"
    );
}

/// `cache_usage()` never exceeds the capacity across point reads of a store
/// several times larger than the cache, and the cache holds something.
///
/// 1 MiB (two shards by `shard_count`), so the cache holds many 4 KiB
/// blocks and evicts.
#[test]
fn usage_stays_within_capacity() {
    const CAP: u64 = MIB;
    let sim = SimFs::new();
    let mut o = roomy(CAP);
    o.table_bytes = 256 * KIB;
    let s = Store::open(&sim, o).unwrap();
    let n = 24_000u32;
    for i in 0..n {
        s.db.put(&key(i), &vec![(i % 251) as u8; 100 + (i % 100) as usize])
            .unwrap();
    }
    s.db.flush().unwrap();
    s.db.compact().unwrap();
    let mut rng = SimRng::new(7);
    for j in 0..8000 {
        let i = rng.below(u64::from(n)) as u32;
        assert_eq!(
            s.db.get(&key(i)).unwrap(),
            Some(vec![(i % 251) as u8; 100 + (i % 100) as usize])
        );
        check_usage(&s.db, CAP, &format!("after get {j}"));
    }
    assert!(s.db.cache_usage() > 0, "a 1 MiB cache held nothing");
}

// ---------------------------------------------------------------------------
// Stale keys

/// Every round overwrites the same keys and flushes a new table whose blocks
/// sit at the same offsets as the last one's; compaction then deletes the
/// old tables. Reads, cached or not, return the newest values.
#[test]
fn reads_stay_correct_after_compaction_deletes_tables() {
    for cache in [8 * KIB, 256 * KIB, 64 * MIB] {
        let sim = SimFs::new();
        let s = Store::open(&sim, roomy(cache)).unwrap();
        let mut m = Model::new();
        let keys: Vec<Vec<u8>> = (0..60).map(key).collect();
        let mut deleted_tables = 0;
        for round in 0..8u32 {
            let ctx = format!("cache {cache}, round {round}");
            for (i, k) in keys.iter().enumerate() {
                if (i as u32 + round).is_multiple_of(7) {
                    s.db.delete(k).unwrap();
                    m.remove(k);
                } else {
                    let v = format!("r{round}-k{i}-{}", "z".repeat(i % 9)).into_bytes();
                    s.db.put(k, &v).unwrap();
                    m.insert(k.clone(), v);
                }
            }
            s.db.flush().unwrap();
            // Twice: the second pass is served from the cache.
            check(&s.db, &m, &keys, &format!("{ctx}: after flush"));
            check(&s.db, &m, &keys, &format!("{ctx}: after flush, warm"));
            if round % 2 == 1 {
                let before = tables(&sim);
                s.db.compact().unwrap();
                let after = tables(&sim);
                deleted_tables += before.iter().filter(|t| !after.contains(t)).count();
                check(&s.db, &m, &keys, &format!("{ctx}: after compaction"));
                check(&s.db, &m, &keys, &format!("{ctx}: after compaction, warm"));
            }
            check_usage(&s.db, cache, &ctx);
        }
        assert!(
            deleted_tables > 0,
            "cache {cache}: compaction deleted no table"
        );
    }
}

// ---------------------------------------------------------------------------
// Corruption

/// A data block that fails its checksum is `Corruption` on every read and
/// is never cached.
#[test]
fn corrupt_block_is_an_error_and_not_cached() {
    let base = SimFs::new();
    {
        let s = Store::open(&base, roomy(64 * MIB)).unwrap();
        for i in 0..20 {
            s.db.put(&key(i), format!("v{i}").as_bytes()).unwrap();
        }
        s.db.flush().unwrap();
    }
    let t = tables(&base);
    assert_eq!(t.len(), 1);
    let path = PathBuf::from(DIR).join(format!("{:016x}.gtb", t[0]));
    // The first data block starts at offset 0 and its header alone is
    // longer than 63 bytes.
    for pos in [0usize, 5, 33, 63] {
        let sim = base.crash(CrashKind::Process, &mut SimRng::new(0));
        let mut bytes = sim.read_all(&path).unwrap();
        bytes[pos] ^= 0x10;
        sim.remove(&path).unwrap();
        let mut f = sim.create(&path).unwrap();
        f.append(&bytes).unwrap();
        f.sync().unwrap();
        sim.sync_dir(Path::new(DIR)).unwrap();

        let s = Store::open(&sim, roomy(64 * MIB))
            .unwrap_or_else(|e| panic!("flip at {pos}: open checks no data block: {e}"));
        for attempt in 0..3 {
            let r = s.db.get(&key(0));
            assert!(
                matches!(r, Err(Error::Corruption(_))),
                "flip at {pos}, attempt {attempt}: get of a key in the damaged block: {r:?}"
            );
        }
        assert_eq!(
            s.db.cache_usage(),
            0,
            "flip at {pos}: a block that failed verification was cached"
        );
    }
}

// ---------------------------------------------------------------------------
// Differential: cache sizes 0, 8 KiB, 256 KiB and 64 MiB

/// One seeded workload; returns the transcript of every read's result.
fn run_workload(seed: u64, cache: u64) -> Vec<String> {
    let ctx = |i: usize| {
        format!("seed {seed} (replay with GLUON_CACHE_SEED={seed}), cache {cache}, op {i}")
    };
    let sim = SimFs::new();
    let s = Store::open(&sim, small(cache)).unwrap();
    let db = &s.db;
    let u = universe();
    let mut rng = SimRng::new(seed);
    let mut m = Model::new();
    let mut snaps: Vec<(Snapshot, Model)> = Vec::new();
    let mut out = Vec::new();
    let pick = |rng: &mut SimRng| -> Vec<u8> {
        let n = if rng.chance(1, 2) { 12 } else { u.len() };
        u[rng.below(n as u64) as usize].clone()
    };

    for i in 0..1500 {
        match rng.below(100) {
            0..=39 => {
                let (k, v) = (pick(&mut rng), rand_value(&mut rng));
                db.put(&k, &v)
                    .unwrap_or_else(|e| panic!("{}: put: {e}", ctx(i)));
                m.insert(k, v);
            }
            40..=49 => {
                let k = pick(&mut rng);
                db.delete(&k)
                    .unwrap_or_else(|e| panic!("{}: delete: {e}", ctx(i)));
                m.remove(&k);
            }
            50..=74 => {
                let k = pick(&mut rng);
                let got = db
                    .get(&k)
                    .unwrap_or_else(|e| panic!("{}: get: {e}", ctx(i)));
                assert_eq!(got.as_ref(), m.get(&k), "{}: get {}", ctx(i), show(&k));
                out.push(format!("get {k:02x?} {got:02x?}"));
            }
            75..=79 => {
                let ks: Vec<Vec<u8>> = (0..1 + rng.below(6)).map(|_| pick(&mut rng)).collect();
                let refs: Vec<&[u8]> = ks.iter().map(Vec::as_slice).collect();
                let got = db
                    .multi_get(&refs)
                    .unwrap_or_else(|e| panic!("{}: multi_get: {e}", ctx(i)));
                for (k, g) in ks.iter().zip(&got) {
                    assert_eq!(g.as_ref(), m.get(k), "{}: multi_get {}", ctx(i), show(k));
                }
                out.push(format!("multi_get {got:02x?}"));
            }
            80..=84 => {
                let (a, b) = (pick(&mut rng), pick(&mut rng));
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                let limit = 1 + rng.below(20) as usize;
                let got = db
                    .scan(&lo, Some(&hi), limit)
                    .unwrap_or_else(|e| panic!("{}: scan: {e}", ctx(i)));
                let want: Vec<(Vec<u8>, Vec<u8>)> = m
                    .range(lo.clone()..hi.clone())
                    .take(limit)
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                assert!(got == want, "{}: scan differs from the model", ctx(i));
                out.push(format!("scan {got:02x?}"));
            }
            85..=88 => {
                if snaps.len() >= 2 {
                    snaps.remove(0);
                }
                snaps.push((db.snapshot(), m.clone()));
            }
            89..=92 if !snaps.is_empty() => {
                let (snap, sm) = &snaps[rng.below(snaps.len() as u64) as usize];
                let k = pick(&mut rng);
                let got = db
                    .get_at(snap, &k)
                    .unwrap_or_else(|e| panic!("{}: get_at: {e}", ctx(i)));
                assert_eq!(got.as_ref(), sm.get(&k), "{}: get_at {}", ctx(i), show(&k));
                out.push(format!("get_at {k:02x?} {got:02x?}"));
            }
            93..=96 => db
                .flush()
                .unwrap_or_else(|e| panic!("{}: flush: {e}", ctx(i))),
            97..=99 => db
                .compact()
                .unwrap_or_else(|e| panic!("{}: compact: {e}", ctx(i))),
            _ => {}
        }
        if cache == 0 {
            assert_eq!(db.cache_usage(), 0, "{}: cache off, usage not 0", ctx(i));
        } else {
            check_usage(db, cache, &ctx(i));
        }
    }
    drop(snaps);
    check(db, &m, &u, &format!("{}: final", ctx(1500)));
    out
}

#[test]
fn results_identical_across_cache_sizes() {
    for seed in seeds("GLUON_CACHE_SEEDS", 8) {
        let off = run_workload(seed, 0);
        assert!(!off.is_empty());
        for cache in [8 * KIB, 256 * KIB, 64 * MIB] {
            let on = run_workload(seed, cache);
            assert!(
                on == off,
                "seed {seed} (replay with GLUON_CACHE_SEED={seed}): cache {cache} \
                 gave different results from cache 0"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Crash and recover cycles

/// With every write synced, each crash (power loss or process) and reopen
/// keeps every acknowledged write, and reads through a warm cache before
/// the crash and a cold one after it agree with the model.
#[test]
fn crash_and_recover_cycles_with_cache() {
    for seed in seeds("GLUON_CACHE_CRASH_SEEDS", 6) {
        for cache in [8 * KIB, 256 * KIB, 64 * MIB] {
            let mut rng = SimRng::new(seed ^ 0xC4A5);
            let mut opts = small(cache);
            opts.sync_writes = true;
            let u = universe();
            let mut m = Model::new();
            let mut sim = SimFs::new();
            let mut s = Store::open(&sim, opts.clone()).unwrap();
            for cycle in 0..4 {
                let ctx = format!(
                    "seed {seed} (replay with GLUON_CACHE_SEED={seed}), cache {cache}, cycle {cycle}"
                );
                for i in 0..150 {
                    let k = u[rng.below(u.len() as u64) as usize].clone();
                    match rng.below(20) {
                        0..=9 => {
                            let v = rand_value(&mut rng);
                            s.db.put(&k, &v)
                                .unwrap_or_else(|e| panic!("{ctx}, op {i}: put: {e}"));
                            m.insert(k, v);
                        }
                        10..=11 => {
                            s.db.delete(&k)
                                .unwrap_or_else(|e| panic!("{ctx}, op {i}: delete: {e}"));
                            m.remove(&k);
                        }
                        12..=17 => {
                            let got =
                                s.db.get(&k)
                                    .unwrap_or_else(|e| panic!("{ctx}, op {i}: get: {e}"));
                            assert_eq!(got.as_ref(), m.get(&k), "{ctx}, op {i}: get {}", show(&k));
                        }
                        18 => {
                            s.db.flush()
                                .unwrap_or_else(|e| panic!("{ctx}, op {i}: flush: {e}"))
                        }
                        _ => {
                            s.db.compact()
                                .unwrap_or_else(|e| panic!("{ctx}, op {i}: compact: {e}"))
                        }
                    }
                }
                check(&s.db, &m, &u, &format!("{ctx}: before the crash"));
                let kind = if rng.chance(1, 2) {
                    CrashKind::PowerLoss
                } else {
                    CrashKind::Process
                };
                let img = sim.crash(kind, &mut rng);
                drop(s);
                sim = img;
                s = Store::open(&sim, opts.clone())
                    .unwrap_or_else(|e| panic!("{ctx}: reopen after {kind:?}: {e}"));
                assert_eq!(
                    s.db.cache_usage(),
                    0,
                    "{ctx}: a reopened store's cache is empty"
                );
                check(&s.db, &m, &u, &format!("{ctx}: after {kind:?}"));
                check(&s.db, &m, &u, &format!("{ctx}: after {kind:?}, warm"));
                check_usage(&s.db, cache, &ctx);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Concurrency

/// Sets the flag when dropped, panic or not.
struct SetOnDrop<'a>(&'a AtomicBool);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// Four readers `get` while a writer overwrites, flushes and compacts.
/// Every value read belongs to the key asked for, and a reader never sees
/// a key's version go backwards.
#[test]
fn concurrent_readers_see_only_their_keys() {
    const KEYS: u64 = 64;
    for cache in [32 * KIB, 64 * MIB] {
        let sim = SimFs::new();
        let s = Store::open(&sim, small(cache)).unwrap();
        let db = &s.db;
        let done = AtomicBool::new(false);
        let value = |k: u64, version: u64, pad: u64| {
            let mut v = format!("k{k:03}|{version:08}|").into_bytes();
            v.resize(v.len() + pad as usize, b'.');
            v
        };
        std::thread::scope(|sc| {
            sc.spawn(|| {
                // Ends the readers even if the writer panics.
                let _done = SetOnDrop(&done);
                let mut rng = SimRng::new(99);
                for version in 1..=2500u64 {
                    let k = rng.below(KEYS);
                    db.put(
                        format!("k{k:03}").as_bytes(),
                        &value(k, version, rng.below(80)),
                    )
                    .unwrap();
                    if version % 150 == 0 {
                        db.flush().unwrap();
                    }
                    if version % 700 == 0 {
                        db.compact().unwrap();
                    }
                }
            });
            for t in 0..4u64 {
                let done = &done;
                sc.spawn(move || {
                    let mut rng = SimRng::new(1000 + t);
                    let mut seen = vec![0u64; KEYS as usize];
                    let mut reads = 0u64;
                    while !done.load(Ordering::SeqCst) || reads < 2000 {
                        let k = rng.below(KEYS);
                        let got = db.get(format!("k{k:03}").as_bytes()).unwrap();
                        reads += 1;
                        let Some(v) = got else { continue };
                        let text = String::from_utf8_lossy(&v).into_owned();
                        let prefix = format!("k{k:03}|");
                        assert!(
                            text.starts_with(&prefix),
                            "cache {cache}, reader {t}: get k{k:03} returned {text:?}"
                        );
                        let version: u64 = text[prefix.len()..prefix.len() + 8].parse().unwrap();
                        assert!(
                            version >= seen[k as usize],
                            "cache {cache}, reader {t}: k{k:03} went from version {} to {version}",
                            seen[k as usize]
                        );
                        seen[k as usize] = version;
                    }
                });
            }
        });
        check_usage(db, cache, &format!("cache {cache}: after the run"));
    }
}
