//! Bounded metadata.
//!
//! The metadata share is at its 16 MiB floor, and the store's tables hold
//! about ten times that in metadata: 1000-byte keys in blocks of one entry
//! each, so every table's index is about as large as its data. Every
//! `memory_usage()` taken while the store loads, reads and reopens must
//! show `metadata.live` within its limit and `over` clear: the tables that
//! cannot be evicted (L0's, and those a running read or compaction holds)
//! stay far below the share here, so the "pinned tables alone exceed it"
//! exception never applies. In `Threads` mode the samples taken beside a flush
//! allow one memtable (1 MiB) more: one that a call in progress held when its
//! flush installed is charged to metadata, with no eviction, until that flush
//! returns.
//!
//! A counting global allocator, as in `memory_budget_bound.rs`, checks
//! that the real heap of the whole process stays within `memory_budget +
//! SLACK` while it runs, on `StdFs` (file contents are not heap there), in
//! `Inline` and `Threads` modes.
//!
//! A second test covers the exception: L0 tables, which are never evicted,
//! hold more metadata than the share. `over` is set and every read still
//! succeeds; once a compaction has moved them to L1, reading every table
//! brings `metadata.live` back within the limit and clears `over`.
//!
//! Tests in this binary take [`SERIAL`] for their whole run, so only one
//! store allocates at a time. Scratch directories are
//! `$TMPDIR/gluon-029-<name>-<random>`.
//!
//! Debug builds load a quarter of the data (the metadata is then about 2.5
//! times the share); `GLUON_TC_FULL=1` runs the full size.

mod table_cache_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::env;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use gluon_storage::budget::MemoryUsage;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng, StdFs};
use gluon_storage::key::Kind;
use gluon_storage::memtable::Memtable;
use gluon_storage::{Db, Options, WriteBatch};
use table_cache_util::{TempDir, nonempty_levels, table_count};

// ---------------------------------------------------------------------------
// Counting allocator

/// Bytes live on the heap now (requested sizes), over the whole process.
static LIVE: AtomicI64 = AtomicI64::new(0);
/// The largest `LIVE` seen while [`ARMED`].
static PEAK: AtomicI64 = AtomicI64::new(0);
static ARMED: AtomicBool = AtomicBool::new(false);

fn grew(n: usize) {
    let now = LIVE.fetch_add(n as i64, Ordering::Relaxed) + n as i64;
    if ARMED.load(Ordering::Relaxed) {
        PEAK.fetch_max(now, Ordering::Relaxed);
    }
}

fn shrank(n: usize) {
    LIVE.fetch_sub(n as i64, Ordering::Relaxed);
}

struct Counting;

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters are
// atomics in statics, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged; `ptr` came from this allocator,
        // which is `System`'s.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                grew(new_size - layout.size());
            } else {
                shrank(layout.size() - new_size);
            }
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) };
        shrank(layout.size());
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Measures the peak live heap above the heap live now, until dropped.
struct Meter {
    base: i64,
}

impl Meter {
    fn arm() -> Meter {
        let base = LIVE.load(Ordering::Relaxed);
        PEAK.store(base, Ordering::Relaxed);
        ARMED.store(true, Ordering::Relaxed);
        Meter { base }
    }

    fn peak(&self) -> u64 {
        (PEAK.load(Ordering::Relaxed) - self.base).max(0) as u64
    }
}

impl Drop for Meter {
    fn drop(&mut self) {
        ARMED.store(false, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// Fixture

const MIB: u64 = 1 << 20;
const BUDGET: u64 = 256 * MIB;
const METADATA_FLOOR: u64 = 16 * MIB;
/// What the process may hold beyond the budget: the test's own buffers
/// (one batch, one scan chunk) and std's.
const SLACK: u64 = 2 << 20;

static SERIAL: Mutex<()> = Mutex::new(());

const KEY_LEN: usize = 1000;
const VALUE_LEN: usize = 16;

/// 4 in debug builds unless `GLUON_TC_FULL` is set: the data is divided by
/// this.
fn scale() -> u64 {
    if cfg!(debug_assertions) && env::var_os("GLUON_TC_FULL").is_none() {
        4
    } else {
        1
    }
}

/// Key `id`: `m`, 15 digits, then `.` up to 1000 bytes. Ordered by `id`.
fn key(id: u64) -> Vec<u8> {
    let mut k = format!("m{id:015}").into_bytes();
    k.resize(KEY_LEN, b'.');
    k
}

fn value(id: u64, v: u8) -> [u8; VALUE_LEN] {
    let mut out = [v; VALUE_LEN];
    out[..8].copy_from_slice(&id.to_le_bytes());
    out
}

/// The shares: 1 MiB memtables (2 MiB with the sealed one), 1 KiB blocks (one
/// entry each), 1 MiB tables, metadata at its 16 MiB floor and
/// the block cache the rest of 256 MiB. L1's target is large, so the data lands in L1 and only L0 → L1 compactions
/// run.
fn opts(mode: Background, fs_for_probe: &SimFs) -> Options {
    opts_l0(mode, 2, 4, fs_for_probe)
}

/// [`opts`] with L0's compaction and stop triggers set (the background
/// reserve depends on the stop trigger).
fn opts_l0(mode: Background, trigger: usize, stop: usize, fs_for_probe: &SimFs) -> Options {
    let mut o = Options::plain();
    o.memtable_bytes = 1 << 20;
    o.max_imms = 1;
    o.table_bytes = 1 << 20;
    o.l0_compaction_trigger = trigger;
    o.l0_stop_trigger = stop;
    o.level_base_bytes = 1 << 40;
    o.level_multiplier = 10;
    o.background = mode;
    o.block_cache_bytes = 0;
    o.max_open_files = None;
    let bg = background_limit(&o, fs_for_probe);
    let fixed = 2 * MIB + bg + METADATA_FLOOR;
    assert!(fixed < BUDGET, "fixture: shares {fixed} B leave no cache");
    o.block_cache_bytes = BUDGET - fixed;
    o.memory_budget = BUDGET;
    o
}

/// The background share for `o`, read back from a store opened with a
/// budget large enough for any shares (the formula ignores the budget).
fn background_limit(o: &Options, fs: &SimFs) -> u64 {
    let mut p = o.clone();
    p.memory_budget = 1 << 50;
    let db = Db::open(Arc::new(fs.clone()), Path::new("/probe"), p).expect("probe open");
    let u = db.memory_usage();
    db.close().expect("probe close");
    u.background.limit
}

/// `passing`: the most a flushed memtable that a call in progress held may add
/// now, 0 if no flush can be running.
fn check_metadata(u: &MemoryUsage, passing: u64, ctx: &str) {
    assert_eq!(
        u.metadata.limit, METADATA_FLOOR,
        "{ctx}: fixture: the metadata share must be at its floor; {u:?}"
    );
    assert!(
        u.metadata.live <= u.metadata.limit + passing,
        "{ctx}: metadata live {} B above its {} B share and a memtable of at most \
         {passing} B, with no pinned table set large enough to excuse it; {u:?}",
        u.metadata.live,
        u.metadata.limit
    );
    assert_eq!(
        u.over,
        u.metadata.live > u.metadata.limit,
        "{ctx}: `over`; {u:?}"
    );
}

fn check_peak(meter: &Meter, ctx: &str) {
    let peak = meter.peak();
    assert!(
        peak <= BUDGET + SLACK,
        "{ctx}: peak live heap {peak} B ({} MiB) above the budget {BUDGET} B + slack {SLACK} B",
        peak >> 20
    );
}

fn write_range(db: &Db, ids: std::ops::Range<u64>, v: u8, ctx: &str, mut sample: impl FnMut()) {
    let mut b = WriteBatch::new();
    for id in ids {
        b.put(&key(id), &value(id, v));
        if b.len() == 16 {
            db.write(&b, false)
                .unwrap_or_else(|e| panic!("{ctx}: write: {e}"));
            b = WriteBatch::new();
            if id % 1024 < 16 {
                sample();
            }
        }
    }
    if !b.is_empty() {
        db.write(&b, false)
            .unwrap_or_else(|e| panic!("{ctx}: write: {e}"));
    }
}

/// Scans every key in chunks of 256, checking each pair; `sample` runs
/// after each chunk. Returns how many keys it saw.
fn scan_all(db: &Db, n: u64, v_of: impl Fn(u64) -> u8, ctx: &str, mut sample: impl FnMut()) {
    let mut start = Vec::new();
    let mut next = 0u64;
    loop {
        let got = db
            .scan(&start, None, 256)
            .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
        for (k, val) in &got {
            assert!(next < n, "{ctx}: scan returned more than {n} keys");
            assert!(k == &key(next), "{ctx}: scan: key {next} out of place");
            assert_eq!(
                val[..],
                value(next, v_of(next))[..],
                "{ctx}: scan: key {next}"
            );
            next += 1;
        }
        sample();
        match got.last() {
            Some((k, _)) if got.len() == 256 => {
                start = k.clone();
                start.push(0);
            }
            _ => break,
        }
    }
    assert_eq!(next, n, "{ctx}: the scan saw {next} of {n} keys");
}

fn random_reads(
    db: &Db,
    n: u64,
    v_of: impl Fn(u64) -> u8,
    rng: &mut SimRng,
    ctx: &str,
    mut sample: impl FnMut(),
) {
    for i in 0..300 {
        let id = rng.below(n);
        let got = db
            .get(&key(id))
            .unwrap_or_else(|e| panic!("{ctx}: get {id}: {e}"));
        assert_eq!(
            got.as_deref(),
            Some(&value(id, v_of(id))[..]),
            "{ctx}: get {id}"
        );
        if i % 16 == 0 {
            sample();
        }
    }
    let ids: Vec<u64> = (0..64).map(|_| rng.below(n)).collect();
    let keys: Vec<Vec<u8>> = ids.iter().map(|&i| key(i)).collect();
    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let got = db
        .multi_get(&refs)
        .unwrap_or_else(|e| panic!("{ctx}: multi_get: {e}"));
    for (id, g) in ids.iter().zip(&got) {
        assert_eq!(
            g.as_deref(),
            Some(&value(*id, v_of(*id))[..]),
            "{ctx}: multi_get {id}"
        );
    }
    sample();
}

/// The total metadata of the store at `dir`: what `memory_usage` reports
/// after every table has been read, with a share far larger than it.
fn total_metadata(dir: &Path, o: &Options, n: u64, v_of: impl Fn(u64) -> u8) -> u64 {
    let mut p = o.clone();
    p.memory_budget = 1 << 40;
    p.block_cache_bytes = 0;
    p.background = Background::Inline;
    // Enough descriptors for every table, whatever the process's limit.
    p.max_open_files = Some(1 << 20);
    let db = Db::open(Arc::new(StdFs), dir, p).expect("metadata probe open");
    scan_all(&db, n, v_of, "metadata probe", || {});
    let live = db.memory_usage().metadata.live;
    db.close().expect("metadata probe close");
    live
}

fn bounded(mode: Background, test: &str) {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let scratch = TempDir::new(test);
    let dir = scratch.path().join("db");
    let o = opts(mode, &SimFs::new());
    // About 256 MiB of keys. The tables hold about 542 B of metadata a key (22,731,371 B
    // for 41,943 keys): 8.7 times the metadata share, and 2.2 times at a scale of 4.
    let n = (256 * MIB) / KEY_LEN as u64 / scale();
    let ctx = format!("{mode:?}, {n} keys of {KEY_LEN} B");
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    // This thread writes, reads and samples, so at a sample only the flush
    // worker can hold a retired memtable, the one it is flushing: `memtable_bytes`
    // and less than one batch more.
    let passing = if mode == Background::Threads {
        let m = Memtable::new();
        for id in 0..16 {
            m.insert(&key(id), id + 1, Kind::Value, &value(id, 1));
        }
        (o.memtable_bytes + m.approximate_bytes()) as u64
    } else {
        0
    };

    // 1. Load in key order, sampling memory_usage as it goes.
    {
        let meter = Meter::arm();
        let db = Db::open(Arc::clone(&fs), &dir, o.clone())
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        let c = format!("{ctx}: load");
        write_range(&db, 0..n, 1, &c, || {
            check_metadata(&db.memory_usage(), passing, &c)
        });
        db.flush().unwrap_or_else(|e| panic!("{c}: flush: {e}"));
        db.compact().unwrap_or_else(|e| panic!("{c}: compact: {e}"));
        check_metadata(&db.memory_usage(), 0, &format!("{c}: settled"));
        assert!(
            // Depends on the scale: about 44 tables at the debug scale of 4.
            nonempty_levels(&db) >= 1 && table_count(&db) as u64 >= (100 / scale()).max(20),
            "{c}: fixture: {:?}",
            db.shape()
        );
        db.close().unwrap_or_else(|e| panic!("{c}: close: {e}"));
        check_peak(&meter, &c);
    }

    // The store's metadata, measured with a share that holds it all.
    let total = total_metadata(&dir, &o, n, |_| 1);
    let want = if scale() == 1 { 8 } else { 2 };
    assert!(
        total >= want * METADATA_FLOOR,
        "{ctx}: fixture: the tables hold {total} B of metadata, want {want} × the 16 MiB share"
    );

    // 2. Reopen with the 16 MiB share: read every table, at random, and
    //    overwrite a slice of the keys.
    let meter = Meter::arm();
    let db =
        Db::open(Arc::clone(&fs), &dir, o.clone()).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    let c = format!("{ctx}: reads");
    let sample = || check_metadata(&db.memory_usage(), passing, &c);
    check_metadata(&db.memory_usage(), 0, &format!("{c}: at open"));
    scan_all(&db, n, |_| 1, &c, sample);
    let mut rng = SimRng::new(0x0292);
    random_reads(&db, n, |_| 1, &mut rng, &c, sample);
    let lo = n / 2;
    let hi = lo + n / 10;
    let v_of = |id: u64| if (lo..hi).contains(&id) { 2 } else { 1 };
    write_range(&db, lo..hi, 2, &c, sample);
    random_reads(&db, n, v_of, &mut rng, &c, sample);
    scan_all(&db, n, v_of, &c, sample);
    let st = db.table_cache_stats();
    // The share forces metadata out, by demotion first.
    assert!(
        st.evicted + st.demotions > 0,
        "{c}: the cache never evicted or demoted a table under the metadata share; {st:?}"
    );
    db.close().unwrap_or_else(|e| panic!("{c}: close: {e}"));
    check_peak(&meter, &c);
    eprintln!(
        "{ctx}: {total} B of metadata over a {METADATA_FLOOR} B share; peak live heap {} MiB",
        meter.peak() >> 20
    );
}

#[test]
fn metadata_within_share_inline() {
    bounded(Background::Inline, "metadata-inline");
}

#[test]
fn metadata_within_share_threads() {
    bounded(Background::Threads, "metadata-threads");
}

/// L0 tables are never evicted: with more L0 metadata than the share,
/// `over` is set and reads still succeed. After a compaction moves them to
/// L1 and every table is read, the share holds again.
#[test]
fn pinned_l0_over_the_share_sets_over_and_never_fails_a_read() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let sim = SimFs::new();
    let o = opts_l0(Background::Manual, 64, 64, &sim);
    // About 32 MiB of keys, a table for each of them. At 542 B of metadata a key that is
    // 18.2 MB, above the share of 16.8 MB.
    let n = (32 * MIB) / KEY_LEN as u64;
    let ctx = format!("pinned L0, {n} keys");
    let db = Db::open(Arc::new(sim), Path::new("/db"), o.clone())
        .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let mut b = WriteBatch::new();
    for id in 0..n {
        b.put(&key(id), &value(id, 1));
        if b.len() == 16 || id + 1 == n {
            while db.shape().imms >= o.max_imms {
                assert!(db.run_background_once().expect("flush step"));
            }
            db.write(&b, false)
                .unwrap_or_else(|e| panic!("{ctx}: write: {e}"));
            b = WriteBatch::new();
        }
    }
    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
    let shape = db.shape();
    assert!(
        shape.tables.len() == 1 && shape.tables[0] >= 16,
        "{ctx}: fixture: every table must be in L0; {shape:?}"
    );

    let mut rng = SimRng::new(0x0293);
    random_reads(&db, n, |_| 1, &mut rng, &ctx, || {});
    scan_all(&db, n, |_| 1, &ctx, || {});
    let u = db.memory_usage();
    assert!(
        u.metadata.live > u.metadata.limit && u.over,
        "{ctx}: fixture: L0's metadata must exceed the share and set `over`; {u:?}"
    );

    db.compact()
        .unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
    let shape = db.shape();
    assert!(
        shape.tables.first().copied().unwrap_or(0) == 0,
        "{ctx}: fixture: compact leaves L0 empty; {shape:?}"
    );
    scan_all(&db, n, |_| 1, &format!("{ctx}, after compact"), || {});
    random_reads(
        &db,
        n,
        |_| 1,
        &mut rng,
        &format!("{ctx}, after compact"),
        || {},
    );
    check_metadata(
        &db.memory_usage(),
        0,
        &format!("{ctx}, after compact and reads"),
    );
    db.close().unwrap();
}
