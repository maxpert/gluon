//! The memory budget bounds the real heap.
//!
//! A counting global allocator tracks the live heap of the whole process
//! (every thread: the test's, the harness's and the `Db`'s workers). A
//! mixed workload whose metadata fits its share runs against a store on
//! the real file system (`StdFs`, so file contents are not heap, as they
//! would be under `SimFs`), in each background mode. The peak live heap
//! while it runs must stay within `memory_budget + SLACK`.
//!
//! The budget is the 256 MiB minimum, and the shares are sized to fill it
//! exactly: metadata gets its 16 MiB floor, the memtables a fixed size,
//! and the block cache the rest after the background reserve (read back
//! from `memory_usage()`). The workload then fills the shares: it writes
//! more than the memtables hold, scans the tables to fill the cache while
//! the memtables are full, and flushes and compacts with both full. The
//! store is dropped with unflushed writes and reopened, so WAL replay is
//! measured too ("replay stays within the memtable share"), and a
//! dedicated test replays memtables that fill most of the budget.
//!
//! Tests in this binary take [`SERIAL`] for their whole run, so only one
//! store allocates at a time. Each uses its own scratch directory,
//! `$TMPDIR/gluon-budget-bound-<pid>-<test>`, removed when it ends.
//!
//! Debug builds write a quarter of the data (the bound still holds, but
//! the shares are less full); `GLUON_BUDGET_FULL=1` runs the full size.

use std::alloc::{GlobalAlloc, Layout, System};
use std::env;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

mod memory_budget_util;

use gluon_storage::budget::MemoryUsage;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, StdFs};
use gluon_storage::{Db, Options, WriteBatch};
use memory_budget_util::*;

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

    /// The peak live heap since `arm`, above the heap live at `arm`.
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

/// What the process may hold beyond the budget: the test's own buffers
/// (one batch, one scan's result) and std's (the harness, thread
/// handles). Thread stacks are not heap and are not counted.
const SLACK: u64 = 2 << 20;

static SERIAL: Mutex<()> = Mutex::new(());

const VALUE_LEN: usize = 1000;

/// 1 in debug builds unless `GLUON_BUDGET_FULL` is set: the data written
/// is divided by this.
fn scale() -> u64 {
    if cfg!(debug_assertions) && env::var_os("GLUON_BUDGET_FULL").is_none() {
        4
    } else {
        1
    }
}

/// A scratch directory under `$TMPDIR`, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Scratch {
        let p = env::temp_dir().join(format!("gluon-budget-bound-{}-{test}", process::id()));
        let _ = std::fs::remove_dir_all(&p);
        Scratch(p)
    }

    fn db(&self) -> PathBuf {
        self.0.join("db")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn key(id: u64) -> [u8; 16] {
    let mut k = [b'0'; 16];
    k[0] = b'b';
    let s = format!("{id:015}");
    k[1..].copy_from_slice(s.as_bytes());
    k
}

/// The value of version `v` of key `id`, written into `buf`.
fn fill_value(buf: &mut [u8; VALUE_LEN], id: u64, v: u8) {
    let b = (id as u8) ^ v.rotate_left(3);
    buf.fill(b);
    buf[..8].copy_from_slice(&id.to_le_bytes());
    buf[8] = v;
}

/// The versions of every key: 0 absent, else the version. Allocated before
/// the meter is armed.
struct Keys {
    ver: Vec<u8>,
}

impl Keys {
    fn new(n: u64) -> Keys {
        Keys {
            ver: vec![0; n as usize],
        }
    }

    fn len(&self) -> u64 {
        self.ver.len() as u64
    }

    /// Writes versions of keys `ids` in batches of 16: puts, with every
    /// seventh a delete when `deletes`.
    fn write(&mut self, db: &Db, ids: impl Iterator<Item = u64>, deletes: bool, mode: Background) {
        let mut buf = [0u8; VALUE_LEN];
        let mut b = WriteBatch::new();
        for id in ids {
            let slot = &mut self.ver[id as usize];
            if deletes && id % 7 == 3 {
                *slot = 0;
                b.delete(&key(id));
            } else {
                *slot = slot.wrapping_add(1).max(1);
                fill_value(&mut buf, id, *slot);
                b.put(&key(id), &buf);
            }
            if b.len() == 16 {
                put_batch(db, &b, mode);
                b = WriteBatch::new();
            }
        }
        if !b.is_empty() {
            put_batch(db, &b, mode);
        }
    }

    /// Checks every `step`th key against its version.
    fn verify(&self, db: &Db, step: u64, ctx: &str) {
        let mut buf = [0u8; VALUE_LEN];
        for id in (0..self.len()).step_by(step as usize) {
            let got = db
                .get(&key(id))
                .unwrap_or_else(|e| panic!("{ctx}: get {id}: {e}"));
            match self.ver[id as usize] {
                0 => assert!(got.is_none(), "{ctx}: key {id} should be absent"),
                v => {
                    fill_value(&mut buf, id, v);
                    assert!(
                        got.as_deref() == Some(&buf[..]),
                        "{ctx}: key {id}, version {v}"
                    );
                }
            }
        }
    }
}

/// In `Manual` mode a write that must wait for background work would wait
/// forever on this thread: run steps first until it need not.
fn put_batch(db: &Db, b: &WriteBatch, mode: Background) {
    if mode == Background::Manual {
        loop {
            let s = db.shape();
            let l0 = s.tables.first().copied().unwrap_or(0);
            if s.imms < 2 && l0 < 12 {
                break;
            }
            assert!(db.run_background_once().expect("background step"));
        }
    }
    db.write(b, false).expect("write");
}

/// Scans every key in chunks, which fills the block cache.
fn scan_all(db: &Db) {
    let mut start = key(0).to_vec();
    loop {
        let got = db.scan(&start, None, 256).expect("scan");
        match got.last() {
            Some((k, _)) if got.len() == 256 => {
                start = k.clone();
                start.push(0);
            }
            _ => return,
        }
    }
}

fn open_std(dir: &Path, o: Options) -> Db {
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    Db::open(fs, dir, o).unwrap_or_else(|e| panic!("open {}: {e}", dir.display()))
}

/// The shares of the workload: 24 MiB memtables (72 MiB with two sealed), 4
/// KiB blocks and 4 MiB tables, metadata at its 16 MiB floor, the decoder
/// pool (taken from the metadata share), and the block cache the rest of 256
/// MiB.
fn workload_opts(mode: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 24 << 20;
    o.max_imms = 2;
    o.block_bytes = 4096;
    o.table_bytes = 4 << 20;
    o.l0_compaction_trigger = 4;
    o.l0_stop_trigger = 12;
    o.level_base_bytes = 32 << 20;
    o.level_multiplier = 10;
    o.background = mode;
    o.block_cache_bytes = 0;
    let bg = background_limit(&o);
    let fixed = memtables_share(&o).unwrap() + bg + MIN_METADATA;
    assert!(
        fixed < MIN_BUDGET,
        "fixture: shares {fixed} B leave no cache"
    );
    o.block_cache_bytes = MIN_BUDGET - fixed;
    o.memory_budget = MIN_BUDGET;
    o
}

fn check_peak(meter: &Meter, o: &Options, last: Option<&MemoryUsage>, ctx: &str) {
    let peak = meter.peak();
    assert!(
        peak <= o.memory_budget + SLACK,
        "{ctx}: peak live heap {peak} B ({} MiB) above the budget {} B + slack {SLACK} B; \
         last memory_usage: {last:?}",
        peak >> 20,
        o.memory_budget
    );
}

/// The usage once metadata is within its share, or after a minute as it is.
/// Nothing writes or reads meanwhile. A flushed memtable (24 MiB, more than
/// the share) that a scan held at its flush's install is charged to metadata
/// until that flush returns, so `over` may be set for that long.
fn settled_usage(db: &Db) -> MemoryUsage {
    let end = Instant::now() + Duration::from_secs(60);
    loop {
        let u = db.memory_usage();
        if !u.over || Instant::now() >= end {
            return u;
        }
        std::thread::yield_now();
    }
}

/// The mixed workload in `mode`; see the module docs.
fn bounded(mode: Background, test: &str) {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let scratch = Scratch::new(test);
    let o = workload_opts(mode);
    let s = scale();
    // About 144 MiB of values: twice the memtables share, and more than
    // the cache holds.
    let n = (144 << 20) / VALUE_LEN as u64 / s;
    let mut keys = Keys::new(n + 1);
    let ctx = format!("{mode:?}, {n} keys");

    let meter = Meter::arm();
    let db = open_std(&scratch.db(), o.clone());
    // 1. Load every key: flushes and compactions run.
    keys.write(&db, 0..n, false, mode);
    check_peak(&meter, &o, None, &format!("{ctx}: load"));
    // 2. Overwrite and delete half the keys into the memtables, then fill
    //    the cache with scans while they hold them.
    keys.write(&db, (0..n).step_by(2), true, mode);
    scan_all(&db);
    scan_all(&db);
    let u = settled_usage(&db);
    check_usage(&u, &o, &format!("{ctx}: memtables and cache full"));
    assert!(
        !u.over,
        "{ctx}: fixture: metadata must fit its share; {u:?}"
    );
    check_peak(&meter, &o, Some(&u), &format!("{ctx}: scans"));
    // 3. Write on with the cache full: flushes and compactions run with
    //    every other share full.
    keys.write(&db, (1..n).step_by(2), true, mode);
    keys.verify(&db, 97, &ctx);
    let u = db.memory_usage();
    check_usage(&u, &o, &format!("{ctx}: after the second pass"));
    check_peak(&meter, &o, Some(&u), &format!("{ctx}: second pass"));
    // 4. Drop with writes in the memtables, and reopen: WAL replay.
    keys.write(&db, (0..n).step_by(3), false, mode);
    drop(db);
    let db = open_std(&scratch.db(), o.clone());
    let u = db.memory_usage();
    check_usage(&u, &o, &format!("{ctx}: after replay"));
    check_peak(&meter, &o, Some(&u), &format!("{ctx}: replay"));
    // 5. Fill the cache again and read every key range.
    scan_all(&db);
    keys.verify(&db, 31, &format!("{ctx}: after reopen"));
    let u = settled_usage(&db);
    check_usage(&u, &o, &format!("{ctx}: end"));
    assert!(
        !u.over,
        "{ctx}: fixture: metadata must fit its share; {u:?}"
    );
    db.close().expect("close");
    check_peak(&meter, &o, Some(&u), &format!("{ctx}: end"));
    eprintln!(
        "{ctx}: peak live heap {} MiB of a {} MiB budget",
        meter.peak() >> 20,
        o.memory_budget >> 20
    );
    if s == 1 {
        let peak = meter.peak();
        assert!(
            peak >= o.memory_budget / 2,
            "{ctx}: fixture: the peak {peak} B never came near the budget"
        );
    }
}

#[test]
fn peak_heap_within_budget_inline() {
    bounded(Background::Inline, "inline");
}

#[test]
fn peak_heap_within_budget_manual() {
    bounded(Background::Manual, "manual");
}

#[test]
fn peak_heap_within_budget_threads() {
    bounded(Background::Threads, "threads");
}

/// WAL replay of memtables that fill most of the budget: `Manual` mode
/// seals two memtables of about a third of the budget each without
/// flushing them, the store is dropped, and the reopen replays them. The
/// replay must stay within the memtables share, so the peak stays within
/// the budget: a replay that holds the WAL's records and the memtable
/// together needs about twice the replayed bytes.
#[test]
fn wal_replay_stays_within_the_budget() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let scratch = Scratch::new("replay");
    let mode = Background::Manual;
    let mut o = Options::legacy_runs();
    o.block_bytes = 4096;
    o.table_bytes = 4 << 20;
    o.max_imms = 2;
    o.background = mode;
    o.block_cache_bytes = 0;
    o.memtable_bytes = 24 << 20;
    let bg = background_limit(&o);
    let s = scale();
    // Three memtables in what the budget leaves after the reserve, the
    // metadata floor and a 1 MiB cache, in whole MiB.
    let mem = ((MIN_BUDGET - bg - MIN_METADATA - MIB) / 3) & !(MIB - 1);
    o.memtable_bytes = (mem / s) as usize;
    o.block_cache_bytes = MIN_BUDGET - memtables_share(&o).unwrap() - bg - MIN_METADATA;
    o.memory_budget = MIN_BUDGET;
    let n = (3 * mem) / VALUE_LEN as u64 / s;
    let mut keys = Keys::new(n);
    let ctx = format!("replay, memtables {} B × 3", o.memtable_bytes);

    let meter = Meter::arm();
    let db = open_std(&scratch.db(), o.clone());
    // Write until two memtables are sealed; the next seal would wait.
    let mut buf = [0u8; VALUE_LEN];
    let mut id = 0;
    while db.shape().imms < o.max_imms {
        assert!(id < n, "{ctx}: fixture: two memtables never sealed");
        let mut b = WriteBatch::new();
        for _ in 0..16 {
            keys.ver[id as usize] = 1;
            fill_value(&mut buf, id, 1);
            b.put(&key(id), &buf);
            id += 1;
        }
        db.write(&b, false).expect("write");
    }
    let u = db.memory_usage();
    check_usage(&u, &o, &format!("{ctx}: before the drop"));
    drop(db);
    check_peak(&meter, &o, Some(&u), &format!("{ctx}: writes"));

    let db = open_std(&scratch.db(), o.clone());
    let u = db.memory_usage();
    check_usage(&u, &o, &format!("{ctx}: after replay"));
    check_peak(&meter, &o, Some(&u), &format!("{ctx}: replay"));
    keys.ver.truncate(id as usize);
    keys.verify(&db, 101, &ctx);
    db.close().expect("close");
    check_peak(&meter, &o, Some(&u), &format!("{ctx}: end"));
}
