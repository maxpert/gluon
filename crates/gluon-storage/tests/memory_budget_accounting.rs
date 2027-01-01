//! The accounting of the memory budget.
//!
//! `memory_usage()` equals the sum of the structures' charges at random
//! points of a mixed workload (puts, deletes, gets, scans, multi-gets,
//! flushes, compactions, crashes and reopens) across flushes, compactions
//! and cache eviction, in all three background modes. Each share's live
//! bytes stay within its limit, except metadata, which may exceed its
//! share only with `over` set.
//!
//! # The structures' charges, computed outside the engine
//!
//! - **Memtables.** Each insert is charged what `Memtable` charges it
//!   (`memory_budget_util::insert_charge`, its estimate read from the
//!   structure). The memtable and the sealed memtables always hold a suffix
//!   of the writes, since flushes go oldest first and WAL replay replays
//!   exactly the writes not yet flushed. So `memtables.live` must be the
//!   charge of some suffix of the acknowledged writes, and the suffix's start
//!   never moves back ([`Writes::check`]). This holds whatever rule decides
//!   when the memtable switches. After `flush()` in `Inline` and `Manual`
//!   modes it is exactly 0, and in `Manual` mode, where only a background
//!   step, `flush`, `compact` or a reopen moves data to tables, it is exactly
//!   the charge of every write since the last check if none of those ran in
//!   between.
//! - **Block cache.** `block_cache.live` is `Db::cache_usage()`, the cache's
//!   own charge.
//! - **Metadata.** For every live table of the store, a fresh `Table::open`
//!   gives the structures' charges, `resident_bytes()`. The share's live
//!   bytes must be at least their sum and at most [`TABLE_SLACK`] plus the
//!   footer's two keys more per table, for the table and handle structs and
//!   the footer. With no table it is 0. Checked whenever no background step
//!   can run: between calls in `Inline` and `Manual` modes; in `Threads` mode
//!   after `flush()` and `compact()`, retrying while a worker may still drop
//!   a compaction's inputs ([`METADATA_RETRIES`]).
//! - **Background.** No working buffer exists between calls in `Inline` and
//!   `Manual` modes, so the share's live bytes are 0 there; in `Threads` mode
//!   they stay within the limit.
//!
//! Across a crash and reopen at a quiescent point (everything flushed and
//! compacted) the metadata charge is the same: the ledger built up by
//! flushes and compactions equals the count a fresh open makes.
//!
//! Seeds: `GLUON_BUDGET_SEEDS` (default 3 per mode), `GLUON_BUDGET_SEED`
//! to replay one; `GLUON_BUDGET_OPS` steps per seed (default 3,000). Every
//! failure message names the mode, the seed and the step.

mod g3c_util;
mod memory_budget_util;

use std::cell::Cell;
use std::collections::BTreeMap;
use std::env;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use gluon_storage::budget::MemoryUsage;
use gluon_storage::db::Background;
use gluon_storage::fs::control::CONTROL_CHARGE;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::key::Kind;
use gluon_storage::{Db, Options, WriteBatch};
use gluon_sys::StagingSlots;
use memory_budget_util::*;

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

/// Bytes per table the metadata share may count beyond the structures'
/// charges: the `Table` struct and its `Arc`, the engine's handle for the
/// table and its key range, and a filter buffer's spare capacity (the
/// trailer the reader truncates). A structure left out of the count fails
/// the lower bound whatever this is; this bounds over-counting.
const TABLE_SLACK: u64 = 2048;

/// The most the buffers of reads hold, which metadata is charged with once this
/// thread has read: a thread keeps those of one reader. A read is
/// at most one table of 32 KiB, and unpacks one block.
const READER: u64 = 48 << 10;

/// How often a `Threads`-mode metadata check is retried, yielding between
/// tries, while a worker may still hold a finished compaction's inputs.
const METADATA_RETRIES: usize = 20_000;

fn ops_per_seed() -> usize {
    env::var("GLUON_BUDGET_OPS")
        .ok()
        .map(|s| s.trim().parse().expect("GLUON_BUDGET_OPS must be a usize"))
        .unwrap_or(3000)
}

/// Small shares so that the memtable switches, flushes, compactions and
/// cache evictions all happen many times per seed.
fn opts(mode: Background) -> Options {
    let mut o = Options::plain();
    o.memtable_bytes = 32 << 10;
    o.max_imms = 2;
    o.wal_segment_bytes = 16 << 10;
    o.table_bytes = 32 << 10;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 4;
    o.level_base_bytes = 64 << 10;
    o.level_multiplier = 4;
    o.block_cache_bytes = 24 << 10;
    o.background = mode;
    o.sync_writes = true;
    o
}

/// The key universe: short keys, keys of `FF` bytes, and long keys.
fn universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = (0..2000).map(|i| format!("k{i:04}").into_bytes()).collect();
    for n in [1, 2, 8, 40] {
        u.push(vec![0xFF; n]);
    }
    for i in 0..20 {
        let mut k = format!("long{i:03}").into_bytes();
        k.resize(200, b'L');
        u.push(k);
    }
    u
}

fn value(rng: &mut SimRng, step: usize) -> Vec<u8> {
    let len = rng.below(301) as usize;
    let mut v = format!("v{step}:").into_bytes();
    v.resize(len.max(v.len()), b'.');
    v.truncate(len);
    v
}

// ---------------------------------------------------------------------------
// The memtable model: the charges of the acknowledged writes

/// The charge of every acknowledged write, in order, and the start of the
/// suffix the memtables held at the last check.
#[derive(Debug, Default)]
struct Writes {
    /// `prefix[i]`: the charges of the first `i` writes.
    prefix: Vec<u64>,
    /// The memtables hold no write before this one.
    start: usize,
}

impl Writes {
    fn new() -> Self {
        Writes {
            prefix: vec![0],
            start: 0,
        }
    }

    fn len(&self) -> usize {
        self.prefix.len() - 1
    }

    fn push(&mut self, charge: u64) {
        assert!(charge > 0, "fixture: every insert has a positive charge");
        let t = self.prefix[self.len()];
        self.prefix.push(t + charge);
    }

    fn suffix(&self, j: usize) -> u64 {
        self.prefix[self.len()] - self.prefix[j]
    }

    /// `live` must be the charge of writes `j..` for some `j` at or after
    /// the last start; that `j` becomes the start. Charges are positive,
    /// so at most one `j` matches. With `still` (no flush can have run
    /// since the last check), `j` must be the last start: nothing left the
    /// memtables.
    fn check(&mut self, live: u64, still: bool, ctx: &str) {
        if still && self.suffix(self.start) != live {
            panic!(
                "{ctx}: no flush ran since the last check, so memtables.live must be the \
                 charge of every write since write {} of {}: {}, not {live}",
                self.start,
                self.len(),
                self.suffix(self.start)
            );
        }
        let n = self.len();
        // suffix(j) falls as j grows: binary search on it.
        let (mut lo, mut hi) = (self.start, n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.suffix(mid) > live {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo > n || self.suffix(lo) != live {
            let near: Vec<u64> = (self.start..=n)
                .rev()
                .take(6)
                .map(|j| self.suffix(j))
                .collect();
            panic!(
                "{ctx}: memtables.live {live} is not the charge of a suffix of the writes \
                 since write {} of {n} (suffix charges from the newest: {near:?}; all since \
                 write {}: {})",
                self.start,
                self.start,
                self.suffix(self.start)
            );
        }
        self.start = lo;
    }

    /// Every write so far is in a table.
    fn all_flushed(&mut self) {
        self.start = self.len();
    }
}

// ---------------------------------------------------------------------------
// The metadata charges of the store's tables

fn table_files(fs: &SimFs) -> Vec<(PathBuf, u64)> {
    let mut out: Vec<(PathBuf, u64)> = fs
        .list(Path::new(DIR))
        .expect("list the store")
        .into_iter()
        .filter_map(|n| {
            let stem = n.strip_suffix(".gtb")?;
            let number = u64::from_str_radix(stem, 16).ok()?;
            Some((Path::new(DIR).join(&n), number))
        })
        .collect();
    out.sort();
    out
}

/// `(tables, the sum of their structures' charges, the slack allowed)`. Each
/// live table opened on its own (under its manifest identity) charges its
/// `resident_bytes()` (filter and index pages, index level 0 and the fence);
/// the slack per table is [`TABLE_SLACK`] plus the footer's two keys, which
/// the table keeps.
fn table_charges(fs: &SimFs) -> (u64, u64, u64) {
    let afs: Arc<dyn Fs> = arc(fs);
    let ts = g3c_util::assert_store(&afs, "metadata charges");
    let sum = ts.iter().map(|t| t.open.resident_bytes() as u64).sum();
    let slack = ts
        .iter()
        .map(|t| {
            let f = &t.table.footer;
            TABLE_SLACK + (f.smallest.len() + f.largest.len()) as u64
        })
        .sum();
    (ts.len() as u64, sum, slack)
}

/// The I/O controller's state, charged to metadata at open while
/// `adaptive_io` is on.
fn control_charge(o: &Options) -> u64 {
    if o.adaptive_io {
        CONTROL_CHARGE as u64
    } else {
        0
    }
}

/// The page cache's packed staging slots (`StagingSlots`, `SLOTS` x
/// `SLOT_BYTES`), charged to metadata at open while the cache has a frame
/// arena: `block_cache_bytes > 0` and `wire_frames`.
fn staging_charge(o: &Options) -> u64 {
    if o.block_cache_bytes > 0 && o.wire_frames {
        (StagingSlots::SLOTS * StagingSlots::SLOT_BYTES) as u64
    } else {
        0
    }
}

/// Whether `metadata.live` matches the tables' charges plus the
/// controller's, or why not.
fn metadata_matches(u: &MemoryUsage, fs: &SimFs, o: &Options) -> Result<(), String> {
    let (n, tables, slack) = table_charges(fs);
    // The controller's charge plus the staging slots'.
    let control = control_charge(o) + staging_charge(o);
    let sum = tables + control;
    let slack = slack + READER;
    let live = u.metadata.live;
    if n == 0 && !(control..=control + READER).contains(&live) {
        return Err(format!(
            "no table, but metadata.live is {live}, not the controller's {control}"
        ));
    }
    if live < sum || live > sum + slack {
        return Err(format!(
            "metadata.live {live} outside [{sum}, {sum} + {slack}]: the {n} tables' \
             resident bytes are {tables}, the controller's charge {control}"
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The run

struct Run {
    mode: Background,
    seed: u64,
    o: Options,
    rng: SimRng,
    fs: SimFs,
    db: Option<Db>,
    model: Model,
    writes: Writes,
    /// The largest block cache charge seen (fixture check).
    cache_peak: u64,
    samples: u64,
    /// A flush may have run since the last check: a background step, a
    /// flush, a compaction or a reopen, or any write outside `Manual`
    /// mode (which may flush the memtable it seals). In `Manual` mode
    /// only these move memtable data to tables.
    stepped: Cell<bool>,
}

impl Run {
    fn new(mode: Background, seed: u64) -> Self {
        let mut o = opts(mode);
        // Odd seeds run with the controller off, so its charge is checked
        // both ways.
        o.adaptive_io = seed.is_multiple_of(2);
        let fs = SimFs::new();
        let db = open_sim(&fs, o.clone()).expect("open");
        Run {
            mode,
            seed,
            o,
            rng: SimRng::new(seed ^ 0x0280_A11C),
            fs,
            db: Some(db),
            model: Model::new(),
            writes: Writes::new(),
            cache_peak: 0,
            samples: 0,
            stepped: Cell::new(true),
        }
    }

    fn db(&self) -> &Db {
        self.db.as_ref().expect("db open")
    }

    fn ctx(&self, step: usize, what: &str) -> String {
        format!(
            "mode {:?} seed {} step {step} ({what}); replay with GLUON_BUDGET_SEED={}",
            self.mode, self.seed, self.seed
        )
    }

    fn quiet(&self) -> bool {
        self.mode != Background::Threads
    }

    /// In `Manual` mode a write that must wait for background work would
    /// wait forever on this thread: run steps until it need not.
    fn make_room(&self, ctx: &str) {
        if self.mode != Background::Manual {
            return;
        }
        let stop = self.o.l0_stop_trigger.max(self.o.l0_compaction_trigger);
        loop {
            let s = self.db().shape();
            let l0 = s.tables.first().copied().unwrap_or(0);
            if s.imms < self.o.max_imms && l0 < stop {
                return;
            }
            self.stepped.set(true);
            let did = self
                .db()
                .run_background_once()
                .unwrap_or_else(|e| panic!("{ctx}: run_background_once: {e}"));
            assert!(did, "{ctx}: a stall with no background work: {s:?}");
        }
    }

    fn write(&mut self, step: usize, universe: &[Vec<u8>]) {
        let ctx = self.ctx(step, "write");
        self.make_room(&ctx);
        let mut b = WriteBatch::new();
        let mut charge = 0;
        let n = 1 + self.rng.below(4);
        for _ in 0..n {
            let k = universe[self.rng.below(universe.len() as u64) as usize].clone();
            if self.rng.chance(3, 4) {
                let v = value(&mut self.rng, step);
                charge += insert_charge(&k, Kind::Value, &v);
                b.put(&k, &v);
                self.model.insert(k, v);
            } else {
                charge += insert_charge(&k, Kind::Tombstone, b"");
                b.delete(&k);
                self.model.remove(&k);
            }
        }
        self.db()
            .write(&b, true)
            .unwrap_or_else(|e| panic!("{ctx}: {e}"));
        self.writes.push(charge);
    }

    fn get(&mut self, step: usize, universe: &[Vec<u8>]) {
        let ctx = self.ctx(step, "get");
        let k = &universe[self.rng.below(universe.len() as u64) as usize];
        let got = self.db().get(k).unwrap_or_else(|e| panic!("{ctx}: {e}"));
        assert_eq!(got.as_ref(), self.model.get(k), "{ctx}: get {k:?}");
    }

    fn multi_get(&mut self, step: usize, universe: &[Vec<u8>]) {
        let ctx = self.ctx(step, "multi_get");
        let n = 1 + self.rng.below(8) as usize;
        let keys: Vec<&[u8]> = (0..n)
            .map(|_| universe[self.rng.below(universe.len() as u64) as usize].as_slice())
            .collect();
        let got = self
            .db()
            .multi_get(&keys)
            .unwrap_or_else(|e| panic!("{ctx}: {e}"));
        for (k, g) in keys.iter().zip(&got) {
            assert_eq!(g.as_ref(), self.model.get(*k), "{ctx}: key {k:?}");
        }
    }

    fn scan(&mut self, step: usize, universe: &[Vec<u8>]) {
        let ctx = self.ctx(step, "scan");
        let start = universe[self.rng.below(universe.len() as u64) as usize].clone();
        let limit = 1 + self.rng.below(40) as usize;
        let got = self
            .db()
            .scan(&start, None, limit)
            .unwrap_or_else(|e| panic!("{ctx}: {e}"));
        let want: Vec<(Vec<u8>, Vec<u8>)> = self
            .model
            .range::<[u8], _>((Bound::Included(start.as_slice()), Bound::Unbounded))
            .take(limit)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert_eq!(got, want, "{ctx}");
    }

    fn flush(&mut self, step: usize) {
        let ctx = self.ctx(step, "flush");
        self.stepped.set(true);
        self.db().flush().unwrap_or_else(|e| panic!("{ctx}: {e}"));
        if self.quiet() {
            let u = self.db().memory_usage();
            assert_eq!(u.memtables.live, 0, "{ctx}: every write is flushed; {u:?}");
            self.writes.all_flushed();
        }
        self.sample(step, "after flush");
    }

    fn compact(&mut self, step: usize) {
        let ctx = self.ctx(step, "compact");
        self.stepped.set(true);
        self.db().compact().unwrap_or_else(|e| panic!("{ctx}: {e}"));
        self.sample(step, "after compact");
    }

    /// Crashes the `SimFs` (every write was synced, so a power loss keeps
    /// them all too), drops the store and reopens it.
    fn crash_reopen(&mut self, step: usize, kind: CrashKind) {
        let ctx = self.ctx(step, &format!("crash {kind:?} and reopen"));
        self.stepped.set(true);
        let fs = self.fs.crash(kind, &mut self.rng);
        drop(self.db.take());
        self.fs = fs;
        self.db = Some(
            open_sim(&self.fs, self.o.clone()).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}")),
        );
        let got = self
            .db()
            .scan(b"", None, usize::MAX)
            .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
        let want: Vec<(Vec<u8>, Vec<u8>)> = self
            .model
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert_eq!(got, want, "{ctx}: the store after reopen");
        self.sample(step, "after reopen");
    }

    /// One accounting check at the current point.
    fn sample(&mut self, step: usize, what: &str) {
        let ctx = self.ctx(step, what);
        let db = self.db.as_ref().expect("db open");
        let before = db.cache_usage();
        let u = db.memory_usage();
        let after = db.cache_usage();
        self.samples += 1;
        check_usage(&u, &self.o, &ctx);
        // Only reads fill the cache, and this thread does all of them; the
        // bracket covers an implementation whose workers touch it.
        let (lo, hi) = (before.min(after), before.max(after));
        assert!(
            (lo..=hi).contains(&u.block_cache.live),
            "{ctx}: block_cache.live {} is not the cache's charge ({before} before, {after} \
             after); {u:?}",
            u.block_cache.live
        );
        self.cache_peak = self.cache_peak.max(u.block_cache.live);
        let still = self.mode == Background::Manual && !self.stepped.replace(false);
        self.writes.check(u.memtables.live, still, &ctx);
        assert!(!u.over, "{ctx}: metadata is tiny next to its share; {u:?}");
        if self.quiet() {
            assert_eq!(
                u.background.live, 0,
                "{ctx}: no flush or compaction is running; {u:?}"
            );
            if let Err(e) = metadata_matches(&u, &self.fs, &self.o) {
                panic!("{ctx}: {e}; {u:?}");
            }
        }
    }

    /// `Threads` mode: after `flush()` and `compact()` no step is pending;
    /// a worker may still be dropping the inputs of the step it just
    /// finished, so retry the metadata check a bounded number of times.
    fn settled_metadata(&mut self, step: usize) {
        let ctx = self.ctx(step, "settled metadata");
        self.stepped.set(true);
        self.db()
            .flush()
            .unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        self.db()
            .compact()
            .unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
        let mut last = String::new();
        for _ in 0..METADATA_RETRIES {
            let u = self.db().memory_usage();
            match metadata_matches(&u, &self.fs, &self.o) {
                Ok(()) => {
                    check_usage(&u, &self.o, &ctx);
                    return;
                }
                Err(e) => last = format!("{e}; {u:?}"),
            }
            thread::yield_now();
        }
        panic!("{ctx}: after {METADATA_RETRIES} tries: {last}");
    }

    /// Everything flushed and compacted, then a crash and a reopen: the
    /// metadata charge a fresh open counts equals the one flushes and
    /// compactions built up, over the same tables.
    fn final_check(&mut self, step: usize) {
        let ctx = self.ctx(step, "final");
        if self.quiet() {
            self.flush(step);
            self.compact(step);
        } else {
            self.settled_metadata(step);
        }
        let before = self.db().memory_usage();
        let files = table_files(&self.fs);
        let kind = if self.rng.chance(1, 2) {
            CrashKind::Process
        } else {
            CrashKind::PowerLoss
        };
        self.crash_reopen(step, kind);
        assert_eq!(table_files(&self.fs), files, "{ctx}: the same tables");
        if self.quiet() {
            let after = self.db().memory_usage();
            assert!(
                after.metadata.live.abs_diff(before.metadata.live) <= READER,
                "{ctx}: metadata after reopen; before {before:?}, after {after:?}"
            );
        } else {
            self.settled_metadata(step);
        }
        assert!(
            self.cache_peak >= self.o.block_cache_bytes / 2,
            "{ctx}: fixture: the cache never filled (peak {} of {})",
            self.cache_peak,
            self.o.block_cache_bytes
        );
        assert!(!files.is_empty(), "{ctx}: fixture: no table at the end");
        self.db
            .take()
            .expect("db open")
            .close()
            .unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    }
}

fn run(mode: Background, seed: u64) {
    let universe = universe();
    let mut r = Run::new(mode, seed);
    r.sample(0, "new store");
    let ops = ops_per_seed();
    for step in 1..=ops {
        let x = r.rng.below(1000);
        match x {
            0..550 => r.write(step, &universe),
            550..700 => r.get(step, &universe),
            700..760 => r.scan(step, &universe),
            760..790 => r.multi_get(step, &universe),
            790..900 => {
                if mode == Background::Manual {
                    let ctx = r.ctx(step, "run_background_once");
                    r.stepped.set(true);
                    r.db()
                        .run_background_once()
                        .unwrap_or_else(|e| panic!("{ctx}: {e}"));
                } else {
                    r.get(step, &universe);
                }
            }
            900..925 => r.flush(step),
            925..945 => r.compact(step),
            945..955 => {
                let kind = if r.rng.chance(1, 2) {
                    CrashKind::Process
                } else {
                    CrashKind::PowerLoss
                };
                r.crash_reopen(step, kind);
            }
            955..965 if mode == Background::Threads => r.settled_metadata(step),
            _ => {}
        }
        if r.rng.chance(1, 3) {
            r.sample(step, "random point");
        }
    }
    // Fixture: compactions reached below L1 (with the default step count;
    // a short `GLUON_BUDGET_OPS` run may stop earlier).
    let shape = r.db().shape();
    assert!(
        ops < 3000 || shape.tables.len() >= 3,
        "{}: fixture: compaction never reached L2: {shape:?}",
        r.ctx(ops, "end")
    );
    assert!(
        r.samples >= ops as u64 / 4,
        "{}: fixture: only {} accounting checks",
        r.ctx(ops, "end"),
        r.samples
    );
    r.final_check(ops + 1);
}

#[test]
fn accounting_matches_the_charges_inline() {
    for seed in seeds(3) {
        run(Background::Inline, seed);
    }
}

#[test]
fn accounting_matches_the_charges_manual() {
    for seed in seeds(3) {
        run(Background::Manual, seed);
    }
}

#[test]
fn accounting_matches_the_charges_threads() {
    for seed in seeds(3) {
        run(Background::Threads, seed);
    }
}

// ---------------------------------------------------------------------------
// Metadata over its share

/// Metadata may exceed its share; then `over` is set and nothing else
/// changes: writes, reads and the other shares go on as before.
///
/// The fixture: a 256 MiB budget whose cache takes all but 16 MiB of
/// metadata, and range deletes with bounds of 1,000 bytes, which the
/// tables hold in memory. Writes go on until metadata passes 16 MiB, then
/// a little further.
#[test]
fn metadata_over_its_share_sets_over_and_changes_nothing_else() {
    let mut o = Options::plain();
    o.memtable_bytes = 4 << 20;
    o.max_imms = 1;
    o.table_bytes = 64 << 20;
    o.l0_compaction_trigger = 600;
    o.l0_stop_trigger = 600;
    o.background = Background::Inline;
    o.block_cache_bytes = 0;
    let bg = background_limit(&o);
    o.block_cache_bytes = MIN_BUDGET - memtables_share(&o).unwrap() - bg - MIN_METADATA;
    o.memory_budget = MIN_BUDGET;

    let fs = SimFs::new();
    let db = open_sim(&fs, o.clone()).expect("open");
    let key = |i: u64| {
        let mut k = format!("meta{i:010}").into_bytes();
        k.resize(200, b'm');
        k
    };
    let u = db.memory_usage();
    check_usage(&u, &o, "new store");
    assert_eq!(u.metadata.limit, MIN_METADATA, "fixture: {u:?}");

    const BATCH: u64 = 100;
    const CAP: u64 = 200_000;
    let mut written = 0u64;
    let mut over_at = None;
    while written < CAP {
        let mut b = WriteBatch::new();
        for i in written..written + BATCH {
            b.put(&key(i), &i.to_le_bytes());
        }
        for i in written / 10..written / 10 + 10 {
            let mut from = format!("range{i:010}").into_bytes();
            from.resize(1_000, b'r');
            let mut to = from.clone();
            to.push(0);
            b.delete_range(&from, Some(&to));
        }
        db.write(&b, false).expect("write");
        written += BATCH;
        let u = db.memory_usage();
        let ctx = format!("{written} keys written");
        check_usage(&u, &o, &ctx);
        match over_at {
            None if u.over => over_at = Some(written),
            None => {}
            Some(at) => {
                assert!(u.over, "{ctx}: over set at {at} keys, then cleared; {u:?}");
                if written >= at + 20 * BATCH {
                    break;
                }
            }
        }
    }
    let at =
        over_at.unwrap_or_else(|| panic!("fixture: metadata never exceeded 16 MiB in {CAP} keys"));

    // Nothing else changed: the store still writes, flushes and reads.
    db.flush().expect("flush while over");
    db.put(b"after", b"over").expect("write while over");
    assert_eq!(db.get(b"after").unwrap().as_deref(), Some(&b"over"[..]));
    for i in (0..written).step_by(997) {
        assert_eq!(
            db.get(&key(i)).unwrap().as_deref(),
            Some(&i.to_le_bytes()[..]),
            "key {i} while over (over since {at} keys)"
        );
    }
    let first = db.scan(&key(0), None, 3).expect("scan while over");
    assert_eq!(first.len(), 3);
    let u = db.memory_usage();
    check_usage(&u, &o, "after the reads");
    assert!(u.over, "{u:?}");
    assert!(u.metadata.live > u.metadata.limit, "{u:?}");
    db.close().expect("close while over");
}
