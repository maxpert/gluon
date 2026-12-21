//! Slice 029, acceptance 3: correctness under churn.
//!
//! `Background::Threads` with `max_open_files = 8` over `SimFs`: one
//! writer, three readers and a checker run together while the workers
//! flush and compact tiny tables, so tables are opened, evicted, reopened
//! and deleted all the time.
//!
//! # What is checked
//!
//! The writer is the only one, so its batches, in the order they return,
//! are the history; each batch's last seq is a state boundary, and
//! `state(s)` is the model after every batch up to seq `s`. The writer
//! records each batch in the history before it publishes the batch's seq
//! in `acked`.
//!
//! - **Reads.** Each `get`, `multi_get` and scan records `lb = acked`
//!   before it starts and `ub`, the seq of a snapshot taken after it
//!   returns. Its result must equal `state(s)`, restricted to what it read,
//!   for one boundary `s` with `lb <= s <= ub`: no error, no stale read (a
//!   state before `lb`), no wrong data. Scans use large limits, so one scan
//!   walks many tables of an old version while compactions delete them:
//!   the stale-reader case ("the reader keeps the `Arc` it already holds,
//!   or gets an error, never wrong data"; acceptance 3 rules out the
//!   error).
//! - **Snapshots.** A reader holds a snapshot across many later writes,
//!   flushes and compactions; every `get_at` and `scan_at` at it must
//!   equal `state(seq)` exactly.
//! - **Every descriptor opens.** The checker calls
//!   `Db::check_table_cache` in a loop: every table of the current version
//!   opens through the cache or is found pinned, never an error.
//! - **End.** After the writer stops, a flush and a compaction, the store
//!   equals the final state, the cache has evicted, and so does the store
//!   reopened after `close`.
//!
//! Interleavings are not deterministic; every check holds for any of them.
//! Each thread's choices come from a `SimRng` seeded from the seed.
//! Seeds: `GLUON_TC_SEEDS` (default 4), `GLUON_TC_SEED=n` replays one. A
//! failure names its seed.

mod table_cache_util;

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Options, WriteBatch};
use table_cache_util::*;

const MAX_OPEN: usize = 8;
const KEYS: u64 = 1500;
const BATCHES: u64 = 2500;
const READERS: u64 = 3;

fn options() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 4 << 10;
    o.wal_segment_bytes = 16 << 10;
    o.block_bytes = 256;
    o.table_bytes = 1 << 10;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 4;
    o.max_imms = 1;
    o.level_base_bytes = 8 << 10;
    o.level_multiplier = 4;
    o.block_cache_bytes = 16 << 10;
    o.background = Background::Threads;
    o.max_open_files = Some(MAX_OPEN);
    o
}

fn key(i: u64) -> Vec<u8> {
    if i == KEYS - 1 {
        return vec![0xFF; 24];
    }
    format!("c{i:05}").into_bytes()
}

/// The history: per key, its writes `(seq, value)` in seq order; and every
/// batch's last seq, in order.
#[derive(Default)]
struct History {
    per_key: Vec<Vec<(Seq, Option<Vec<u8>>)>>,
    bounds: Vec<Seq>,
}

impl History {
    fn new() -> History {
        History {
            per_key: vec![Vec::new(); KEYS as usize],
            bounds: vec![0],
        }
    }

    /// Key `i`'s value at seq `s`.
    fn at(&self, i: u64, s: Seq) -> Option<&Vec<u8>> {
        let h = &self.per_key[i as usize];
        let n = h.partition_point(|(q, _)| *q <= s);
        n.checked_sub(1).and_then(|j| h[j].1.as_ref())
    }

    /// The batch boundaries in `[lb, ub]`, newest first. `lb` is always one.
    fn bounds_in(&self, lb: Seq, ub: Seq) -> Vec<Seq> {
        let from = self.bounds.partition_point(|&b| b < lb);
        let mut v: Vec<Seq> = self.bounds[from..]
            .iter()
            .copied()
            .take_while(|&b| b <= ub)
            .collect();
        v.reverse();
        v
    }

    /// `state(s)` over keys `ids` in key order, as scan pairs.
    fn pairs_at(&self, s: Seq, ids: impl Iterator<Item = u64>) -> Pairs {
        ids.filter_map(|i| self.at(i, s).map(|v| (key(i), v.clone())))
            .collect()
    }
}

struct Shared {
    db: Db,
    hist: RwLock<History>,
    acked: AtomicU64,
    writer_done: AtomicBool,
    stop: AtomicBool,
    reads: AtomicU64,
    checks: AtomicU64,
}

impl Shared {
    /// Waits until the history covers `ub`.
    fn wait_acked(&self, ub: Seq) {
        while self.acked.load(Ordering::Acquire) < ub {
            if self.stop.load(Ordering::Relaxed) {
                panic!("stopped while waiting for seq {ub} to be recorded");
            }
            thread::yield_now();
        }
    }

    fn ub(&self) -> Seq {
        let s = self.db.snapshot();
        let ub = s.seq();
        drop(s);
        self.wait_acked(ub);
        ub
    }
}

/// Key ids in key order (the `0xFF` key sorts last).
fn ids_sorted() -> Vec<u64> {
    let mut ids: Vec<u64> = (0..KEYS).collect();
    ids.sort_by_key(|&i| key(i));
    ids
}

fn writer(sh: &Shared, seed: u64) {
    let mut rng = SimRng::new(seed ^ 0x3157);
    for b in 0..BATCHES {
        let n = 1 + rng.below(6);
        let mut ids: Vec<u64> = (0..n).map(|_| rng.below(KEYS)).collect();
        ids.sort_unstable();
        ids.dedup();
        let mut batch = WriteBatch::new();
        let mut ops = Vec::new();
        for &i in &ids {
            if rng.chance(1, 5) {
                batch.delete(&key(i));
                ops.push((i, None));
            } else {
                let mut v = format!("{i}/{b}/").into_bytes();
                v.resize(10 + rng.below(90) as usize, b'w');
                batch.put(&key(i), &v);
                ops.push((i, Some(v)));
            }
        }
        let last = sh
            .db
            .write(&batch, false)
            .unwrap_or_else(|e| panic!("writer: batch {b}: {e}"));
        {
            let mut h = sh.hist.write().unwrap();
            for (i, v) in ops {
                h.per_key[i as usize].push((last, v));
            }
            h.bounds.push(last);
        }
        sh.acked.store(last, Ordering::Release);
    }
}

fn reader(sh: &Shared, seed: u64, id: u64) {
    let mut rng = SimRng::new(seed ^ (0x7EAD << 8) ^ id);
    let sorted = ids_sorted();
    let mut snap: Option<(gluon_storage::Snapshot, u64)> = None;
    while !sh.writer_done.load(Ordering::Acquire) && !sh.stop.load(Ordering::Relaxed) {
        sh.reads.fetch_add(1, Ordering::Relaxed);
        match rng.below(10) {
            0..=2 => {
                let i = rng.below(KEYS);
                let lb = sh.acked.load(Ordering::Acquire);
                let got = sh
                    .db
                    .get(&key(i))
                    .unwrap_or_else(|e| panic!("reader {id}: get {i}: {e}"));
                let ub = sh.ub();
                let h = sh.hist.read().unwrap();
                let ok = h
                    .bounds_in(lb, ub)
                    .iter()
                    .any(|&s| h.at(i, s) == got.as_ref());
                assert!(
                    ok,
                    "reader {id}: get {i} returned {:?}, no state in [{lb}, {ub}] has it",
                    got.as_deref().map(show)
                );
            }
            3..=4 => {
                let n = 1 + rng.below(30);
                let ids: Vec<u64> = (0..n).map(|_| rng.below(KEYS)).collect();
                let keys: Vec<Vec<u8>> = ids.iter().map(|&i| key(i)).collect();
                let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
                let lb = sh.acked.load(Ordering::Acquire);
                let got = sh
                    .db
                    .multi_get(&refs)
                    .unwrap_or_else(|e| panic!("reader {id}: multi_get: {e}"));
                let ub = sh.ub();
                let h = sh.hist.read().unwrap();
                let ok = h
                    .bounds_in(lb, ub)
                    .iter()
                    .any(|&s| ids.iter().zip(&got).all(|(&i, g)| h.at(i, s) == g.as_ref()));
                assert!(
                    ok,
                    "reader {id}: multi_get of {n} keys matches no single state in [{lb}, {ub}]"
                );
            }
            5..=7 => {
                // Long scans: from a random key, up to all of them.
                let from = rng.below(KEYS) as usize;
                let start = key(sorted[from]);
                let limit = if rng.chance(1, 2) {
                    usize::MAX
                } else {
                    1 + rng.below(800) as usize
                };
                let lb = sh.acked.load(Ordering::Acquire);
                let got = sh
                    .db
                    .scan(&start, None, limit)
                    .unwrap_or_else(|e| panic!("reader {id}: scan: {e}"));
                let ub = sh.ub();
                let h = sh.hist.read().unwrap();
                let ok = h.bounds_in(lb, ub).iter().any(|&s| {
                    let want: Pairs = h
                        .pairs_at(s, sorted[from..].iter().copied())
                        .into_iter()
                        .take(limit)
                        .collect();
                    want == got
                });
                assert!(
                    ok,
                    "reader {id}: scan from {} limit {limit} ({} pairs) matches no state in [{lb}, {ub}]",
                    show(&start),
                    got.len()
                );
            }
            8 => {
                // Take or renew the held snapshot.
                if snap.is_none() || rng.chance(1, 4) {
                    let s = sh.db.snapshot();
                    let seq = s.seq();
                    sh.wait_acked(seq);
                    snap = Some((s, seq));
                }
            }
            _ => {
                let Some((s, seq)) = &snap else {
                    continue;
                };
                let i = rng.below(KEYS);
                let got = sh
                    .db
                    .get_at(s, &key(i))
                    .unwrap_or_else(|e| panic!("reader {id}: get_at: {e}"));
                assert_eq!(
                    got.as_ref(),
                    sh.hist.read().unwrap().at(i, *seq),
                    "reader {id}: get_at {i} at snapshot {seq}"
                );
                let from = rng.below(KEYS) as usize;
                let got = sh
                    .db
                    .scan_at(s, &key(sorted[from]), None, usize::MAX)
                    .unwrap_or_else(|e| panic!("reader {id}: scan_at: {e}"));
                let h = sh.hist.read().unwrap();
                let want = h.pairs_at(*seq, sorted[from..].iter().copied());
                if got != want {
                    panic!("reader {id}: scan_at snapshot {seq}: {}", diff(&got, &want));
                }
            }
        }
    }
}

fn checker(sh: &Shared) {
    while !sh.writer_done.load(Ordering::Acquire) && !sh.stop.load(Ordering::Relaxed) {
        sh.db
            .check_table_cache()
            .unwrap_or_else(|e| panic!("checker: a table of the current version: {e}"));
        sh.checks.fetch_add(1, Ordering::Relaxed);
        thread::yield_now();
    }
}

/// Runs `f` on a scoped thread; a panic sets `stop` so the others end.
fn guarded<'s>(
    scope: &'s thread::Scope<'s, '_>,
    sh: &'s Shared,
    f: impl FnOnce() + Send + 's,
) -> thread::ScopedJoinHandle<'s, ()> {
    scope.spawn(move || {
        if let Err(p) = catch_unwind(AssertUnwindSafe(f)) {
            sh.stop.store(true, Ordering::Relaxed);
            resume_unwind(p);
        }
    })
}

fn churn(seed: u64) {
    let sim = SimFs::new();
    let fs = CapFs::new(Arc::new(sim.clone()), u64::MAX);
    let db = open(fs.arc(), options()).unwrap_or_else(|e| panic!("open: {e}"));
    let sh = Shared {
        db,
        hist: RwLock::new(History::new()),
        acked: AtomicU64::new(0),
        writer_done: AtomicBool::new(false),
        stop: AtomicBool::new(false),
        reads: AtomicU64::new(0),
        checks: AtomicU64::new(0),
    };
    thread::scope(|scope| {
        let mut hs = Vec::new();
        for r in 0..READERS {
            let shr = &sh;
            hs.push(guarded(scope, &sh, move || reader(shr, seed, r)));
        }
        let shr = &sh;
        hs.push(guarded(scope, &sh, move || checker(shr)));
        let w = guarded(scope, &sh, move || {
            writer(shr, seed);
            shr.writer_done.store(true, Ordering::Release);
        });
        let mut first: Option<Box<dyn std::any::Any + Send>> = None;
        for h in std::iter::once(w).chain(hs) {
            if let Err(p) = h.join() {
                first.get_or_insert(p);
            }
        }
        if let Some(p) = first {
            resume_unwind(p);
        }
    });
    assert!(
        sh.reads.load(Ordering::Relaxed) > 0 && sh.checks.load(Ordering::Relaxed) > 0,
        "fixture: the readers and the checker must have run"
    );

    // End: settle, check the final state, the cache, and the reopen.
    let Shared { db, hist, .. } = sh;
    let hist = hist.into_inner().unwrap();
    let last = *hist.bounds.last().unwrap();
    let mut model = Model::new();
    for i in 0..KEYS {
        if let Some(v) = hist.at(i, last) {
            model.insert(key(i), v.clone());
        }
    }
    db.flush().unwrap_or_else(|e| panic!("flush: {e}"));
    db.compact().unwrap_or_else(|e| panic!("compact: {e}"));
    assert_db_eq(&db, &model, &[], "after the run");
    let tables = table_count(&db) as u64;
    assert_eq!(
        db.check_table_cache()
            .unwrap_or_else(|e| panic!("check_table_cache: {e}")),
        tables,
        "check_table_cache visits every table"
    );
    let st = db.table_cache_stats();
    assert!(
        st.evicted > 0 && st.max_open_files == MAX_OPEN as u64,
        "fixture: the cache must have evicted under max_open_files {MAX_OPEN}; {st:?}"
    );
    db.close().unwrap_or_else(|e| panic!("close: {e}"));
    assert_eq!(fs.snap().total(), 0, "handles left after close");
    let db = open(fs.arc(), options()).unwrap_or_else(|e| panic!("reopen: {e}"));
    assert_db_eq(&db, &model, &[], "after reopen");
    db.close().unwrap();
}

#[test]
fn churn_threads_max_open_files_8() {
    for_each_seed(
        "churn_threads_max_open_files_8",
        "GLUON_TC_SEEDS",
        "GLUON_TC_SEED",
        4,
        churn,
    );
}
