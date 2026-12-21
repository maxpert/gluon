//! Slice 018, acceptance 5: several writers, readers, snapshots and scans
//! against a model while background flushes and compactions run on the
//! `Db`'s worker threads (`Background::Threads`, over `SimFs`).
//!
//! Small sizes make memtables seal, flushes and compactions run, and both
//! stalls (`max_imms` 2, `l0_stop_trigger` 4) happen throughout.
//!
//! # What is checked
//!
//! The writers' batches, ordered by the seqs `write` returned, are the
//! history; their seqs must be distinct and contiguous from 1. `state(s)` is
//! the model after every batch with seqs up to `s`. Then:
//!
//! - **Reads.** Each `get`, `multi_get` and range scan records `lb`, the
//!   largest seq acknowledged to any writer before it began, and `ub`, the
//!   seq of a snapshot taken after it returned. Its result must equal
//!   `state(s)` (restricted to what it read) for one `s` with
//!   `lb <= s <= ub`: it sees every write acknowledged before it, and a
//!   consistent prefix.
//! - **Snapshots.** A snapshot's seq is at least the `lb` taken before it,
//!   its full scan equals `state(seq)` exactly, and later reads at it, after
//!   more writes, flushes and compactions, return the same: a full scan, a
//!   `get_at` and a range `scan_at`.
//! - **End.** Once the writers stop, the workers settle with L0 below its
//!   trigger, the store equals the final state, and so does the store
//!   reopened after `close`.
//!
//! Interleavings are not deterministic; every check holds for any of them.
//! Each thread's choices come from a `SimRng` seeded from the seed.
//! Seeds: `GLUON_BG_SEEDS` (default 2), `GLUON_BG_SEED=n` replays one. A
//! failure names its seed.

mod bg_util;

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use bg_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Options, WriteBatch};

const WRITERS: u64 = 3;
const WRITES_PER_WRITER: u64 = 1500;
const READERS: u64 = 2;
const KEYS: u64 = 300;
const MAX_OBS_PER_READER: usize = 4000;
const MAX_SNAP_OBS: usize = 200;

fn options(seed: u64) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 8 << 10;
        o.wal_segment_bytes = 16 << 10;
        o.block_bytes = 512;
        o.table_bytes = 8 << 10;
        o.l0_compaction_trigger = 2;
        o.level_base_bytes = 32 << 10;
        o.level_multiplier = 3;
        o.sync_writes = false;
        o.block_cache_bytes = if seed.is_multiple_of(2) { 0 } else { 64 << 10 };
        o.background = Background::Threads;
        o.max_imms = 2;
        o.l0_stop_trigger = 4;
        o
    }
}

fn key(i: u64) -> Vec<u8> {
    format!("k{i:04}").into_bytes()
}

/// One acknowledged batch: its seqs and ops (`None` deletes).
#[derive(Debug, Clone)]
struct Rec {
    first: Seq,
    last: Seq,
    ops: Vec<(Vec<u8>, Option<Vec<u8>>)>,
}

#[derive(Debug)]
enum Read {
    Get(Vec<u8>, Option<Vec<u8>>),
    Multi(Vec<Vec<u8>>, Vec<Option<Vec<u8>>>),
    Scan {
        start: Vec<u8>,
        end: Option<Vec<u8>>,
        limit: usize,
        got: Pairs,
    },
}

#[derive(Debug)]
struct Obs {
    lb: Seq,
    ub: Seq,
    read: Read,
}

impl Obs {
    fn matches(&self, m: &Model) -> bool {
        match &self.read {
            Read::Get(k, got) => m.get(k) == got.as_ref(),
            Read::Multi(keys, got) => keys.iter().zip(got).all(|(k, g)| m.get(k) == g.as_ref()),
            Read::Scan {
                start,
                end,
                limit,
                got,
            } => &model_scan(m, start, end.as_deref(), *limit) == got,
        }
    }
}

/// A snapshot observed: the `lb` before it, its seq and its full scan.
#[derive(Debug)]
struct SnapObs {
    lb: Seq,
    seq: Seq,
    full: Pairs,
}

fn writer(db: &Db, w: u64, seed: u64, acked: &AtomicU64) -> Vec<Rec> {
    let mut rng = SimRng::new(seed ^ (0x5717 + w));
    let mut out = Vec::new();
    for i in 0..WRITES_PER_WRITER {
        let mut b = WriteBatch::new();
        let mut ops = Vec::new();
        for j in 0..1 + rng.below(4) {
            let k = key(rng.below(KEYS));
            if rng.chance(1, 5) {
                b.delete(&k);
                ops.push((k, None));
            } else {
                let v = value(&format!("w{w}-{i}-{j}"), rng.below(150) as usize);
                b.put(&k, &v);
                ops.push((k, Some(v)));
            }
        }
        let sync = rng.chance(1, 10);
        let last = db
            .write(&b, sync)
            .unwrap_or_else(|e| panic!("writer {w}, write {i}: {e}"));
        let first = last + 1 - ops.len() as u64;
        acked.fetch_max(last, Ordering::SeqCst);
        out.push(Rec { first, last, ops });
    }
    out
}

fn reader(db: &Db, r: u64, seed: u64, acked: &AtomicU64, done: &AtomicBool) -> Vec<Obs> {
    let mut rng = SimRng::new(seed ^ (0x8EAD + r));
    let mut out = Vec::new();
    while !done.load(Ordering::SeqCst) && out.len() < MAX_OBS_PER_READER {
        let lb = acked.load(Ordering::SeqCst);
        let read = match rng.below(20) {
            0..=9 => {
                let k = key(rng.below(KEYS));
                let got = db
                    .get(&k)
                    .unwrap_or_else(|e| panic!("reader {r}: get: {e}"));
                Read::Get(k, got)
            }
            10..=12 => {
                let keys: Vec<Vec<u8>> = (0..1 + rng.below(8))
                    .map(|_| key(rng.below(KEYS)))
                    .collect();
                let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
                let got = db
                    .multi_get(&refs)
                    .unwrap_or_else(|e| panic!("reader {r}: multi_get: {e}"));
                Read::Multi(keys, got)
            }
            _ => {
                let start = key(rng.below(KEYS));
                let end = rng.chance(1, 2).then(|| key(rng.below(KEYS + 10)));
                let limit = 1 + rng.below(40) as usize;
                let got = db
                    .scan(&start, end.as_deref(), limit)
                    .unwrap_or_else(|e| panic!("reader {r}: scan: {e}"));
                Read::Scan {
                    start,
                    end,
                    limit,
                    got,
                }
            }
        };
        let ub = db.snapshot().seq();
        out.push(Obs { lb, ub, read });
    }
    out
}

/// Takes snapshots, re-reads live ones, drops them.
fn snapshotter(db: &Db, seed: u64, acked: &AtomicU64, done: &AtomicBool) -> Vec<SnapObs> {
    let mut rng = SimRng::new(seed ^ 0x5AA9);
    let mut live: Vec<(gluon_storage::Snapshot, Model)> = Vec::new();
    let mut out = Vec::new();
    while !done.load(Ordering::SeqCst) {
        match rng.below(10) {
            0..=2 if live.len() < 4 && out.len() < MAX_SNAP_OBS => {
                let lb = acked.load(Ordering::SeqCst);
                let s = db.snapshot();
                let seq = s.seq();
                assert!(seq >= lb, "snapshot seq {seq} below acknowledged seq {lb}");
                let full = db.scan_at(&s, b"", None, usize::MAX).unwrap();
                let m: Model = full.iter().cloned().collect();
                out.push(SnapObs { lb, seq, full });
                live.push((s, m));
            }
            3..=8 if !live.is_empty() => {
                let (s, m) = &live[rng.below(live.len() as u64) as usize];
                let seq = s.seq();
                let got = db.scan_at(s, b"", None, usize::MAX).unwrap();
                let want = pairs(m);
                assert!(
                    got == want,
                    "snapshot at {seq}: repeated full scan: {}",
                    diff(&got, &want)
                );
                let k = key(rng.below(KEYS));
                assert_eq!(
                    db.get_at(s, &k).unwrap().as_ref(),
                    m.get(&k),
                    "snapshot at {seq}: get_at {}",
                    show(&k)
                );
                let a = key(rng.below(KEYS));
                let e = key(rng.below(KEYS + 10));
                let limit = 1 + rng.below(30) as usize;
                let got = db.scan_at(s, &a, Some(&e), limit).unwrap();
                let want = model_scan(m, &a, Some(&e), limit);
                assert!(
                    got == want,
                    "snapshot at {seq}: scan_at: {}",
                    diff(&got, &want)
                );
            }
            9 if !live.is_empty() => {
                let i = rng.below(live.len() as u64) as usize;
                live.swap_remove(i);
            }
            _ => thread::yield_now(),
        }
    }
    out
}

fn stress(seed: u64) {
    let opts = options(seed);
    let sim = SimFs::new();
    let db = Arc::new(open(Arc::new(sim.clone()), opts.clone()).unwrap());
    let acked = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicBool::new(false));

    let writers: Vec<_> = (0..WRITERS)
        .map(|w| {
            let (db, acked) = (Arc::clone(&db), Arc::clone(&acked));
            thread::spawn(move || writer(&db, w, seed, &acked))
        })
        .collect();
    let readers: Vec<_> = (0..READERS)
        .map(|r| {
            let (db, acked, done) = (Arc::clone(&db), Arc::clone(&acked), Arc::clone(&done));
            thread::spawn(move || reader(&db, r, seed, &acked, &done))
        })
        .collect();
    let snapper = {
        let (db, acked, done) = (Arc::clone(&db), Arc::clone(&acked), Arc::clone(&done));
        thread::spawn(move || snapshotter(&db, seed, &acked, &done))
    };

    // Join the writers first; stop the readers whatever happened.
    let wres: Vec<_> = writers.into_iter().map(|h| h.join()).collect();
    done.store(true, Ordering::SeqCst);
    let rres: Vec<_> = readers.into_iter().map(|h| h.join()).collect();
    let sres = snapper.join();
    let mut recs = Vec::new();
    for r in wres {
        recs.extend(r.unwrap_or_else(|p| resume_unwind(p)));
    }
    let mut obs = Vec::new();
    for r in rres {
        obs.extend(r.unwrap_or_else(|p| resume_unwind(p)));
    }
    let mut snaps = sres.unwrap_or_else(|p| resume_unwind(p));

    // The history: distinct, contiguous seqs from 1.
    recs.sort_by_key(|r| r.first);
    let mut next = 1;
    for r in &recs {
        assert_eq!(
            r.first,
            next,
            "seqs are not contiguous: a batch at {} follows {}",
            r.first,
            next - 1
        );
        next = r.last + 1;
    }
    let boundaries: Vec<Seq> = std::iter::once(0)
        .chain(recs.iter().map(|r| r.last))
        .collect();

    // Replay, matching every observation at its seq or in its window.
    obs.sort_by_key(|o| o.lb);
    snaps.sort_by_key(|s| s.seq);
    for s in &snaps {
        assert!(
            boundaries.binary_search(&s.seq).is_ok(),
            "snapshot at {} splits a batch",
            s.seq
        );
    }
    let mut m = Model::new();
    let mut open_obs: Vec<&Obs> = Vec::new();
    let (mut oi, mut si) = (0, 0);
    let mut matched = 0usize;
    for (bi, &s) in boundaries.iter().enumerate() {
        if bi > 0 {
            for (k, v) in &recs[bi - 1].ops {
                match v {
                    Some(v) => m.insert(k.clone(), v.clone()),
                    None => m.remove(k),
                };
            }
        }
        while si < snaps.len() && snaps[si].seq == s {
            let want = pairs(&m);
            assert!(
                snaps[si].full == want,
                "snapshot at {s} (lb {}): {}",
                snaps[si].lb,
                diff(&snaps[si].full, &want)
            );
            si += 1;
        }
        while oi < obs.len() && obs[oi].lb <= s {
            open_obs.push(&obs[oi]);
            oi += 1;
        }
        open_obs.retain(|o| {
            if o.matches(&m) {
                matched += 1;
                return false;
            }
            assert!(
                o.ub > s,
                "a read matches no state in its window [{}, {}]: {:?}",
                o.lb,
                o.ub,
                o.read
            );
            true
        });
    }
    assert!(
        open_obs.is_empty() && oi == obs.len(),
        "{} reads match no state",
        open_obs.len() + obs.len() - oi
    );
    eprintln!(
        "seed {seed}: {} batches, {matched} reads, {} snapshots",
        recs.len(),
        snaps.len()
    );

    // The end: the workers settle, and the data is the final state.
    let (d2, o2) = (Arc::clone(&db), opts.clone());
    assert!(
        wait_until(Duration::from_secs(60), move || {
            let s = d2.shape();
            s.imms == 0 && l0(&s) < o2.l0_compaction_trigger
        }),
        "background work never settled: {:?}",
        db.shape()
    );
    assert_db_eq(&db, &m, &[], "after the stress");
    let db = Arc::try_unwrap(db).expect("every thread is joined");
    db.close().unwrap();
    let db = open(Arc::new(sim), {
        let mut o = opts;
        o.background = Background::Inline;
        o
    })
    .unwrap();
    assert_db_eq(&db, &m, &[], "reopened after the stress");
}

/// Acceptance 5.
#[test]
fn writers_readers_snapshots_and_scans_match_the_model_under_background_work() {
    for seed in seeds("GLUON_BG_SEEDS", "GLUON_BG_SEED", 2) {
        let r = within(
            &format!("stress seed {seed} (replay with GLUON_BG_SEED={seed})"),
            Duration::from_secs(300),
            move || catch_unwind(AssertUnwindSafe(|| stress(seed))),
        );
        if let Err(p) = r {
            panic!(
                "stress: seed {seed} failed (replay with GLUON_BG_SEED={seed}): {}",
                panic_text(&*p)
            );
        }
    }
}
