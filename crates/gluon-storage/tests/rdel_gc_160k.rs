//! Slice 049e §5.5, acceptance (a), from 049d M-A
//! (`the design notes`; ruling 8: this file is
//! the one exception to the 60 s rule, up to 120 s in release, under a
//! watchdog; its debug run is skipped).
//!
//! **`gc_160k_random_disjoint_{inline,threads}`**: 049d's `m_a_case`
//! fixture (`rdel_e2e_review2`): default options, no snapshot, a key put
//! under (`d{i}a`, "dead") and beside (`d{i}c`, "live") every 100th
//! delete, then 160,000 disjoint range deletes `[d{i}a, d{i}b)` in random
//! order (seed 49_045), each its own write.
//!
//! - **Writes never stop:** every write returns `Ok`; under `Threads` none
//!   blocks past the watchdog; under `Inline` L0 holds at most
//!   `l0_stop_trigger` tables, sampled every 1,000 writes.
//! - `memory_usage().carry_refusals == 0` at every sample.
//! - Every share within its limit, and the total within the budget, at
//!   every sample.
//! - After `flush` and `compact_all`: no fragment remains (no table with
//!   fragments, every memtable list 0); the tables' `entries` equal
//!   `kept_by_gc(m.last, true)`, which for this fixture is the 1,600 live
//!   keys (every `d{i}a` lies under a newer delete, every `d{i}c` under
//!   none; the model is computed directly, not through 160,000 range ops);
//!   every 100th delete's key reads absent, the key beside it live.
//!
//! **The phase 0 trigger (§13.1), a measurement, ignored:**
//! `phase0_trigger_160k_under_snapshot_{inline,threads}`: the same
//! fixture with a snapshot taken after the puts and held across the
//! 160,000 deletes, so GC can drop nothing and the carried lists grow as
//! in 049d. Under option B a refusal may fire that GC cannot clear; that
//! is the measurement that decides whether phase 0 (the streaming merge)
//! returns. It reports `carry_refusals`, the writes refused (count, first
//! index and text), L0's peak and the shape, and asserts nothing about
//! them; it asserts only what holds either way: no write hangs past the
//! watchdog, a refused write is `OverBudget` (decision 3, no poison), and
//! every acknowledged delete's key reads absent. Run it only with the
//! maintainer's approval (ignored tests are above Small):
//! `scripts/heavy cargo test -p gluon-storage --release --test rdel_gc_160k -- --ignored
//! phase0_trigger`.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_gc_160k`.

mod rdel_e2e_util;
mod rdel_gc_util;
mod rdel_util;

use std::time::{Duration, Instant};

use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Options};

use rdel_e2e_util::open_ok;
use rdel_gc_util::{self as gc, dkey, shuffled, watch};

const N: u64 = 160_000;
const SEED: u64 = 49_045;

/// Every 100th `i`: a key under its delete and one beside it.
fn spot_puts(db: &Db, ctx: &str) {
    for i in (0..N).step_by(100) {
        db.put(&dkey(i, b'a'), b"dead")
            .unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
        db.put(&dkey(i, b'c'), b"live")
            .unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
    }
}

fn spot_reads(db: &Db, ctx: &str) {
    for i in (0..N).step_by(100) {
        assert_eq!(
            db.get(&dkey(i, b'a'))
                .unwrap_or_else(|e| panic!("{ctx}: get: {e}")),
            None,
            "{ctx}: d{i:08}a is under a range delete"
        );
        assert_eq!(
            db.get(&dkey(i, b'c'))
                .unwrap_or_else(|e| panic!("{ctx}: get: {e}"))
                .as_deref(),
            Some(&b"live"[..]),
            "{ctx}: d{i:08}c"
        );
    }
}

/// One sample: shares, refusals, and under `Inline` L0's count.
fn sample(db: &Db, o: &Options, ctx: &str) {
    let u = db.memory_usage();
    gc::within_budget(&u, ctx);
    assert_eq!(
        u.carry_refusals,
        0,
        "{ctx}: a carry was refused (049e: no permanent refusal without GC); {u:?}; {:?}",
        db.shape()
    );
    if o.background == Background::Inline {
        let l0 = db.shape().tables.first().copied().unwrap_or(0);
        // `l0_stop_trigger` raised to `l0_compaction_trigger` (slice 018).
        let stop = o.l0_stop_trigger.max(o.l0_compaction_trigger);
        assert!(
            l0 <= stop,
            "{ctx}: L0 holds {l0} tables, past the stop trigger {stop}"
        );
    }
}

fn case(mode: Background) {
    let name = format!("gc_160k: 160,000 random disjoint deletes, defaults ({mode:?})");
    watch(&name.clone(), Duration::from_secs(120), move |step| {
        let ctx = name.as_str();
        let mut o = Options::legacy_runs();
        o.background = mode;
        let fs = SimFs::new();
        let db = open_ok(&fs, &o, ctx);
        step.at("puts");
        spot_puts(&db, ctx);
        step.at("range deletes");
        let t0 = Instant::now();
        for (j, &i) in shuffled(N, SEED).iter().enumerate() {
            step.at(format!("range delete {j}"));
            db.delete_range(&dkey(i, b'a'), Some(&dkey(i, b'b')))
                .unwrap_or_else(|e| {
                    panic!(
                        "{ctx} (seed {SEED}): delete {j} of {N} (d{i:08}) refused: {e}; {:?}; {:?}",
                        db.memory_usage(),
                        db.shape()
                    )
                });
            if j % 1_000 == 999 {
                sample(&db, &o, &format!("{ctx} (seed {SEED}): after delete {j}"));
            }
        }
        eprintln!(
            "{ctx} (seed {SEED}): {N} deletes in {:?}; {:?}; {:?}",
            t0.elapsed(),
            db.memory_usage(),
            db.shape()
        );
        step.at("flush");
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        sample(&db, &o, &format!("{ctx}: after flush"));
        step.at("compact_all");
        db.compact_all()
            .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        sample(&db, &o, &format!("{ctx}: after compact_all"));
        step.at("space");
        gc::no_fragments(&db, &format!("{ctx}: after flush and compact_all"));
        let live = N / 100;
        let tables: usize = db.shape().tables.iter().sum();
        assert!(tables > 0, "{ctx}: fixture: tables remain");
        step.at("reads");
        spot_reads(&db, ctx);
        step.at("the manifest, with the store closed");
        drop(db);
        assert_eq!(
            gc::entries(&fs),
            live,
            "{ctx}: the tables' entries after compact_all: the {live} live keys \
             (kept_by_gc(m.last, true)); every covered version dropped"
        );
        let db = open_ok(&fs, &o, ctx);
        spot_reads(&db, &format!("{ctx}: reopened"));
    });
}

/// §13.1's phase 0 trigger: [`case`]'s fixture with a snapshot held
/// across the deletes (see the module docs). A measurement: reports, and
/// asserts only what holds whatever the carry does.
fn snapshot_case(mode: Background) {
    let name =
        format!("phase 0 trigger: 160,000 random disjoint deletes, snapshot held ({mode:?})");
    watch(&name.clone(), Duration::from_secs(300), move |step| {
        let ctx = name.as_str();
        let mut o = Options::legacy_runs();
        o.background = mode;
        let fs = SimFs::new();
        let db = open_ok(&fs, &o, ctx);
        step.at("puts");
        spot_puts(&db, ctx);
        let snap = db.snapshot();
        step.at("range deletes");
        let t0 = Instant::now();
        let mut acked = vec![false; N as usize];
        let mut refused = 0u64;
        let mut first: Option<(usize, String)> = None;
        let mut l0_peak = 0usize;
        let mut refusals_at = Vec::new();
        for (j, &i) in shuffled(N, SEED).iter().enumerate() {
            step.at(format!("range delete {j}"));
            match db.delete_range(&dkey(i, b'a'), Some(&dkey(i, b'b'))) {
                Ok(_) => acked[i as usize] = true,
                Err(e) => {
                    assert!(
                        matches!(e, gluon_storage::Error::OverBudget(_)),
                        "{ctx} (seed {SEED}): delete {j} (d{i:08}): a refused write is \
                         OverBudget (decision 3): {e}"
                    );
                    refused += 1;
                    if first.is_none() {
                        first = Some((j, e.to_string()));
                    }
                }
            }
            if j % 1_000 == 999 {
                let l0 = db.shape().tables.first().copied().unwrap_or(0);
                l0_peak = l0_peak.max(l0);
                let r = db.memory_usage().carry_refusals;
                if refusals_at.last().map_or(r > 0, |&(_, last)| r > last) {
                    refusals_at.push((j, r));
                }
            }
        }
        let u = db.memory_usage();
        eprintln!(
            "{ctx} (seed {SEED}): MEASUREMENT: {N} deletes in {:?}; carry_refusals {}; writes \
             refused {refused} (first {first:?}); L0 peak {l0_peak}; refusals rose at (delete, \
             count) {refusals_at:?}; shape {:?}; {u:?}",
            t0.elapsed(),
            u.carry_refusals,
            db.shape()
        );
        step.at("the snapshot drops; flush and compact_all");
        drop(snap);
        let f = db.flush();
        let c = db.compact_all();
        eprintln!(
            "{ctx}: MEASUREMENT: after the snapshot dropped: flush {f:?}, compact_all {c:?}; \
             carry_refusals {}; shape {:?}",
            db.memory_usage().carry_refusals,
            db.shape()
        );
        step.at("reads");
        for i in (0..N).step_by(100) {
            if acked[i as usize] {
                assert_eq!(
                    db.get(&dkey(i, b'a'))
                        .unwrap_or_else(|e| panic!("{ctx}: get: {e}")),
                    None,
                    "{ctx}: d{i:08}a is under an acknowledged range delete"
                );
            }
            assert_eq!(
                db.get(&dkey(i, b'c'))
                    .unwrap_or_else(|e| panic!("{ctx}: get: {e}"))
                    .as_deref(),
                Some(&b"live"[..]),
                "{ctx}: d{i:08}c"
            );
        }
    });
}

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn gc_160k_random_disjoint_inline() {
    case(Background::Inline);
}

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn gc_160k_random_disjoint_threads() {
    case(Background::Threads);
}

/// §13.1 (measurement; ignored, run only with the maintainer's token).
#[test]
#[ignore = "measurement for the phase 0 decision (§13.1); above Small"]
fn phase0_trigger_160k_under_snapshot_inline() {
    snapshot_case(Background::Inline);
}

/// §13.1 (measurement; ignored, run only with the maintainer's token).
#[test]
#[ignore = "measurement for the phase 0 decision (§13.1); above Small"]
fn phase0_trigger_160k_under_snapshot_threads() {
    snapshot_case(Background::Threads);
}
