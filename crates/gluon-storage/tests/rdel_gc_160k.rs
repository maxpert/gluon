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
        let mut o = Options::default();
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
