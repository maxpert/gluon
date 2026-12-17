//! Slice 059b §4 test 5 (`the design notes`):
//! a crash test over the failed-job path, across seeds.
//!
//! Per seed: a fork of slice 059's fixture (`verify_util`) with one
//! flipped key-page byte in a seeded L1 table, at a seeded page; the mode
//! rotates `Inline`, `Manual`, `Threads` by seed (the L0 triggers are set
//! out of reach, so no background compaction runs beside the call). Then
//! [`CYCLES`] cycles of:
//!
//! 1. open; the bad set is empty at open; every acknowledged write reads
//!    back (the model);
//! 2. random synced writes (puts and deletes over keys above the fixture's
//!    range, so no read of them reaches the corrupt table), each
//!    acknowledged into the model;
//! 3. `compact_all`, which reads the corrupt table:
//!    - half the cycles, untouched: it fails with `Corruption` naming the
//!      table; the store is not poisoned (a synced write succeeds, and is
//!      acknowledged); the table is listed bad; no output of the job
//!      remains (the directory lists only the tables the manifest names);
//!    - the other half, a power cut after a seeded number of mutating
//!      operations, drawn below what the same call takes on a fork (so the
//!      cut lands in the job: its merge, its outputs, or their removal);
//! 4. a crash, `PowerLoss` or `Process` (seeded), and the next cycle opens
//!    the image.
//!
//! A final open checks the model. Every write is synced, so after any crash
//! every acknowledged write must be there, with its value.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 8; Small is at most 20),
//! `GLUON_CRASH_SEED=n` replays one. Every failure names its seed.

mod audit_util;
mod bg_util;
mod isolate_util;
mod verify_util;

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::{Db, Options};

use isolate_util::{
    assert_bad, assert_no_stray_tables, bad_numbers, fixture_value, is_corruption, names_table,
    open_with, seeds, write_synced,
};
use verify_util::{PAGE, fill, fresh, in_page, key, key_page_near, rot_in, sim_tables};

const CYCLES: u32 = 3;
const DEFAULT_SEEDS: u64 = 8;
/// Model keys: `key(BASE..BASE + SPAN)`, above the fixture's.
const BASE: u64 = 10_000;
const SPAN: u64 = 300;

type Model = BTreeMap<u64, Option<Vec<u8>>>;

fn mode_of(seed: u64) -> Background {
    match seed % 3 {
        0 => Background::Inline,
        1 => Background::Manual,
        _ => Background::Threads,
    }
}

fn opts_for(mode: Background) -> Options {
    let mut o = isolate_util::fixture_opts(mode);
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o
}

#[track_caller]
fn check_model(db: &Db, model: &Model, ctx: &str) {
    for (i, want) in model {
        let got = db
            .get(&key(*i))
            .unwrap_or_else(|e| panic!("{ctx}: get of model key {i}: {e}"));
        assert!(
            &got == want,
            "{ctx}: model key {i}: got {:?} bytes, want {:?} (an acknowledged write lost or \
             resurrected)",
            got.as_ref().map(Vec::len),
            want.as_ref().map(Vec::len)
        );
    }
    // Keys of the L0 tables and of the replayed memtable, never in L1+.
    for i in [3_001u64, 4_001, 5_000, 5_055] {
        let got = db
            .get(&key(i))
            .unwrap_or_else(|e| panic!("{ctx}: get of fixture key {i}: {e}"));
        assert!(got == fixture_value(i), "{ctx}: fixture key {i}");
    }
}

fn random_writes(db: &Db, r: &mut SimRng, model: &mut Model, ctx: &str) {
    for w in 0..(5 + r.below(15)) {
        let mut pairs = Vec::new();
        for _ in 0..(1 + r.below(4)) {
            let i = BASE + r.below(SPAN);
            let v = if r.chance(1, 4) {
                None
            } else {
                Some(fill(r.next_u64(), 1 + r.below(300) as usize))
            };
            pairs.push((i, v));
        }
        let kv: Vec<_> = pairs.iter().map(|(i, v)| (key(*i), v.clone())).collect();
        write_synced(db, &kv).unwrap_or_else(|e| panic!("{ctx}: write {w}: {e}"));
        for (i, v) in pairs {
            model.insert(i, v);
        }
    }
}

/// Mutating operations `compact_all` takes on a fork of `fs` (the dry run
/// that bounds the cut).
fn dry_run_ops(fs: &SimFs, o: &Options) -> u64 {
    let dry = fs.fork();
    let Ok(db) = open_with(&dry, o.clone()) else {
        return 1;
    };
    let before = dry.mutating_ops();
    let _ = db.compact_all();
    let n = dry.mutating_ops() - before;
    drop(db);
    n.max(1)
}

fn run_seed(seed: u64) {
    let mut r = SimRng::new(seed ^ 0x059B_C4A5);
    let mode = mode_of(seed);
    let o = opts_for(mode);
    let mut fs = fresh();
    let ts = sim_tables(&fs);
    let l1: Vec<_> = ts.iter().filter(|t| t.level > 0).cloned().collect();
    let t = l1[r.below(l1.len() as u64) as usize].clone();
    let frac = 0.15 + 0.7 * (r.below(100) as f64 / 100.0);
    let p = key_page_near(&t, frac);
    let rot = rot_in(&fs, &t.path, in_page(p, 0, PAGE));
    let base_ctx = format!(
        "seed {seed} ({mode:?}): {rot:?}: key page {p} of {} (L{})",
        t.name, t.level
    );
    let mut model = Model::new();
    let mut hist: Vec<String> = Vec::new();

    for cycle in 0..CYCLES {
        let ctx = format!("{base_ctx}, cycle {cycle} after {hist:?}");
        let db = open_with(&fs, o.clone()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        assert!(
            db.bad_tables().is_empty(),
            "{ctx}: the bad set must be empty at open: {:?}",
            db.bad_tables()
        );
        check_model(&db, &model, &ctx);
        random_writes(&db, &mut r, &mut model, &ctx);

        if r.chance(1, 2) {
            let n = dry_run_ops(&fs, &o);
            let cut = 1 + r.below(n);
            fs.cut_power_after(cut);
            let res = db.compact_all();
            let _ = fs.take_cut();
            hist.push(format!("cut after {cut} of {n} ops: {:?}", res.err()));
        } else {
            let e = db.compact_all().expect_err(&format!(
                "{ctx}: compact_all over a corrupt input must fail"
            ));
            assert!(is_corruption(&e), "{ctx}: want Corruption, got {e:?}");
            let i = BASE + r.below(SPAN);
            let v = fill(r.next_u64(), 50);
            write_synced(&db, &[(key(i), Some(v.clone()))]).unwrap_or_else(|e| {
                panic!("{ctx}: the store is poisoned after the failed job: {e}")
            });
            model.insert(i, Some(v));
            assert!(
                names_table(&e.to_string(), t.meta.number),
                "{ctx}: the error does not name {}: {e}",
                t.name
            );
            assert_no_stray_tables(&fs, &ctx);
            assert_bad(&db, t.meta.number, t.level, &ctx);
            assert_eq!(bad_numbers(&db), vec![t.meta.number], "{ctx}");
            hist.push("refused".into());
        }
        let kind = if r.chance(1, 2) {
            CrashKind::PowerLoss
        } else {
            CrashKind::Process
        };
        hist.push(format!("{kind:?}"));
        let image = fs.crash(kind, &mut r);
        drop(db);
        fs = image;
    }
    let ctx = format!("{base_ctx}, final, after {hist:?}");
    let db = open_with(&fs, o).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    check_model(&db, &model, &ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

#[test]
fn failed_job_crash_cycles() {
    let mut failed = Vec::new();
    for seed in seeds(DEFAULT_SEEDS) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| run_seed(seed))) {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_default();
            eprintln!("seed {seed} FAILED: {msg}");
            failed.push(seed);
        }
    }
    assert!(
        failed.is_empty(),
        "failing seeds {failed:?} (replay one with GLUON_CRASH_SEED=n)"
    );
}
