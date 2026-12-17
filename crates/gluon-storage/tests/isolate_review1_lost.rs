//! Slice 059b review 1, weak tests (`the design notes`
//! §9): after a power cut **after** a failed job, a reopen moves nothing to
//! `lost/` (`Db::lost_files()` is empty).
//!
//! A failed job removes its outputs (`Writer::discard`): their creates and
//! removes are directory operations, durable only once the directory is
//! synced. Without that sync a power loss may keep a prefix of them that
//! ends between an output's create and its remove: the output comes back,
//! named by no manifest, and the next open moves it to `lost/`, an
//! operator-visible "lost file" no crash of a healthy store should leave.
//!
//! Per seed: a fork of slice 059's fixture (`verify_util`) with one flipped
//! key-page byte near 80% of the last L1 table, so `compact_all`'s step
//! creates outputs before it reads the page (as `isolate_util::named`'s
//! test 5). The mode alternates `Inline` and `Manual` by seed (L0 triggers
//! out of reach: no compaction but the call's). Then [`CYCLES`] cycles of:
//!
//! 1. open: `lost_files()` is empty, and every acknowledged write reads
//!    back;
//! 2. random synced writes (keys above the fixture's), acknowledged into
//!    the model;
//! 3. `compact_all` fails with `Corruption`; it created outputs (the
//!    premise), and none is listed after it;
//! 4. a few more synced writes (the WAL only: no directory sync of the
//!    store directory);
//! 5. a crash, one of three kinds, rotated by `seed + cycle` so every seed
//!    runs each:
//!    - `PowerLoss` (a random prefix of the pending directory operations);
//!    - `Process`, then `PowerLoss` of that image (a process crash keeps
//!      the pending operations pending);
//!    - the power loss that keeps exactly the pending directory operations
//!      before the first remove of one of the job's outputs
//!      (`SimFs::crash_keeping_dir_ops`): the worst prefix, a legal
//!      outcome of a power cut at that point.
//!
//! A final open checks the same. Every failure names its seed.
//!
//! **Not covered here (a decision the ruling left open):** a power cut
//! *during* the failed job, before its removes are synced, may leave its
//! outputs, as a cut during any compaction may; open then moves them to
//! `lost/` (slice 026: every unreferenced table it cannot prove dead). So
//! `lost_files()` is pinned empty only for cuts after the job returned;
//! `isolate_crash` covers cuts during it (acknowledged writes survive).
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 8; Small is at most 20),
//! `GLUON_CRASH_SEED=n` replays one.

mod audit_util;
mod bg_util;
mod isolate_util;
mod verify_util;

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::{Db, Options};

use isolate_util::{
    Recorder, assert_no_stray_tables, file_name, fixture_value, is_corruption, open_with, seeds,
    write_synced,
};
use verify_util::{PAGE, fill, fresh, in_page, key, key_page_near, rot_in, sim_tables};

const CYCLES: u64 = 3;
const DEFAULT_SEEDS: u64 = 8;
/// Model keys: `key(BASE..BASE + SPAN)`, above the fixture's.
const BASE: u64 = 10_000;
const SPAN: u64 = 300;

type Model = BTreeMap<u64, Option<Vec<u8>>>;

fn opts_for(mode: Background) -> Options {
    let mut o = isolate_util::fixture_opts(mode);
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o
}

#[track_caller]
fn check_open(db: &Db, model: &Model, ctx: &str) {
    assert!(
        db.lost_files().is_empty(),
        "{ctx}: the open moved files to lost/ (a failed job's outputs came back after the \
         power cut: their removal was not made durable): {:?}",
        db.lost_files()
    );
    for (i, want) in model {
        let got = db
            .get(&key(*i))
            .unwrap_or_else(|e| panic!("{ctx}: get of model key {i}: {e}"));
        assert!(
            &got == want,
            "{ctx}: model key {i}: got {:?} bytes, want {:?}",
            got.as_ref().map(Vec::len),
            want.as_ref().map(Vec::len)
        );
    }
    for i in [3_001u64, 4_001, 5_000, 5_055] {
        let got = db
            .get(&key(i))
            .unwrap_or_else(|e| panic!("{ctx}: get of fixture key {i}: {e}"));
        assert!(got == fixture_value(i), "{ctx}: fixture key {i}");
    }
}

fn random_writes(db: &Db, r: &mut SimRng, model: &mut Model, n: u64, ctx: &str) {
    for w in 0..n {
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

/// The worst legal power loss for `created`: keeps the pending directory
/// operations before the first remove of one of them (all, if none is
/// pending).
fn worst_prefix(fs: &SimFs, created: &[PathBuf], r: &mut SimRng) -> (SimFs, String) {
    let ops = fs.pending_dir_ops();
    let removes: Vec<String> = created
        .iter()
        .map(|p| format!("remove {}", p.display()))
        .collect();
    let cut = ops
        .iter()
        .position(|op| removes.contains(op))
        .unwrap_or(ops.len());
    let what = format!(
        "worst prefix: kept {cut} of {} pending dir ops {:?}",
        ops.len(),
        &ops[..cut]
    );
    (fs.crash_keeping_dir_ops(|i| i < cut, r), what)
}

fn run_seed(seed: u64) {
    let mut r = SimRng::new(seed ^ 0x059B_105E);
    let mode = if seed.is_multiple_of(2) {
        Background::Inline
    } else {
        Background::Manual
    };
    let o = opts_for(mode);
    let mut fs = fresh();
    let ts = sim_tables(&fs);
    let t = ts
        .iter()
        .rfind(|t| t.level > 0)
        .cloned()
        .expect("test bug: no L1+ table");
    let p = key_page_near(&t, 0.8);
    let rot = rot_in(&fs, &t.path, in_page(p, 0, PAGE));
    let base_ctx = format!(
        "seed {seed} ({mode:?}): {rot:?}: key page {p} of {} (L{})",
        t.name, t.level
    );
    let mut model = Model::new();
    let mut hist: Vec<String> = Vec::new();

    for cycle in 0..CYCLES {
        let ctx = format!("{base_ctx}, cycle {cycle} after {hist:?}");
        let rec = Recorder::over(&fs);
        let db = rec
            .open(o.clone())
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        check_open(&db, &model, &ctx);
        let n = 3 + r.below(10);
        random_writes(&db, &mut r, &mut model, n, &ctx);

        rec.arm(true);
        let e = db.compact_all().expect_err(&format!(
            "{ctx}: compact_all over a corrupt input must fail"
        ));
        rec.arm(false);
        assert!(is_corruption(&e), "{ctx}: want Corruption, got {e:?}");
        let created = rec.created();
        assert!(
            !created.is_empty(),
            "test bug: {ctx}: the job created no output before it read the corrupt page"
        );
        assert_no_stray_tables(&fs, &ctx);
        let n = r.below(4);
        random_writes(&db, &mut r, &mut model, n, &ctx);

        let (image, what) = match (seed + cycle) % 3 {
            0 => (fs.crash(CrashKind::PowerLoss, &mut r), "PowerLoss".into()),
            1 => {
                let p = fs.crash(CrashKind::Process, &mut r);
                (
                    p.crash(CrashKind::PowerLoss, &mut r),
                    "Process, then PowerLoss".into(),
                )
            }
            _ => worst_prefix(&fs, &created, &mut r),
        };
        hist.push(format!(
            "{} outputs {:?} removed; {what}",
            created.len(),
            created.iter().map(|p| file_name(p)).collect::<Vec<_>>()
        ));
        drop(db);
        fs = image;
    }
    let ctx = format!("{base_ctx}, final, after {hist:?}");
    let db = open_with(&fs, o).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    check_open(&db, &model, &ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

#[test]
fn no_lost_files_after_a_power_cut_after_a_failed_job() {
    let mut failed = Vec::new();
    for seed in seeds(DEFAULT_SEEDS) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| run_seed(seed))) {
            eprintln!("seed {seed} FAILED: {}", bg_util::panic_text(&*p));
            failed.push(seed);
        }
    }
    assert!(
        failed.is_empty(),
        "failing seeds {failed:?} (replay one with GLUON_CRASH_SEED=n)"
    );
}
