//! Slice 059c re-review 4 (`the design notes` §17 H): a
//! rerun after a repair that failed or crashed before its commit salvages
//! exactly what a repair that ran once salvages, when the first run's WAL
//! chain stopped before the tail.
//!
//! When a segment before the tail holds a bad record, repair takes the
//! chain-stop branch (no tail, no seal) and creates the new floor segment
//! `w` with `prev = 0` before the commit. A repair that then fails, or
//! crashes, before the commit leaves `w` in `wal/`, numbered above every
//! other segment; today the rerun's `find_chain(floor)` takes `w` for the
//! tail, fails with "no predecessor", falls into the "no chain reads"
//! branch and merges nothing (the reviewer's reproduction:
//! `baselines/repair-poc-2026-12-17/review5_sweep_scratch.rs`,
//! `rv_mid_prefix`).
//!
//! The store is `repair_review2_util::wal_store` (the fixture plus 2,000
//! synced puts of `zz` keys over WAL segments of 64 KiB) with one bit
//! flipped in the middle of the middle record of the middle segment at or
//! above the manifest's WAL floor (segment 0x37 of 0x32..=0x39 today), as
//! in the reviewer's `mid()`.
//!
//! Against a reference repair of a fork of the untouched store:
//!
//! - **(a)** ([`mid_chain_stop_rerun_after_a_failed_current_tmp`]): the
//!   creation of `CURRENT.tmp` fails with EIO, so the repair returns
//!   `Err`; then a rerun.
//! - **(b)** ([`mid_chain_stop_rerun_after_a_crash_before_the_commit`]):
//!   power is cut at every event from the creation of `w` up to, not
//!   including, the rename onto `CURRENT` (the switch), then a crash
//!   (power loss and process crash, `GLUON_CRASH_SEEDS`, default 4); then
//!   a rerun.
//!
//! In both cases the rerun's `wal.records_merged`, `wal.bytes_lost`,
//! `lost()` and the set of `zz` keys a (strict) open reads after it equal
//! the reference run's.
//!
//! The old store stays openable as before (§17, §2.1): after the failure
//! in (a) ([`mid_chain_stop_old_store_opens_as_before_after_a_failed_current_tmp`]),
//! and after a cut in (b) at the creation of `w` and at the event after
//! its `sync_dir(wal)`
//! ([`mid_chain_stop_old_store_opens_as_before_after_a_crash_at_w`]), a
//! lenient open (`paranoid_checks` off) of the old store gives what a
//! lenient open of the untouched store gives.
//!
//! A pin ([`mid_chain_stop_rerun_after_a_committed_repair_reports_no_wal_loss`]):
//! a rerun after a repair that committed (uncrashed, and crashed at the
//! first event after the commit) reports `wal.bytes_lost == 0`.
//!
//! Preconditions are labelled "test bug": the bad segment is not the tail;
//! the reference run merges records, counts at least the bad record and
//! every byte after it on the chain, and reads some but not all `zz` keys;
//! the failed run returns `Err`; the cut events exist in the reference
//! run's event log.
//!
//! Decisions the ruling did not settle:
//!
//! - **A lenient open of the untouched store refuses it today**
//!   (`Corruption("WAL segment 55: record checksum mismatch at offset
//!   32770, before its successor's prev_end 65634")`): a bad record before
//!   the tail fails open even with `paranoid_checks` off. "Reads what a
//!   lenient open of the untouched store reads" is therefore checked as:
//!   both opens succeed and every fixture key and `zz` key reads the same,
//!   or both fail with the same error text. The error text names where
//!   open's chain stops, so equal text is how "the leftover `w` does not
//!   change open's chain" is checked; after the failed run today it reads
//!   "WAL segment 71 has no predecessor but the floor is 50".
//! - **The creation of `w`** is the first `create` under `wal/` before the
//!   switch in the reference run's event log (the chain-stop branch seals
//!   nothing, so no other file is created there first). "The event after
//!   its `sync_dir(wal)`" is the event after the first `sync_dir(wal)`
//!   that follows it.
//! - **The cut range of (b)** runs from the creation of `w` (the cut fails
//!   that create) to the event before the switch's rename; every event in
//!   it is cut (11 today), for both crash kinds.
//! - **The readable `zz` keys** are compared as the per-key vector of
//!   `zz_present` (which key reads, not only how many) after a strict
//!   reopen, as the reference reads them.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::sync::Arc;

use gluon_storage::Db;
use gluon_storage::fs::{CrashKind, Fs, SimFs};
use gluon_storage::repair::{RepairReport, repair};

use bg_util::{Ev, HookFs};
use repair_review1_util::{Phase, eio, is_current_tmp};
use repair_review2_util::{
    PUTS, Rec, crash_after_commit, crash_at, lenient, per_seed, reads, record_events, wal_dir,
    wal_segments, wal_store, zz_present,
};
use repair_util::{arc, dir, flip, panic_text, reopen, ropts, run_repair, seeds, state};
use verify_util::wal_records;

const NAME: &str = "a bad record in a middle segment";

// ───────────────────────────── the store ─────────────────────────────

/// The store: [`wal_store`] with the middle record of the middle segment
/// at or above the floor damaged.
struct Store {
    fs: SimFs,
    /// The damaged segment's name.
    seg: String,
    /// The bytes from the bad record to the end of its segment, plus every
    /// segment after it: what the reference run must count at least.
    later: u64,
}

fn store() -> Store {
    let fs = wal_store();
    let floor = state(&arc(&fs), dir()).log_number;
    let segs: Vec<(u64, String, Vec<u8>)> = wal_segments(&fs)
        .into_iter()
        .filter(|s| s.0 >= floor)
        .collect();
    assert!(
        segs.len() >= 3,
        "test bug: {NAME}: {} segments at or above the floor {floor}, want at least 3",
        segs.len()
    );
    let i = segs.len() / 2;
    assert!(
        i + 1 < segs.len(),
        "test bug: {NAME}: the middle segment is the tail"
    );
    let (_, seg, orig) = segs[i].clone();
    let recs = wal_records(&orig);
    assert!(
        recs.len() >= 4,
        "test bug: {NAME}: {seg} holds {} records, want at least 4",
        recs.len()
    );
    let (a, b) = recs[recs.len() / 2];
    flip(&*arc(&fs), &wal_dir().join(&seg), ((a + b) / 2) as u64);
    let later =
        (orig.len() - a) as u64 + segs[i + 1..].iter().map(|s| s.2.len() as u64).sum::<u64>();
    Store { fs, seg, later }
}

// ───────────────────────────── the reference ─────────────────────────────

/// What a repair salvaged, and what a strict open reads after it.
struct Outcome {
    report: RepairReport,
    zz: Vec<bool>,
}

fn count(zz: &[bool]) -> usize {
    zz.iter().filter(|b| **b).count()
}

/// The reference: a repair of a fork of the untouched store, then a strict
/// open. It must take the chain-stop branch, or the comparison means
/// nothing.
fn reference(s: &Store) -> Outcome {
    let fs = s.fs.fork();
    let report = run_repair(&fs, &ropts(), &format!("{NAME}: reference"));
    let zz = zz_present(
        &reopen(&fs, &format!("{NAME}: reference")),
        &format!("{NAME}: reference"),
    );
    let n = count(&zz);
    assert!(
        report.wal.records_merged > 0
            && report.lost()
            && report.wal.bytes_lost >= s.later
            && n > 0
            && n < PUTS as usize,
        "test bug: {NAME}: the reference run does not stop its chain at {} (want records merged, \
         lost(), wal.bytes_lost >= {} and some but not all of {PUTS} zz keys): merged {}, \
         bytes_lost {}, lost() {}, {n} zz keys",
        s.seg,
        s.later,
        report.wal.records_merged,
        report.wal.bytes_lost,
        report.lost()
    );
    Outcome { report, zz }
}

/// The rerun on `fs` salvages what the reference did. Panics (naming
/// `ctx`) if not.
fn check_rerun(fs: &SimFs, r0: &Outcome, ctx: &str) {
    let r1 = run_repair(fs, &ropts(), &format!("{ctx}: rerun"));
    let zz = zz_present(
        &reopen(fs, &format!("{ctx}: rerun")),
        &format!("{ctx}: rerun"),
    );
    let (a, b) = (&r1.wal, &r0.report.wal);
    assert!(
        a.records_merged == b.records_merged
            && a.bytes_lost == b.bytes_lost
            && r1.lost() == r0.report.lost()
            && zz == r0.zz,
        "{ctx}: the rerun salvages records_merged {}, wal.bytes_lost {}, lost() {}, {} zz keys \
         (differing at {} keys); the reference run {}, {}, {}, {} zz keys (§17 H: a rerun after \
         a failure before the commit salvages exactly what the reference run did; the leftover \
         floor segment must not be taken for the tail)",
        a.records_merged,
        a.bytes_lost,
        r1.lost(),
        count(&zz),
        zz.iter().zip(&r0.zz).filter(|(x, y)| x != y).count(),
        b.records_merged,
        b.bytes_lost,
        r0.report.lost(),
        count(&r0.zz),
    );
}

// ───────────────────────────── a lenient open ─────────────────────────────

/// What a lenient open of a fork of `fs` gives: every fixture key's and
/// `zz` key's read, or the error's text.
fn lenient_view(fs: &SimFs, ctx: &str) -> Result<Vec<Option<Vec<u8>>>, String> {
    let f = fs.fork();
    match Db::open(arc(&f), dir(), lenient()) {
        Ok(db) => {
            let r = reads(&db, &format!("{ctx}: lenient open"));
            let _ = db.close();
            Ok(r)
        }
        Err(e) => Err(e.to_string()),
    }
}

fn describe(v: &Result<Vec<Option<Vec<u8>>>, String>) -> String {
    match v {
        Ok(r) => format!(
            "opens, {} keys read",
            r.iter().filter(|x| x.is_some()).count()
        ),
        Err(e) => format!("refuses: {e}"),
    }
}

/// A lenient open of the old store `fs` gives what one of the untouched
/// store gives (`want`).
fn check_old_store(fs: &SimFs, want: &Result<Vec<Option<Vec<u8>>>, String>, ctx: &str) {
    let got = lenient_view(fs, ctx);
    assert!(
        got == *want,
        "{ctx}: a lenient open of the old store {}, of the untouched store {} (§17: the old \
         store stays openable as before a failure before the commit; the leftover floor segment \
         does not change open's chain)",
        describe(&got),
        describe(want)
    );
}

// ───────────────────────── (a) CURRENT.tmp fails ─────────────────────────

/// A fork of the store after a repair whose creation of `CURRENT.tmp`
/// failed with EIO.
fn failed_current_tmp(s: &Store, ctx: &str) -> SimFs {
    let fs = s.fs.fork();
    let hook = HookFs::over(&fs);
    hook.set_hook(|e| match *e {
        Ev::Create(p) if is_current_tmp(p) => Err(eio()),
        _ => Ok(()),
    });
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &ropts());
    hook.clear_hook();
    assert!(
        res.is_err(),
        "test bug: {ctx}: the repair did not return Err: {:?}",
        res.map(|r| r.lost())
    );
    fs
}

#[test]
fn mid_chain_stop_rerun_after_a_failed_current_tmp() {
    let s = store();
    let r0 = reference(&s);
    let ctx = format!("{NAME}: the creation of CURRENT.tmp failed (EIO)");
    let fs = failed_current_tmp(&s, &ctx);
    check_rerun(&fs, &r0, &ctx);
}

#[test]
fn mid_chain_stop_old_store_opens_as_before_after_a_failed_current_tmp() {
    let s = store();
    let want = lenient_view(&s.fs, &format!("{NAME}: untouched"));
    let ctx = format!("{NAME}: the creation of CURRENT.tmp failed (EIO)");
    let fs = failed_current_tmp(&s, &ctx);
    check_old_store(&fs, &want, &ctx);
}

// ─────────────────── (b) a crash before the commit ───────────────────

/// Events of the reference run (indices into its event log).
struct Cuts {
    /// The creation of the new floor segment `w`.
    w: usize,
    /// The event after the first `sync_dir(wal)` that follows it.
    after_sync: usize,
    /// The rename onto `CURRENT` (the switch): not cut.
    switch: usize,
    log: Vec<(Phase, Rec)>,
}

fn cuts(s: &Store) -> Cuts {
    let (res, log, _) = record_events(&s.fs, &ropts());
    res.unwrap_or_else(|e| panic!("test bug: {NAME}: the reference repair returned Err: {e:?}"));
    let switch = log
        .iter()
        .position(|(_, r)| matches!(r, Rec::Rename(_, b) if b == "CURRENT"))
        .unwrap_or_else(|| panic!("test bug: {NAME}: no rename onto CURRENT in the reference run"));
    let w = log[..switch]
        .iter()
        .position(|(_, r)| matches!(r, Rec::Create(p) if p.starts_with("wal/")))
        .unwrap_or_else(|| {
            panic!("test bug: {NAME}: no create under wal/ before the switch in the reference run")
        });
    let after_sync = w
        + 1
        + log[w + 1..switch]
            .iter()
            .position(|(_, r)| matches!(r, Rec::SyncDir(p) if p == "wal"))
            .unwrap_or_else(|| {
                panic!("test bug: {NAME}: no sync_dir(wal) between w's creation and the switch")
            })
        + 1;
    assert!(
        after_sync < switch,
        "test bug: {NAME}: the switch directly follows w's sync_dir(wal)"
    );
    Cuts {
        w,
        after_sync,
        switch,
        log,
    }
}

/// Runs `f` for every event in `ats`, seed and crash kind, on the image of
/// a power cut at that event; collects failures and panics at the end
/// naming each seed, kind and event.
fn each_cut(
    s: &Store,
    cuts: &Cuts,
    ats: &[usize],
    seeds: &[u64],
    what: &str,
    f: &dyn Fn(&SimFs, &str),
) {
    let mut failed = Vec::new();
    for &at in ats {
        for &seed in seeds {
            for kind in [CrashKind::PowerLoss, CrashKind::Process] {
                let ctx = format!(
                    "seed {seed}, {kind:?}, {NAME}: power cut at event {at} ({:?})",
                    cuts.log[at].1
                );
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let (img, hit) = crash_at(&s.fs, &ropts(), at, kind, seed);
                    assert!(
                        hit.as_ref() == Some(&cuts.log[at].1),
                        "test bug: {ctx}: the cut hit {hit:?}"
                    );
                    f(&img, &ctx);
                }));
                if let Err(p) = r {
                    eprintln!("{ctx} FAILED: {}", panic_text(p.as_ref()));
                    failed.push(format!("seed {seed} {kind:?} event {at}"));
                }
            }
        }
    }
    assert!(
        failed.is_empty(),
        "{what}: {} failing: {failed:?} (replay one with GLUON_CRASH_SEED=n)",
        failed.len()
    );
}

#[test]
fn mid_chain_stop_rerun_after_a_crash_before_the_commit() {
    let s = store();
    let r0 = reference(&s);
    let c = cuts(&s);
    let ats: Vec<usize> = (c.w..c.switch).collect();
    each_cut(
        &s,
        &c,
        &ats,
        &seeds(4),
        &format!("{NAME}: a rerun after a power cut between w's creation and the switch"),
        &|img, ctx| check_rerun(img, &r0, ctx),
    );
}

#[test]
fn mid_chain_stop_old_store_opens_as_before_after_a_crash_at_w() {
    let s = store();
    let want = lenient_view(&s.fs, &format!("{NAME}: untouched"));
    let c = cuts(&s);
    each_cut(
        &s,
        &c,
        &[c.w, c.after_sync],
        &seeds(4),
        &format!("{NAME}: a lenient open after a power cut at w's creation or after its sync_dir"),
        &|img, ctx| check_old_store(img, &want, ctx),
    );
}

// ───────────────────── a rerun after a committed repair ─────────────────────

fn assert_no_wal_loss(fs: &SimFs, ctx: &str) {
    let r = run_repair(fs, &ropts(), &format!("{ctx}: rerun"));
    assert!(
        r.wal.bytes_lost == 0,
        "{ctx}: a rerun after a committed repair reports wal.bytes_lost {} (after a commit the \
         new floor lies above every old segment, nothing counts twice); lost() {}; report {r:?}",
        r.wal.bytes_lost,
        r.lost()
    );
}

#[test]
fn mid_chain_stop_rerun_after_a_committed_repair_reports_no_wal_loss() {
    let s = store();
    reference(&s);
    let fs = s.fs.fork();
    run_repair(&fs, &ropts(), &format!("{NAME}: first repair"));
    assert_no_wal_loss(&fs, &format!("{NAME}: uncrashed"));
    per_seed(
        &seeds(2),
        &format!("{NAME}: a crash right after the commit"),
        &|seed, kind, ctx| {
            let img = crash_after_commit(&s.fs, &ropts(), kind, seed, ctx);
            assert_no_wal_loss(&img, ctx);
        },
    );
}
