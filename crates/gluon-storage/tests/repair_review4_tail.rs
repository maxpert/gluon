//! Slice 059c re-review 3 (`the design notes` §15 M): a
//! rerun after a repair that failed or crashed before its commit reports
//! the same WAL loss as a repair that ran once, when the WAL's tail
//! segment held a bad record.
//!
//! Before the commit, repair copies the damaged tail whole into `lost/`
//! (§9 M3) and then trims `wal/<tail>` to the records before the bad one
//! (`seal_recovered`: a `.seal` file renamed over the tail, then
//! `sync_dir(wal)`). A repair that then fails, or crashes, before the
//! commit leaves a clean, sealed, shorter tail in `wal/` and the full copy
//! in `lost/`. The rerun must count the difference (§15: when a `lost/`
//! copy of segment n is longer than `wal/n`, the rerun counts the
//! difference).
//!
//! The store is `repair_review2_util::wal_store` (the fixture plus 2,000
//! synced puts of `zz` keys over WAL segments of 64 KiB) with one bit
//! flipped in the middle of the tail segment's middle record, as in the
//! reviewer's reproduction (`baselines/repair-poc-2026-12-17/
//! review4_tail_rerun_scratch.rs`) and `repair_wal::bad_record_keeps_the_prefix`.
//!
//! Against a reference repair of the untouched store:
//!
//! - **(a)** ([`tail_bad_record_rerun_after_a_failed_current_tmp`]): the
//!   creation of `CURRENT.tmp` fails with EIO, so the repair returns
//!   `Err`; then a rerun.
//! - **(b)** ([`tail_bad_record_rerun_after_a_crash_after_the_seal`]):
//!   power is cut at the event after the seal's `sync_dir(wal)`, then a
//!   crash (power loss and process crash, `GLUON_CRASH_SEEDS`, default 4);
//!   then a rerun.
//!
//! In both cases the rerun's `wal.bytes_lost` and `lost()` equal the
//! reference run's. Preconditions (labelled "test bug"): the reference run
//! counts the loss, and before the rerun `wal/<tail>` is shorter than its
//! copy in `lost/`.
//!
//! A pin ([`tail_bad_record_rerun_after_a_committed_repair_reports_no_wal_loss`]):
//! a rerun after a repair that committed (uncrashed, and crashed at the
//! first event after the commit) reports `wal.bytes_lost == 0`.
//!
//! Decisions the ruling did not settle:
//!
//! - "Its copy in `lost/`" is found by content: the `lost/` file whose
//!   bytes equal the damaged tail's bytes before any repair (the M3 copy is
//!   whole).
//! - Whether the rerun copies the tail into `lost/` again is not checked:
//!   §15 does not say.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::sync::Arc;

use gluon_storage::fs::{CrashKind, Fs, SimFs};
use gluon_storage::repair::{RepairReport, repair};

use bg_util::{Ev, HookFs};
use repair_review1_util::{Phase, eio, is_current_tmp};
use repair_review2_util::{
    Rec, crash_after_commit, crash_at, per_seed, record_events, wal_dir, wal_segments, wal_store,
};
use repair_util::{arc, dir, flip, lost_files, ropts, run_repair, seeds};
use verify_util::wal_records;

const NAME: &str = "tail with a bad record";

/// The store: [`wal_store`] with the tail segment's middle record damaged.
struct Store {
    fs: SimFs,
    /// The tail segment's name.
    seg: String,
    /// The tail's bytes after the damage, before any repair.
    bytes: Vec<u8>,
    /// The bytes of the bad record and every record after it in the tail.
    later: u64,
}

fn store() -> Store {
    let fs = wal_store();
    let segs = wal_segments(&fs);
    let (_, seg, orig) = segs.last().cloned().expect("test bug: no WAL segment");
    let recs = wal_records(&orig);
    assert!(
        recs.len() >= 4,
        "test bug: {NAME}: the tail {seg} holds {} records, want at least 4",
        recs.len()
    );
    let bad = recs.len() / 2;
    let (a, b) = recs[bad];
    let bytes = flip(&*arc(&fs), &wal_dir().join(&seg), ((a + b) / 2) as u64);
    let later = recs[bad..].iter().map(|(a, b)| (b - a) as u64).sum();
    Store {
        fs,
        seg,
        bytes,
        later,
    }
}

/// The reference: a repair of a fork of the untouched store. It must count
/// the bad record and those after it, or the comparison means nothing.
fn reference(s: &Store) -> RepairReport {
    let r = run_repair(&s.fs.fork(), &ropts(), &format!("{NAME}: reference"));
    assert!(
        r.wal.bytes_lost >= s.later && r.lost(),
        "test bug: {NAME}: the reference run does not count the bad record and those after it \
         in {} ({} B): {r:?}",
        s.seg,
        s.later
    );
    r
}

/// Before the rerun, `wal/<tail>` is shorter than its whole copy in `lost/`
/// (the pre-commit trim and the M3 copy both survived).
fn check_trimmed(fs: &SimFs, s: &Store, ctx: &str) {
    let a = arc(fs);
    let copies = lost_files(&*a)
        .values()
        .filter(|b| b.as_slice() == s.bytes.as_slice())
        .count();
    let in_wal = a.read_all(&wal_dir().join(&s.seg)).ok().map(|b| b.len());
    assert!(
        copies >= 1 && in_wal.is_some_and(|n| n < s.bytes.len()),
        "test bug: {ctx}: before the rerun, wal/{} ({in_wal:?} B) is not shorter than its copy \
         in lost/ ({} B, {copies} whole copies); lost/ holds {:?}",
        s.seg,
        s.bytes.len(),
        lost_files(&*a).keys().collect::<Vec<_>>()
    );
}

/// The rerun on `fs` reports what the reference did.
fn check_rerun(fs: &SimFs, s: &Store, r0: &RepairReport, ctx: &str) {
    let r1 = run_repair(fs, &ropts(), &format!("{ctx}: rerun"));
    assert!(
        r1.wal.bytes_lost == r0.wal.bytes_lost && r1.lost() == r0.lost(),
        "{ctx}: the rerun reports wal.bytes_lost {} and lost() {}, the reference run {} and {} \
         (§15 M: the lost/ copy of {} is longer than the trimmed wal/ segment; the rerun counts \
         the difference); rerun report {r1:?}",
        r1.wal.bytes_lost,
        r1.lost(),
        r0.wal.bytes_lost,
        r0.lost(),
        s.seg
    );
}

// ───────────────────────── (a) CURRENT.tmp fails ─────────────────────────

#[test]
fn tail_bad_record_rerun_after_a_failed_current_tmp() {
    let s = store();
    let r0 = reference(&s);
    let fs = s.fs.fork();
    let hook = HookFs::over(&fs);
    hook.set_hook(|e| match *e {
        Ev::Create(p) if is_current_tmp(p) => Err(eio()),
        _ => Ok(()),
    });
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &ropts());
    hook.clear_hook();
    let ctx = format!("{NAME}: the creation of CURRENT.tmp failed (EIO)");
    assert!(
        res.is_err(),
        "test bug: {ctx}: the repair did not return Err: {:?}",
        res.map(|r| r.lost())
    );
    check_trimmed(&fs, &s, &ctx);
    check_rerun(&fs, &s, &r0, &ctx);
}

// ──────────────── (b) a crash after the seal's sync_dir(wal) ────────────────

/// The event after the seal's `sync_dir(wal)` in a reference run: the
/// first `sync_dir` of `wal/` after the rename of a `.seal` file over
/// `wal/<tail>`, before the switch onto `CURRENT`.
fn after_seal(s: &Store) -> usize {
    let (res, log, _) = record_events(&s.fs, &ropts());
    res.unwrap_or_else(|e| panic!("test bug: {NAME}: the reference repair returned Err: {e:?}"));
    let target = format!("wal/{}", s.seg);
    let mut sealed = false;
    for (i, (ph, rec)) in log.iter().enumerate() {
        if *ph != Phase::Before {
            break;
        }
        match rec {
            Rec::Rename(a, b) if a.ends_with(".seal") && *b == target => sealed = true,
            Rec::SyncDir(p) if sealed && p == "wal" => return i + 1,
            _ => {}
        }
    }
    panic!(
        "test bug: {NAME}: no seal (a rename of a .seal file over {target}, then \
         sync_dir(wal)) before the commit in the reference run"
    )
}

#[test]
fn tail_bad_record_rerun_after_a_crash_after_the_seal() {
    let s = store();
    let r0 = reference(&s);
    let at = after_seal(&s);
    per_seed(
        &seeds(4),
        &format!("{NAME}: power cut at event {at}, after the seal's sync_dir(wal)"),
        &|seed, kind: CrashKind, ctx| {
            let (img, hit) = crash_at(&s.fs, &ropts(), at, kind, seed);
            let ctx = format!("{ctx} (cut at {hit:?})");
            check_trimmed(&img, &s, &ctx);
            check_rerun(&img, &s, &r0, &ctx);
        },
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
fn tail_bad_record_rerun_after_a_committed_repair_reports_no_wal_loss() {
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
