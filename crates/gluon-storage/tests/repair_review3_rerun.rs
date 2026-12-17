//! Slice 059c re-review 2 (`the design notes` §13 M1): a
//! rerun after a repair that failed or crashed before its commit reports
//! the same WAL loss as a repair that ran once.
//!
//! Re-review M-A moves each WAL segment open would refuse into `lost/`
//! before the commit. A repair that then fails, or crashes, before the
//! commit leaves that segment in `lost/` and the old store live; a rerun
//! must still count it (`lost/` is the durable record) and must not move
//! it again.
//!
//! Every store here is `repair_review2_util::wal_store` (the fixture plus
//! 2,000 synced puts of `zz` keys over WAL segments of 64 KiB), with one
//! segment's header damaged so that M-A sets it aside:
//!
//! - **H2**: the newest segment (newer than the chain's tail);
//! - **no chain reads**: the manifest's WAL floor segment;
//! - **L-4**: `CURRENT` damaged (manifest lost) and the lowest segment,
//!   which holds records.
//!
//! For each store, against a reference repair of the untouched store:
//!
//! - **(a)** ([`h2_rerun_after_a_failed_current_tmp`] and its two
//!   siblings): the creation of `CURRENT.tmp` fails with EIO, so the
//!   repair returns `Err`; then a rerun.
//! - **(b)** ([`h2_rerun_after_a_crash_after_the_aside_move`] and its two
//!   siblings): power is cut at the event after M-A's `sync_dir(wal)`,
//!   then a crash (power loss and process crash, `GLUON_CRASH_SEEDS`,
//!   default 4); then a rerun.
//!
//! In both cases the rerun's `wal.bytes_lost` and `lost()` equal the
//! reference run's, and the set-aside segment is in `lost/` exactly once,
//! byte for byte.
//!
//! A pin ([`rerun_after_a_committed_repair_reports_no_wal_loss`]): a rerun
//! after a repair that committed (uncrashed, and crashed at the first event
//! after the commit) reports `wal.bytes_lost == 0`: after a commit the new
//! floor lies above every old segment, so nothing in `lost/` counts again.
//!
//! Decisions the ruling did not settle:
//!
//! - "The old segment is in `lost/` exactly once" is checked for the
//!   segment M-A set aside (the damaged one), by its bytes. Other segments
//!   that lost bytes (on the "no chain reads" store, those above the floor)
//!   are copied into `lost/` (§9 M3), not set aside; they are not checked
//!   here.
//! - "Lists it": `RepairReport` has no list of WAL segments, so only
//!   `bytes_lost` and `lost()` are compared.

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
use repair_util::{arc, dir, flip, lost_files, ropts, run_repair, seeds, state};
use verify_util::wal_records;

/// A store with one WAL segment's header damaged, the segment M-A sets
/// aside.
struct Store {
    name: &'static str,
    fs: SimFs,
    /// The damaged segment's name and bytes.
    seg: String,
    bytes: Vec<u8>,
}

/// Flips bit 4 of header byte 0x10 of segment `seg`, which must hold a
/// record.
fn damage(fs: &SimFs, seg: &(u64, String, Vec<u8>), store: &str) -> (String, Vec<u8>) {
    assert!(
        !wal_records(&seg.2).is_empty(),
        "test bug: {store}: segment {} holds no record",
        seg.1
    );
    let b = flip(&*arc(fs), &wal_dir().join(&seg.1), 0x10);
    (seg.1.clone(), b)
}

/// H2: the newest segment's header damaged.
fn h2() -> Store {
    let fs = wal_store();
    let segs = wal_segments(&fs);
    let (seg, bytes) = damage(&fs, segs.last().expect("test bug: no segment"), "H2");
    Store {
        name: "H2 (the newest segment's header damaged)",
        fs,
        seg,
        bytes,
    }
}

/// No chain reads: the manifest's floor segment's header damaged.
fn no_chain() -> Store {
    let fs = wal_store();
    let floor = state(&arc(&fs), dir()).log_number;
    let segs = wal_segments(&fs);
    let s = segs
        .iter()
        .find(|s| s.0 == floor)
        .unwrap_or_else(|| panic!("test bug: no floor segment {floor}"));
    let (seg, bytes) = damage(&fs, s, "no chain reads");
    Store {
        name: "no chain reads (the floor segment's header damaged)",
        fs,
        seg,
        bytes,
    }
}

/// L-4: `CURRENT` damaged (bit 4 of the manifest name's first hex digit:
/// the manifest is lost) and the lowest segment's header damaged.
fn l4() -> Store {
    let fs = wal_store();
    let segs = wal_segments(&fs);
    flip(&*arc(&fs), &dir().join("CURRENT"), 9);
    let (seg, bytes) = damage(&fs, &segs[0], "L-4");
    Store {
        name: "L-4 (manifest lost, the lowest segment's header damaged)",
        fs,
        seg,
        bytes,
    }
}

/// How many files in `lost/` hold exactly `bytes`.
fn copies_in_lost(fs: &dyn Fs, bytes: &[u8]) -> usize {
    lost_files(fs)
        .values()
        .filter(|b| b.as_slice() == bytes)
        .count()
}

/// The reference: a repair of a fork of the untouched store. Its report
/// must count the damaged segment (§11 M-A, L-4) for the comparison to
/// mean anything.
fn reference(s: &Store) -> RepairReport {
    let r = run_repair(&s.fs.fork(), &ropts(), &format!("{}: reference", s.name));
    let past_header = s.bytes.len() as u64 - 64;
    assert!(
        r.wal.bytes_lost >= past_header && r.lost(),
        "test bug: {}: the reference run does not count the damaged segment {} ({past_header} B \
         past its header): {r:?}",
        s.name,
        s.seg
    );
    r
}

/// The rerun on `fs` reports what the reference did, and the set-aside
/// segment is in `lost/` exactly once.
fn check_rerun(fs: &SimFs, s: &Store, r0: &RepairReport, ctx: &str) {
    let r1 = run_repair(fs, &ropts(), &format!("{ctx}: rerun"));
    let n = copies_in_lost(&*arc(fs), &s.bytes);
    assert!(
        r1.wal.bytes_lost == r0.wal.bytes_lost && r1.lost() == r0.lost(),
        "{ctx}: the rerun reports wal.bytes_lost {} and lost() {}, the reference run {} and {} \
         (§13 M1: a segment a repair that never committed set aside in lost/ is still lost); \
         the damaged segment {} is in lost/ {n} times; rerun report {r1:?}",
        r1.wal.bytes_lost,
        r1.lost(),
        r0.wal.bytes_lost,
        r0.lost(),
        s.seg
    );
    assert!(
        n == 1,
        "{ctx}: after the rerun the damaged segment {} is in lost/ {n} times, not exactly once \
         (§13 M1: not moved again); lost/ holds {:?}",
        s.seg,
        lost_files(&*arc(fs)).keys().collect::<Vec<_>>()
    );
}

// ───────────────────────── (a) CURRENT.tmp fails ─────────────────────────

fn rerun_after_failed_current_tmp(s: Store) {
    let r0 = reference(&s);
    let fs = s.fs.fork();
    let hook = HookFs::over(&fs);
    hook.set_hook(|e| match *e {
        Ev::Create(p) if is_current_tmp(p) => Err(eio()),
        _ => Ok(()),
    });
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &ropts());
    hook.clear_hook();
    let ctx = format!("{}: the creation of CURRENT.tmp failed (EIO)", s.name);
    assert!(
        res.is_err(),
        "test bug: {ctx}: the repair did not return Err: {:?}",
        res.map(|r| r.lost())
    );
    let a = arc(&fs);
    assert!(
        copies_in_lost(&*a, &s.bytes) == 1 && !a.exists(&wal_dir().join(&s.seg)),
        "test bug: {ctx}: M-A did not move the damaged segment {} into lost/ before the failure \
         (in lost/ {} times, in wal/ {})",
        s.seg,
        copies_in_lost(&*a, &s.bytes),
        a.exists(&wal_dir().join(&s.seg))
    );
    check_rerun(&fs, &s, &r0, &ctx);
}

#[test]
fn h2_rerun_after_a_failed_current_tmp() {
    rerun_after_failed_current_tmp(h2());
}

#[test]
fn no_chain_rerun_after_a_failed_current_tmp() {
    rerun_after_failed_current_tmp(no_chain());
}

#[test]
fn manifest_lost_rerun_after_a_failed_current_tmp() {
    rerun_after_failed_current_tmp(l4());
}

// ──────────────── (b) a crash after M-A's sync_dir(wal) ────────────────

/// The event after M-A's `sync_dir(wal)` in a reference run of `s`: the
/// first `sync_dir` of `wal/` after a rename from `wal/` into `lost/`,
/// before the switch onto `CURRENT`.
fn after_aside_move(s: &Store) -> usize {
    let (res, log, _) = record_events(&s.fs, &ropts());
    res.unwrap_or_else(|e| {
        panic!(
            "test bug: {}: the reference repair returned Err: {e:?}",
            s.name
        )
    });
    let mut moved = false;
    for (i, (ph, rec)) in log.iter().enumerate() {
        if *ph != Phase::Before {
            break;
        }
        match rec {
            Rec::Rename(a, b) if a.starts_with("wal/") && b.starts_with("lost/") => moved = true,
            Rec::SyncDir(p) if moved && p == "wal" => return i + 1,
            _ => {}
        }
    }
    panic!(
        "test bug: {}: no M-A move (a rename from wal/ into lost/, then sync_dir(wal)) before \
         the commit in the reference run",
        s.name
    )
}

fn rerun_after_crash(s: Store) {
    let r0 = reference(&s);
    let at = after_aside_move(&s);
    per_seed(
        &seeds(4),
        &format!(
            "{}: power cut at event {at}, after M-A's sync_dir(wal)",
            s.name
        ),
        &|seed, kind: CrashKind, ctx| {
            let (img, hit) = crash_at(&s.fs, &ropts(), at, kind, seed);
            let ctx = format!("{ctx} (cut at {hit:?})");
            let a = arc(&img);
            assert!(
                copies_in_lost(&*a, &s.bytes) == 1 && !a.exists(&wal_dir().join(&s.seg)),
                "test bug: {ctx}: the damaged segment {} is not durably in lost/ alone after \
                 the crash (in lost/ {} times, in wal/ {})",
                s.seg,
                copies_in_lost(&*a, &s.bytes),
                a.exists(&wal_dir().join(&s.seg))
            );
            check_rerun(&img, &s, &r0, &ctx);
        },
    );
}

#[test]
fn h2_rerun_after_a_crash_after_the_aside_move() {
    rerun_after_crash(h2());
}

#[test]
fn no_chain_rerun_after_a_crash_after_the_aside_move() {
    rerun_after_crash(no_chain());
}

#[test]
fn manifest_lost_rerun_after_a_crash_after_the_aside_move() {
    rerun_after_crash(l4());
}

// ───────────────────── a rerun after a committed repair ─────────────────────

fn assert_no_wal_loss(fs: &SimFs, ctx: &str) {
    let r = run_repair(fs, &ropts(), &format!("{ctx}: rerun"));
    assert!(
        r.wal.bytes_lost == 0,
        "{ctx}: a rerun after a committed repair reports wal.bytes_lost {} (§13 M1: after a \
         commit the new floor lies above every old segment, nothing counts twice); lost() {}; \
         report {r:?}",
        r.wal.bytes_lost,
        r.lost()
    );
}

#[test]
fn rerun_after_a_committed_repair_reports_no_wal_loss() {
    for s in [h2(), no_chain(), l4()] {
        let fs = s.fs.fork();
        run_repair(&fs, &ropts(), &format!("{}: first repair", s.name));
        assert_no_wal_loss(&fs, &format!("{}: uncrashed", s.name));
        per_seed(
            &seeds(2),
            &format!("{}: a crash right after the commit", s.name),
            &|seed, kind, ctx| {
                let img = crash_after_commit(&s.fs, &ropts(), kind, seed, ctx);
                assert_no_wal_loss(&img, ctx);
            },
        );
    }
}
