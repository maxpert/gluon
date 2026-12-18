//! Slice 059c re-review 6 (`the design notes` §21
//! finding 1, finding 2), added by the implementer: after the commit,
//! `retire_old_wal` makes each old segment's removal durable (a sync of
//! `wal/`) before it issues the next one. A removal whose sync fails, or
//! cannot run because a sync of `lost/` failed before it (re-review L-2), is
//! reported not durably moved, and the pass stops there.
//!
//! The store is `repair_review7_reorder`'s **Middle** store: the WAL store
//! (`repair_review2_util::wal_store`) with one bit flipped in the middle
//! record of the middle segment at or above the floor, so that the repair
//! copies `j..=T` into `lost/` before its commit and removes them from
//! `wal/` after it (`T` first), then moves the segments below `j`.
//!
//! 1. [`a_failed_sync_after_a_removal_reports_it_and_stops_the_pass`]. For
//!    each post-commit removal of a `wal/` file in a recorded run, a repair
//!    whose sync of `wal/` right after that removal fails with EIO.
//! 2. [`a_sync_that_cannot_run_after_a_removal_reports_it_and_stops_the_pass`].
//!    A repair whose post-commit sync of `lost/` fails before the first
//!    removal from `wal/` (re-review L-2: no source directory is synced
//!    after that).
//!
//! The check, for the removal `r` of `wal/<x>` whose sync failed or did
//! not run:
//! - the repair returns `Ok` (review 1, H1) and reports a loss;
//! - `wal/<x>` is gone from `wal/` but listed in `not_moved` (`NotDurably`:
//!   the report lists a file not durably moved; one not touched at all
//!   would still be in `wal/`);
//! - the pass stopped: no removal or rename away of a `wal/` file, and no
//!   sync of `wal/`, is issued after `r`'s failed (or skipped) sync; every
//!   other old segment the recorded run took out after `r` is still in
//!   `wal/` and listed in `not_moved`;
//! - every removal the recorded run issued before `r` (after the commit)
//!   is not listed in `not_moved` (it was synced: `Durably`).
//!
//! Decisions (the rulings did not settle them): a failed sync is EIO, once;
//! the "cannot run" case is reached through a failed sync of `lost/`, the
//! only way `LostDir::sync_failed` is set.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::repair::{RepairReport, repair};

use bg_util::{Ev, HookFs};
use repair_review1_util::{Commit, Phase, eio, in_lost};
use repair_review2_util::{wal_dir, wal_segments, wal_store};
use repair_util::{arc, dir, flip, ropts, state};
use verify_util::wal_records;

/// The Middle store of `repair_review7_reorder`.
fn middle_store() -> SimFs {
    let fs = wal_store();
    let floor = state(&arc(&fs), dir()).log_number;
    let segs: Vec<(u64, String, Vec<u8>)> = wal_segments(&fs)
        .into_iter()
        .filter(|s| s.0 >= floor)
        .collect();
    let i = segs.len() / 2;
    assert!(
        segs.len() >= 3 && i + 2 < segs.len(),
        "test bug: segments at or above the floor {floor}: {:?}",
        segs.iter().map(|s| s.0).collect::<Vec<_>>()
    );
    let (_, seg, orig) = &segs[i];
    let recs = wal_records(orig);
    assert!(
        recs.len() >= 4,
        "test bug: {seg} holds {} records",
        recs.len()
    );
    let (a, b) = recs[recs.len() / 2];
    flip(&*arc(&fs), &wal_dir().join(seg), ((a + b) / 2) as u64);
    fs
}

/// One event of a run after the commit, as this test keeps it.
#[derive(Debug, Clone, PartialEq, Eq)]
enum E {
    /// A removal of `wal/<name>`.
    WalRemove(String),
    /// A rename of `wal/<name>` away.
    WalRename(String),
    /// A sync of `wal/`.
    WalSync,
    /// A sync of `lost/`.
    LostSync,
    Other,
}

fn wal_name(p: &std::path::Path) -> Option<String> {
    (p.parent() == Some(wal_dir().as_path()))
        .then(|| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .flatten()
}

fn of(e: &Ev<'_>) -> E {
    match *e {
        Ev::Remove(p) => wal_name(p).map_or(E::Other, E::WalRemove),
        Ev::Rename(p, _) => wal_name(p).map_or(E::Other, E::WalRename),
        Ev::SyncDir(p) if p == wal_dir() => E::WalSync,
        Ev::SyncDir(p) if in_lost(p) => E::LostSync,
        _ => E::Other,
    }
}

/// What to fail after the commit.
#[derive(Debug, Clone, Copy)]
enum Fail {
    /// The first sync of `wal/` after the `k`-th post-commit removal of a
    /// `wal/` file (0-based).
    WalSyncAfterRemoval(usize),
    /// The first sync of `lost/` after the commit.
    FirstLostSync,
}

/// A repair of a fork of `base` that fails `fail` (once, with EIO), with
/// every post-commit event recorded, and the index in that record of the
/// failed event (if one was failed).
fn run(base: &SimFs, fail: Option<Fail>) -> (RepairReport, Vec<E>, Option<usize>, SimFs) {
    let fs = base.fork();
    let hook = HookFs::over(&fs);
    let commit = Commit::new();
    let log: Arc<Mutex<Vec<E>>> = Arc::new(Mutex::new(Vec::new()));
    let removals = Arc::new(AtomicUsize::new(0));
    let failed_at: Arc<Mutex<Option<usize>>> = Arc::new(Mutex::new(None));
    let armed = Arc::new(AtomicBool::new(false));
    {
        let (c, log, removals, failed_at, armed) = (
            commit.clone(),
            Arc::clone(&log),
            Arc::clone(&removals),
            Arc::clone(&failed_at),
            Arc::clone(&armed),
        );
        hook.set_hook(move |e| {
            if c.see(e) != Phase::Committed {
                return Ok(());
            }
            let ev = of(e);
            let mut log = log.lock().unwrap_or_else(|p| p.into_inner());
            let idx = log.len();
            log.push(ev.clone());
            let mut done = failed_at.lock().unwrap_or_else(|p| p.into_inner());
            if done.is_some() {
                return Ok(());
            }
            let fire = match (fail, &ev) {
                (Some(Fail::WalSyncAfterRemoval(k)), E::WalRemove(_)) => {
                    if removals.fetch_add(1, Ordering::Relaxed) == k {
                        armed.store(true, Ordering::Relaxed);
                    }
                    false
                }
                (Some(Fail::WalSyncAfterRemoval(_)), E::WalSync) => armed.load(Ordering::Relaxed),
                (Some(Fail::FirstLostSync), E::LostSync) => true,
                _ => false,
            };
            if fire {
                *done = Some(idx);
                return Err(eio());
            }
            Ok(())
        });
    }
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &ropts());
    hook.clear_hook();
    let rep = res.unwrap_or_else(|e| {
        panic!("{fail:?}: the repair returned Err after its commit (review 1 H1): {e:?}")
    });
    let log = std::mem::take(&mut *log.lock().unwrap_or_else(|p| p.into_inner()));
    let at = *failed_at.lock().unwrap_or_else(|p| p.into_inner());
    (rep, log, at, fs)
}

/// The `wal/` files the recorded post-commit events take out, in order.
fn taken_out(log: &[E]) -> Vec<String> {
    log.iter()
        .filter_map(|e| match e {
            E::WalRemove(n) | E::WalRename(n) => Some(n.clone()),
            _ => None,
        })
        .collect()
}

fn in_wal(fs: &SimFs, name: &str) -> bool {
    fs.list(&wal_dir())
        .unwrap_or_default()
        .iter()
        .any(|n| n == name)
}

/// The check of the module docs: the removal of `wal/<x>` was not made
/// durable (its sync failed at event `failed_at` of the faulted run's
/// `log`, or did not run: then `failed_at` is the removal), and the pass
/// stopped.
fn check_stopped(
    ctx: &str,
    reference: &[E],
    rep: &RepairReport,
    log: &[E],
    x: &str,
    failed_at: usize,
    fs: &SimFs,
) {
    let wal_not_moved = |n: &str| rep.not_moved.iter().any(|m| *m == format!("wal/{n}"));
    assert!(rep.lost(), "{ctx}: the repair reports no loss");
    assert!(
        !in_wal(fs, x),
        "{ctx}: wal/{x} is still in wal/ after its removal returned Ok"
    );
    assert!(
        wal_not_moved(x),
        "{ctx}: wal/{x} was removed but its sync failed or did not run, so it must be reported \
         not durably moved (NotDurably, in not_moved); not_moved {:?}",
        rep.not_moved
    );
    let after: Vec<&E> = log[failed_at + 1..]
        .iter()
        .filter(|e| matches!(e, E::WalRemove(_) | E::WalRename(_) | E::WalSync))
        .collect();
    assert!(
        after.is_empty(),
        "{ctx}: the pass did not stop at wal/{x}: after its failed or skipped sync it issued \
         {after:?}"
    );
    let all = taken_out(reference);
    let pos = all
        .iter()
        .position(|n| n == x)
        .unwrap_or_else(|| panic!("test bug: {ctx}: wal/{x} not in the recorded run {all:?}"));
    for n in &all[pos + 1..] {
        assert!(
            in_wal(fs, n) && wal_not_moved(n),
            "{ctx}: wal/{n}, after wal/{x} in the pass, must stay in wal/ ({}) and be listed in \
             not_moved ({:?})",
            in_wal(fs, n),
            rep.not_moved
        );
    }
    for n in &all[..pos] {
        assert!(
            !wal_not_moved(n),
            "{ctx}: wal/{n}, before wal/{x} in the pass and synced, is listed in not_moved {:?}",
            rep.not_moved
        );
    }
}

#[test]
fn a_failed_sync_after_a_removal_reports_it_and_stops_the_pass() {
    let base = middle_store();
    let (_, reference, _, _) = run(&base, None);
    let removals: Vec<String> = reference
        .iter()
        .filter_map(|e| match e {
            E::WalRemove(n) => Some(n.clone()),
            _ => None,
        })
        .collect();
    assert!(
        removals.len() >= 2,
        "test bug: the Middle store's repair removed {removals:?} from wal/ after its commit, \
         want at least 2 (j..=T)"
    );
    for (k, x) in removals.iter().enumerate() {
        let ctx = format!("EIO on the sync of wal/ after removal {k} (wal/{x})");
        let (rep, log, at, fs) = run(&base, Some(Fail::WalSyncAfterRemoval(k)));
        let failed_at =
            at.unwrap_or_else(|| panic!("{ctx}: no sync of wal/ followed the removal of wal/{x}"));
        let r_at = log
            .iter()
            .position(|e| *e == E::WalRemove(x.clone()))
            .unwrap_or_else(|| panic!("{ctx}: wal/{x} was never removed"));
        assert!(
            log[r_at + 1..failed_at]
                .iter()
                .all(|e| !matches!(e, E::WalRemove(_) | E::WalRename(_))),
            "{ctx}: another wal/ file was taken out between the removal of wal/{x} and its \
             sync: {:?}",
            &log[r_at..=failed_at]
        );
        check_stopped(&ctx, &reference, &rep, &log, x, failed_at, &fs);
    }
}

#[test]
fn a_sync_that_cannot_run_after_a_removal_reports_it_and_stops_the_pass() {
    let base = middle_store();
    let (_, reference, _, _) = run(&base, None);
    let first_lost = reference.iter().position(|e| *e == E::LostSync);
    let first_removal = reference.iter().position(|e| matches!(e, E::WalRemove(_)));
    let (Some(l), Some(r)) = (first_lost, first_removal) else {
        panic!(
            "test bug: the Middle store's repair has no post-commit sync of lost/ ({first_lost:?}) \
             or removal from wal/ ({first_removal:?}): {reference:?}"
        );
    };
    assert!(
        l < r,
        "test bug: the first post-commit sync of lost/ (event {l}) comes after the first \
         removal from wal/ (event {r}): {reference:?}"
    );
    let ctx = "EIO on the first post-commit sync of lost/, then the first removal from wal/";
    let (rep, log, at, fs) = run(&base, Some(Fail::FirstLostSync));
    assert!(at.is_some(), "{ctx}: no sync of lost/ was failed");
    let (r_at, x) = log
        .iter()
        .enumerate()
        .find_map(|(i, e)| match e {
            E::WalRemove(n) => Some((i, n.clone())),
            _ => None,
        })
        .unwrap_or_else(|| panic!("{ctx}: no removal from wal/ was issued: {log:?}"));
    // The removal's own sync cannot run: the pass must stop right after it.
    check_stopped(ctx, &reference, &rep, &log, &x, r_at, &fs);
}
