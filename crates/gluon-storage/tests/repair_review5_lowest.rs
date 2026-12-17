//! Slice 059c re-review 4 (`the design notes` §17 H),
//! the manifest-lost path: an implementer-added companion to
//! `repair_review5_chain_stop.rs`.
//!
//! The store is the same (`wal_store` with one bit flipped in the middle
//! record of the middle segment at or above the floor), repaired with
//! `rebuild_manifest`, so the WAL is read from the lowest segment that
//! starts a chain. Before the fix, a first run that failed at the creation
//! of `CURRENT.tmp` left its floor segment `w` with `prev = 0` above every
//! other one: the rerun's `find_chain` from each lower segment took `w` for
//! the tail and failed ("no predecessor"), until the one from `w` itself
//! found a chain of `w` alone, so the rerun reported no WAL loss at all.
//!
//! On this path the failed run's output tables stay in the directory, and
//! the rerun takes them as inputs (every `*.gtb`): they hold the WAL's
//! records, so the rerun merges none from the WAL (its tables' seqs cover
//! them). So `records_merged` is not compared; `wal.bytes_lost`, `lost()`
//! and the `zz` keys a strict open reads are.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::sync::Arc;

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::repair::{RepairOptions, repair};

use bg_util::{Ev, HookFs};
use repair_review1_util::{eio, is_current_tmp};
use repair_review2_util::{wal_dir, wal_segments, wal_store, zz_present};
use repair_util::{arc, dir, flip, reopen, ropts, run_repair, state};
use verify_util::wal_records;

const NAME: &str = "manifest-lost path, a bad record in a middle segment";

fn rebuild() -> RepairOptions {
    let mut r = ropts();
    r.rebuild_manifest = true;
    r
}

/// `wal_store` with the middle record of the middle segment at or above
/// the floor damaged (as `repair_review5_chain_stop`'s store).
fn store() -> SimFs {
    let fs = wal_store();
    let floor = state(&arc(&fs), dir()).log_number;
    let segs: Vec<(u64, String, Vec<u8>)> = wal_segments(&fs)
        .into_iter()
        .filter(|s| s.0 >= floor)
        .collect();
    let i = segs.len() / 2;
    assert!(
        segs.len() >= 3 && i + 1 < segs.len(),
        "test bug: {NAME}: {} segments at or above the floor",
        segs.len()
    );
    let (_, seg, orig) = segs[i].clone();
    let recs = wal_records(&orig);
    assert!(
        recs.len() >= 4,
        "test bug: {NAME}: {seg} holds too few records"
    );
    let (a, b) = recs[recs.len() / 2];
    flip(&*arc(&fs), &wal_dir().join(&seg), ((a + b) / 2) as u64);
    fs
}

#[test]
fn lowest_chain_stop_rerun_after_a_failed_current_tmp() {
    let s = store();

    let fs0 = s.fork();
    let r0 = run_repair(&fs0, &rebuild(), &format!("{NAME}: reference"));
    let zz0 = zz_present(&reopen(&fs0, NAME), NAME);
    assert!(
        r0.wal.records_merged > 0 && r0.wal.bytes_lost > 0 && r0.lost(),
        "test bug: {NAME}: the reference run does not stop its chain: {:?}",
        r0.wal
    );

    let fs = s.fork();
    let hook = HookFs::over(&fs);
    hook.set_hook(|e| match *e {
        Ev::Create(p) if is_current_tmp(p) => Err(eio()),
        _ => Ok(()),
    });
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &rebuild());
    hook.clear_hook();
    assert!(res.is_err(), "test bug: {NAME}: the failed run returned Ok");

    let r1 = run_repair(&fs, &rebuild(), &format!("{NAME}: rerun"));
    let zz1 = zz_present(&reopen(&fs, NAME), NAME);
    assert!(
        r1.wal.bytes_lost == r0.wal.bytes_lost && r1.lost() == r0.lost() && zz1 == zz0,
        "{NAME}: the rerun after a failed CURRENT.tmp reports wal.bytes_lost {}, lost() {}, {} zz \
         keys; the reference {}, {}, {} (§17 H: the leftover floor segment must not be taken for \
         the tail)",
        r1.wal.bytes_lost,
        r1.lost(),
        zz1.iter().filter(|b| **b).count(),
        r0.wal.bytes_lost,
        r0.lost(),
        zz0.iter().filter(|b| **b).count(),
    );
}
