//! Slice 059c re-review (`the design notes` §11 L-2):
//! "never under neither name" holds through the end of the install.
//!
//! A file renamed from a source directory (the store directory or `wal/`)
//! into `lost/` is under neither name after a power loss if the source's
//! sync made its removal durable while `lost/`'s did not make its new name
//! durable. So once a `sync_dir` of `lost/` has failed, no later step may
//! sync a source directory whose entries were renamed into `lost/`.
//!
//! [`no_source_sync_after_a_failed_lost_sync`]: for the fixture, for
//! review 1's H2 store (a damaged WAL segment newer than the tail) and
//! (§13 L-a) for a store with a damaged record in the middle of the WAL
//! chain, whose copied segments are removed from `wal/` after the commit
//! (`remove_copied` over `wal_removes`), a
//! reference repair counts its `sync_dir` calls on `lost/`; then, for each
//! `k`, a repair through a `HookFs` that fails the `k`-th one (once) and
//! records every later `sync_dir`. None of those may be of a *tainted*
//! source: a directory from which a file was renamed into `lost/` either
//! after the last `lost/` sync that succeeded before the failure (its new
//! name was not made durable) or at any point after the failure (`lost/`
//! is not trusted again once a sync of it failed). A source whose renames
//! all landed under a `lost/` sync that succeeded before the failure is
//! not tainted. When the failure comes after the commit, repair still
//! returns `Ok` (§9 H1) and reports the files not durably moved in
//! `not_moved`, with `lost()` true.
//!
//! Decision (the ruling did not settle it): "whose entries were renamed
//! into `lost/`" is read as the tainted sources above, not as every
//! directory that ever had a file renamed into `lost/`. A repair that stops
//! syncing every source once a `lost/` sync failed passes either reading.
//!
//! `SimFs` logs a cross-directory rename against its destination only, so
//! a power loss cannot show the lost name here: the test checks the order
//! of the syncs itself.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::repair::repair;

use bg_util::{Ev, HookFs};
use repair_review1_util::{Commit, Phase, eio, in_lost};
use repair_review2_util::{Rec, record_events, wal_segments, wal_store};
use repair_util::{arc, dir, flip, ropts};

/// What one faulted run saw.
#[derive(Debug, Default)]
struct Seen {
    /// lost/ syncs so far.
    lost_syncs: usize,
    /// The phase the failed lost/ sync ran in, once it failed.
    failed_in: Option<Phase>,
    /// Sources of renames into lost/ since the last lost/ sync that
    /// succeeded (before the failure), then, from the failure on, every
    /// source of a rename into lost/: the tainted sources.
    tainted: BTreeSet<PathBuf>,
    /// Every sync_dir after the failure: (path, tainted by then).
    later: Vec<(PathBuf, bool)>,
}

fn h2_store() -> SimFs {
    let fs = wal_store();
    let segs = wal_segments(&fs);
    let newest = segs.last().expect("test bug: no segment");
    flip(&*arc(&fs), &dir().join("wal").join(&newest.1), 0x10);
    fs
}

/// §13 L-a: a store whose `wal_removes` is non-empty. A record in the
/// middle of a chain segment that is neither the floor nor the tail is
/// damaged, so the chain stops short there: the segments before it lost
/// nothing and are renamed into `lost/` after the commit, and it and every
/// later one lost bytes, are copied into `lost/` before the commit and
/// removed from `wal/` after it (`remove_copied`). Checked through the
/// reference run's events: after the commit, a rename from `wal/` into
/// `lost/` and a removal from `wal/`.
fn mid_chain_store() -> SimFs {
    let fs = wal_store();
    let floor = repair_util::state(&arc(&fs), dir()).log_number;
    let chain: Vec<_> = wal_segments(&fs)
        .into_iter()
        .filter(|s| s.0 >= floor)
        .collect();
    assert!(
        chain.len() >= 3,
        "test bug: the WAL store's chain from floor {floor} has {} segments",
        chain.len()
    );
    let mid = &chain[1];
    flip(
        &*arc(&fs),
        &dir().join("wal").join(&mid.1),
        mid.2.len() as u64 / 2,
    );
    let (res, log, _) = record_events(&fs, &ropts());
    res.unwrap_or_else(|e| panic!("test bug: mid-chain store: the repair returned Err: {e:?}"));
    let renamed = log.iter().any(|(ph, r)| {
        *ph == Phase::Committed
            && matches!(r, Rec::Rename(a, b) if a.starts_with("wal/") && b.starts_with("lost/"))
    });
    let removed = log.iter().any(|(ph, r)| {
        *ph == Phase::Committed && matches!(r, Rec::Remove(p) if p.starts_with("wal/"))
    });
    assert!(
        renamed && removed,
        "test bug: mid-chain store (segment {} damaged at its middle): after the commit, a \
         rename from wal/ into lost/ {renamed}, a removal from wal/ {removed}; events {:?}",
        mid.1,
        log.iter()
            .filter(|(ph, _)| *ph == Phase::Committed)
            .collect::<Vec<_>>()
    );
    fs
}

fn check_store(name: &str, base: &SimFs) -> Vec<String> {
    let lost = dir().join("lost");
    let (res, log, _) = record_events(base, &ropts());
    res.unwrap_or_else(|e| panic!("{name}: the reference repair returned Err: {e:?}"));
    let total = log
        .iter()
        .filter(|(_, r)| matches!(r, Rec::SyncDir(p) if p == "lost"))
        .count();
    let after_commit = log
        .iter()
        .filter(|(ph, r)| *ph == Phase::Committed && matches!(r, Rec::SyncDir(p) if p == "lost"))
        .count();
    assert!(
        after_commit >= 1,
        "test bug: {name}: no sync_dir of lost/ after the commit in the reference run ({total} \
         in all)"
    );

    let mut failures = Vec::new();
    for k in 0..total {
        let ctx = format!("{name}: sync_dir of lost/ number {k} (of {total}) fails");
        let fs = base.fork();
        let hook = HookFs::over(&fs);
        let commit = Commit::new();
        let seen = Arc::new(Mutex::new(Seen::default()));
        {
            let (c, seen, lost) = (commit.clone(), Arc::clone(&seen), lost.clone());
            hook.set_hook(move |e| {
                let ph = c.see(e);
                let mut s = seen.lock().unwrap_or_else(|p| p.into_inner());
                match *e {
                    Ev::Rename(from, to) if in_lost(to) && !in_lost(from) => {
                        if let Some(p) = from.parent() {
                            s.tainted.insert(p.to_path_buf());
                        }
                    }
                    Ev::SyncDir(p) if p == lost => {
                        let n = s.lost_syncs;
                        s.lost_syncs += 1;
                        if n == k {
                            s.failed_in = Some(ph);
                            return Err(eio());
                        }
                        if s.failed_in.is_some() {
                            s.later.push((p.to_path_buf(), false));
                        } else {
                            // Every rename into lost/ so far is durable.
                            s.tainted.clear();
                        }
                    }
                    Ev::SyncDir(p) if s.failed_in.is_some() => {
                        let src = s.tainted.contains(p);
                        s.later.push((p.to_path_buf(), src));
                    }
                    _ => {}
                }
                Ok(())
            });
        }
        let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &ropts());
        hook.clear_hook();
        let s = std::mem::take(&mut *seen.lock().unwrap_or_else(|p| p.into_inner()));
        let Some(ph) = s.failed_in else {
            // The faulted run issued fewer lost/ syncs (an earlier
            // difference); nothing failed.
            failures.push(format!(
                "{ctx}: the faulted run issued only {} lost/ syncs (repair: {:?})",
                s.lost_syncs,
                res.map(|r| r.lost())
            ));
            continue;
        };
        let bad: Vec<String> = s
            .later
            .iter()
            .filter(|(_, src)| *src)
            .map(|(p, _)| p.display().to_string())
            .collect();
        if !bad.is_empty() {
            failures.push(format!(
                "{ctx} (in phase {ph:?}): later sync_dir of tainted source directories {bad:?} \
                 (§11 L-2: none may follow a failed lost/ sync); every later sync_dir (path, \
                 tainted) {:?}; tainted at the end {:?}",
                s.later, s.tainted
            ));
        }
        if ph == Phase::Committed {
            match res {
                Ok(r) => {
                    if r.not_moved.is_empty() || !r.lost() {
                        failures.push(format!(
                            "{ctx} (after the commit): not_moved {:?}, lost() {} (§9 H1: a \
                             file not durably moved is listed)",
                            r.not_moved,
                            r.lost()
                        ));
                    }
                }
                Err(e) => failures.push(format!(
                    "{ctx} (after the commit): repair returned Err {e:?} (§9 H1)"
                )),
            }
        }
    }
    failures
}

#[test]
fn no_source_sync_after_a_failed_lost_sync() {
    let mut failures = check_store("the fixture", &repair_util::fresh());
    failures.extend(check_store(
        "the H2 store (the newest WAL segment's header damaged)",
        &h2_store(),
    ));
    failures.extend(check_store(
        "the mid-chain store (a record in the middle of the chain damaged; §13 L-a)",
        &mid_chain_store(),
    ));
    for f in &failures {
        eprintln!("{f}");
    }
    assert!(
        failures.is_empty(),
        "{} failures, first: {}",
        failures.len(),
        failures[0]
    );
}
