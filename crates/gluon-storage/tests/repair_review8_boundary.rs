//! Slice 059c re-review 7 (`the design notes` §23, §24):
//! the replay-boundary rule. On the manifest-lost (Lowest) path, a chain
//! replay whose first error is at a segment boundary (`prev`/`prev_end`
//! against the next segment's `first_seq`, or a missing predecessor) merges
//! none of that chain's records; those above the tables' max seq are
//! counted lost and the report sets `lost()`. Correctness must no longer
//! depend on which removals or moves of the old WAL segments survived.
//!
//! The stores are `repair_review7_reorder`'s (copied here): `wal_store`
//! (the fixture plus 2,000 synced puts of `zz` keys over WAL segments of
//! 64 KiB) with one bit flipped in the middle record of segment `j`:
//! `j = T - 1` (**BeforeTail**) or the middle segment at or above the floor
//! (**Middle**). The reference: a repair (manifest path) of a fork of the
//! untouched store, a strict open, then a `rebuild_manifest` repair and a
//! strict open.
//!
//! 1. Ported from the reviewer's
//!    `baselines/repair-poc-2026-12-17/review8_fsyncgate_scratch.rs`
//!    (fsyncgate: a failed `sync_dir(wal/)` drops the pending removal for
//!    good, so `T` comes back alone after a later power loss):
//!    - [`rv8_repair_native_syncdir_eio_then_open_then_power_loss`], the
//!      `SimFs`-native `SyncDir` fault after the first post-commit removal
//!      in repair's pass, then a strict open, then a power loss;
//!    - [`rv8_open_step9_native_syncdir_eio_then_reopen_then_power_loss`]:
//!      a committed repair whose pass stopped on an EIO removing `T`, an
//!      open whose first sync of `wal/` after a step-9 removal fails
//!      natively, a reopen, then a power loss.
//! 2. [`any_subset_of_old_segments_left_in_wal_then_rebuild_never_replays_past_the_damage`]:
//!    a committed chain-stop repair whose pass stopped at once (EIO on the
//!    removal of `T`, so every old segment is still in `wal/`); then every
//!    subset of `j..=T` is removed from `wal/` (then `wal/` synced), with
//!    the old segments below `j` kept, and again with them removed. Then a
//!    `rebuild_manifest` repair and a strict open.
//! 3. [`a_not_durable_move_of_an_old_segment_stops_the_pass`], the pin for
//!    §23's Low: a post-commit move of an old segment (`lost/` synced, the
//!    sync of `wal/` fails) is `NotDurably`, and the pass must stop there.
//!    The surviving mutant was
//!    `*m == Moved::Not || (to.is_none() && *m != Moved::Durably)` as the
//!    stop condition of `retire_old_wal`.
//!
//! **The check** of tests 1 and 2 (`check`), by what is visible only:
//! - a strict open (of a fork) before the rebuild reads the reference's
//!   `zz` keys;
//! - then a `rebuild_manifest` repair and a strict open: no `zz` key at or
//!   past the damaged record's key reads; no missing `zz` key is followed
//!   by a present one; the `zz` keys that read equal the reference's;
//!   every fixture and `zz` key reads what it reads after the reference;
//! - when any of the old segments `j..=T` is in `wal/` before the rebuild
//!   (so records past the damage are there and must be dropped), the
//!   rebuild reports `lost()`.
//!
//! `bytes_lost` and `records_merged` are not pinned: the rule over-reports
//! by design (§23).
//!
//! Decisions the rulings did not settle:
//!
//! - **Test 2's base state** is the committed repair whose post-commit pass
//!   failed its first step (the removal of `T`, EIO), so every old segment
//!   is in `wal/`. The ruling's subsets are of `j..=T`; the segments below
//!   `j` are a second axis, kept all or removed all, since whether the
//!   lowest segment present is below `j` or inside `j..=T` changes the
//!   chain the Lowest path walks. Removing all of `j..=T` with the segments
//!   below `j` kept is included (a chain that ends at `j - 1` and cannot
//!   reach `w`).
//! - **`lost()`** is required exactly when a segment of `j..=T` is in
//!   `wal/` before the rebuild (each holds records above the tables' max
//!   seq). When none is, `lost()` is not checked either way.
//! - **Test 1's seeds:** the power loss draws from
//!   `SimRng::new(7 + seed)` for each seed of `GLUON_CRASH_SEEDS` (default
//!   1; seed 0 is the scratch's `SimRng::new(7)`).
//! - **Test 3** uses the Middle store (its pass removes `j..=T`, then moves
//!   the segments below `j`), fails with EIO the first sync of `wal/` after
//!   the `k`-th post-commit rename of a `wal/` file, for every `k`, and
//!   checks the stop as `repair_review7_sync_stop` does for removals.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gluon_storage::Db;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimOp, SimRng};
use gluon_storage::repair::{RepairOptions, RepairReport, repair};

use bg_util::{Ev, HookFs};
use repair_review1_util::{Commit, Phase, eio, in_lost};
use repair_review2_util::{PUTS, reads, wal_dir, wal_segments, wal_store, zz_present};
use repair_util::{arc, dir, flip, opts, ropts, seeds, state};
use verify_util::wal_records;

/// Seeds of test 1's power loss by default (Small).
const DEFAULT_SEEDS: u64 = 1;
/// Test 2 enumerates every subset of `j..=T`; more segments than this is a
/// test bug (the store changed shape).
const MAX_SUBSET_SEGMENTS: usize = 8;
/// Failures named in a test's final message (all are counted).
const NAMED: usize = 12;

fn rebuild() -> RepairOptions {
    let mut r = ropts();
    r.rebuild_manifest = true;
    r
}

fn count(v: &[bool]) -> usize {
    v.iter().filter(|b| **b).count()
}

/// The first missing `zz` key followed by a present one, and that one.
fn hole_then_present(v: &[bool]) -> Option<(usize, usize)> {
    let gap = v.iter().position(|b| !*b)?;
    let after = v[gap..].iter().position(|b| *b)? + gap;
    Some((gap, after))
}

fn wal_list(fs: &SimFs) -> Vec<String> {
    let mut v = fs.list(&wal_dir()).unwrap_or_default();
    v.sort();
    v
}

// ───────────────────────────── the stores ─────────────────────────────

#[derive(Debug, Clone, Copy)]
enum Damage {
    /// The bad record is in `T - 1`.
    BeforeTail,
    /// The bad record is in the middle segment, at least one segment
    /// between it and `T`.
    Middle,
}

struct Store {
    name: String,
    fs: SimFs,
    /// The damaged segment `j` and the tail `T`.
    j: u64,
    t: u64,
    /// The segments `j..=T` (number, name).
    copied: Vec<(u64, String)>,
    /// The index of the `zz` key of the damaged record.
    first_lost: usize,
}

/// The first `zz` key (`zz` and eight digits) in `bytes`.
fn zz_key_in(bytes: &[u8]) -> Option<usize> {
    bytes.windows(10).find_map(|w| {
        (w[..2] == *b"zz" && w[2..].iter().all(u8::is_ascii_digit))
            .then(|| std::str::from_utf8(&w[2..]).ok()?.parse().ok())
            .flatten()
    })
}

fn store(d: Damage) -> Store {
    let fs = wal_store();
    let floor = state(&arc(&fs), dir()).log_number;
    let segs: Vec<(u64, String, Vec<u8>)> = wal_segments(&fs)
        .into_iter()
        .filter(|s| s.0 >= floor)
        .collect();
    let name = format!("{d:?}");
    let i = match d {
        Damage::BeforeTail => segs.len().saturating_sub(2),
        Damage::Middle => segs.len() / 2,
    };
    let need = match d {
        Damage::BeforeTail => i + 2 == segs.len(),
        Damage::Middle => i + 2 < segs.len(),
    };
    assert!(
        segs.len() >= 3 && need,
        "test bug: {name}: segments at or above the floor {floor}: {:?}, damaged index {i}",
        segs.iter().map(|s| s.0).collect::<Vec<_>>()
    );
    let (j, seg, orig) = segs[i].clone();
    let recs = wal_records(&orig);
    assert!(
        recs.len() >= 4,
        "test bug: {name}: {seg} holds {} records, want at least 4",
        recs.len()
    );
    let (a, b) = recs[recs.len() / 2];
    let first_lost = zz_key_in(&orig[a..b])
        .unwrap_or_else(|| panic!("test bug: {name}: the damaged record of {seg} holds no zz key"));
    assert!(
        first_lost > 0 && first_lost < PUTS as usize,
        "test bug: {name}: the damaged record holds zz{first_lost}"
    );
    flip(&*arc(&fs), &wal_dir().join(&seg), ((a + b) / 2) as u64);
    let t = segs.last().map(|s| s.0).unwrap_or_default();
    let copied = segs[i..].iter().map(|s| (s.0, s.1.clone())).collect();
    Store {
        name,
        fs,
        j,
        t,
        copied,
        first_lost,
    }
}

impl Store {
    /// The name of the tail `T`.
    fn t_name(&self) -> &str {
        &self.copied[self.copied.len() - 1].1
    }

    /// Which of `j..=T` are in `wal/` of `fs`.
    fn copied_present(&self, fs: &SimFs) -> Vec<String> {
        let l = wal_list(fs);
        self.copied
            .iter()
            .filter(|(_, n)| l.contains(n))
            .map(|(_, n)| n.clone())
            .collect()
    }
}

// ───────────────────────────── the reference ─────────────────────────────

struct Reference {
    /// The `zz` keys a strict open reads after the reference repair.
    zz: Vec<bool>,
    /// Every fixture and `zz` key's read after the reference rebuild.
    reads: Vec<Option<Vec<u8>>>,
}

fn must_repair(fs: &SimFs, ro: &RepairOptions, ctx: &str) -> RepairReport {
    repair(arc(fs), dir(), ro).unwrap_or_else(|e| panic!("{ctx}: repair returned Err: {e:?}"))
}

fn must_open(fs: &SimFs, ctx: &str) -> Db {
    Db::open(arc(fs), dir(), opts()).unwrap_or_else(|e| panic!("{ctx}: strict open: {e}"))
}

/// A repair of a fork of the untouched store, a strict open (of a fork),
/// then a `rebuild_manifest` repair and a strict open.
fn reference(s: &Store) -> Reference {
    let ctx = format!("{}: reference", s.name);
    let fs = s.fs.fork();
    let r0 = must_repair(&fs, &ropts(), &ctx);
    let zz = zz_present(&must_open(&fs.fork(), &ctx), &ctx);
    let want: Vec<bool> = (0..PUTS as usize).map(|i| i < s.first_lost).collect();
    assert!(
        r0.wal.records_merged > 0 && r0.lost() && zz == want,
        "reference: {}: the reference repair must merge WAL records, report a loss, and read \
         exactly the zz keys below the damaged record's zz{} (segment {:#x}, tail {:#x}): merged \
         {}, lost() {}, {} zz keys, first hole then present {:?}",
        s.name,
        s.first_lost,
        s.j,
        s.t,
        r0.wal.records_merged,
        r0.lost(),
        count(&zz),
        hole_then_present(&zz)
    );
    let _ = must_repair(&fs, &rebuild(), &format!("{ctx} rebuild"));
    let db = must_open(&fs, &format!("{ctx} rebuild"));
    let reads = reads(&db, &format!("{ctx} rebuild"));
    let zzr = zz_present(&db, &format!("{ctx} rebuild"));
    drop(db);
    assert!(
        zzr == zz,
        "{ctx}: a rebuild_manifest repair after a committed, unfaulted repair reads {} zz keys \
         (first hole then present {:?}), the repair {}",
        count(&zzr),
        hole_then_present(&zzr),
        count(&zz)
    );
    Reference { zz, reads }
}

/// On the image `fs` of a committed repair that met faults after its
/// commit: a strict open (of a fork) reads the reference's `zz` keys; then
/// a `rebuild_manifest` repair and a strict open read no key past the
/// damage, no hole followed by present keys, and what the reference reads;
/// and the rebuild reports `lost()` when a segment of `j..=T` was in
/// `wal/`. Returns every violation.
fn check(fs: &SimFs, s: &Store, r: &Reference) -> Result<(), String> {
    let mut bad: Vec<String> = Vec::new();
    let listing = wal_list(fs);
    let past_segments = s.copied_present(fs);
    match Db::open(arc(&fs.fork()), dir(), opts()) {
        Err(e) => bad.push(format!("a strict open before the rebuild fails: {e}")),
        Ok(db) => {
            let zz = zz_present(&db, "open before the rebuild");
            if zz != r.zz {
                bad.push(format!(
                    "a strict open before the rebuild reads {} zz keys (first hole then \
                     present {:?}), the reference {}",
                    count(&zz),
                    hole_then_present(&zz),
                    count(&r.zz)
                ));
            }
        }
    }
    let r1 = match repair(arc(fs), dir(), &rebuild()) {
        Ok(r1) => r1,
        Err(e) => {
            bad.push(format!("the rebuild_manifest repair returned Err: {e:?}"));
            return Err(format!(
                "{} (wal/ before the rebuild: {listing:?})",
                bad.join("; ")
            ));
        }
    };
    let db = match Db::open(arc(fs), dir(), opts()) {
        Ok(db) => db,
        Err(e) => {
            bad.push(format!("a strict open after the rebuild fails: {e}"));
            return Err(format!(
                "{} (wal/ before the rebuild: {listing:?})",
                bad.join("; ")
            ));
        }
    };
    let zz = zz_present(&db, "open after the rebuild");
    let all = reads(&db, "open after the rebuild");
    drop(db);
    let past: Vec<usize> = (s.first_lost..PUTS as usize).filter(|&i| zz[i]).collect();
    if !past.is_empty() {
        bad.push(format!(
            "{} zz keys at or past the damaged record's zz{} read (first {:?}): records from \
             past the damage were replayed",
            past.len(),
            s.first_lost,
            &past[..past.len().min(4)]
        ));
    }
    if let Some((gap, after)) = hole_then_present(&zz) {
        bad.push(format!(
            "zz{gap} is missing but zz{after} reads: a state that never existed"
        ));
    }
    if zz != r.zz {
        bad.push(format!(
            "{} zz keys read, the reference {} ({} keys differ)",
            count(&zz),
            count(&r.zz),
            zz.iter().zip(&r.zz).filter(|(a, b)| a != b).count()
        ));
    }
    if all != r.reads {
        bad.push(format!(
            "{} of {} fixture and zz keys read otherwise than after the reference",
            all.iter().zip(&r.reads).filter(|(a, b)| a != b).count(),
            all.len()
        ));
    }
    if !past_segments.is_empty() && !r1.lost() {
        bad.push(format!(
            "the old segments {past_segments:?} (of j..=T, holding records past the damage) were \
             in wal/ and none of their records may be merged, but the rebuild reports no loss \
             (§23: they are counted in bytes_lost and lost() is set)"
        ));
    }
    if bad.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{} (wal/ before the rebuild: {listing:?}; rebuild report: records_merged {}, \
             bytes_lost {}, lost() {})",
            bad.join("; "),
            r1.wal.records_merged,
            r1.wal.bytes_lost,
            r1.lost()
        ))
    }
}

/// Failures of one test.
#[derive(Default)]
struct Failures {
    cases: usize,
    failed: Vec<String>,
}

impl Failures {
    fn case(&mut self, ctx: String, res: Result<(), String>) {
        self.cases += 1;
        if let Err(m) = res {
            if self.failed.len() < NAMED {
                eprintln!("{ctx} FAILED: {m}");
            }
            self.failed.push(format!("{ctx}: {m}"));
        }
    }

    fn finish(self, what: &str) {
        eprintln!(
            "{what}: {} images checked, {} failing",
            self.cases,
            self.failed.len()
        );
        let past = self
            .failed
            .iter()
            .filter(|m| m.contains("records from past the damage were replayed"))
            .count();
        assert!(
            self.failed.is_empty(),
            "{what}: {} of {} images failing, {past} of them replaying records past the damage \
             (§23, the replay-boundary rule: a Lowest-path chain whose replay first breaks at a \
             segment boundary merges none of its records); the first {}:\n{}",
            self.failed.len(),
            self.cases,
            self.failed.len().min(NAMED),
            self.failed[..self.failed.len().min(NAMED)].join("\n")
        );
    }
}

/// A fork of the store after a repair whose post-commit removal or rename
/// of `wal/<name>` fails with EIO. The repair must return `Ok`.
fn eio_after_commit(s: &Store, name: &str, ctx: &str) -> SimFs {
    let fs = s.fs.fork();
    let hook = HookFs::over(&fs);
    let commit = Commit::new();
    let hit = Arc::new(AtomicBool::new(false));
    {
        let (c, hit) = (commit.clone(), Arc::clone(&hit));
        let p = wal_dir().join(name);
        hook.set_hook(move |e| {
            let ph = c.see(e);
            match *e {
                Ev::Remove(a) | Ev::Rename(a, _) if ph == Phase::Committed && a == p => {
                    hit.store(true, Ordering::Relaxed);
                    Err(eio())
                }
                _ => Ok(()),
            }
        });
    }
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &ropts());
    hook.clear_hook();
    assert!(
        hit.load(Ordering::Relaxed),
        "{ctx}: the repair never removed or moved wal/{name} after its commit (§2.6 step 4)"
    );
    if let Err(e) = res {
        panic!("{ctx}: the repair returned Err after its commit (review 1 H1): {e:?}");
    }
    fs
}

// ─────────────── 1. native SyncDir EIO (fsyncgate), then a power loss ───────────────

/// A repair whose first post-commit `sync_dir(wal/)` after a removal from
/// `wal/` fails natively in `SimFs` (its pending operations dropped).
fn repair_with_native_wal_sync_eio(s: &Store, ctx: &str) -> SimFs {
    let fs = s.fs.fork();
    let hook = HookFs::over(&fs);
    let commit = Commit::new();
    let armed = Arc::new(AtomicBool::new(false));
    let fired = Arc::new(AtomicBool::new(false));
    {
        let (c, sim, armed, fired) = (
            commit.clone(),
            fs.clone(),
            Arc::clone(&armed),
            Arc::clone(&fired),
        );
        hook.set_hook(move |e| {
            if c.see(e) != Phase::Committed {
                return Ok(());
            }
            match *e {
                Ev::Remove(p) if p.parent() == Some(wal_dir().as_path()) => {
                    armed.store(true, Ordering::Relaxed);
                }
                Ev::SyncDir(p)
                    if p == wal_dir()
                        && armed.load(Ordering::Relaxed)
                        && !fired.swap(true, Ordering::Relaxed) =>
                {
                    let w = wal_dir();
                    sim.fail_next(
                        SimOp::SyncDir,
                        move |q| q == w.as_path(),
                        std::io::ErrorKind::Other,
                        1,
                    );
                }
                _ => {}
            }
            Ok(())
        });
    }
    let rep = repair(hook.clone() as Arc<dyn Fs>, dir(), &ropts());
    hook.clear_hook();
    let rep = rep.unwrap_or_else(|e| {
        panic!("{ctx}: the repair returned Err after its commit (review 1 H1): {e:?}")
    });
    assert!(
        fired.load(Ordering::Relaxed),
        "test bug: {ctx}: no sync of wal/ followed a post-commit removal from wal/"
    );
    eprintln!("{ctx}: not_moved {:?}", rep.not_moved);
    fs
}

#[test]
fn rv8_repair_native_syncdir_eio_then_open_then_power_loss() {
    let what = "native SyncDir EIO after a removal in repair's pass, open, power loss";
    let mut f = Failures::default();
    for d in [Damage::Middle, Damage::BeforeTail] {
        let s = store(d);
        let r = reference(&s);
        for seed in seeds(DEFAULT_SEEDS) {
            let ctx = format!(
                "seed {seed}, {} (damaged {:#x}, tail {:#x}): {what}",
                s.name, s.j, s.t
            );
            let fs = repair_with_native_wal_sync_eio(&s, &ctx);
            eprintln!("{ctx}: wal/ after the repair {:?}", wal_list(&fs));
            drop(must_open(&fs, &format!("{ctx}: the open after the repair")));
            eprintln!("{ctx}: wal/ after the open {:?}", wal_list(&fs));
            let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(7 + seed));
            eprintln!("{ctx}: wal/ after the power loss {:?}", wal_list(&img));
            f.case(ctx, check(&img, &s, &r));
        }
    }
    f.finish(what);
}

#[test]
fn rv8_open_step9_native_syncdir_eio_then_reopen_then_power_loss() {
    let what = "EIO removing T in repair's pass, open with a native SyncDir EIO after a step-9 \
                removal, reopen, power loss";
    let mut f = Failures::default();
    for d in [Damage::Middle, Damage::BeforeTail] {
        let s = store(d);
        let r = reference(&s);
        for seed in seeds(DEFAULT_SEEDS) {
            let ctx = format!(
                "seed {seed}, {} (damaged {:#x}, tail {:#x}): {what}",
                s.name, s.j, s.t
            );
            // A committed repair whose pass stopped on an EIO removing T.
            let fs = eio_after_commit(&s, s.t_name(), &ctx);
            eprintln!("{ctx}: wal/ after the repair {:?}", wal_list(&fs));
            // An open whose first sync of wal/ after a step-9 removal fails
            // natively.
            let hook = HookFs::over(&fs);
            let armed = Arc::new(AtomicBool::new(false));
            let fired = Arc::new(AtomicBool::new(false));
            {
                let (sim, armed, fired) = (fs.clone(), Arc::clone(&armed), Arc::clone(&fired));
                hook.set_hook(move |e| {
                    match *e {
                        Ev::Remove(p) if p.parent() == Some(wal_dir().as_path()) => {
                            armed.store(true, Ordering::Relaxed);
                        }
                        Ev::SyncDir(p)
                            if p == wal_dir()
                                && armed.load(Ordering::Relaxed)
                                && !fired.swap(true, Ordering::Relaxed) =>
                        {
                            let w = wal_dir();
                            sim.fail_next(
                                SimOp::SyncDir,
                                move |q| q == w.as_path(),
                                std::io::ErrorKind::Other,
                                1,
                            );
                        }
                        _ => {}
                    }
                    Ok(())
                });
            }
            let res = Db::open(hook.clone() as Arc<dyn Fs>, dir(), opts());
            hook.clear_hook();
            assert!(
                fired.load(Ordering::Relaxed),
                "test bug: {ctx}: the open issued no sync of wal/ after a removal from wal/"
            );
            eprintln!("{ctx}: the first open: {:?}", res.as_ref().err());
            drop(res);
            drop(must_open(&fs, &format!("{ctx}: the reopen")));
            eprintln!("{ctx}: wal/ after the reopen {:?}", wal_list(&fs));
            let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(7 + seed));
            eprintln!("{ctx}: wal/ after the power loss {:?}", wal_list(&img));
            f.case(ctx, check(&img, &s, &r));
        }
    }
    f.finish(what);
}

// ─────────────── 2. any subset of the old segments left in wal/ ───────────────

#[test]
fn any_subset_of_old_segments_left_in_wal_then_rebuild_never_replays_past_the_damage() {
    let what = "every subset of j..=T removed from wal/ after a committed chain-stop repair";
    let mut f = Failures::default();
    for d in [Damage::Middle, Damage::BeforeTail] {
        let s = store(d);
        let r = reference(&s);
        let base_ctx = format!("{} (damaged {:#x}, tail {:#x})", s.name, s.j, s.t);
        let base = eio_after_commit(&s, s.t_name(), &base_ctx);
        let listing = wal_list(&base);
        assert!(
            s.copied.iter().all(|(_, n)| listing.contains(n)),
            "test bug: {base_ctx}: the repair's pass stopped at T, yet j..=T {:?} are not all \
             in wal/ {listing:?}",
            s.copied
        );
        let below: Vec<String> = wal_segments(&base)
            .into_iter()
            .filter(|seg| seg.0 < s.j)
            .map(|seg| seg.1)
            .collect();
        assert!(
            !below.is_empty(),
            "test bug: {base_ctx}: no old segment below j in wal/ {listing:?}"
        );
        let k = s.copied.len();
        assert!(
            (2..=MAX_SUBSET_SEGMENTS).contains(&k),
            "test bug: {base_ctx}: j..=T has {k} segments"
        );
        for drop_below in [false, true] {
            for mask in 0..1u64 << k {
                let removed: Vec<&str> = s
                    .copied
                    .iter()
                    .enumerate()
                    .filter(|(b, _)| mask & (1 << b) != 0)
                    .map(|(_, (_, n))| n.as_str())
                    .chain(below.iter().map(String::as_str).filter(|_| drop_below))
                    .collect();
                let ctx = format!(
                    "{base_ctx}: segments below j {}, removed from wal/ {removed:?}",
                    if drop_below { "removed" } else { "kept" }
                );
                let fs = base.fork();
                for n in &removed {
                    fs.remove(&wal_dir().join(n))
                        .unwrap_or_else(|e| panic!("test bug: {ctx}: remove wal/{n}: {e}"));
                }
                fs.sync_dir(&wal_dir())
                    .unwrap_or_else(|e| panic!("test bug: {ctx}: sync wal/: {e}"));
                f.case(ctx, check(&fs, &s, &r));
            }
        }
    }
    f.finish(what);
}

// ─────────────── 3. a NotDurably move stops the pass ───────────────

/// One event of a run after the commit, as test 3 keeps it.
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

/// A repair of a fork of `base`, every post-commit event recorded; with
/// `fail = Some(k)`, the first sync of `wal/` after the `k`-th (0-based)
/// post-commit rename of a `wal/` file fails with EIO, once. Returns the
/// report, the record, the index in it of the failed sync, and the fork.
fn run_moves(base: &SimFs, fail: Option<usize>) -> (RepairReport, Vec<E>, Option<usize>, SimFs) {
    let fs = base.fork();
    let hook = HookFs::over(&fs);
    let commit = Commit::new();
    let log: Arc<Mutex<Vec<E>>> = Arc::new(Mutex::new(Vec::new()));
    let renames = Arc::new(AtomicUsize::new(0));
    let failed_at: Arc<Mutex<Option<usize>>> = Arc::new(Mutex::new(None));
    let armed = Arc::new(AtomicBool::new(false));
    {
        let (c, log, renames, failed_at, armed) = (
            commit.clone(),
            Arc::clone(&log),
            Arc::clone(&renames),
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
                (Some(k), E::WalRename(_)) => {
                    if renames.fetch_add(1, Ordering::Relaxed) == k {
                        armed.store(true, Ordering::Relaxed);
                    }
                    false
                }
                (Some(_), E::WalSync) => armed.load(Ordering::Relaxed),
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

#[test]
fn a_not_durable_move_of_an_old_segment_stops_the_pass() {
    let s = store(Damage::Middle);
    let (_, reference, _, _) = run_moves(&s.fs, None);
    let all = taken_out(&reference);
    let moves: Vec<String> = reference
        .iter()
        .filter_map(|e| match e {
            E::WalRename(n) => Some(n.clone()),
            _ => None,
        })
        .collect();
    // At least one move must have a later step in the pass, or the stop
    // is not observable.
    let last_move = moves.last().and_then(|m| all.iter().position(|n| n == m));
    assert!(
        moves.len() >= 2 || last_move.is_some_and(|p| p + 1 < all.len()),
        "test bug: the Middle store's repair moved {moves:?} out of wal/ after its commit (the \
         whole pass {all:?}); want a move followed by another step"
    );
    let in_wal = |fs: &SimFs, n: &str| wal_list(fs).iter().any(|x| x == n);
    for (k, x) in moves.iter().enumerate() {
        let ctx = format!(
            "{} (damaged {:#x}, tail {:#x}): EIO on the sync of wal/ after move {k} (wal/{x} to \
             lost/)",
            s.name, s.j, s.t
        );
        let (rep, log, at, fs) = run_moves(&s.fs, Some(k));
        let failed_at =
            at.unwrap_or_else(|| panic!("{ctx}: no sync of wal/ followed the move of wal/{x}"));
        let wal_not_moved = |n: &str| rep.not_moved.iter().any(|m| *m == format!("wal/{n}"));
        assert!(
            !in_wal(&fs, x),
            "{ctx}: wal/{x} is still in wal/ after its rename returned Ok"
        );
        assert!(
            wal_not_moved(x),
            "{ctx}: wal/{x} was moved but the sync of wal/ after it failed, so it must be \
             reported not durably moved (NotDurably, in not_moved); not_moved {:?}",
            rep.not_moved
        );
        let after: Vec<&E> = log[failed_at + 1..]
            .iter()
            .filter(|e| matches!(e, E::WalRemove(_) | E::WalRename(_) | E::WalSync))
            .collect();
        assert!(
            after.is_empty(),
            "{ctx}: the pass did not stop at the NotDurably move of wal/{x} (§23 Low, \
             retire_old_wal): after its failed sync it issued {after:?}"
        );
        let pos = all
            .iter()
            .position(|n| n == x)
            .unwrap_or_else(|| panic!("test bug: {ctx}: wal/{x} not in the recorded pass {all:?}"));
        for n in &all[pos + 1..] {
            assert!(
                in_wal(&fs, n) && wal_not_moved(n),
                "{ctx}: wal/{n}, after wal/{x} in the pass, must stay in wal/ ({}) and be listed \
                 in not_moved ({:?}): the pass must stop at a NotDurably move",
                in_wal(&fs, n),
                rep.not_moved
            );
        }
        for n in &all[..pos] {
            assert!(
                !wal_not_moved(n),
                "{ctx}: wal/{n}, before wal/{x} in the pass and synced, is listed in not_moved \
                 {:?}",
                rep.not_moved
            );
        }
    }
}
