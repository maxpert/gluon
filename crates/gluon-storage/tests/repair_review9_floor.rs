//! Slice 059c re-review 8 (`the design notes` §25, §26),
//! ported from the reviewer's
//! `baselines/repair-poc-2026-12-17/review9_scratch.rs` (`rv9_a` to `rv9_d`).
//!
//! 1. [`failed_rebuild_keeps_the_old_store_opening_as_before`] (M1,
//!    `rv9_a`): after a `rebuild_manifest` repair that fails before its
//!    commit (creating `CURRENT.tmp` fails) on a store whose chain stops at
//!    a damaged, obsolete segment below the manifest floor, a strict and a
//!    lenient open of the old store succeed and read what they read before
//!    the run (§2.6, §17).
//! 2. [`plain_rerun_after_a_failed_rebuild_equals_the_reference`] (M1,
//!    `rv9_b`): the same store with 1,000 synced `yy` puts in the live WAL;
//!    a plain repair after the failed rebuild merges what a plain repair of
//!    the untouched store merges (1,000 records, 0 bytes lost) and reads
//!    the same keys.
//! 3. [`acked_writes_after_a_repair_survive_a_rebuild`] (M2, `rv9_c`): the
//!    §23 sequence (a committed repair of the Middle store whose first
//!    post-commit `sync_dir(wal/)` after a removal fails natively, then an
//!    open) plus 200 synced `yy` puts in that open, then a crash, then a
//!    `rebuild_manifest` repair: every `yy` key reads, and no `zz` key at
//!    or past the damaged record does.
//! 4. [`segments_a_boundary_stop_discards_are_kept`] (L1, `rv9_d`): a
//!    `rebuild_manifest` repair whose replay meets a boundary (a middle
//!    segment truncated) and a crash right after its commit, then an open:
//!    every segment holding the intact records the repair discarded is
//!    still in `wal/` or its bytes are in `lost/` (originals are never
//!    deleted, §1, §2.6 step 4). The mutant is `repair.rs`'s
//!    `out.lost_segs.extend(above_segs…)` removed.
//!
//! Only visible outcomes are asserted: open results, keys read, the report's
//! merged counts against the reference where §26 names them, and the
//! contents of `wal/` and `lost/`. The M1 marker and the M2 retry are the
//! implementer's choice and are not pinned.
//!
//! **The store builder** (`lingering`, from the scratch, in the reviewer's
//! fixed form): an open of `wal_store` whose flush is cut by a power cut
//! (then a Process crash) at its first removal of an obsolete segment, so
//! the obsolete segments linger below the new floor. An EIO there instead
//! would poison the store.
//!
//! Decisions the rulings did not settle:
//! - **Test 1, "reads what they read before"**: every fixture and `zz` key
//!   is read; the strict open after the failure is compared with a strict
//!   open of the untouched store, the lenient one with a lenient one.
//! - **Test 2** compares `records_merged`, `bytes_lost`, `lost()`, the `yy`
//!   keys and every fixture and `zz` key with the reference; the reference
//!   itself is checked to merge exactly 1,000 records and lose 0 bytes (a
//!   test-bug guard, §26's numbers).
//! - **Test 3, "no key past the damage"**: no `zz` key at or past the
//!   damaged record's key reads after the rebuild, and every `zz` key
//!   below it reads (they are in the committed repair's tables). Both
//!   crash kinds run, with `SimRng::new(7 + seed)` for each seed of
//!   `GLUON_CRASH_SEEDS` (default 1; seed 0 is the scratch's
//!   `SimRng::new(7)`). Only the power loss brings `T` back (fsyncgate);
//!   the Process crash is a weaker case kept for coverage.
//! - **Test 4** runs both crash kinds for each seed (default 1), and also
//!   requires the open after the crash to succeed.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gluon_storage::Db;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimOp, SimRng};
use gluon_storage::repair::{RepairOptions, RepairReport, repair};

use bg_util::{Ev, HookFs};
use repair_review1_util::{Commit, Phase, eio, is_current_tmp, lost_holding, put_file};
use repair_review2_util::{
    PUTS, crash_after_commit, lenient, reads, wal_dir, wal_segments, wal_store, zz_present,
};
use repair_util::{arc, dir, flip, opts, ropts, seeds, state};
use verify_util::wal_records;

/// Seeds of tests 3 and 4 by default (Small).
const DEFAULT_SEEDS: u64 = 1;
/// The `yy` puts of test 2.
const PUTS_B: u64 = 1_000;
/// The `yy` puts of test 3.
const PUTS_C: u64 = 200;

fn rebuild() -> RepairOptions {
    let mut r = ropts();
    r.rebuild_manifest = true;
    r
}

fn yy(i: u64) -> Vec<u8> {
    format!("yy{i:08}").into_bytes()
}

fn yy_value() -> Vec<u8> {
    vec![7u8; 100]
}

fn wal_list(fs: &SimFs) -> Vec<String> {
    let mut v = fs.list(&wal_dir()).unwrap_or_default();
    v.sort();
    v
}

/// Whether each of the first `n` `yy` keys reads its value (and never
/// another value).
fn yy_present(db: &Db, n: u64, ctx: &str) -> Vec<bool> {
    let want = yy_value();
    (0..n)
        .map(|i| match db.get(&yy(i)) {
            Err(e) => panic!("{ctx}: get yy{i}: {e}"),
            Ok(None) => false,
            Ok(Some(v)) => {
                assert!(v == want, "{ctx}: yy{i} reads a value never written");
                true
            }
        })
        .collect()
}

fn count(v: &[bool]) -> usize {
    v.iter().filter(|b| **b).count()
}

/// The first `zz` key (`zz` and eight digits) in `bytes`.
fn zz_key_in(bytes: &[u8]) -> Option<usize> {
    bytes.windows(10).find_map(|w| {
        (w[..2] == *b"zz" && w[2..].iter().all(u8::is_ascii_digit))
            .then(|| std::str::from_utf8(&w[2..]).ok()?.parse().ok())
            .flatten()
    })
}

// ───────────────────── the lingering store (tests 1, 2) ─────────────────────

/// `wal_store`, then an open whose flush is cut by a power cut (then a
/// Process crash) at its first removal of an obsolete segment: the
/// obsolete segments linger below the new floor. With `puts`, a normal
/// open then writes `puts` synced `yy` puts (no close), and the obsolete
/// segments are put back as a crash of a `Threads` store between the
/// flush's edit and its removals would leave them (writers continue in the
/// new segment meanwhile). Then a bad record in an obsolete (flushed,
/// below-floor) segment.
fn lingering(puts: u64) -> SimFs {
    let fs = wal_store();
    let mut o = opts();
    o.wal_segment_bytes = 64 << 10;
    let hook = HookFs::over(&fs);
    let db = Db::open(hook.clone() as Arc<dyn Fs>, dir(), o.clone()).expect("test: open");
    {
        let sim = fs.clone();
        hook.set_hook(move |e| match *e {
            Ev::Remove(p) if p.parent() == Some(wal_dir().as_path()) => {
                sim.cut_power();
                Err(eio())
            }
            _ => Ok(()),
        });
    }
    let fr = db.flush();
    eprintln!("lingering({puts}): flush: {fr:?}");
    hook.clear_hook();
    drop(db);
    let fs = fs.crash(CrashKind::Process, &mut SimRng::new(1));
    let floor = state(&arc(&fs), dir()).log_number;
    let below: Vec<_> = wal_segments(&fs)
        .into_iter()
        .filter(|s| s.0 < floor)
        .collect();
    assert!(
        !below.is_empty(),
        "test bug: lingering({puts}): no segment below the floor {floor:#x}"
    );
    let fs = if puts > 0 {
        let db = Db::open(arc(&fs), dir(), o).expect("test: open 2");
        for i in 0..puts {
            db.put(&yy(i), &yy_value()).expect("test: put yy");
        }
        db.sync_wal().expect("test: sync_wal");
        drop(db);
        let fs = fs.crash(CrashKind::Process, &mut SimRng::new(2));
        for (_, name, bytes) in &below {
            put_file(&*arc(&fs), &wal_dir().join(name), bytes);
        }
        fs.sync_dir(&wal_dir()).expect("test: sync_dir");
        fs
    } else {
        fs
    };
    let floor = state(&arc(&fs), dir()).log_number;
    let segs = wal_segments(&fs);
    eprintln!(
        "lingering({puts}): floor {floor:#x}; wal/ {:?}",
        segs.iter().map(|s| (s.0, s.2.len())).collect::<Vec<_>>()
    );
    let (_, name, bytes) = below[below.len() / 2].clone();
    let recs = wal_records(&bytes);
    assert!(
        recs.len() >= 4,
        "test bug: lingering({puts}): {name} holds {} records",
        recs.len()
    );
    let (a, b) = recs[recs.len() / 2];
    flip(&*arc(&fs), &wal_dir().join(&name), ((a + b) / 2) as u64);
    eprintln!("lingering({puts}): damaged the below-floor segment {name}");
    fs
}

/// A fork of `base` after a `rebuild_manifest` repair whose creation of
/// `CURRENT.tmp` fails (before the commit). The repair must return `Err`.
fn failed_rebuild(base: &SimFs, ctx: &str) -> SimFs {
    let fs = base.fork();
    let hook = HookFs::over(&fs);
    let hit = Arc::new(AtomicBool::new(false));
    {
        let hit = Arc::clone(&hit);
        hook.set_hook(move |e| match *e {
            Ev::Create(p) if is_current_tmp(p) => {
                hit.store(true, Ordering::Relaxed);
                Err(eio())
            }
            _ => Ok(()),
        });
    }
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &rebuild());
    hook.clear_hook();
    assert!(
        hit.load(Ordering::Relaxed),
        "test bug: {ctx}: the rebuild never created CURRENT.tmp (result {:?})",
        res.map(|r| r.lost())
    );
    assert!(
        res.is_err(),
        "{ctx}: the rebuild returned Ok although creating CURRENT.tmp failed"
    );
    eprintln!("{ctx}: after the failed rebuild, wal/ {:?}", wal_list(&fs));
    fs
}

/// What an open of a fork of `fs` with `o` reads for every fixture and `zz`
/// key, or its error text.
fn open_reads(
    fs: &SimFs,
    o: gluon_storage::Options,
    ctx: &str,
) -> Result<Vec<Option<Vec<u8>>>, String> {
    match Db::open(arc(&fs.fork()), dir(), o) {
        Err(e) => Err(format!("{e}")),
        Ok(db) => Ok(reads(&db, ctx)),
    }
}

fn differing(a: &[Option<Vec<u8>>], b: &[Option<Vec<u8>>]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
}

// ─────────────────────────────── 1. M1, rv9_a ───────────────────────────────

#[test]
fn failed_rebuild_keeps_the_old_store_opening_as_before() {
    let ctx = "rv9_a (chain stop below the manifest floor, empty live WAL)";
    let base = lingering(0);
    let strict0 = open_reads(&base, opts(), &format!("{ctx}: untouched, strict"));
    let lenient0 = open_reads(&base, lenient(), &format!("{ctx}: untouched, lenient"));
    let strict0 = strict0.unwrap_or_else(|e| {
        panic!("test bug: {ctx}: the untouched store's strict open fails: {e}")
    });
    let lenient0 = lenient0.unwrap_or_else(|e| {
        panic!("test bug: {ctx}: the untouched store's lenient open fails: {e}")
    });
    let failed = failed_rebuild(&base, ctx);
    let strict1 = open_reads(
        &failed,
        opts(),
        &format!("{ctx}: after the failure, strict"),
    );
    let lenient1 = open_reads(
        &failed,
        lenient(),
        &format!("{ctx}: after the failure, lenient"),
    );
    let mut bad = Vec::new();
    match &strict1 {
        Err(e) => bad.push(format!("a strict open fails: {e}")),
        Ok(r) if *r != strict0 => bad.push(format!(
            "a strict open reads {} of {} fixture and zz keys otherwise than before",
            differing(r, &strict0),
            strict0.len()
        )),
        Ok(_) => {}
    }
    match &lenient1 {
        Err(e) => bad.push(format!("a lenient open fails: {e}")),
        Ok(r) if *r != lenient0 => bad.push(format!(
            "a lenient open reads {} of {} fixture and zz keys otherwise than before",
            differing(r, &lenient0),
            lenient0.len()
        )),
        Ok(_) => {}
    }
    assert!(
        bad.is_empty(),
        "{ctx}: after a rebuild_manifest repair failed before its commit, the old store no \
         longer opens as it did (§25 M1, §2.6: a failed repair leaves the old store as it was): \
         {} (wal/ {:?})",
        bad.join("; "),
        wal_list(&failed)
    );
}

// ─────────────────────────────── 2. M1, rv9_b ───────────────────────────────

struct Outcome {
    rep: RepairReport,
    yy: Vec<bool>,
    reads: Vec<Option<Vec<u8>>>,
}

fn plain_repair_and_open(fs: &SimFs, ctx: &str) -> Outcome {
    let rep = repair(arc(fs), dir(), &ropts())
        .unwrap_or_else(|e| panic!("{ctx}: the plain repair returned Err: {e:?}"));
    let db = Db::open(arc(fs), dir(), opts())
        .unwrap_or_else(|e| panic!("{ctx}: a strict open after the repair fails: {e}"));
    let yy = yy_present(&db, PUTS_B, ctx);
    let reads = reads(&db, ctx);
    drop(db);
    eprintln!(
        "{ctx}: merged {} bytes_lost {} lost() {}; yy {} of {PUTS_B}",
        rep.wal.records_merged,
        rep.wal.bytes_lost,
        rep.lost(),
        count(&yy)
    );
    Outcome { rep, yy, reads }
}

#[test]
fn plain_rerun_after_a_failed_rebuild_equals_the_reference() {
    let ctx = "rv9_b (chain stop below the manifest floor, 1,000 live yy records)";
    let base = lingering(PUTS_B);
    let r = plain_repair_and_open(&base.fork(), &format!("{ctx}: reference"));
    assert!(
        r.rep.wal.records_merged == PUTS_B
            && r.rep.wal.bytes_lost == 0
            && count(&r.yy) == PUTS_B as usize,
        "test bug: {ctx}: the reference repair merged {} records, lost {} B and reads {} yy \
         keys; want {PUTS_B}, 0 and {PUTS_B}",
        r.rep.wal.records_merged,
        r.rep.wal.bytes_lost,
        count(&r.yy)
    );
    let failed = failed_rebuild(&base, ctx);
    let g = plain_repair_and_open(&failed, &format!("{ctx}: rerun"));
    let mut bad = Vec::new();
    if g.rep.wal.records_merged != r.rep.wal.records_merged {
        bad.push(format!(
            "records_merged {}, the reference {}",
            g.rep.wal.records_merged, r.rep.wal.records_merged
        ));
    }
    if g.rep.wal.bytes_lost != r.rep.wal.bytes_lost {
        bad.push(format!(
            "bytes_lost {}, the reference {}",
            g.rep.wal.bytes_lost, r.rep.wal.bytes_lost
        ));
    }
    if g.rep.lost() != r.rep.lost() {
        bad.push(format!(
            "lost() {}, the reference {}",
            g.rep.lost(),
            r.rep.lost()
        ));
    }
    if g.yy != r.yy {
        bad.push(format!(
            "{} yy keys read, the reference {}",
            count(&g.yy),
            count(&r.yy)
        ));
    }
    if g.reads != r.reads {
        bad.push(format!(
            "{} of {} fixture and zz keys read otherwise than after the reference",
            differing(&g.reads, &r.reads),
            r.reads.len()
        ));
    }
    assert!(
        bad.is_empty(),
        "{ctx}: a plain repair after a failed pre-commit rebuild_manifest repair salvages less \
         than a plain repair of the untouched store (§25 M1, §17): {}",
        bad.join("; ")
    );
}

// ─────────────────────────────── 3. M2, rv9_c ───────────────────────────────

/// `wal_store` with a bad record in the middle segment at or above the
/// floor (the Middle store of `repair_review8_boundary`), and the index of
/// the damaged record's `zz` key.
fn middle_store() -> (SimFs, usize) {
    let fs = wal_store();
    let floor = state(&arc(&fs), dir()).log_number;
    let segs: Vec<_> = wal_segments(&fs)
        .into_iter()
        .filter(|s| s.0 >= floor)
        .collect();
    assert!(
        segs.len() >= 3,
        "test bug: segments at or above the floor {floor:#x}: {:?}",
        segs.iter().map(|s| s.0).collect::<Vec<_>>()
    );
    let (_, seg, orig) = segs[segs.len() / 2].clone();
    let recs = wal_records(&orig);
    assert!(
        recs.len() >= 4,
        "test bug: {seg} holds {} records",
        recs.len()
    );
    let (a, b) = recs[recs.len() / 2];
    let first_lost = zz_key_in(&orig[a..b])
        .unwrap_or_else(|| panic!("test bug: the damaged record of {seg} holds no zz key"));
    assert!(
        first_lost > 0 && first_lost < PUTS as usize,
        "test bug: the damaged record holds zz{first_lost}"
    );
    flip(&*arc(&fs), &wal_dir().join(&seg), ((a + b) / 2) as u64);
    (fs, first_lost)
}

/// A fork of `s` after a repair whose first post-commit `sync_dir(wal/)`
/// after a removal from `wal/` fails natively in `SimFs` (its pending
/// operations dropped: fsyncgate). The repair must return `Ok`.
fn repair_with_native_wal_sync_eio(s: &SimFs, ctx: &str) -> SimFs {
    let fs = s.fork();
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
    eprintln!(
        "{ctx}: not_moved {:?}; wal/ {:?}",
        rep.not_moved,
        wal_list(&fs)
    );
    fs
}

/// One run of test 3; every violation.
fn rv9_c_case(
    s: &SimFs,
    first_lost: usize,
    kind: CrashKind,
    seed: u64,
    ctx: &str,
) -> Result<(), String> {
    let fs = repair_with_native_wal_sync_eio(s, ctx);
    let db = Db::open(arc(&fs), dir(), opts())
        .unwrap_or_else(|e| panic!("{ctx}: a strict open after the repair fails: {e}"));
    for i in 0..PUTS_C {
        db.put(&yy(i), &yy_value())
            .unwrap_or_else(|e| panic!("{ctx}: put yy{i}: {e}"));
    }
    db.sync_wal()
        .unwrap_or_else(|e| panic!("{ctx}: sync_wal of the yy puts: {e}"));
    assert_eq!(
        count(&yy_present(&db, PUTS_C, ctx)),
        PUTS_C as usize,
        "test bug: {ctx}: the yy puts do not read before the crash"
    );
    let img = fs.crash(kind, &mut SimRng::new(7 + seed));
    drop(db);
    let listing = wal_list(&img);
    eprintln!("{ctx}: wal/ after the crash {listing:?}");
    let mut bad = Vec::new();
    match Db::open(arc(&img.fork()), dir(), opts()) {
        Err(e) => bad.push(format!("a strict open of the image fails: {e}")),
        Ok(db) => {
            let n = count(&yy_present(&db, PUTS_C, ctx));
            if n != PUTS_C as usize {
                bad.push(format!(
                    "a strict open of the image reads {n} of {PUTS_C} acknowledged, synced yy keys"
                ));
            }
        }
    }
    let r1 = match repair(arc(&img), dir(), &rebuild()) {
        Ok(r) => r,
        Err(e) => {
            bad.push(format!("the rebuild_manifest repair returned Err: {e:?}"));
            return Err(format!(
                "{} (wal/ before the rebuild {listing:?})",
                bad.join("; ")
            ));
        }
    };
    let db = match Db::open(arc(&img), dir(), opts()) {
        Ok(db) => db,
        Err(e) => {
            bad.push(format!("a strict open after the rebuild fails: {e}"));
            return Err(format!(
                "{} (wal/ before the rebuild {listing:?})",
                bad.join("; ")
            ));
        }
    };
    let yy = yy_present(&db, PUTS_C, ctx);
    let zz = zz_present(&db, ctx);
    drop(db);
    if count(&yy) != PUTS_C as usize {
        bad.push(format!(
            "{} of {PUTS_C} acknowledged, synced yy keys written after the repair read after \
             the rebuild (first missing yy{})",
            count(&yy),
            yy.iter().position(|b| !*b).unwrap_or_default()
        ));
    }
    let past: Vec<usize> = (first_lost..PUTS as usize).filter(|&i| zz[i]).collect();
    if !past.is_empty() {
        bad.push(format!(
            "{} zz keys at or past the damaged record's zz{first_lost} read (first {:?}): \
             records from past the damage were replayed",
            past.len(),
            &past[..past.len().min(4)]
        ));
    }
    let below_missing = (0..first_lost).filter(|&i| !zz[i]).count();
    if below_missing > 0 {
        bad.push(format!(
            "{below_missing} zz keys below the damaged record's zz{first_lost} (in the committed \
             repair's tables) do not read"
        ));
    }
    if bad.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{} (wal/ before the rebuild {listing:?}; rebuild report: records_merged {}, \
             bytes_lost {}, lost() {})",
            bad.join("; "),
            r1.wal.records_merged,
            r1.wal.bytes_lost,
            r1.lost()
        ))
    }
}

#[test]
fn acked_writes_after_a_repair_survive_a_rebuild() {
    let what = "rv9_c (Middle store; native SyncDir EIO after a removal in repair's pass, open, \
                200 synced yy puts, crash, rebuild_manifest repair)";
    let (s, first_lost) = middle_store();
    let mut failed = Vec::new();
    let mut cases = 0;
    for seed in seeds(DEFAULT_SEEDS) {
        for kind in [CrashKind::PowerLoss, CrashKind::Process] {
            cases += 1;
            let ctx = format!("seed {seed}, {kind:?}: {what}");
            if let Err(m) = rv9_c_case(&s, first_lost, kind, seed, &ctx) {
                eprintln!("{ctx} FAILED: {m}");
                failed.push(format!("seed {seed}, {kind:?}: {m}"));
            }
        }
    }
    assert!(
        failed.is_empty(),
        "{what}: {} of {cases} cases failing (§25 M2: after a boundary stop, records on \
         segments after the boundary are kept; replay one with GLUON_CRASH_SEED=n):\n{}",
        failed.len(),
        failed.join("\n")
    );
}

// ─────────────────────────────── 4. L1, rv9_d ───────────────────────────────

#[test]
fn segments_a_boundary_stop_discards_are_kept() {
    let what = "rv9_d (a middle segment truncated; rebuild_manifest repair; crash after the \
                commit; open)";
    let fs = wal_store();
    let floor = state(&arc(&fs), dir()).log_number;
    let segs: Vec<_> = wal_segments(&fs)
        .into_iter()
        .filter(|s| s.0 >= floor)
        .collect();
    assert!(
        segs.len() >= 3,
        "test bug: segments at or above the floor {floor:#x}: {:?}",
        segs.iter().map(|s| s.0).collect::<Vec<_>>()
    );
    let m = segs.len() / 2;
    let (_, name, bytes) = segs[m].clone();
    assert!(
        bytes.len() > 100,
        "test bug: {name} holds {} B",
        bytes.len()
    );
    let path = wal_dir().join(&name);
    fs.remove(&path).expect("test: remove");
    put_file(&fs, &path, &bytes[..bytes.len() - 100]);
    let mut failed = Vec::new();
    let mut cases = 0;
    for seed in seeds(DEFAULT_SEEDS) {
        for kind in [CrashKind::Process, CrashKind::PowerLoss] {
            cases += 1;
            let ctx = format!("seed {seed}, {kind:?}: {what}");
            let img = crash_after_commit(&fs, &rebuild(), kind, seed, &ctx);
            eprintln!("{ctx}: wal/ after the crash {:?}", wal_list(&img));
            if let Err(e) = Db::open(arc(&img), dir(), opts()) {
                eprintln!("{ctx} FAILED: open after the crash: {e}");
                failed.push(format!("{ctx}: a strict open after the crash fails: {e}"));
                continue;
            }
            let listing = wal_list(&img);
            eprintln!("{ctx}: wal/ after the open {listing:?}");
            let gone: Vec<&String> = segs[..m]
                .iter()
                .filter(|(_, n, b)| lost_holding(&img, b).is_none() && !listing.contains(n))
                .map(|(_, n, _)| n)
                .collect();
            if !gone.is_empty() {
                eprintln!("{ctx} FAILED: gone {gone:?}");
                failed.push(format!(
                    "{ctx}: the segments {gone:?}, holding intact WAL records the repair \
                     discarded, are neither in wal/ nor in lost/ (wal/ {listing:?})"
                ));
            }
        }
    }
    assert!(
        failed.is_empty(),
        "{} of {cases} cases failing (§25 L1: originals are never deleted, §1, §2.6 step 4; \
         replay one with GLUON_CRASH_SEED=n):\n{}",
        failed.len(),
        failed.join("\n")
    );
}
