//! Slice 032, review round 2 follow-up: tests for the four low findings.
//!
//! - L1 (harness): an open that cannot rename `RESERVE.tmp` over a shorter
//!   `RESERVE` for lack of space succeeds with `reserve_missing`, keeping
//!   the old one; `audit_util::reserve_tolerance` accepts that fault as its
//!   case (b), and only on a reserve file.
//! - L2 (harness): `full_disk_util::reserve_matches_report` accepts a
//!   partial `RESERVE` the open kept and reported missing, and nothing else
//!   partial. (The sweep that found it, with a reserve over several chunks,
//!   is `full_disk_reserve.rs`'s
//!   `reserve_crash_sweep_over_release_and_rerun_multi_chunk`.)
//! - L3 (red): a rename onto `CURRENT` that fails before taking effect does
//!   not commit the attempt. The attempt's files (the replay's L0 table,
//!   its manifest) are removed, not left behind for the rerun to move to
//!   `lost/`: with `StorageFull` (released and rerun) and with EIO (the
//!   open fails). The rename that completes and then fails is review round
//!   1's finding 2, `full_disk_review1.rs`, unchanged.
//! - L4 (red): a failed rename into `lost/` after earlier ones of the same
//!   call succeeded still records the names already moved, so the report
//!   of the rerun names every file the open set aside: for stray tables
//!   and for damaged WAL segments.
//! - Damaged WAL segments are never deleted (maintainer ruling on review
//!   round 2: a pre-existing medium finding, fixed here). An open that
//!   installs its manifest and then fails, or loses power, before it has
//!   set the damaged segments aside must not leave them to the next open
//!   as off-chain garbage: at every point each damaged segment's bytes are
//!   in `wal/` or `lost/`, and after the next open they are in `lost/`
//!   exactly once.
//!
//! Seeds: `GLUON_AUDIT_SEEDS` (default as each test says),
//! `GLUON_AUDIT_SEED=n` replays one. A failure names its seed.

mod audit_util;
mod full_disk_util;

use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use audit_util::{FaultPlan, ReserveTolerance, Target, open_ops, reserve_tolerance, wal_records};
use full_disk_util::*;
use gluon_storage::Options;
use gluon_storage::budget::{MIN_MEMORY_BUDGET, MIN_METADATA_BYTES, background_reserve};
use gluon_storage::db::{Background, RecoveryReport};
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimOp, SimRng};

fn no_paranoid(mut o: Options) -> Options {
    o.paranoid_checks = false;
    o
}

fn plant(fs: &SimFs, path: &Path, bytes: &[u8]) {
    let mut f = fs.create(path).unwrap();
    f.append(bytes).unwrap();
    f.sync().unwrap();
    drop(f);
    fs.sync_dir(path.parent().unwrap()).unwrap();
}

fn lost_dir() -> PathBuf {
    dir().join("lost")
}

fn lost_names(fs: &SimFs) -> Vec<String> {
    let mut v = fs.list(&lost_dir()).unwrap_or_default();
    v.sort();
    v
}

// ---------------------------------------------------------------------------
// L1: StorageFull on the rename of RESERVE.tmp over RESERVE

/// The short reserve's size.
const OLD: u64 = R / 2;

/// Review round 2, L1: a durable `RESERVE` of `OLD` zeros, an open with
/// `reserve_bytes = R`, and `StorageFull` on the rename of `RESERVE.tmp`
/// over `RESERVE` (the disk has space; only that rename fails). The open
/// succeeds with `reserve_missing` and not `reserve_released`; the old
/// reserve is held, in the running image and after a power loss; no
/// `RESERVE.tmp` is left; and the crash harnesses' tolerance check
/// (`audit_util::reserve_tolerance`) takes the fault as case (b), missing.
/// Green on the engine of `4218792`; it guards the harness.
#[test]
fn a_storage_full_rename_of_reserve_tmp_keeps_the_old_reserve() {
    let fs = SimFs::new();
    let db = open(&fs, opts(0)).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 20, 100);
    db.close().unwrap();
    plant(&fs, &reserve_path(), &vec![0u8; OLD as usize]);

    let fired: Arc<Mutex<Option<PathBuf>>> = Arc::default();
    let f = Arc::clone(&fired);
    fs.fail_next(
        SimOp::Rename,
        move |p: &Path| {
            let yes = p == reserve_tmp_path();
            if yes {
                *f.lock().unwrap() = Some(p.to_path_buf());
            }
            yes
        },
        io::ErrorKind::StorageFull,
        1,
    );
    let rec = RecFs::new(fs.clone());
    let r = open_on(rec.arc(), opts(R));
    assert_eq!(
        fs.faults_fired(),
        1,
        "fixture: the open never renamed RESERVE.tmp"
    );
    fs.clear_faults();
    let db = r.unwrap_or_else(|e| {
        panic!("an open that cannot rename RESERVE.tmp for lack of space must succeed: {e:?}")
    });
    let rep = db.recovery_report();
    assert!(
        rep.reserve_missing && !rep.reserve_released,
        "want reserve_missing and not reserve_released: {rep:?}"
    );
    check_acked(&db, &m, None).unwrap();
    old_reserve_held(&fs, OLD).unwrap_or_else(|e| panic!("after the open: {e}"));
    assert_eq!(
        reserve_files(&fs),
        vec![RESERVE_NAME.to_string()],
        "only the old RESERVE may be left"
    );
    reserve_matches_report(&fs, &db, R).unwrap_or_else(|e| panic!("after the open: {e}"));
    let log = rec.take();
    let removed = log
        .iter()
        .position(|r| *r == Rec::Remove(reserve_tmp_path()))
        .unwrap_or_else(|| panic!("RESERVE.tmp was never removed: {log:?}"));
    assert!(
        log[removed..].contains(&Rec::SyncDir(dir().to_path_buf())),
        "no sync_dir({DIR}) after removing RESERVE.tmp: {log:?}"
    );

    // The harness's tolerance: case (b).
    let plan = FaultPlan {
        op: SimOp::Rename,
        target: Target::Any,
        kind: io::ErrorKind::StorageFull,
        skip: 0,
    };
    let on = fired.lock().unwrap().clone();
    assert_eq!(
        on,
        Some(reserve_tmp_path()),
        "fixture: fired on RESERVE.tmp"
    );
    assert_eq!(
        reserve_tolerance(&plan, on.as_deref(), dir(), &rep),
        Some(ReserveTolerance::Missing),
        "reserve_tolerance must take a StorageFull rename of RESERVE.tmp as case (b): {rep:?}"
    );
    drop(db);

    for_each_seed(
        "a_storage_full_rename_of_reserve_tmp_keeps_the_old_reserve",
        4,
        |seed| {
            let img = fs
                .fork()
                .crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
            old_reserve_held(&img, OLD).unwrap_or_else(|e| panic!("after a power loss: {e}"));
            assert!(
                !img.exists(&reserve_tmp_path()),
                "RESERVE.tmp is back after a power loss"
            );
            let db = open(&img, opts(R)).unwrap_or_else(|e| panic!("open with space: {e:?}"));
            let rep = db.recovery_report();
            assert!(!rep.reserve_missing && !rep.reserve_released, "{rep:?}");
            reserve_is_full_size(&img, R).unwrap_or_else(|e| panic!("open with space: {e}"));
            check_acked(&db, &m, None).unwrap();
        },
    );
}

/// Review round 2, L1, the rule alone: case (b) takes a `StorageFull`
/// rename only when it fired on a reserve file (`RESERVE` or
/// `RESERVE.tmp`) and the report says `reserve_missing` and not
/// `reserve_released`; never an EIO rename.
#[test]
fn reserve_tolerance_takes_a_rename_as_missing_only_on_a_reserve_file() {
    let plan = |kind| FaultPlan {
        op: SimOp::Rename,
        target: Target::Any,
        kind,
        skip: 0,
    };
    let full = plan(io::ErrorKind::StorageFull);
    let mut missing = RecoveryReport::default();
    missing.reserve_missing = true;
    let mut released = RecoveryReport::default();
    released.reserve_released = true;
    let mut both = RecoveryReport::default();
    both.reserve_missing = true;
    both.reserve_released = true;
    let none = RecoveryReport::default();
    let tmp = reserve_tmp_path();
    let res = reserve_path();
    let current = dir().join("CURRENT");
    type Case<'a> = (
        &'a str,
        &'a FaultPlan,
        Option<&'a Path>,
        &'a RecoveryReport,
        Option<ReserveTolerance>,
    );
    let cases: Vec<Case<'_>> = vec![
        (
            "RESERVE.tmp, missing",
            &full,
            Some(&tmp),
            &missing,
            Some(ReserveTolerance::Missing),
        ),
        (
            "RESERVE, missing",
            &full,
            Some(&res),
            &missing,
            Some(ReserveTolerance::Missing),
        ),
        ("CURRENT, missing", &full, Some(&current), &missing, None),
        ("not fired, missing", &full, None, &missing, None),
        (
            "RESERVE.tmp, nothing reported",
            &full,
            Some(&tmp),
            &none,
            None,
        ),
        (
            "CURRENT, released",
            &full,
            Some(&current),
            &released,
            Some(ReserveTolerance::Released),
        ),
        (
            "RESERVE.tmp, released and missing",
            &full,
            Some(&tmp),
            &both,
            Some(ReserveTolerance::Released),
        ),
    ];
    let mut failures = Vec::new();
    for (what, p, on, rep, want) in cases {
        let got = reserve_tolerance(p, on, dir(), rep);
        if got != want {
            failures.push(format!("{what}: got {got:?}, want {want:?}"));
        }
    }
    let eio = plan(io::ErrorKind::Other);
    let got = reserve_tolerance(&eio, Some(&tmp), dir(), &missing);
    if got.is_some() {
        failures.push(format!(
            "EIO on RESERVE.tmp, missing: got {got:?}, want None"
        ));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ---------------------------------------------------------------------------
// L2: the RESERVE check accepts a partial file reported missing

/// Review round 2, L2, canary for [`reserve_agrees`] (the check behind
/// `reserve_matches_report`): absent passes only with `reserve_missing`;
/// full size only without it; a partial, non-empty file only with it; an
/// empty file, a longer one or a non-zero byte never.
#[test]
fn canary_the_reserve_check_takes_a_partial_file_only_when_reported_missing() {
    let fs = SimFs::new();
    fs.create_dir_all(dir()).unwrap();
    let set = |len: usize, byte: u8| {
        let _ = fs.remove(&reserve_path());
        let mut f = fs.create(&reserve_path()).unwrap();
        f.append(&vec![byte; len]).unwrap();
        f.sync().unwrap();
    };
    let mut failures = Vec::new();
    let mut check = |what: &str, missing: bool, ok: bool| {
        let got = reserve_agrees(&fs, 100, missing);
        if got.is_ok() != ok {
            failures.push(format!(
                "{what}, reserve_missing = {missing}: got {got:?}, want {}",
                if ok { "Ok" } else { "Err" }
            ));
        }
    };
    check("absent", true, true);
    check("absent", false, false);
    set(100, 0);
    check("full size", false, true);
    check("full size", true, false);
    set(99, 0);
    check("partial", true, true);
    check("partial", false, false);
    set(1, 0);
    check("one byte", true, true);
    set(0, 0);
    check("empty", true, false);
    check("empty", false, false);
    set(101, 0);
    check("longer", true, false);
    check("longer", false, false);
    set(50, 1);
    check("partial, non-zero", true, false);
    set(100, 1);
    check("full size, non-zero", false, false);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ---------------------------------------------------------------------------
// L3: a rename onto CURRENT that fails before taking effect

/// The first session's options: 8 MiB memtables, two sealed, 1 MiB WAL
/// segments, `Manual` so nothing flushes (as `tests/memory_budget_replay.rs`).
fn big() -> Options {
    let mut o = opts(R);
    o.memtable_bytes = 8 << 20;
    o.max_imms = 2;
    o.wal_segment_bytes = 1 << 20;
    o.block_bytes = 4096;
    o.table_bytes = 4 << 20;
    o.block_cache_bytes = 0;
    o.background = Background::Manual;
    o
}

/// The reopen's: 64 KiB memtables, one sealed, and a block cache that
/// leaves metadata its 16 MiB floor, so that the replay of [`big`]'s log
/// flushes to L0.
fn small() -> Options {
    let mut o = big();
    o.memtable_bytes = 64 << 10;
    o.max_imms = 1;
    o.memory_budget = MIN_MEMORY_BUDGET;
    o.block_cache_bytes = MIN_MEMORY_BUDGET
        - (128 << 10)
        - background_reserve(&o)
        - gluon_storage::budget::decoder_pool_bytes(&o)
        - MIN_METADATA_BYTES;
    o
}

/// A closed store with a full-size `RESERVE` (`R`) and about 20 MiB of
/// acknowledged writes, none flushed: all in the WAL, which an open with
/// [`small`] replays into L0.
fn store_with_a_long_log() -> (SimFs, Model) {
    let o = big();
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut m = Model::new();
    let goal = 2 * o.memtable_bytes as u64 + (4 << 20);
    let mut i = 0u64;
    while db.shape().imms < 2 || db.memory_usage().memtables.live < goal {
        let mut b = gluon_storage::WriteBatch::new();
        for _ in 0..16 {
            let (k, v) = (key("k", i), value("k", i, 1000));
            b.put(&k, &v);
            m.insert(k, v);
            i += 1;
        }
        db.write(&b, false).unwrap();
    }
    db.sync_wal().unwrap();
    assert_eq!(
        db.shape().tables.iter().sum::<usize>(),
        0,
        "fixture: no table"
    );
    db.close().unwrap();
    reserve_is_full_size(&fs, R).unwrap_or_else(|e| panic!("fixture: {e}"));
    (fs, m)
}

fn is_table_path(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "gtb")
}

fn is_manifest_path(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with("MANIFEST-"))
}

/// What one open through [`failing_current_rename`] recorded: the calls
/// before the failed rename onto `CURRENT` (the first attempt), and those
/// after it.
struct Split {
    first: Vec<Rec>,
    rest: Vec<Rec>,
}

impl Split {
    /// The files the first attempt created (in creation order), a table
    /// (slice RPR-1: created as `build-{n}.gtb`) under its final name.
    fn created(&self) -> Vec<PathBuf> {
        self.first
            .iter()
            .filter_map(|r| match r {
                Rec::Create(p) => Some(
                    self.first
                        .iter()
                        .find_map(|r| match r {
                            Rec::Rename(from, to) if from == p && is_table_path(p) => {
                                Some(to.clone())
                            }
                            _ => None,
                        })
                        .unwrap_or_else(|| p.clone()),
                ),
                _ => None,
            })
            .collect()
    }
}

/// Opens the store on `fs` with `o` through a wrapper whose first rename
/// onto `CURRENT` returns an error of `kind` without renaming: it fails
/// before taking effect. Returns the open's result and what it did.
fn failing_current_rename(
    fs: &SimFs,
    o: Options,
    kind: io::ErrorKind,
) -> (gluon_storage::Result<gluon_storage::Db>, Split) {
    let rec = RecFs::new(fs.clone());
    let first: Arc<Mutex<Option<Vec<Rec>>>> = Arc::default();
    let armed = Arc::new(AtomicBool::new(true));
    let (r2, f2, a2) = (rec.clone(), Arc::clone(&first), Arc::clone(&armed));
    let current = dir().join("CURRENT");
    let hook: Arc<RenameHook> = Arc::new(move |inner: &dyn Fs, from: &Path, to: &Path| {
        if to == current && a2.swap(false, Ordering::SeqCst) {
            *f2.lock().unwrap() = Some(r2.take());
            return Err(io::Error::new(
                kind,
                "the rename onto CURRENT failed before taking effect",
            ));
        }
        inner.rename(from, to)
    });
    let fwd = Fwd {
        inner: rec.arc(),
        hook: Some(hook),
    };
    let r = open_on(Arc::new(fwd), o);
    let first = first
        .lock()
        .unwrap()
        .take()
        .expect("fixture: the open never renamed onto CURRENT");
    (
        r,
        Split {
            first,
            rest: rec.take(),
        },
    )
}

/// The first attempt's tables and manifests that are still on `fs` (in
/// `dir` or moved to `lost/`), by the calls recorded after its failure:
/// each one must be removed (`Rec::Remove` of its path) before anything
/// creates that path again, and never renamed.
fn first_attempt_files_left(split: &Split) -> Vec<String> {
    let mut left = Vec::new();
    for p in split
        .created()
        .into_iter()
        .filter(|p| is_table_path(p) || is_manifest_path(p))
    {
        let mut fate = None;
        for r in &split.rest {
            match r {
                Rec::Remove(q) if *q == p => {
                    fate = Some(Ok(()));
                    break;
                }
                Rec::Create(q) if *q == p => {
                    fate = Some(Err("created again before it was removed".to_string()));
                    break;
                }
                Rec::Rename(from, to) if *from == p => {
                    fate = Some(Err(format!("renamed to {}", to.display())));
                    break;
                }
                _ => {}
            }
        }
        match fate {
            Some(Ok(())) => {}
            Some(Err(why)) => left.push(format!("{}: {why}", p.display())),
            None => left.push(format!("{}: never removed", p.display())),
        }
    }
    left
}

/// Review round 2, L3 (a): the rename onto `CURRENT` returns `StorageFull`
/// without renaming, in an open whose replay flushes the WAL into an L0
/// table. `CURRENT` still names the old manifest, so the attempt did not
/// commit: the open removes the files it created (its L0 table, its
/// manifest), releases `RESERVE` and reruns. It succeeds with
/// `reserve_released`; no table or manifest of the first attempt is left
/// in `dir` or moved to `lost/` (by the recorded calls: each is removed,
/// none renamed); `lost/` holds nothing; and every acknowledged write is
/// there, after the open and after a power loss.
#[test]
fn a_storage_full_rename_onto_current_that_did_not_take_effect_leaves_no_files() {
    let (fs, m) = store_with_a_long_log();
    let (r, split) = failing_current_rename(&fs, small(), io::ErrorKind::StorageFull);
    let created = split.created();
    assert!(
        created.iter().any(|p| is_table_path(p)),
        "fixture: the first attempt's replay flushed no table: {created:?}"
    );
    assert!(
        created.iter().any(|p| is_manifest_path(p)),
        "fixture: the first attempt created no manifest: {created:?}"
    );
    let db = r.unwrap_or_else(|e| {
        panic!("a StorageFull rename onto CURRENT is out of space; the open must rerun: {e:?}")
    });
    let rep = db.recovery_report();
    assert!(rep.reserve_released, "want reserve_released: {rep:?}");
    let left = first_attempt_files_left(&split);
    assert!(
        left.is_empty(),
        "files of the first attempt (whose rename onto CURRENT failed before taking effect) \
         left behind:\n- {}",
        left.join("\n- ")
    );
    assert!(
        lost_names(&fs).is_empty() && rep.lost_files.is_empty(),
        "nothing of this store belongs in lost/: lost/ = {:?}, report {rep:?}",
        lost_names(&fs)
    );
    let tables_in_dir = fs
        .list(dir())
        .unwrap()
        .iter()
        .filter(|n| n.ends_with(".gtb"))
        .count();
    assert_eq!(
        tables_in_dir,
        db.shape().tables.iter().sum::<usize>(),
        "every table in {DIR} is one of the version's"
    );
    reserve_is_full_size(&fs, R).unwrap_or_else(|e| panic!("after the rerun: {e}"));
    check_acked(&db, &m, None).unwrap_or_else(|e| panic!("after the rerun: {e}"));
    drop(db);
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(3));
    let db = open(&img, small()).unwrap_or_else(|e| panic!("open after a power loss: {e:?}"));
    check_acked(&db, &m, None).unwrap_or_else(|e| panic!("after a power loss: {e}"));
    assert!(lost_names(&img).is_empty(), "lost/ after a power loss");
}

/// Review round 2, L3 (c): the same, with EIO: the rename onto `CURRENT`
/// fails before taking effect, and the open fails with it. The attempt did
/// not commit, so it removes every file it created and did not rename away
/// (its L0 table, its manifest, `CURRENT.tmp`, its new WAL segment):
/// none of them is on the file system after the open. `CURRENT` still
/// names the old manifest, `RESERVE` is whole, and the next open, in the
/// same boot and after a power loss, succeeds with every acknowledged
/// write and nothing in `lost/`.
#[test]
fn an_eio_rename_onto_current_that_did_not_take_effect_removes_the_attempts_files() {
    let (fs, m) = store_with_a_long_log();
    let current_before = fs.read_all(&dir().join("CURRENT")).unwrap();
    let (r, split) = failing_current_rename(&fs, small(), io::ErrorKind::Other);
    let created = split.created();
    assert!(
        created.iter().any(|p| is_table_path(p)),
        "fixture: the first attempt's replay flushed no table: {created:?}"
    );
    assert!(
        r.is_err(),
        "an EIO rename onto CURRENT must fail the open, got {:?}",
        r.as_ref().map(|db| db.recovery_report())
    );
    drop(r);
    assert_eq!(
        fs.read_all(&dir().join("CURRENT")).unwrap(),
        current_before,
        "fixture: CURRENT changed"
    );
    let left: Vec<&PathBuf> = created.iter().filter(|p| fs.exists(p)).collect();
    assert!(
        left.is_empty(),
        "files the failed attempt created are left behind (its rename onto CURRENT failed \
         before taking effect, so it did not commit): {left:?}"
    );
    assert!(lost_names(&fs).is_empty(), "lost/: {:?}", lost_names(&fs));
    reserve_is_full_size(&fs, R).unwrap_or_else(|e| panic!("after the failed open: {e}"));

    let img = fs.fork();
    let db = open(&img, small()).unwrap_or_else(|e| panic!("the next open: {e:?}"));
    check_acked(&db, &m, None).unwrap_or_else(|e| panic!("the next open: {e}"));
    assert!(lost_names(&img).is_empty(), "lost/ after the next open");
    drop(db);
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(4));
    let db = open(&img, small()).unwrap_or_else(|e| panic!("open after a power loss: {e:?}"));
    check_acked(&db, &m, None).unwrap_or_else(|e| panic!("after a power loss: {e}"));
    assert!(lost_names(&img).is_empty(), "lost/ after a power loss");
}

// ---------------------------------------------------------------------------
// L4: a failed move into lost/ records the names already moved

/// Arms `StorageFull` on the `nth` (1-based) rename into `lost/` on `fs`.
fn fail_nth_rename_into_lost(fs: &SimFs, nth: u64) {
    let seen = AtomicU64::new(0);
    let lost = lost_dir();
    fs.fail_next(
        SimOp::Rename,
        move |p: &Path| p.starts_with(&lost) && seen.fetch_add(1, Ordering::SeqCst) + 1 == nth,
        io::ErrorKind::StorageFull,
        1,
    );
}

/// `names` holds each of `want` exactly once, and nothing else.
fn exactly_once(names: &[String], want: &BTreeSet<String>) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    for n in names {
        if !seen.insert(n.clone()) {
            return Err(format!("{n} named twice in {names:?}"));
        }
    }
    if &seen != want {
        return Err(format!("names {names:?}, want each of {want:?} once"));
    }
    Ok(())
}

/// Review round 2, L4, stray tables: two unreferenced tables (different
/// bytes, so neither is a duplicate of the other) and `StorageFull` on the
/// second rename into `lost/`, after the manifest commit. The first stray
/// is in `lost/` by then; the open releases `RESERVE` and reruns, which
/// moves the second. The open succeeds with `reserve_released`, and
/// `RecoveryReport::lost_files` and `Db::lost_files` name both strays (as
/// they are named in `lost/`), exactly once each.
#[test]
fn a_rerun_after_a_failed_move_into_lost_reports_every_stray_moved() {
    let o = opts(R);
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 30, 100);
    db.close().unwrap();
    reserve_is_full_size(&fs, R).unwrap();
    let strays = ["00000000000000f0.gtb", "00000000000000f1.gtb"];
    for (i, s) in strays.iter().enumerate() {
        plant(
            &fs,
            &dir().join(s),
            format!("stray table {i}, unreferenced").as_bytes(),
        );
    }
    fail_nth_rename_into_lost(&fs, 2);
    let r = open(&fs, o.clone());
    assert_eq!(
        fs.faults_fired(),
        1,
        "fixture: the open made no second rename into lost/"
    );
    fs.clear_faults();
    let db = r.unwrap_or_else(|e| {
        panic!("a StorageFull rename into lost/ is out of space; the open must rerun: {e:?}")
    });
    let rep = db.recovery_report();
    assert!(rep.reserve_released, "fixture: no rerun: {rep:?}");
    let want: BTreeSet<String> = strays.iter().map(|s| s.to_string()).collect();
    let in_lost: BTreeSet<String> = lost_names(&fs).into_iter().collect();
    assert_eq!(in_lost, want, "fixture: both strays are in lost/");
    exactly_once(&rep.lost_files, &want)
        .unwrap_or_else(|e| panic!("RecoveryReport::lost_files after the rerun: {e}"));
    exactly_once(&db.lost_files(), &want)
        .unwrap_or_else(|e| panic!("Db::lost_files after the rerun: {e}"));
    check_acked(&db, &m, None).unwrap();
}

/// A store whose two newest WAL segments each hold one acknowledged
/// record above the manifest's `last_seq` (a reopen with
/// `wal_segment_bytes = 0` rolls the WAL before every write, writing no
/// manifest edit), after a power loss, with a bit of each of their headers
/// flipped. With `paranoid_checks` off, an open recovers the records of the
/// segments below them and moves the two damaged ones to `lost/` (slice
/// 030, ruling 7). Returns the image, the model it recovers, and the
/// damaged segments' names and bytes.
fn two_damaged_segments() -> (SimFs, Model, Vec<(String, Vec<u8>)>) {
    let fs = SimFs::new();
    let db = open(&fs, opts(R)).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "k0-", 3, 100);
    db.close().unwrap();
    let mut rolling = opts(R);
    rolling.wal_segment_bytes = 0;
    let db = open(&fs, rolling).unwrap();
    put_acked(&db, &mut Model::new(), "k1-", 2, 100);
    drop(db);
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(5));
    let wal = dir().join("wal");
    let mut logs: Vec<String> = img
        .list(&wal)
        .unwrap()
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    logs.sort();
    assert!(logs.len() >= 3, "fixture: three segments or more, {logs:?}");
    let mut damaged = Vec::new();
    for name in &logs[logs.len() - 2..] {
        let p = wal.join(name);
        let mut b = img.read_all(&p).unwrap();
        assert_eq!(wal_records(&b).len(), 1, "fixture: one record in {name}");
        b[0x10] ^= 1;
        img.remove(&p).unwrap();
        plant(&img, &p, &b);
        damaged.push((name.clone(), b));
    }
    reserve_is_full_size(&img, R).unwrap_or_else(|e| panic!("fixture: {e}"));
    (img, m, damaged)
}

/// Review round 2, L4, damaged WAL segments: two segments with damaged
/// headers (ruling 7, `paranoid_checks` off) and `StorageFull` on the
/// second rename into `lost/`. The open releases `RESERVE` and reruns, and
/// succeeds with `reserve_released`; `lost/` holds both segments byte for
/// byte, and `damaged_wal`, `lost_files` and `Db::lost_files` name both,
/// exactly once each, as an open without the fault does.
///
/// Recording the name already moved is not enough here: on `4218792` the
/// rerun also deletes the second damaged segment, which the first attempt
/// left in `wal/`. The first attempt's manifest is installed with its new
/// segment, whose header is valid and above the damaged one, so the rerun
/// takes the new segment for the tail and the damaged one for an
/// off-chain segment (garbage), not a damaged one (ruling 7).
#[test]
fn a_rerun_after_a_failed_move_into_lost_reports_every_damaged_segment() {
    let (fs, m, damaged) = two_damaged_segments();
    let o = no_paranoid(opts(R));
    let want: BTreeSet<String> = damaged.iter().map(|(n, _)| n.clone()).collect();

    // Without the fault, on a fork: what a single attempt reports.
    let probe = fs.fork();
    let db = open(&probe, o.clone()).unwrap();
    let base = db.recovery_report();
    exactly_once(&base.damaged_wal, &want)
        .unwrap_or_else(|e| panic!("fixture: a single attempt's damaged_wal: {e}"));
    drop(db);

    fail_nth_rename_into_lost(&fs, 2);
    let r = open(&fs, o.clone());
    assert_eq!(
        fs.faults_fired(),
        1,
        "fixture: the open made no second rename into lost/"
    );
    fs.clear_faults();
    let db = r.unwrap_or_else(|e| {
        panic!("a StorageFull rename into lost/ is out of space; the open must rerun: {e:?}")
    });
    let rep = db.recovery_report();
    assert!(rep.reserve_released, "fixture: no rerun: {rep:?}");
    let mut failures = Vec::new();
    for (name, bytes) in &damaged {
        match fs.read_all(&lost_dir().join(name)) {
            Ok(b) if b == *bytes => {}
            Ok(b) => failures.push(format!("lost/{name} holds {} B of other bytes", b.len())),
            Err(e) => failures.push(format!(
                "damaged segment {name} is not in lost/ ({e}); lost/ = {:?}, wal/ = {:?}",
                lost_names(&fs),
                fs.list(&dir().join("wal")).unwrap_or_default()
            )),
        }
    }
    for (what, names) in [
        ("damaged_wal", rep.damaged_wal.clone()),
        ("lost_files", rep.lost_files.clone()),
        ("Db::lost_files", db.lost_files()),
    ] {
        if let Err(e) = exactly_once(&names, &want) {
            failures.push(format!("{what} after the rerun: {e}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    check_acked(&db, &m, None).unwrap();
}

// ---------------------------------------------------------------------------
// Damaged WAL segments are never deleted (ruling on review round 2)

/// The names of the files directly in `d` on `fs` that hold exactly
/// `bytes`.
fn holders(fs: &SimFs, d: &Path, bytes: &[u8]) -> Vec<String> {
    let mut v: Vec<String> = fs
        .list(d)
        .unwrap_or_default()
        .into_iter()
        .filter(|n| fs.read_all(&d.join(n)).ok().as_deref() == Some(bytes))
        .collect();
    v.sort();
    v
}

/// Arms one EIO on the first `Rename` or `Remove` of a damaged segment's
/// original path in `wal/`, whichever the open makes first: today's open
/// renames it into `lost/`, the fixed one removes it once its copy is in
/// `lost/`; both after the manifest commit. The fault on the other op stays
/// armed but never fires (a shared flag) until `clear_faults`.
fn fail_first_move_or_removal(fs: &SimFs, damaged: &[(String, Vec<u8>)]) {
    let wal = dir().join("wal");
    let paths: Arc<Vec<PathBuf>> = Arc::new(damaged.iter().map(|(n, _)| wal.join(n)).collect());
    let fired = Arc::new(AtomicBool::new(false));
    for op in [SimOp::Rename, SimOp::Remove] {
        let (paths, fired) = (Arc::clone(&paths), Arc::clone(&fired));
        fs.fail_next(
            op,
            move |p: &Path| paths.iter().any(|d| d == p) && !fired.swap(true, Ordering::SeqCst),
            io::ErrorKind::Other,
            1,
        );
    }
}

/// Ruling on review round 2, no rerun: two damaged segments (ruling 7,
/// `paranoid_checks` off) and EIO on the open's first rename or removal of
/// one of them, after its manifest commit (`CURRENT` changed), so the open
/// fails. The next plain open, in the same boot, succeeds; each damaged
/// segment's exact bytes are in `lost/`, in exactly one file; that file is
/// named exactly once in the next open's `damaged_wal` (and so once in its
/// `lost_files`); and `wal/` no longer holds them.
#[test]
fn damaged_segments_survive_an_open_that_fails_after_its_commit() {
    let (fs, m, damaged) = two_damaged_segments();
    let o = no_paranoid(opts(R));
    let current_before = fs.read_all(&dir().join("CURRENT")).unwrap();
    fail_first_move_or_removal(&fs, &damaged);
    let r = open(&fs, o.clone());
    assert_eq!(
        fs.faults_fired(),
        1,
        "fixture: the open never renamed or removed a damaged segment"
    );
    fs.clear_faults();
    assert!(
        r.is_err(),
        "fixture: the open must fail with the EIO, got {:?}",
        r.as_ref().map(|db| db.recovery_report())
    );
    drop(r);
    assert_ne!(
        fs.read_all(&dir().join("CURRENT")).unwrap(),
        current_before,
        "fixture: the fault must fire after the manifest commit"
    );
    let wal = dir().join("wal");
    let mut failures = Vec::new();
    for (name, bytes) in &damaged {
        if holders(&fs, &wal, bytes).is_empty() && holders(&fs, &lost_dir(), bytes).is_empty() {
            failures.push(format!(
                "after the failed open, damaged segment {name}'s bytes are in neither wal/ nor lost/"
            ));
        }
    }

    let db = open(&fs, o.clone()).unwrap_or_else(|e| panic!("the next open: {e:?}"));
    let rep = db.recovery_report();
    let wal_names = fs.list(&wal).unwrap_or_default();
    for (name, bytes) in &damaged {
        if !holders(&fs, &wal, bytes).is_empty() || wal_names.contains(name) {
            failures.push(format!(
                "damaged segment {name} is still in wal/ after the next open"
            ));
        }
        let in_lost = holders(&fs, &lost_dir(), bytes);
        if in_lost.len() != 1 {
            failures.push(format!(
                "damaged segment {name}: {} file(s) in lost/ hold its bytes ({in_lost:?}), want 1; \
                 lost/ = {:?}, wal/ = {wal_names:?}",
                in_lost.len(),
                lost_names(&fs)
            ));
            continue;
        }
        let held = &in_lost[0];
        for (what, names) in [
            ("damaged_wal", &rep.damaged_wal),
            ("lost_files", &rep.lost_files),
        ] {
            let n = names.iter().filter(|x| *x == held).count();
            if n != 1 {
                failures.push(format!(
                    "damaged segment {name} (lost/{held}): named {n} time(s) in the next open's \
                     {what} {names:?}, want once"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    check_acked(&db, &m, None).unwrap();
}

const ENDS: [&str; 3] = ["PowerLoss", "Process", "ProcessThenPowerLoss"];

fn end_image(img: &SimFs, end: &str, rng: &mut SimRng) -> SimFs {
    match end {
        "PowerLoss" => img.crash(CrashKind::PowerLoss, rng),
        "Process" => img.crash(CrashKind::Process, rng),
        _ => img
            .crash(CrashKind::Process, rng)
            .crash(CrashKind::PowerLoss, rng),
    }
}

/// Ruling on review round 2, crash sweep: power is cut at every mutating op
/// of an open that finds two damaged segments (`paranoid_checks` off), and
/// each cut is ended in each crash kind (power loss, process crash, process
/// crash then power loss), for 2 seeds (`GLUON_AUDIT_SEEDS`). After each
/// cut, every damaged segment's exact bytes are in a file in `wal/` or in
/// `lost/`. The next open succeeds and holds every acknowledged write, and
/// then each damaged segment's bytes are in `lost/`, in exactly one file.
/// Every failing cut is listed.
#[test]
fn damaged_segments_survive_a_power_cut_anywhere_in_the_open() {
    let (fs, m, damaged) = two_damaged_segments();
    let o = no_paranoid(opts(R));
    let total = open_ops(&fs, |f| open(f, o.clone()).is_ok());
    assert!(total > 0, "fixture: the open writes");
    let wal = dir().join("wal");
    for_each_seed(
        "damaged_segments_survive_a_power_cut_anywhere_in_the_open",
        2,
        |seed| {
            let mut rng = SimRng::new(seed ^ 0xDA3A);
            let mut failures = Vec::new();
            for n in 0..total {
                for end in ENDS {
                    let ctx = format!("cut after {n} of {total} ops, {end}");
                    let img = fs.fork();
                    img.cut_power_after(n);
                    let res = open(&img, o.clone());
                    assert!(img.is_powered_off(), "{ctx}: fixture: the cut did not land");
                    drop(res);
                    let img = end_image(&img, end, &mut rng);
                    for (name, bytes) in &damaged {
                        if holders(&img, &wal, bytes).is_empty()
                            && holders(&img, &lost_dir(), bytes).is_empty()
                        {
                            failures.push(format!(
                                "{ctx}: damaged segment {name}'s bytes are in neither wal/ nor lost/"
                            ));
                        }
                    }
                    let db = match open(&img, o.clone()) {
                        Ok(db) => db,
                        Err(e) => {
                            failures.push(format!("{ctx}: the next open failed: {e:?}"));
                            continue;
                        }
                    };
                    if let Err(e) = check_acked(&db, &m, None) {
                        failures.push(format!("{ctx}: {e}"));
                    }
                    for (name, bytes) in &damaged {
                        let in_lost = holders(&img, &lost_dir(), bytes);
                        if in_lost.len() != 1 {
                            failures.push(format!(
                                "{ctx}: after the next open, {} file(s) in lost/ hold damaged \
                                 segment {name}'s bytes ({in_lost:?}), want 1",
                                in_lost.len()
                            ));
                        }
                    }
                }
            }
            assert!(
                failures.is_empty(),
                "{} failure(s):\n{}",
                failures.len(),
                failures.join("\n")
            );
        },
    );
}
