//! Slice 032, review round 1: tests for the accepted findings that need a
//! file of their own (findings 4 and 5 are in `full_disk_impl.rs`).
//!
//! - Finding 2, the commit point: a rename onto `CURRENT` that completes and
//!   still returns an error (a non-idempotent rename retried over NFS
//!   returns ENOENT) has installed the new manifest. The failed open must
//!   not remove the files `CURRENT` now names.
//! - Finding 3: a damaged WAL tail that an open copied into `lost/`
//!   (`paranoid_checks` off) keeps that copy, byte for byte, when the open
//!   then fails before its manifest commit.
//! - Finding 6: a read-only open through a forwarding `Fs` creates no
//!   `LOCK` (`StdFs`); through a wrapper that does not override
//!   `lock_existing`, it fails with `Unsupported`, the default's error
//!   (maintainer ruling 5), and changes nothing.
//! - Finding 7: an open whose first attempt set a damaged tail aside in
//!   `lost/` and then ran out of space reports that tail, after its rerun,
//!   in `damaged_wal` and `lost_files`.
//! - Finding 8: a `RESERVE` shorter than `reserve_bytes` is never removed
//!   before the larger one is fully in place. If growing it runs out of
//!   space, the old one's bytes are still held and the open succeeds with
//!   `reserve_missing`. maintainer ruling 1: growing writes
//!   `RESERVE.tmp`, syncs it, renames it over `RESERVE`, then syncs the
//!   directory; a leftover `RESERVE.tmp` is removed by a read-write open
//!   and left alone by a read-only one.
//!
//! Seeds: `GLUON_AUDIT_SEEDS` (default as each test says),
//! `GLUON_AUDIT_SEED=n` replays one. A failure names its seed.

mod audit_util;
mod full_disk_util;

use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use audit_util::{open_ops, wal_records};
use full_disk_util::*;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimOp, SimRng, StdFs};
use gluon_storage::{Db, Error, Options};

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

fn no_paranoid(mut o: Options) -> Options {
    o.paranoid_checks = false;
    o
}

// ---------------------------------------------------------------------------
// Finding 2: the commit point

/// The manifest `CURRENT` names on `fs`: its first line, `MANIFEST-<16
/// hex>`.
fn current_manifest(fs: &SimFs) -> String {
    let b = fs.read_all(&dir().join("CURRENT")).unwrap();
    let line = b.split(|&c| c == b'\n').next().unwrap_or_default();
    String::from_utf8(line.to_vec()).unwrap()
}

/// Review round 1, finding 2: the rename onto `CURRENT` is the commit
/// point even when it returns an error after completing. A wrapper `Fs`
/// performs that rename, then returns ENOENT, once.
///
/// - The open fails.
/// - Nothing that existed when the rename completed is removed: the
///   manifest `CURRENT` names, the new WAL segment and every table stay.
/// - The next plain open succeeds and holds every synced, acknowledged
///   write, in the same boot and after each kind of crash.
#[test]
fn a_rename_onto_current_that_completes_then_fails_keeps_what_current_names() {
    let o = opts(R);
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 40, 100);
    db.flush().unwrap();
    put_acked(&db, &mut m, "b", 40, 100);
    db.close().unwrap();

    let armed = Arc::new(AtomicBool::new(true));
    let at_commit: Arc<Mutex<Option<BTreeSet<PathBuf>>>> = Arc::default();
    let (a, c) = (Arc::clone(&armed), Arc::clone(&at_commit));
    let current = dir().join("CURRENT");
    let hook: Arc<RenameHook> = Arc::new(move |inner: &dyn Fs, from: &Path, to: &Path| {
        inner.rename(from, to)?;
        if to == current && a.swap(false, Ordering::SeqCst) {
            *c.lock().unwrap() = Some(paths(inner, dir()));
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "the rename onto CURRENT completed, then reported ENOENT \
                 (a non-idempotent rename retried over NFS)",
            ));
        }
        Ok(())
    });
    let fwd = Fwd {
        inner: Arc::new(fs.clone()),
        hook: Some(hook),
    };
    let r = open_on(Arc::new(fwd), o.clone());
    let at_commit = at_commit
        .lock()
        .unwrap()
        .clone()
        .expect("fixture: the open never renamed onto CURRENT");
    assert!(
        r.is_err(),
        "the open must fail with the rename's error, got {:?}",
        r.as_ref().map(|db| db.recovery_report())
    );
    drop(r);

    let manifest = current_manifest(&fs);
    assert!(
        fs.exists(&dir().join(&manifest)),
        "CURRENT names {manifest}, which the failed open removed"
    );
    let now = paths(&fs, dir());
    let gone: Vec<&PathBuf> = at_commit.difference(&now).collect();
    assert!(
        gone.is_empty(),
        "the failed open removed files that existed once CURRENT named the new manifest \
         ({manifest}): {gone:?}"
    );

    // The next plain open, in the same boot.
    let img = fs.fork();
    let db = open(&img, o.clone())
        .unwrap_or_else(|e| panic!("the next open in the same boot must succeed: {e:?}"));
    check_acked(&db, &m, None).unwrap_or_else(|e| panic!("the next open, same boot: {e}"));
    drop(db);
    // And after each kind of crash.
    for_each_seed(
        "a_rename_onto_current_that_completes_then_fails_keeps_what_current_names",
        4,
        |seed| {
            let mut rng = SimRng::new(seed ^ 0xC0_77E7);
            for end in ENDS {
                let img = end_image(&fs.fork(), end, &mut rng);
                let db = open(&img, o.clone())
                    .unwrap_or_else(|e| panic!("{end}: the next open must succeed: {e:?}"));
                check_acked(&db, &m, None).unwrap_or_else(|e| panic!("{end}: {e}"));
            }
        },
    );
}

// ---------------------------------------------------------------------------
// Findings 3 and 7: a damaged WAL tail set aside in lost/

/// A store written with `o` whose WAL tail holds `n` synced records (keys
/// `k000000`...), after a power loss, with one bit flipped in the middle
/// of record `bad`. With `paranoid_checks` off, an open recovers the
/// records before it and first copies the tail whole into `lost/`
/// (slice 030, F3). Returns the image, the model of the records before the
/// damage, and the damaged tail's bytes.
fn damaged_tail(o: &Options, n: u64, bad: usize) -> (SimFs, Model, Vec<u8>) {
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut all = Model::new();
    put_acked(&db, &mut all, "k", n, 100);
    drop(db);
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(7));
    let wal = dir().join("wal");
    let logs: Vec<String> = img
        .list(&wal)
        .unwrap()
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    assert_eq!(logs.len(), 1, "fixture: one segment, {logs:?}");
    let seg = wal.join(&logs[0]);
    let mut bytes = img.read_all(&seg).unwrap();
    let recs = wal_records(&bytes);
    assert_eq!(recs.len() as u64, n, "fixture: {n} records in the tail");
    let (lo, hi) = recs[bad];
    bytes[lo + (hi - lo) / 2] ^= 1;
    img.remove(&seg).unwrap();
    let mut f = img.create(&seg).unwrap();
    f.append(&bytes).unwrap();
    f.sync().unwrap();
    drop(f);
    img.sync_dir(&wal).unwrap();
    let m: Model = (0..bad as u64)
        .map(|i| (key("k", i), value("k", i, 100)))
        .collect();
    (img, m, bytes)
}

/// The name of the file in `lost/` on `fs` that holds exactly `bytes`.
fn lost_copy(fs: &SimFs, bytes: &[u8]) -> Option<String> {
    let lost = dir().join("lost");
    fs.list(&lost)
        .unwrap_or_default()
        .into_iter()
        .find(|n| fs.read_all(&lost.join(n)).ok().as_deref() == Some(bytes))
}

fn lost_names(fs: &SimFs) -> Vec<String> {
    fs.list(&dir().join("lost")).unwrap_or_default()
}

/// Review round 1, finding 3: the copy of a damaged tail in `lost/`
/// survives an open that fails after making it and before its manifest
/// commit: with EIO creating the seal, with EIO creating the new segment
/// (after the seal rewrote the tail, so the copy is the only record of the
/// bytes past the damage), and out of space creating the new segment with
/// no reserve to release. The copy holds the damaged tail's bytes exactly,
/// after the failed open, after a power loss, and after the next open.
#[test]
fn a_lost_copy_of_a_damaged_tail_survives_a_failed_open() {
    type Pred = fn(&Path) -> bool;
    let seal: Pred = |p| {
        p.parent() == Some(dir().join("wal").as_path())
            && p.extension().is_some_and(|e| e == "seal")
    };
    let segment: Pred = |p| {
        p.parent() == Some(dir().join("wal").as_path()) && p.extension().is_some_and(|e| e == "log")
    };
    let cases: [(&str, u64, Pred, io::ErrorKind); 3] = [
        ("EIO creating the seal", R, seal, io::ErrorKind::Other),
        (
            "EIO creating the new segment",
            R,
            segment,
            io::ErrorKind::Other,
        ),
        (
            "out of space creating the new segment, no reserve",
            0,
            segment,
            io::ErrorKind::StorageFull,
        ),
    ];
    let test = "a_lost_copy_of_a_damaged_tail_survives_a_failed_open";
    every_case(test, cases, |(what, reserve, pred, kind)| {
        let (fs, m, damaged) = damaged_tail(&opts(reserve), 6, 2);
        let o = no_paranoid(opts(reserve));
        fs.fail_next(SimOp::Create, pred, kind, 1);
        let r = open(&fs, o.clone());
        assert_eq!(
            fs.faults_fired(),
            1,
            "{what}: fixture: the fault never fired"
        );
        fs.clear_faults();
        assert!(
            r.is_err(),
            "{what}: fixture: the open must fail, got {:?}",
            r.as_ref().map(|db| db.recovery_report())
        );
        drop(r);
        lost_copy(&fs, &damaged).unwrap_or_else(|| {
            panic!(
                "{what}: after the failed open no file in lost/ holds the damaged tail's {} B; \
                 lost/ = {:?}",
                damaged.len(),
                lost_names(&fs)
            )
        });
        for_each_seed(
            &format!("a_lost_copy_of_a_damaged_tail_survives_a_failed_open ({what})"),
            2,
            |seed| {
                let img = fs
                    .fork()
                    .crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
                lost_copy(&img, &damaged).unwrap_or_else(|| {
                    panic!(
                        "after a power loss no file in lost/ holds the damaged tail; lost/ = {:?}",
                        lost_names(&img)
                    )
                });
                let db = open(&img, o.clone())
                    .unwrap_or_else(|e| panic!("the next open must succeed: {e:?}"));
                check_acked(&db, &m, None).unwrap_or_else(|e| panic!("the next open: {e}"));
                lost_copy(&img, &damaged).unwrap_or_else(|| {
                    panic!(
                        "after the next open no file in lost/ holds the damaged tail; lost/ = {:?}",
                        lost_names(&img)
                    )
                });
            },
        );
    });
}

/// Review round 1, finding 7: an open whose first attempt copies a damaged
/// tail into `lost/` and seals it, then runs out of space (creating the
/// manifest), releases `RESERVE` and reruns. The rerun finds the tail
/// sealed, but the final report's `damaged_wal` and `lost_files` (and
/// `Db::lost_files`) still name the copy the first attempt set aside, as an
/// open without the fault reports it.
#[test]
fn a_rerun_reports_the_damaged_tail_the_first_attempt_set_aside() {
    let (fs, m, damaged) = damaged_tail(&opts(R), 6, 2);
    reserve_is_full_size(&fs, R).unwrap_or_else(|e| panic!("fixture: {e}"));
    let o = no_paranoid(opts(R));

    // Without the fault, on a fork: what a single attempt reports.
    let probe = fs.fork();
    let db = open(&probe, o.clone()).unwrap();
    let baseline = db.recovery_report();
    drop(db);
    let name = lost_copy(&probe, &damaged).expect("fixture: the open copies the tail to lost/");
    assert!(
        baseline.damaged_wal.contains(&name) && baseline.lost_files.contains(&name),
        "fixture: a single attempt reports {name}: {baseline:?}"
    );

    let rec = RecFs::new(fs.clone());
    fs.fail_next(
        SimOp::Create,
        |p: &Path| {
            p.parent() == Some(dir())
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("MANIFEST-"))
        },
        io::ErrorKind::StorageFull,
        1,
    );
    let r = open_on(rec.arc(), o.clone());
    assert_eq!(
        fs.faults_fired(),
        1,
        "fixture: the open created no manifest"
    );
    fs.clear_faults();
    let db =
        r.unwrap_or_else(|e| panic!("fixture: the open must release RESERVE and rerun: {e:?}"));
    let rep = db.recovery_report();
    assert!(rep.reserve_released, "fixture: no rerun: {rep:?}");
    // The first attempt sealed the tail before it ran out of space.
    let log = rec.take();
    let sealed = log.iter().position(
        |r| matches!(r, Rec::Rename(from, _) if from.extension().is_some_and(|e| e == "seal")),
    );
    let released = log.iter().position(|r| *r == Rec::Remove(reserve_path()));
    assert!(
        matches!((sealed, released), (Some(s), Some(r)) if s < r),
        "fixture: the first attempt must seal the tail before the release: {log:?}"
    );
    let name = lost_copy(&fs, &damaged).unwrap_or_else(|| {
        panic!(
            "no file in lost/ holds the damaged tail; lost/ = {:?}",
            lost_names(&fs)
        )
    });
    assert!(
        rep.damaged_wal.contains(&name),
        "the report's damaged_wal must name lost/{name}, which the first attempt set aside: \
         {rep:?} (an open without the fault reports {:?})",
        baseline.damaged_wal
    );
    assert!(
        rep.lost_files.contains(&name),
        "the report's lost_files must name lost/{name}: {rep:?}"
    );
    assert!(
        db.lost_files().contains(&name),
        "Db::lost_files must name lost/{name}: {:?}",
        db.lost_files()
    );
    check_acked(&db, &m, None).unwrap();
}

// ---------------------------------------------------------------------------
// Finding 8: a RESERVE of the wrong size

/// The short reserve's size.
const OLD: u64 = R / 2;
/// Free space for the open's own writes, below what growing needs.
const SLACK: u64 = 64 << 10;
const _: () = assert!(SLACK < R - OLD);

/// A closed store with acknowledged writes and a durable `RESERVE` of
/// `OLD` zeros (planted by hand), shorter than `R`.
fn store_with_short_reserve() -> (SimFs, Model) {
    let fs = SimFs::new();
    let db = open(&fs, opts(0)).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 20, 100);
    db.close().unwrap();
    let mut f = fs.create(&reserve_path()).unwrap();
    f.append(&vec![0u8; OLD as usize]).unwrap();
    f.sync().unwrap();
    drop(f);
    fs.sync_dir(dir()).unwrap();
    (fs, m)
}

/// No reserve file but `RESERVE` is left in the store directory.
fn no_stray_reserve_files(fs: &SimFs) -> Result<(), String> {
    let extra: Vec<String> = reserve_files(fs)
        .into_iter()
        .filter(|n| n != RESERVE_NAME)
        .collect();
    if extra.is_empty() {
        Ok(())
    } else {
        Err(format!("files left beside RESERVE: {extra:?}"))
    }
}

/// Review round 1, finding 8 (growing, out of space): a `RESERVE` of `OLD`
/// bytes, an open with `reserve_bytes = R`, and only `SLACK` bytes free:
/// enough for the open's own writes, not for growing the reserve. The open
/// succeeds with `reserve_missing` (not `reserve_released`), and the old
/// reserve's bytes are still held ([`old_reserve_held`]: `RESERVE` is at
/// least `OLD` zero bytes), in the running image and after a power loss;
/// no partial file is left beside it. Once space is freed, the next open
/// makes it exactly `R`.
#[test]
fn growing_a_short_reserve_out_of_space_keeps_the_old_one() {
    let (fs, m) = store_with_short_reserve();
    // The open's own writes fit in SLACK: checked on a fork, with the
    // reserve already the right size.
    let probe = fs.fork();
    probe.set_capacity(Some(probe.used_bytes() + SLACK));
    let db = open(&probe, opts(OLD)).unwrap_or_else(|e| panic!("fixture: {e:?}"));
    assert_eq!(
        probe.full_rejections(),
        0,
        "fixture: the open's own writes must fit in {SLACK} B"
    );
    drop(db);

    fs.set_capacity(Some(fs.used_bytes() + SLACK));
    let rec = RecFs::new(fs.clone());
    let db = open_on(rec.arc(), opts(R)).unwrap_or_else(|e| {
        panic!("an open that cannot grow RESERVE for lack of space must still succeed: {e:?}")
    });
    assert!(
        fs.full_rejections() > 0,
        "fixture: growing never ran out of space"
    );
    let rep = db.recovery_report();
    assert!(
        rep.reserve_missing && !rep.reserve_released,
        "want reserve_missing and not reserve_released: {rep:?}"
    );
    check_acked(&db, &m, None).unwrap();
    old_reserve_held(&fs, OLD).unwrap_or_else(|e| panic!("after the open: {e}"));
    // Ruling 1: it grew through RESERVE.tmp, which it removed, then synced
    // the directory; RESERVE itself was never removed.
    let log = rec.take();
    let (tmp, res) = (reserve_tmp_path(), reserve_path());
    assert!(
        log.contains(&Rec::Create(tmp.clone())),
        "growing must write RESERVE.tmp: {log:?}"
    );
    let removed = log
        .iter()
        .position(|r| *r == Rec::Remove(tmp.clone()))
        .unwrap_or_else(|| panic!("the partial RESERVE.tmp was never removed: {log:?}"));
    assert!(
        log[removed..].contains(&Rec::SyncDir(dir().to_path_buf())),
        "no sync_dir({DIR}) after removing RESERVE.tmp: {log:?}"
    );
    assert!(
        !log.contains(&Rec::Remove(res.clone())),
        "RESERVE was removed: {log:?}"
    );
    no_stray_reserve_files(&fs).unwrap_or_else(|e| panic!("after the open: {e}"));
    drop(db);
    for_each_seed(
        "growing_a_short_reserve_out_of_space_keeps_the_old_one",
        4,
        |seed| {
            let img = fs
                .fork()
                .crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
            old_reserve_held(&img, OLD).unwrap_or_else(|e| panic!("after a power loss: {e}"));
        },
    );

    fs.set_capacity(None);
    let db = open(&fs, opts(R)).unwrap_or_else(|e| panic!("open with space: {e:?}"));
    let rep = db.recovery_report();
    assert!(!rep.reserve_missing && !rep.reserve_released, "{rep:?}");
    reserve_is_full_size(&fs, R).unwrap_or_else(|e| panic!("open with space: {e}"));
    no_stray_reserve_files(&fs).unwrap_or_else(|e| panic!("open with space: {e}"));
    check_acked(&db, &m, None).unwrap();
}

/// Review round 1, finding 8 (growing, crash sweep): with space to spare,
/// power is cut at every mutating op of the open that grows a `RESERVE` of
/// `OLD` bytes to `R`, and each cut is ended in each crash kind. At every
/// cut the old reserve's bytes are still held ([`old_reserve_held`]); the
/// next open succeeds, holds every acknowledged write and leaves `RESERVE`
/// exactly `R` with nothing beside it.
#[test]
fn growing_a_short_reserve_never_removes_it_first() {
    let (fs, m) = store_with_short_reserve();
    let o = opts(R);
    let total = open_ops(&fs, |f| open(f, o.clone()).is_ok());
    assert!(total > 0, "fixture: the open writes");
    for_each_seed(
        "growing_a_short_reserve_never_removes_it_first",
        2,
        |seed| {
            let mut rng = SimRng::new(seed ^ 0x6_0A0);
            for n in 0..total {
                for end in ENDS {
                    let ctx = format!("cut after {n} of {total} ops, {end}");
                    let img = fs.fork();
                    img.cut_power_after(n);
                    let res = open(&img, o.clone());
                    assert!(img.is_powered_off(), "{ctx}: fixture: the cut did not land");
                    drop(res);
                    let img = end_image(&img, end, &mut rng);
                    old_reserve_held(&img, OLD).unwrap_or_else(|e| panic!("{ctx}: {e}"));
                    let db = open(&img, o.clone())
                        .unwrap_or_else(|e| panic!("{ctx}: the next open must succeed: {e:?}"));
                    check_acked(&db, &m, None).unwrap_or_else(|e| panic!("{ctx}: {e}"));
                    reserve_is_full_size(&img, R).unwrap_or_else(|e| panic!("{ctx}: {e}"));
                    no_stray_reserve_files(&img).unwrap_or_else(|e| panic!("{ctx}: {e}"));
                }
            }
        },
    );
}

/// Review round 1, maintainer ruling 1, the protocol: with space to
/// spare, an open that grows a `RESERVE` of `OLD` bytes to `R` writes
/// `RESERVE.tmp` (all `R` bytes, zeros), syncs it, renames it over
/// `RESERVE`, then syncs the directory; it never removes `RESERVE`, and
/// nothing is left beside it.
#[test]
fn growing_a_reserve_writes_reserve_tmp_then_renames_it_over() {
    let (fs, m) = store_with_short_reserve();
    let rec = RecFs::new(fs.clone());
    let db = open_on(rec.arc(), opts(R)).unwrap_or_else(|e| panic!("open: {e:?}"));
    let log = rec.take();
    let (tmp, res) = (reserve_tmp_path(), reserve_path());
    let at = |want: &Rec, from: usize| {
        log[from..]
            .iter()
            .position(|r| r == want)
            .map(|i| i + from)
            .unwrap_or_else(|| panic!("no {want:?} after op {from}: {log:?}"))
    };
    let created = at(&Rec::Create(tmp.clone()), 0);
    let synced = at(&Rec::Sync(tmp.clone()), created);
    let renamed = at(&Rec::Rename(tmp.clone(), res.clone()), synced);
    at(&Rec::SyncDir(dir().to_path_buf()), renamed);
    let written: u64 = log[created..synced]
        .iter()
        .map(|r| match r {
            Rec::Append(p, n, zero) if *p == tmp => {
                assert!(*zero, "RESERVE.tmp holds non-zero bytes");
                *n as u64
            }
            _ => 0,
        })
        .sum();
    assert_eq!(
        written, R,
        "RESERVE.tmp must be written in full before its sync"
    );
    assert!(
        !log.contains(&Rec::Remove(res.clone())),
        "RESERVE was removed: {log:?}"
    );
    reserve_is_full_size(&fs, R).unwrap();
    no_stray_reserve_files(&fs).unwrap();
    check_acked(&db, &m, None).unwrap();
}

/// Review round 1, maintainer ruling 1: a leftover `RESERVE.tmp` (a
/// crash leftover, of any length) is removed by a read-write open, durably,
/// whatever `RESERVE` is (whole, short, missing, or disabled with
/// `reserve_bytes = 0`); and a read-only open leaves it, and everything
/// else, alone.
#[test]
fn a_leftover_reserve_tmp_is_removed_by_a_read_write_open_and_left_by_a_read_only_one() {
    let mut cases = Vec::new();
    for tmp_len in [0, 100, R / 2, R, R + 5000] {
        for (state, reserve) in [
            ("RESERVE whole", Some(R)),
            ("RESERVE short", Some(OLD)),
            ("no RESERVE", None),
            ("reserve disabled", Some(0)),
        ] {
            cases.push((tmp_len, state, reserve));
        }
    }
    let test = "a_leftover_reserve_tmp_is_removed_by_a_read_write_open_and_left_by_a_read_only_one";
    every_case(test, cases, |(tmp_len, state, reserve)| {
        let ctx = format!("RESERVE.tmp of {tmp_len} B, {state}");
        let want = if reserve == Some(0) { 0 } else { R };
        let fs = SimFs::new();
        let db = open(&fs, opts(0)).unwrap();
        let mut m = Model::new();
        put_acked(&db, &mut m, "a", 20, 100);
        db.close().unwrap();
        let plant = |path: PathBuf, len: u64| {
            let mut f = fs.create(&path).unwrap();
            f.append(&vec![0u8; len as usize]).unwrap();
            f.sync().unwrap();
        };
        if let Some(len) = reserve.filter(|&l| l > 0) {
            plant(reserve_path(), len);
        }
        if reserve == Some(0) {
            plant(reserve_path(), R);
        }
        plant(reserve_tmp_path(), tmp_len);
        fs.sync_dir(dir()).unwrap();

        // Read-only: nothing changes.
        let r = without_mutation(&fs, |fs| {
            let db = open(fs, read_only(opts(want))).unwrap();
            check_acked(&db, &m, None).unwrap();
        });
        if let Err((_, why)) = r {
            panic!("{ctx}: the read-only open wrote: {why}");
        }

        // Read-write: RESERVE.tmp goes, durably.
        let db = open(&fs, opts(want)).unwrap_or_else(|e| panic!("{ctx}: open: {e:?}"));
        check_acked(&db, &m, None).unwrap_or_else(|e| panic!("{ctx}: {e}"));
        assert!(
            !fs.exists(&reserve_tmp_path()),
            "{ctx}: the read-write open left RESERVE.tmp"
        );
        if want > 0 {
            reserve_is_full_size(&fs, want).unwrap_or_else(|e| panic!("{ctx}: {e}"));
        }
        drop(db);
        let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(tmp_len));
        assert!(
            !img.exists(&reserve_tmp_path()),
            "{ctx}: RESERVE.tmp is back after a power loss"
        );
    });
}

// ---------------------------------------------------------------------------
// Finding 6: a read-only open through a forwarding Fs creates no LOCK

/// Review round 1, finding 6: on `StdFs`, a read-only open through a
/// forwarding wrapper `Fs` ([`Fwd`], which forwards `lock_existing`
/// explicitly) of a store whose `LOCK` file is missing fails with
/// `InvalidArgument` and creates no `LOCK`; with `LOCK` there, it opens and
/// reads.
#[test]
fn a_read_only_open_through_a_forwarding_fs_creates_no_lock() {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "gluon-full_disk_review1-lock-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let store = base.join("db");
    let std_fs: Arc<dyn Fs> = Arc::new(StdFs);
    let db = Db::open(Arc::clone(&std_fs), &store, opts(0)).unwrap();
    db.write(&batch(b"k", b"v"), true).unwrap();
    db.close().unwrap();
    let lock = store.join("LOCK");
    assert!(lock.exists(), "fixture: a read-write open leaves LOCK");
    std::fs::remove_file(&lock).unwrap();

    let fwd: Arc<dyn Fs> = Arc::new(Fwd {
        inner: Arc::clone(&std_fs),
        hook: None,
    });
    let r = Db::open(Arc::clone(&fwd), &store, read_only(opts(0))).map(|_| ());
    let created = lock.exists();
    // With LOCK back (a read-write open makes it), a read-only open through
    // the wrapper serves the store.
    drop(Db::open(Arc::clone(&std_fs), &store, opts(0)).unwrap());
    let read = Db::open(Arc::clone(&fwd), &store, read_only(opts(0))).map(|db| db.get(b"k"));
    let _ = std::fs::remove_dir_all(&base);

    assert!(
        !created,
        "a read-only open through a forwarding Fs created LOCK (it returned {r:?})"
    );
    match &r {
        Err(Error::InvalidArgument(msg)) => {
            assert!(msg.contains("LOCK"), "the error must name LOCK: {msg}")
        }
        other => panic!("want InvalidArgument naming LOCK, got {other:?}"),
    }
    match read {
        Ok(Ok(Some(v))) => assert_eq!(v, b"v"),
        other => panic!("a read-only open with LOCK there: {other:?}"),
    }
}

/// A forwarding `Fs` that does not override `lock_existing`, so that it
/// gets the trait's default (maintainer ruling 5: the default returns
/// `Unsupported` and never calls `lock`).
#[derive(Debug)]
struct NoLockExisting(Arc<dyn Fs>);

impl Fs for NoLockExisting {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.0.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.0.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.0.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::WritableFile>> {
        self.0.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn gluon_storage::fs::ReadableFile>> {
        self.0.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.0.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.0.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.0.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.0.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.0.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.0.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.0.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.0.lock(path)
    }
    fn read_all(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.0.read_all(path)
    }
}

/// Every entry under `root` with its bytes (directories empty), by
/// `std::fs`.
fn std_tree(root: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
    let mut out = std::collections::BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                out.insert(p.clone(), Vec::new());
                stack.push(p);
            } else {
                out.insert(p.clone(), std::fs::read(&p).unwrap_or_default());
            }
        }
    }
    out
}

/// Review round 1, maintainer ruling 5: `Fs::lock_existing` keeps a
/// default, which returns `io::ErrorKind::Unsupported` and never calls
/// `lock`. On `StdFs`, a read-only open through a wrapper that does not
/// override it ([`NoLockExisting`]) fails with that error and changes
/// nothing, whether `LOCK` is missing (it is not created) or there.
#[test]
fn a_read_only_open_through_a_wrapper_without_lock_existing_fails_and_creates_nothing() {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "gluon-full_disk_review1-nolockexisting-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let store = base.join("db");
    let std_fs: Arc<dyn Fs> = Arc::new(StdFs);
    let db = Db::open(Arc::clone(&std_fs), &store, opts(0)).unwrap();
    db.write(&batch(b"k", b"v"), true).unwrap();
    db.close().unwrap();
    let lock = store.join("LOCK");
    assert!(lock.exists(), "fixture: a read-write open leaves LOCK");
    let wrapper: Arc<dyn Fs> = Arc::new(NoLockExisting(Arc::clone(&std_fs)));
    let mut failures = Vec::new();
    for (what, keep_lock) in [("LOCK missing", false), ("LOCK there", true)] {
        if !keep_lock {
            std::fs::remove_file(&lock).unwrap();
        }
        let before = std_tree(&base);
        let r = Db::open(Arc::clone(&wrapper), &store, read_only(opts(0))).map(|_| ());
        let after = std_tree(&base);
        match &r {
            Err(Error::Io(e)) if e.kind() == io::ErrorKind::Unsupported => {}
            other => failures.push(format!(
                "{what}: want Io(Unsupported) from the default lock_existing, got {other:?}"
            )),
        }
        if after != before {
            let rel = |p: &PathBuf| p.strip_prefix(&base).unwrap_or(p).display().to_string();
            let added: Vec<String> = after
                .keys()
                .filter(|p| !before.contains_key(*p))
                .map(rel)
                .collect();
            let removed: Vec<String> = before
                .keys()
                .filter(|p| !after.contains_key(*p))
                .map(rel)
                .collect();
            failures.push(format!(
                "{what}: the read-only open changed files (added {added:?}, removed {removed:?})"
            ));
        }
        if !keep_lock {
            // Put LOCK back for the next case.
            let _ = std::fs::remove_file(&lock);
            drop(Db::open(Arc::clone(&std_fs), &store, opts(0)).unwrap());
        }
    }
    let _ = std::fs::remove_dir_all(&base);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
