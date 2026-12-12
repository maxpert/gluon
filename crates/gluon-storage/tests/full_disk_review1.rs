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
//!   `LOCK` (`StdFs`).
//! - Finding 7: an open whose first attempt set a damaged tail aside in
//!   `lost/` and then ran out of space reports that tail, after its rerun,
//!   in `damaged_wal` and `lost_files`.
//! - Finding 8: a `RESERVE` shorter than `reserve_bytes` is never removed
//!   before the larger one is fully in place. If growing it runs out of
//!   space, the old one's bytes are still held and the open succeeds with
//!   `reserve_missing`.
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

/// The assertion of finding 8: the old reserve's bytes are still held,
/// that is, `RESERVE` exists, is at least `OLD` bytes long, and holds only
/// zeros.
fn old_reserve_held(fs: &SimFs) -> Result<(), String> {
    match reserve_bytes_on(fs) {
        None => Err(format!(
            "RESERVE is gone; the old one ({OLD} B) must be held until the new one is in place"
        )),
        Some(b) if (b.len() as u64) < OLD => Err(format!(
            "RESERVE is {} B, shorter than the old one ({OLD} B)",
            b.len()
        )),
        Some(b) if b.iter().any(|&x| x != 0) => Err("RESERVE holds a non-zero byte".into()),
        Some(_) => Ok(()),
    }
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
    let db = open(&fs, opts(R)).unwrap_or_else(|e| {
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
    old_reserve_held(&fs).unwrap_or_else(|e| panic!("after the open: {e}"));
    no_stray_reserve_files(&fs).unwrap_or_else(|e| panic!("after the open: {e}"));
    drop(db);
    for_each_seed(
        "growing_a_short_reserve_out_of_space_keeps_the_old_one",
        4,
        |seed| {
            let img = fs
                .fork()
                .crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
            old_reserve_held(&img).unwrap_or_else(|e| panic!("after a power loss: {e}"));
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
                    old_reserve_held(&img).unwrap_or_else(|e| panic!("{ctx}: {e}"));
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
