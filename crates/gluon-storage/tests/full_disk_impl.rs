//! Slice 032, tests the implementer added beside the red tests: decisions
//! the spec left open, pinned.
//!
//! - Only a `StorageFull` from a create, an append, a hand-over (ruling 2),
//!   a rename or a directory creation (review round 1, finding 4) is "out
//!   of space": one from an fsync, a read, a file open or a list is not
//!   retried, and `RESERVE` stays.
//! - Review round 1, finding 5: a `StorageFull` from the fsync of a new or
//!   grown `RESERVE` leaves it missing (removed, its directory synced) and
//!   the open succeeds; any other fsync error of it fails the open, as does
//!   a failure to remove it.
//! - A read-only open lists the files a read-write open would delete or
//!   move to `lost/` in `RecoveryReport::unreferenced`, and leaves them.
//! - A read-only open in `Background::Threads` mode starts no worker and
//!   writes nothing, even with L0 over its compaction trigger.
//! - A flush that runs out of space on a worker thread makes `close`
//!   return `NoSpace`.

mod audit_util;
mod full_disk_util;

use std::io;
use std::path::Path;

use full_disk_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimOp};
use gluon_storage::{Error, Options};

/// A closed store with acknowledged data and a full-size `RESERVE`.
fn store_with_reserve(o: &Options) -> (SimFs, Model) {
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 40, 100);
    db.close().unwrap();
    reserve_is_full_size(&fs, reserve_of(o)).unwrap();
    (fs, m)
}

/// A `StorageFull` that is not out of space (a read's, a file open's, a
/// list's, a directory fsync's) fails the open with `NoSpace`; it does not
/// release the reserve. (Review round 1, finding 4: a rename's is out of
/// space, see `storage_full_from_a_rename_or_a_create_dir_in_open_releases_and_reruns`.)
#[test]
fn storage_full_from_a_read_an_open_a_list_or_a_sync_dir_is_not_retried() {
    let o = opts(R);
    for op in [SimOp::Read, SimOp::Open, SimOp::List, SimOp::SyncDir] {
        let (fs, m) = store_with_reserve(&o);
        let res = reserve_path();
        fs.fail_next(
            op,
            move |p: &Path| p.starts_with(DIR) && p != res,
            io::ErrorKind::StorageFull,
            1,
        );
        let r = open(&fs, o.clone());
        assert_eq!(fs.faults_fired(), 1, "{op:?}: fixture: no such op in open");
        assert!(
            matches!(&r, Err(e) if is_no_space(e)),
            "{op:?}: want NoSpace, got {:?}",
            r.as_ref().err()
        );
        drop(r);
        fs.clear_faults();
        reserve_is_full_size(&fs, R)
            .unwrap_or_else(|e| panic!("{op:?}: the reserve must stay: {e}"));
        let db = open(&fs, o.clone()).unwrap_or_else(|e| panic!("{op:?}: reopen: {e:?}"));
        check_acked(&db, &m, None).unwrap();
        assert!(!db.recovery_report().reserve_released);
    }
}

/// [`store_with_reserve`], plus a stray table in the store directory that
/// the next read-write open moves to `lost/` (so that it creates `lost/`
/// and renames into it), and acknowledged writes in the WAL tail (so that
/// it seals the tail, a rename onto it).
fn store_with_reserve_and_stray(o: &Options) -> (SimFs, Model) {
    let (fs, mut m) = store_with_reserve(o);
    let db = open(&fs, o.clone()).unwrap();
    put_acked(&db, &mut m, "b", 20, 100);
    drop(db);
    let stray = dir().join("00000000000000f0.gtb");
    let mut f = fs.create(&stray).unwrap();
    f.append(b"a stray table, unreferenced").unwrap();
    f.sync().unwrap();
    drop(f);
    fs.sync_dir(dir()).unwrap();
    reserve_is_full_size(&fs, reserve_of(o)).unwrap();
    (fs, m)
}

/// Review round 1, finding 4: a `StorageFull` from a rename or a directory
/// creation in a read-write open is out of space, as one from a create, an
/// append or a hand-over is: the open releases `RESERVE`, reruns once,
/// succeeds and reports `reserve_released`. Each rename the open makes
/// (the seal's onto the tail, the manifest's onto `CURRENT`, the stray's
/// into `lost/`) and its creation of `lost/` are failed in turn.
#[test]
fn storage_full_from_a_rename_or_a_create_dir_in_open_releases_and_reruns() {
    type Pred = fn(&Path) -> bool;
    let cases: [(&str, SimOp, Pred); 4] = [
        ("the seal's rename onto the tail", SimOp::Rename, |p| {
            p.parent() == Some(dir().join("wal").as_path())
                && p.extension().is_some_and(|e| e == "log")
        }),
        ("the rename onto CURRENT", SimOp::Rename, |p| {
            p == dir().join("CURRENT")
        }),
        ("the rename into lost/", SimOp::Rename, |p| {
            p.starts_with(dir().join("lost"))
        }),
        ("the creation of lost/", SimOp::CreateDir, |p| {
            p == dir().join("lost")
        }),
    ];
    let o = opts(R);
    let test = "storage_full_from_a_rename_or_a_create_dir_in_open_releases_and_reruns";
    every_case(test, cases, |(what, op, pred)| {
        let (fs, m) = store_with_reserve_and_stray(&o);
        fs.fail_next(op, pred, io::ErrorKind::StorageFull, 1);
        let r = open(&fs, o.clone());
        assert_eq!(
            fs.faults_fired(),
            1,
            "{what}: fixture: the open never made it"
        );
        fs.clear_faults();
        let db = r.unwrap_or_else(|e| {
            panic!(
                "{what}: a StorageFull there is out of space; the open must release RESERVE and \
                 rerun, got {e:?}"
            )
        });
        let rep = db.recovery_report();
        assert!(rep.reserve_released, "{what}: {rep:?}");
        assert!(!rep.reserve_missing, "{what}: the disk has space: {rep:?}");
        reserve_is_full_size(&fs, R).unwrap_or_else(|e| panic!("{what}: {e}"));
        check_acked(&db, &m, None).unwrap_or_else(|e| panic!("{what}: {e}"));
        let lost = fs.list(&dir().join("lost")).unwrap_or_default();
        assert_eq!(
            lost.len(),
            1,
            "{what}: the stray must be in lost/: {lost:?}"
        );
        assert!(
            !fs.exists(&dir().join("00000000000000f0.gtb")),
            "{what}: the stray is still in the store directory"
        );
    });
}

/// Review round 1, maintainer ruling 3: a `StorageFull` from a
/// `create_dir` in step 1 of the open (the store directory or `wal/`,
/// before the store lock) is not retried. The open fails with `NoSpace`,
/// and `RESERVE` is never touched: no call names it, and it is still whole.
#[test]
fn storage_full_from_a_create_dir_before_the_lock_is_not_retried() {
    let o = opts(R);
    let test = "storage_full_from_a_create_dir_before_the_lock_is_not_retried";
    every_case(test, [dir().to_path_buf(), dir().join("wal")], |target| {
        let (fs, m) = store_with_reserve(&o);
        let rec = RecFs::new(fs.clone());
        let t = target.clone();
        fs.fail_next(
            SimOp::CreateDir,
            move |p: &Path| p == t,
            io::ErrorKind::StorageFull,
            1,
        );
        let r = open_on(rec.arc(), o.clone());
        let what = target.display();
        assert_eq!(fs.faults_fired(), 1, "{what}: fixture: never created");
        fs.clear_faults();
        assert!(
            matches!(&r, Err(e) if is_no_space(e)),
            "{what}: want NoSpace, got {:?}",
            r.as_ref().map(|db| db.recovery_report())
        );
        drop(r);
        let touched: Vec<Rec> = rec
            .take()
            .into_iter()
            .filter(|r| r.touches(&reserve_path()) || r.touches(&reserve_tmp_path()))
            .collect();
        assert!(touched.is_empty(), "{what}: RESERVE touched: {touched:?}");
        reserve_is_full_size(&fs, R).unwrap_or_else(|e| panic!("{what}: {e}"));
        let db = open(&fs, o.clone()).unwrap_or_else(|e| panic!("{what}: reopen: {e:?}"));
        assert!(!db.recovery_report().reserve_released, "{what}");
        check_acked(&db, &m, None).unwrap_or_else(|e| panic!("{what}: {e}"));
    });
}

/// A `StorageFull` injected on an append in open is out of space: the open
/// releases the reserve and succeeds, and the next open with space puts
/// the reserve back.
#[test]
fn storage_full_from_an_append_in_open_releases_and_reruns() {
    let o = opts(R);
    let (fs, m) = store_with_reserve(&o);
    let res = reserve_path();
    fs.fail_next(
        SimOp::Append,
        move |p: &Path| p.starts_with(DIR) && p != res,
        io::ErrorKind::StorageFull,
        1,
    );
    let db = open(&fs, o.clone()).unwrap();
    assert_eq!(fs.faults_fired(), 1);
    let rep = db.recovery_report();
    assert!(rep.reserve_released, "{rep:?}");
    assert!(!rep.reserve_missing, "the disk has space: {rep:?}");
    reserve_is_full_size(&fs, R).unwrap();
    check_acked(&db, &m, None).unwrap();
    // Nothing the failed attempt created is left behind.
    let wal = fs.list(&dir().join("wal")).unwrap();
    assert!(
        !wal.iter().any(|n| n.ends_with(".seal")),
        "a partial .seal: {wal:?}"
    );
}

/// The unreferenced files a read-write open would clean up are left in
/// place by a read-only open and listed in the report.
#[test]
fn read_only_open_lists_unreferenced_files() {
    let o = opts(0);
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 40, 100);
    db.close().unwrap();
    // A stray table, a stray seal and an off-chain segment.
    for (p, bytes) in [
        (dir().join("00000000000000f0.gtb"), &b"not a table"[..]),
        (dir().join("wal").join("0000000000000003.seal"), b"seal"),
        (dir().join("wal").join("00000000000000f1.log"), b"junk"),
    ] {
        let mut f = fs.create(&p).unwrap();
        f.append(bytes).unwrap();
        f.sync().unwrap();
    }
    fs.sync_dir(dir()).unwrap();
    fs.sync_dir(&dir().join("wal")).unwrap();
    let r = without_mutation(&fs, |fs| {
        let db = open(fs, read_only(o.clone())).unwrap();
        check_acked(&db, &m, None).unwrap();
        db.recovery_report()
    });
    let rep = r.unwrap_or_else(|(_, why)| panic!("the read-only open wrote: {why}"));
    assert_eq!(
        rep.unreferenced,
        vec![
            "00000000000000f0.gtb".to_string(),
            "wal/0000000000000003.seal".to_string(),
            "wal/00000000000000f1.log".to_string(),
        ],
        "{rep:?}"
    );
    assert!(rep.lost_files.is_empty() && rep.damaged_wal.is_empty());
}

/// `Background::Threads`, read-only, with L0 past its compaction trigger:
/// no worker starts, nothing is written, and the triggered work is
/// refused.
#[test]
fn read_only_threads_mode_starts_no_background_work() {
    // Written with a trigger L0 never reaches, opened with one it is past.
    let mut o = opts(0);
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 12;
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut m = Model::new();
    for round in 0..4 {
        put_acked(&db, &mut m, &format!("r{round}-"), 30, 100);
        db.flush().unwrap();
    }
    put_acked(&db, &mut m, "tail-", 30, 100);
    assert!(
        db.shape().tables.first().copied().unwrap_or(0) >= 4,
        "fixture: L0 over the trigger"
    );
    db.close().unwrap();
    let mut ro = read_only(o);
    ro.background = Background::Threads;
    ro.l0_compaction_trigger = 2;
    let r = without_mutation(&fs, |fs| {
        let db = open(fs, ro.clone()).unwrap();
        // Give a worker, if one had started, time to act.
        std::thread::sleep(std::time::Duration::from_millis(50));
        check_acked(&db, &m, None).unwrap();
        assert!(matches!(db.run_background_once(), Err(Error::ReadOnly)));
        assert!(matches!(db.compact(), Err(Error::ReadOnly)));
        db.close()
    });
    match r {
        Ok(Ok(())) => {}
        Ok(Err(e)) => panic!("close: {e:?}"),
        Err((_, why)) => panic!("a read-only store in Threads mode wrote: {why}"),
    }
}

/// A flush that runs out of space on the flush worker poisons the store,
/// and `close` returns `NoSpace` (the caller that hit it is the worker).
#[test]
fn a_worker_flush_out_of_space_makes_close_return_no_space() {
    // Set up with no worker (so that no file is deleted behind the
    // fixture's back once the disk is filled), then reopen with workers.
    let mut o = opts(R);
    o.background = Background::Manual;
    o.l0_compaction_trigger = 4;
    o.l0_stop_trigger = 12;
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut m = Model::new();
    for round in 0..3 {
        put_acked(&db, &mut m, &format!("r{round}-"), 100, 200);
        db.flush().unwrap();
    }
    db.close().unwrap();
    o.background = Background::Threads;
    let db = open(&fs, o.clone()).unwrap();
    put_acked(&db, &mut m, "r3-", 100, 200);
    // Nothing runs in the background now; checked, not assumed.
    let mut used = fs.used_bytes();
    for _ in 0..5 {
        std::thread::sleep(std::time::Duration::from_millis(10));
        let now = fs.used_bytes();
        assert_eq!(now, used, "fixture: a worker is still writing");
        used = now;
    }
    // Room for the seal's WAL rollover, not for the table: the flush
    // worker runs out of space; the foreground flush waits for it and
    // sees the poison.
    fill_disk(&fs, 1 << 20, 2 << 10);
    let r = db.flush();
    assert!(fs.full_rejections() > 0, "fixture: never ran out of space");
    assert!(
        matches!(&r, Err(e) if is_no_space(e) || matches!(e, Error::Poisoned)),
        "flush: {r:?}"
    );
    check_acked(&db, &m, None).unwrap();
    let c = db.close();
    assert!(
        matches!(&c, Err(e) if is_no_space(e)),
        "close after a worker ran out of space: want NoSpace, got {c:?}"
    );
}

/// Slice 030's rule that a fault anywhere in an open fails it, for the
/// files already in `lost/`: an error opening one while the open looks
/// for a duplicate of a table it moves there (F6) fails the open; it is
/// not taken for "no match" (found by the `all,full` crash harness, seed
/// 262).
#[test]
fn an_error_opening_a_file_in_lost_fails_the_open() {
    let o = opts(0);
    let fs = SimFs::new();
    drop(open(&fs, o.clone()).unwrap());
    let stray = |name: &str, bytes: &[u8]| {
        let mut f = fs.create(&dir().join(name)).unwrap();
        f.append(bytes).unwrap();
        f.sync().unwrap();
        fs.sync_dir(dir()).unwrap();
    };
    stray("00000000000000f0.gtb", b"the first stray table");
    drop(open(&fs, o.clone()).unwrap());
    let lost = dir().join("lost");
    assert_eq!(fs.list(&lost).unwrap().len(), 1, "fixture: moved to lost/");
    stray("00000000000000f1.gtb", b"the second stray table");
    let in_lost = lost.clone();
    fs.fail_next(
        SimOp::Open,
        move |p: &Path| p.starts_with(&in_lost),
        io::ErrorKind::Other,
        1,
    );
    let r = open(&fs, o.clone());
    assert_eq!(fs.faults_fired(), 1, "fixture: lost/ is read");
    assert!(r.is_err(), "the open swallowed the fault");
    drop(r);
    fs.clear_faults();
    drop(open(&fs, o).unwrap());
    assert_eq!(fs.list(&lost).unwrap().len(), 2);
}

/// A failed attempt's cleanup is part of the open: a fault syncing the
/// directories of the files it removed fails the open, with no rerun and
/// the reserve kept (found by the `all,full` crash harness, seed 801).
#[test]
fn a_fault_in_the_cleanup_of_a_failed_attempt_fails_the_open() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    let o = opts(R);
    let (fs, m) = store_with_reserve(&o);
    let res = reserve_path();
    let hit = Arc::new(AtomicBool::new(false));
    let h = Arc::clone(&hit);
    fs.fail_next(
        SimOp::Append,
        move |p: &Path| {
            let yes = p.starts_with(DIR) && p != res;
            if yes {
                h.store(true, Ordering::SeqCst);
            }
            yes
        },
        io::ErrorKind::StorageFull,
        1,
    );
    let h = Arc::clone(&hit);
    fs.fail_next(
        SimOp::SyncDir,
        move |p: &Path| h.load(Ordering::SeqCst) && p.starts_with(DIR),
        io::ErrorKind::Other,
        1,
    );
    let r = open(&fs, o.clone());
    assert_eq!(fs.faults_fired(), 2, "fixture: both faults fire");
    assert!(r.is_err(), "the open swallowed the cleanup's fault");
    drop(r);
    fs.clear_faults();
    // Slice 030: after a failed fsync, only a power loss.
    let img = fs.crash(
        gluon_storage::fs::CrashKind::PowerLoss,
        &mut gluon_storage::fs::SimRng::new(7),
    );
    reserve_is_full_size(&img, R).unwrap();
    let db = open(&img, o).unwrap();
    check_acked(&db, &m, None).unwrap();
}

// ---------------------------------------------------------------------------
// Review round 1, finding 5: a StorageFull fsync of a new or grown RESERVE

/// A closed store with acknowledged writes and no reserve, written with
/// `reserve_bytes = 0`; with `planted`, a durable `RESERVE` of that many
/// zeros (a reserve the next open with `R` must grow).
fn store_for_reserve_sync(planted: Option<u64>) -> (SimFs, Model) {
    let fs = SimFs::new();
    let db = open(&fs, opts(0)).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 10, 100);
    db.close().unwrap();
    if let Some(len) = planted {
        let mut f = fs.create(&reserve_path()).unwrap();
        f.append(&vec![0u8; len as usize]).unwrap();
        f.sync().unwrap();
        drop(f);
        fs.sync_dir(dir()).unwrap();
    }
    (fs, m)
}

/// The path a fault fired on, recorded by its predicate.
type FiredOn = std::sync::Arc<std::sync::Mutex<Option<std::path::PathBuf>>>;

/// Arms one fault of `op` and `kind` on the first reserve file
/// ([`is_reserve_file`]: `RESERVE` or `RESERVE.tmp`)
/// the open calls `op` on; returns where it fired.
fn fail_reserve_op(fs: &SimFs, op: SimOp, kind: io::ErrorKind) -> FiredOn {
    let fired = FiredOn::default();
    let f = std::sync::Arc::clone(&fired);
    fs.fail_next(
        op,
        move |p: &Path| {
            let yes = is_reserve_file(dir(), p);
            if yes {
                *f.lock().unwrap() = Some(p.to_path_buf());
            }
            yes
        },
        kind,
        1,
    );
    fired
}

/// After a power loss of `fs`, an open with a reserve and space to spare
/// succeeds, holds every acknowledged write and makes `RESERVE` whole.
fn power_loss_then_whole(fs: &SimFs, m: &Model, seed: u64, ctx: &str) {
    let img = fs.crash(
        gluon_storage::fs::CrashKind::PowerLoss,
        &mut gluon_storage::fs::SimRng::new(seed),
    );
    let db =
        open(&img, opts(R)).unwrap_or_else(|e| panic!("{ctx}: open after a power loss: {e:?}"));
    check_acked(&db, m, None).unwrap_or_else(|e| panic!("{ctx}: after a power loss: {e}"));
    let rep = db.recovery_report();
    assert!(
        !rep.reserve_missing && !rep.reserve_released,
        "{ctx}: an open with space after a power loss: {rep:?}"
    );
    reserve_is_full_size(&img, R).unwrap_or_else(|e| panic!("{ctx}: after a power loss: {e}"));
    let extra: Vec<String> = reserve_files(&img)
        .into_iter()
        .filter(|n| n != RESERVE_NAME)
        .collect();
    assert!(
        extra.is_empty(),
        "{ctx}: files left beside RESERVE: {extra:?}"
    );
}

/// Review round 1, finding 5: when the fsync of a new or grown reserve
/// fails with `StorageFull` (delayed allocation, NFS), the open succeeds
/// without it: the file whose fsync failed is removed and its directory
/// synced after the removal, and the report says `reserve_missing`, not
/// `reserve_released`. For a new reserve, no reserve file is left at all.
///
/// For a grown one (a shorter `RESERVE` was there; maintainer rulings 1
/// and 2), the fsync that fails is `RESERVE.tmp`'s, which is removed, and
/// the old, shorter `RESERVE` survives ([`old_reserve_held`]), after the
/// open and after a power loss.
#[test]
fn a_storage_full_fsync_of_a_new_or_grown_reserve_leaves_it_missing() {
    let test = "a_storage_full_fsync_of_a_new_or_grown_reserve_leaves_it_missing";
    every_case(
        test,
        [("new", None), ("grown", Some(R / 2))],
        |(what, planted)| {
            let (fs, m) = store_for_reserve_sync(planted);
            let rec = RecFs::new(fs.clone());
            let fired = fail_reserve_op(&fs, SimOp::Sync, io::ErrorKind::StorageFull);
            let r = open_on(rec.arc(), opts(R));
            assert_eq!(
                fs.faults_fired(),
                1,
                "{what}: fixture: no reserve file synced"
            );
            fs.clear_faults();
            let db = r.unwrap_or_else(|e| {
            panic!(
                "{what}: a StorageFull fsync of the reserve must leave it missing, not fail the \
                 open; got {e:?}"
            )
        });
            let rep = db.recovery_report();
            assert!(
                rep.reserve_missing && !rep.reserve_released,
                "{what}: want reserve_missing and not reserve_released: {rep:?}"
            );
            check_acked(&db, &m, None).unwrap_or_else(|e| panic!("{what}: {e}"));
            let bad = fired.lock().unwrap().clone().unwrap();
            assert!(
                !fs.exists(&bad),
                "{what}: {} (its fsync failed) must be removed",
                bad.display()
            );
            let log = rec.take();
            let removed = log
                .iter()
                .position(|r| *r == Rec::Remove(bad.clone()))
                .unwrap_or_else(|| panic!("{what}: {} never removed: {log:?}", bad.display()));
            assert!(
                log[removed..].contains(&Rec::SyncDir(dir().to_path_buf())),
                "{what}: no sync_dir({DIR}) after removing {}: {log:?}",
                bad.display()
            );
            let left = reserve_files(&fs);
            match planted {
                None => assert!(left.is_empty(), "{what}: reserve files left: {left:?}"),
                Some(old) => {
                    assert_eq!(
                        bad,
                        reserve_tmp_path(),
                        "{what}: growing must write and sync RESERVE.tmp (ruling 1)"
                    );
                    assert_eq!(
                        left,
                        vec![RESERVE_NAME.to_string()],
                        "{what}: only the old RESERVE may be left"
                    );
                    old_reserve_held(&fs, old)
                        .unwrap_or_else(|e| panic!("{what}: after the open: {e}"));
                }
            }
            drop(db);
            // Durably: the removal survives a power loss, and the old
            // reserve with it.
            let img = fs.fork().crash(
                gluon_storage::fs::CrashKind::PowerLoss,
                &mut gluon_storage::fs::SimRng::new(5),
            );
            assert!(
                !img.exists(&bad),
                "{what}: {} is back after a power loss",
                bad.display()
            );
            if let Some(old) = planted {
                old_reserve_held(&img, old)
                    .unwrap_or_else(|e| panic!("{what}: after a power loss: {e}"));
            }
            power_loss_then_whole(&fs, &m, 3, what);
        },
    );
}

/// Review round 1, finding 5: any other fsync error of a new or grown
/// reserve (EIO here) still fails the open.
#[test]
fn an_eio_fsync_of_a_new_or_grown_reserve_fails_the_open() {
    let test = "an_eio_fsync_of_a_new_or_grown_reserve_fails_the_open";
    every_case(
        test,
        [("new", None), ("grown", Some(R / 2))],
        |(what, planted)| {
            let (fs, m) = store_for_reserve_sync(planted);
            let _fired = fail_reserve_op(&fs, SimOp::Sync, io::ErrorKind::Other);
            let r = open(&fs, opts(R));
            assert_eq!(
                fs.faults_fired(),
                1,
                "{what}: fixture: no reserve file synced"
            );
            fs.clear_faults();
            assert!(
                r.is_err(),
                "{what}: an EIO fsync of the reserve must fail the open, got {:?}",
                r.as_ref().map(|db| db.recovery_report())
            );
            drop(r);
            // Slice 030: after a failed fsync, only a power loss.
            power_loss_then_whole(&fs, &m, 3, what);
        },
    );
}

/// Review round 1, finding 5: if removing the reserve whose fsync failed
/// with `StorageFull` fails too, the open fails.
#[test]
fn a_failed_removal_of_a_reserve_whose_fsync_ran_out_of_space_fails_the_open() {
    let (fs, m) = store_for_reserve_sync(None);
    let _sync = fail_reserve_op(&fs, SimOp::Sync, io::ErrorKind::StorageFull);
    let _remove = fail_reserve_op(&fs, SimOp::Remove, io::ErrorKind::Other);
    let r = open(&fs, opts(R));
    assert_eq!(
        fs.faults_fired(),
        2,
        "fixture: the open must have synced the reserve, then tried to remove it"
    );
    fs.clear_faults();
    assert!(
        r.is_err(),
        "the open must fail when the bad reserve cannot be removed, got {:?}",
        r.as_ref().map(|db| db.recovery_report())
    );
    drop(r);
    power_loss_then_whole(&fs, &m, 3, "removal failed");
}
