//! Slice 032, tests the implementer added beside the red tests: decisions
//! the spec left open, pinned.
//!
//! - Only a `StorageFull` from a create, an append or a hand-over is "out
//!   of space" (ruling 2): one from a rename, an fsync or a read is not
//!   retried, and `RESERVE` stays.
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

/// A `StorageFull` that is not out of space (a rename's, a read's, a
/// file open's) fails the open with `NoSpace`; it does not release the
/// reserve.
#[test]
fn storage_full_from_a_rename_or_a_read_is_not_retried() {
    let o = opts(R);
    for op in [SimOp::Rename, SimOp::Read, SimOp::Open, SimOp::SyncDir] {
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

/// An fsync of a new `RESERVE` that fails with `StorageFull` is an fsync
/// failure, not out of space: the open fails with `NoSpace` rather than
/// succeeding without the reserve.
#[test]
fn a_failed_fsync_of_a_new_reserve_fails_the_open() {
    let o = opts(R);
    let fs = SimFs::new();
    let db = open(&fs, opts(0)).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 10, 100);
    db.close().unwrap();
    let res = reserve_path();
    fs.fail_next(
        SimOp::Sync,
        move |p: &Path| p == res,
        io::ErrorKind::StorageFull,
        1,
    );
    let r = open(&fs, o.clone());
    assert_eq!(fs.faults_fired(), 1, "fixture: the reserve is synced");
    assert!(
        matches!(&r, Err(e) if is_no_space(e)),
        "want NoSpace, got {:?}",
        r.as_ref().map(|db| db.recovery_report())
    );
    drop(r);
    fs.clear_faults();
    let img = fs.crash(
        gluon_storage::fs::CrashKind::PowerLoss,
        &mut gluon_storage::fs::SimRng::new(3),
    );
    let db = open(&img, o).unwrap();
    check_acked(&db, &m, None).unwrap();
    reserve_is_full_size(&img, R).unwrap();
}
