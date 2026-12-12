//! Slice 032, the reserve file: red tests 2 (a full disk with a reserve),
//! 4 (the compaction ENOSPC loop), 7 (the reserve crash sweep) and 8
//! (`RESERVE` is never touched by recovery), and the file's write protocol
//! ("written in full, zeros, in chunks of at most 1 MiB, synced, then
//! `sync_dir(dir)`", as the last step of the open).
//!
//! Seeds: `GLUON_AUDIT_SEEDS` (default as each test says),
//! `GLUON_AUDIT_SEED=n` replays one. A failure names its seed.

mod audit_util;
mod full_disk_util;

use std::io;
use std::path::Path;

use audit_util::open_ops;
use full_disk_util::*;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimOp, SimRng};
use gluon_storage::{Db, Error, Options};

/// A store with acknowledged data and a reserve, whose disk then filled
/// while it ran: test 1's state. Returns the file system (store not
/// closed), the acked model and the failed write.
fn ran_out_of_space(o: &Options) -> (SimFs, Db, Model, (Vec<u8>, Vec<u8>)) {
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 200, 100);
    fill_disk(&fs, 4 << 20, 2 << 10);
    let (failed, _e) = put_until_full(&db, &mut m, "b", 10_000);
    assert!(
        fs.full_rejections() > 0,
        "fixture: no write ran out of space"
    );
    (fs, db, m, failed)
}

/// Test 2's checks on an open over the full disk: it succeeds, reports
/// `reserve_released`, and serves every acknowledged key; then, after
/// freeing space and reopening, `RESERVE` is back and writes succeed.
fn reopen_full_then_free(
    fs: &SimFs,
    o: &Options,
    m: &Model,
    failed: &(Vec<u8>, Vec<u8>),
    ctx: &str,
) {
    let r = reserve_of(o);
    let db = open(fs, o.clone()).unwrap_or_else(|e| {
        panic!("{ctx}: a read-write open on a full disk with a reserve must succeed, got {e:?}")
    });
    assert!(
        db.recovery_report().reserve_released,
        "{ctx}: the open ran out of space and must report reserve_released"
    );
    reserve_matches_report(fs, &db, r).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    check_acked(&db, m, Some(failed)).unwrap_or_else(|e| panic!("{ctx}: after the release: {e}"));
    // Whether the failed write landed decides the model from here.
    let mut m = m.clone();
    if db.get(&failed.0).unwrap().is_some() {
        m.insert(failed.0.clone(), failed.1.clone());
    }
    drop(db);

    shrink_filler(fs, r + (1 << 20));
    let db = open(fs, o.clone()).unwrap_or_else(|e| panic!("{ctx}: open after freeing space: {e}"));
    let rep = db.recovery_report();
    assert!(
        !rep.reserve_released && !rep.reserve_missing,
        "{ctx}: an open with space must neither release nor miss the reserve: {rep:?}"
    );
    reserve_is_full_size(fs, r).unwrap_or_else(|e| panic!("{ctx}: after freeing space: {e}"));
    check_acked(&db, &m, None).unwrap_or_else(|e| panic!("{ctx}: after freeing space: {e}"));
    put_acked(&db, &mut m, "c", 100, 100);
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: close after writing again: {e}"));
}

/// Red test 2: after test 1, close and reopen on the same full disk.
#[test]
fn full_disk_with_a_reserve_reopens_after_close() {
    let o = opts(R);
    let (fs, db, m, failed) = ran_out_of_space(&o);
    let _ = db.close();
    reopen_full_then_free(&fs, &o, &m, &failed, "after close");
}

/// Red test 2, after a power loss or a process crash instead of a close
/// (several images).
#[test]
fn full_disk_with_a_reserve_reopens_after_a_crash() {
    let o = opts(R);
    let (fs, _db, m, failed) = ran_out_of_space(&o);
    let mut rng = SimRng::new(32);
    for i in 0..6 {
        let kind = if i % 3 == 2 {
            CrashKind::Process
        } else {
            CrashKind::PowerLoss
        };
        let img = fs.fork().crash(kind, &mut rng);
        assert!(
            disk_filled(&img),
            "fixture: the full disk survives the crash"
        );
        reopen_full_then_free(&img, &o, &m, &failed, &format!("image {i} ({kind:?})"));
    }
}

// ---------------------------------------------------------------------------
// Test 4: the compaction ENOSPC loop

fn compaction_opts() -> Options {
    let mut o = opts(R);
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 12;
    o
}

/// Red test 4: a compaction output hits ENOSPC and the store poisons with
/// `NoSpace`. Reopened with the reserve, the open succeeds; the compaction
/// then completes or poisons with `NoSpace` again; either way every acked
/// key is readable after the next power loss and open (a read-write open,
/// or, if that finds no space, a read-only one), and an open after the
/// filler goes succeeds.
#[test]
fn compaction_enospc_loop() {
    let o = compaction_opts();
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut m = Model::new();
    for round in 0..4u64 {
        for i in 0..100u64 {
            let (k, v) = (key("k", i), value(&format!("r{round}"), i, 200));
            db.write(&batch(&k, &v), true).unwrap();
            m.insert(k, v);
        }
        db.flush().unwrap();
    }
    assert_eq!(
        db.shape().tables.first().copied(),
        Some(4),
        "fixture: 4 L0 tables"
    );
    fill_disk(&fs, 4 << 20, 0);
    let r = db.compact();
    assert!(
        fs.full_rejections() > 0,
        "fixture: the compaction found space"
    );
    assert!(
        matches!(&r, Err(e) if is_no_space(e)),
        "a compaction whose output ran out of space must fail with NoSpace, got {r:?}"
    );
    let r = db.put(b"later", b"x");
    assert!(matches!(r, Err(Error::Poisoned)), "put after: {r:?}");
    drop(db);

    let db = open(&fs, o.clone())
        .unwrap_or_else(|e| panic!("the reopen with a reserve must succeed, got {e:?}"));
    assert!(
        db.recovery_report().reserve_released,
        "the reopen must release the reserve"
    );
    check_acked(&db, &m, None).unwrap();
    match db.compact() {
        Ok(()) => {}
        Err(e) if is_no_space(&e) => {}
        Err(e) => {
            panic!("the compaction after the release must complete or fail with NoSpace: {e:?}")
        }
    }
    check_acked(&db, &m, None).unwrap();

    let mut rng = SimRng::new(4);
    for i in 0..4 {
        let img = fs.fork().crash(CrashKind::PowerLoss, &mut rng);
        let ctx = format!("power loss {i}");
        match open(&img, o.clone()) {
            Ok(db) => {
                check_acked(&db, &m, None).unwrap_or_else(|e| panic!("{ctx}: {e}"));
                reserve_matches_report(&img, &db, R).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            }
            Err(e) if is_no_space(&e) => {
                let ro = img.fork();
                let db = open(&ro, read_only(o.clone())).unwrap_or_else(|e| {
                    panic!("{ctx}: the read-write open found no space; a read-only open must work: {e:?}")
                });
                check_acked(&db, &m, None).unwrap_or_else(|e| panic!("{ctx}: read-only: {e}"));
            }
            Err(e) => panic!("{ctx}: open after the power loss: {e:?}"),
        }
        let img = img.fork().crash(CrashKind::PowerLoss, &mut rng);
        free_disk(&img);
        let db = open(&img, o.clone()).unwrap_or_else(|e| {
            panic!("{ctx}: an open after the filler is removed must succeed: {e:?}")
        });
        check_acked(&db, &m, None).unwrap_or_else(|e| panic!("{ctx}: after freeing: {e}"));
        reserve_is_full_size(&img, R).unwrap_or_else(|e| panic!("{ctx}: after freeing: {e}"));
    }
}

// ---------------------------------------------------------------------------
// Test 7: the reserve crash sweep

/// A reserve over several 1 MiB chunks.
const BIG_R: u64 = (2 << 20) + 4096;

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

/// Cuts power at every mutating op of an open of `base` (measured on a
/// fork), ends each cut in each crash kind, and checks that the next open
/// succeeds, every acked key is there, and `RESERVE` is absent or exactly
/// `reserve_bytes`, or (review round 2, L2) a partial one the open kept
/// with `reserve_missing`, and agrees with the report
/// ([`reserve_matches_report`]), after the open and after one more power
/// loss and open. `full` says whether the disk is full (so the reserve may
/// stay missing).
fn sweep(base: &SimFs, o: &Options, m: &Model, full: bool, test: &str) {
    let r = reserve_of(o);
    let total = open_ops(base, |f| open(f, o.clone()).is_ok());
    assert!(total > 0, "{test}: fixture: the open writes");
    for_each_seed(test, 2, |seed| {
        let mut rng = SimRng::new(seed ^ 0x7E5E);
        for n in 0..total {
            for end in ENDS {
                let ctx = format!("cut after {n} of {total} ops, {end}");
                let img = base.fork();
                img.cut_power_after(n);
                let res = open(&img, o.clone());
                assert!(img.is_powered_off(), "{ctx}: fixture: the cut did not land");
                drop(res);
                let img = end_image(&img, end, &mut rng);
                let db = open(&img, o.clone()).unwrap_or_else(|e| {
                    panic!("{ctx}: the open after the cut must succeed: {e:?}")
                });
                check_acked(&db, m, None).unwrap_or_else(|e| panic!("{ctx}: {e}"));
                if !full {
                    reserve_is_full_size(&img, r).unwrap_or_else(|e| {
                        panic!("{ctx}: with space, the open must leave the full reserve: {e}")
                    });
                }
                reserve_matches_report(&img, &db, r).unwrap_or_else(|e| panic!("{ctx}: {e}"));
                drop(db);
                // And it stays so after one more power loss.
                let img = img.crash(CrashKind::PowerLoss, &mut rng);
                let db = open(&img, o.clone())
                    .unwrap_or_else(|e| panic!("{ctx}: open after a further power loss: {e:?}"));
                check_acked(&db, m, None).unwrap_or_else(|e| panic!("{ctx}, then power loss: {e}"));
                reserve_matches_report(&img, &db, r)
                    .unwrap_or_else(|e| panic!("{ctx}, then power loss: {e}"));
            }
        }
    });
}

/// Red test 7, creation: a store without `RESERVE` is opened with a
/// reserve of three chunks; power is cut at every mutating op of that open
/// (reserve creation is its last step).
#[test]
fn reserve_crash_sweep_over_creation() {
    let fs = SimFs::new();
    let db = open(&fs, opts(0)).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 100, 100);
    db.close().unwrap();
    let o = opts(BIG_R);
    sweep(&fs, &o, &m, false, "reserve_crash_sweep_over_creation");
}

/// Red test 7, release and rerun: a store with `RESERVE` on a full disk;
/// power is cut at every mutating op of the open that releases it and
/// reruns.
#[test]
fn reserve_crash_sweep_over_release_and_rerun() {
    let o = opts(R);
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 100, 100);
    db.close().unwrap();
    reserve_is_full_size(&fs, R)
        .unwrap_or_else(|e| panic!("the first open must create RESERVE: {e}"));
    fill_disk(&fs, 1 << 20, 0);
    // The open on the full disk releases the reserve (fork: dry run).
    let probe = fs.fork();
    let db = open(&probe, o.clone())
        .unwrap_or_else(|e| panic!("the open on the full disk must succeed by releasing: {e:?}"));
    assert!(db.recovery_report().reserve_released);
    drop(db);
    sweep(
        &fs,
        &o,
        &m,
        true,
        "reserve_crash_sweep_over_release_and_rerun",
    );
}

/// Red test 7, release and rerun, with a reserve over several 1 MiB chunks
/// (review round 2, L2): the open on the full disk releases `RESERVE`,
/// reruns, then writes the reserve in place and runs out of space. A cut
/// after one or two of its chunks were handed to the OS can leave a
/// partial `RESERVE` that the next open, on the still full disk, cannot
/// grow: it keeps it and reports `reserve_missing`, which the sweep's
/// check accepts ([`reserve_matches_report`]: absent, full size, or partial
/// with `reserve_missing`).
#[test]
fn reserve_crash_sweep_over_release_and_rerun_multi_chunk() {
    let o = opts(BIG_R);
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 100, 100);
    db.close().unwrap();
    reserve_is_full_size(&fs, BIG_R)
        .unwrap_or_else(|e| panic!("the first open must create RESERVE: {e}"));
    fill_disk(&fs, 1 << 20, 0);
    let probe = fs.fork();
    let db = open(&probe, o.clone())
        .unwrap_or_else(|e| panic!("the open on the full disk must succeed by releasing: {e:?}"));
    assert!(db.recovery_report().reserve_released);
    drop(db);
    sweep(
        &fs,
        &o,
        &m,
        true,
        "reserve_crash_sweep_over_release_and_rerun_multi_chunk",
    );
}

// ---------------------------------------------------------------------------
// Test 8: RESERVE is never touched by recovery

/// Red test 8: across reopens, crash images (power loss and process crash,
/// cut at random points of a workload with flushes and compactions) and
/// recoveries, `RESERVE` is never moved to `lost/`, never reported (in
/// `lost_files` or the recovery report), and stays exactly
/// `reserve_bytes` zero bytes.
#[test]
fn reserve_is_never_touched_by_recovery() {
    let mut o = opts(R);
    o.memtable_bytes = 8 << 10;
    o.l0_compaction_trigger = 2;
    o.table_bytes = 4 << 10;
    for_each_seed("reserve_is_never_touched_by_recovery", 8, |seed| {
        let mut rng = SimRng::new(seed ^ 0x8888);
        let mut fs = SimFs::new();
        let mut m = Model::new();
        for cycle in 0..6u64 {
            let ctx = format!("cycle {cycle}");
            let db = open(&fs, o.clone()).unwrap_or_else(|e| panic!("{ctx}: open: {e:?}"));
            reserve_is_full_size(&fs, R).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let rep = db.recovery_report();
            let named = |v: &[String]| v.iter().any(|n| n.contains(RESERVE_NAME));
            assert!(
                !named(&db.lost_files()) && !named(&rep.lost_files) && !named(&rep.damaged_wal),
                "{ctx}: RESERVE reported by recovery: {rep:?}"
            );
            assert!(
                !names_under(&fs, &dir().join("lost"))
                    .iter()
                    .any(|n| n.contains(RESERVE_NAME)),
                "{ctx}: RESERVE in lost/"
            );
            assert!(
                !rep.reserve_released && !rep.reserve_missing,
                "{ctx}: {rep:?}"
            );
            check_acked(&db, &m, None).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            // A workload with flushes and compactions, cut at a random op.
            fs.cut_power_after(rng.below(300));
            let mut maybe: Option<(Vec<u8>, Vec<u8>)> = None;
            for i in 0..80u64 {
                if rng.chance(1, 10) {
                    match db.flush() {
                        Ok(()) => continue,
                        Err(_) if fs.is_powered_off() => break,
                        Err(e) => panic!("{ctx}: flush failed with power on: {e:?}"),
                    }
                }
                let (k, v) = (key("w", rng.below(60)), value(&format!("{cycle}"), i, 150));
                match db.write(&batch(&k, &v), true) {
                    Ok(_) => {
                        m.insert(k, v);
                    }
                    Err(_) if fs.is_powered_off() => {
                        maybe = Some((k, v));
                        break;
                    }
                    Err(e) => panic!("{ctx}: write failed with power on: {e:?}"),
                }
            }
            if !fs.is_powered_off() {
                fs.cut_power_after(u64::MAX);
            }
            drop(db);
            let kind = if rng.chance(1, 2) {
                CrashKind::PowerLoss
            } else {
                CrashKind::Process
            };
            fs = if fs.is_powered_off() || rng.chance(1, 2) {
                fs.crash(kind, &mut rng)
            } else {
                fs
            };
            // The failed write may have landed: take what the store shows.
            if let Some((k, v)) = maybe {
                let probe = fs.fork();
                let db = open(&probe, o.clone()).unwrap();
                if db.get(&k).unwrap().as_ref() == Some(&v) {
                    m.insert(k, v);
                }
            }
        }
    });
}

fn names_under(fs: &SimFs, d: &Path) -> Vec<String> {
    fs.list(d).unwrap_or_default()
}

/// Test 8: a read-write open of a store whose `RESERVE` is the right size
/// does not touch it: no create, write, rename or remove of it.
#[test]
fn reopen_leaves_a_full_size_reserve_alone() {
    let o = opts(R);
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 20, 100);
    db.close().unwrap();
    reserve_is_full_size(&fs, R).unwrap_or_else(|e| panic!("the first open must create it: {e}"));
    let rec = RecFs::new(fs.clone());
    let db = open_on(rec.arc(), o.clone()).unwrap();
    let touched: Vec<Rec> = rec
        .take()
        .into_iter()
        .filter(|r| r.touches(&reserve_path()))
        .collect();
    assert!(
        touched.is_empty(),
        "an open with a full-size RESERVE must not touch it: {touched:?}"
    );
    check_acked(&db, &m, None).unwrap();
}

/// "Created by open: when it is missing or the wrong size": a short or a
/// long `RESERVE` (a crash mid-write, a changed `reserve_bytes`) becomes
/// exactly `reserve_bytes` zeros.
#[test]
fn a_wrong_size_reserve_is_rewritten() {
    for (what, len) in [("short", R / 3), ("long", R + 5000), ("empty", 0)] {
        let fs = SimFs::new();
        let db = open(&fs, opts(0)).unwrap();
        let mut m = Model::new();
        put_acked(&db, &mut m, "a", 20, 100);
        db.close().unwrap();
        let mut f = fs.create(&reserve_path()).unwrap();
        f.append(&vec![0u8; len as usize]).unwrap();
        f.sync().unwrap();
        drop(f);
        fs.sync_dir(dir()).unwrap();
        let db = open(&fs, opts(R)).unwrap_or_else(|e| panic!("{what}: open: {e:?}"));
        reserve_is_full_size(&fs, R).unwrap_or_else(|e| panic!("{what} RESERVE: {e}"));
        check_acked(&db, &m, None).unwrap();
        drop(db);
        // Durable.
        let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(len));
        reserve_is_full_size(&img, R).unwrap_or_else(|e| panic!("{what}, after a power loss: {e}"));
    }
}

/// "The file": `RESERVE` is written in full, zeros, in appends of at most
/// 1 MiB, synced, then `dir` is synced; it is the last step of the open
/// (nothing else is written after it); and it survives a power loss right
/// after the open returns.
#[test]
fn reserve_is_written_in_chunks_synced_then_dir_synced_last() {
    for (what, prior) in [("new store", false), ("existing store", true)] {
        let sim = SimFs::new();
        let mut m = Model::new();
        if prior {
            let db = open(&sim, opts(0)).unwrap();
            put_acked(&db, &mut m, "a", 30, 100);
            db.close().unwrap();
        }
        let rec = RecFs::new(sim.clone());
        let db = open_on(rec.arc(), opts(BIG_R)).unwrap();
        let log = rec.take();
        let res = reserve_path();
        let Some(first) = log.iter().position(|r| r.touches(&res)) else {
            panic!("{what}: the open never wrote RESERVE");
        };
        let tail = &log[first..];
        assert_eq!(tail[0], Rec::Create(res.clone()), "{what}: {tail:?}");
        let mut written = 0u64;
        let mut synced_at = None;
        for (i, r) in tail.iter().enumerate() {
            match r {
                Rec::Append(p, n, zero) if *p == res => {
                    assert!(*n <= 1 << 20, "{what}: an append of {n} B, over 1 MiB");
                    assert!(*zero, "{what}: RESERVE holds non-zero bytes");
                    assert!(synced_at.is_none(), "{what}: an append after the sync");
                    written += *n as u64;
                }
                Rec::Sync(p) | Rec::SyncFile(p) if *p == res => synced_at = Some(i),
                _ => {}
            }
        }
        assert_eq!(written, BIG_R, "{what}: RESERVE written in full");
        let s = synced_at.unwrap_or_else(|| panic!("{what}: RESERVE never synced: {tail:?}"));
        let dir_sync = tail[s..]
            .iter()
            .position(|r| *r == Rec::SyncDir(dir().to_path_buf()))
            .unwrap_or_else(|| panic!("{what}: no sync_dir({DIR}) after RESERVE's sync: {tail:?}"));
        let after = &tail[s + dir_sync + 1..];
        assert!(
            after.is_empty(),
            "{what}: RESERVE must be the open's last step; after it: {after:?}"
        );
        let others: Vec<&Rec> = tail
            .iter()
            .filter(|r| !r.touches(&res) && **r != Rec::SyncDir(dir().to_path_buf()))
            .filter(|r| !matches!(r, Rec::Flush(p) if *p == res))
            .collect();
        assert!(
            others.is_empty(),
            "{what}: other writes interleaved with RESERVE's: {others:?}"
        );
        check_acked(&db, &m, None).unwrap();
        // Durable once the open returns.
        let img = sim.fork().crash(CrashKind::PowerLoss, &mut SimRng::new(7));
        reserve_is_full_size(&img, BIG_R)
            .unwrap_or_else(|e| panic!("{what}: after a power loss: {e}"));
        drop(db);
    }
}

/// Canary for test 7's check: a partial `RESERVE` is caught, an absent or
/// full one passes.
#[test]
fn canary_partial_reserve_is_caught() {
    let fs = SimFs::new();
    fs.create_dir_all(dir()).unwrap();
    assert!(reserve_absent_or_full(&fs, 100).is_ok());
    let mut f = fs.create(&reserve_path()).unwrap();
    f.append(&[0u8; 99]).unwrap();
    f.sync().unwrap();
    assert!(
        reserve_absent_or_full(&fs, 100).is_err(),
        "a partial RESERVE passed"
    );
    f.append(&[0u8; 1]).unwrap();
    f.sync().unwrap();
    assert!(reserve_absent_or_full(&fs, 100).is_ok());
    let mut g = fs.create(&dir().join("x")).unwrap();
    g.append(b"x").unwrap();
    drop(g);
    fs.rename(&dir().join("x"), &reserve_path()).unwrap();
    assert!(
        reserve_is_full_size(&fs, 1).is_err(),
        "a non-zero RESERVE passed"
    );
}

// ---------------------------------------------------------------------------
// Ruling 2: StorageFull from the fsync itself is not "out of space"

/// Ruling 2: on the open path every `sync()` follows a `flush()`, so a
/// `StorageFull` from the sync itself (delayed allocation, NFS) comes from
/// the fsync. It is not retried in-process and does not release the
/// reserve: the open fails with `NoSpace`, and `RESERVE` is still there,
/// whole. (The disk is not full here: only the fsync reports it.)
#[test]
fn storage_full_from_an_fsync_in_open_fails_and_keeps_the_reserve() {
    let o = opts(R);
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 50, 100);
    db.close().unwrap();
    let res = reserve_path();
    fs.fail_next(
        SimOp::Sync,
        move |p: &Path| p.starts_with(DIR) && p != res,
        io::ErrorKind::StorageFull,
        1,
    );
    let r = open(&fs, o.clone());
    assert_eq!(fs.faults_fired(), 1, "fixture: the open synced no file");
    assert!(
        matches!(&r, Err(e) if is_no_space(e)),
        "an open whose fsync reports StorageFull must fail with NoSpace, got {:?}",
        r.as_ref().err()
    );
    drop(r);
    reserve_is_full_size(&fs, R)
        .unwrap_or_else(|e| panic!("a StorageFull fsync must not release the reserve: {e}"));
    // After a power loss (the ruling's restart), the store opens and keeps
    // every acknowledged write.
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(2));
    let db = open(&img, o).unwrap_or_else(|e| panic!("open after the restart: {e:?}"));
    check_acked(&db, &m, None).unwrap();
}

// ---------------------------------------------------------------------------
// Ruling 6: reserve_bytes = Some(0) with an existing RESERVE

/// A closed store with acknowledged data and a planted `RESERVE` of `R`
/// zeros, durable (planted by hand, so the test does not depend on the
/// open creating it).
fn store_with_planted_reserve() -> (SimFs, Model) {
    let fs = SimFs::new();
    let db = open(&fs, opts(0)).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 30, 100);
    db.close().unwrap();
    let mut f = fs.create(&reserve_path()).unwrap();
    f.append(&vec![0u8; R as usize]).unwrap();
    f.sync().unwrap();
    drop(f);
    fs.sync_dir(dir()).unwrap();
    (fs, m)
}

/// Ruling 6: a read-write open with `reserve_bytes = Some(0)` removes an
/// existing `RESERVE`, then syncs `dir`, so the removal is durable.
#[test]
fn disabled_reserve_is_removed_by_a_read_write_open() {
    let (fs, m) = store_with_planted_reserve();
    let rec = RecFs::new(fs.clone());
    let db = open_on(rec.arc(), opts(0)).unwrap();
    let log = rec.take();
    assert!(
        reserve_bytes_on(&fs).is_none(),
        "a read-write open with reserve_bytes = Some(0) must remove RESERVE"
    );
    let removed = log
        .iter()
        .position(|r| *r == Rec::Remove(reserve_path()))
        .expect("RESERVE removed through Fs::remove");
    assert!(
        log[removed..].contains(&Rec::SyncDir(dir().to_path_buf())),
        "the removal of RESERVE must be followed by sync_dir({DIR}): {:?}",
        &log[removed..]
    );
    check_acked(&db, &m, None).unwrap();
    let mut rng = SimRng::new(6);
    for _ in 0..8 {
        let img = fs.fork().crash(CrashKind::PowerLoss, &mut rng);
        assert!(
            reserve_bytes_on(&img).is_none(),
            "the removal of RESERVE did not survive a power loss"
        );
    }
}

/// Ruling 6: a read-only open with `reserve_bytes = Some(0)` leaves an
/// existing `RESERVE` alone (and writes nothing at all).
#[test]
fn disabled_reserve_is_left_alone_by_a_read_only_open() {
    let (fs, m) = store_with_planted_reserve();
    let r = without_mutation(&fs, |fs| {
        let db = open(fs, read_only(opts(0)))?;
        check_acked(&db, &m, None).unwrap();
        db.close()
    });
    match r {
        Ok(Ok(())) => {}
        Ok(Err(e)) => panic!("read-only open: {e:?}"),
        Err((_, why)) => panic!("a read-only open must leave RESERVE and all else alone: {why}"),
    }
    reserve_is_full_size(&fs, R).unwrap();
}
