//! Slice 026, acceptance 3: `close` syncs the WAL (DUR-4, first half).
//!
//! - With `sync_writes = false`: write, `close`, crash the `SimFs` (power
//!   loss, or a process crash then a power loss), reopen: every write
//!   acknowledged before `close` is present, in every background mode.
//! - A planted failure of the WAL sync in `close` is returned as an error.
//! - The worker's poison cause comes first (green on main).
//! - `close` syncs only if the WAL holds unsynced bytes: with nothing
//!   unsynced, a failing sync is never reached (green on main, which never
//!   syncs in `close`).
//! - `Drop` without `close` does not sync the WAL (green on main: today's
//!   behaviour, kept by the slice).
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 50), `GLUON_CRASH_SEED=n` replays one.

mod bg_util;
mod store_safety_util;

use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use bg_util::{Ev, HookFs, is_log, is_table, wait_until};
use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Error, Options};
use store_safety_util::*;

const DIR: &str = "/db";

fn dir() -> &'static Path {
    Path::new(DIR)
}

fn opts(mode: Background) -> Options {
    {
        // `Options` is `#[non_exhaustive]` (slice 028).
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 4 << 10;
        o.wal_segment_bytes = 3 << 10;
        o.block_bytes = 256;
        o.table_bytes = 4 << 10;
        o.l0_compaction_trigger = 3;
        o.level_base_bytes = 16 << 10;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o.block_cache_bytes = 0;
        o.background = mode;
        o.max_imms = 2;
        o.l0_stop_trigger = 12;
        o
    }
}

const MODES: [Background; 3] = [Background::Inline, Background::Manual, Background::Threads];

/// Unsynced random writes (with flushes and rollovers along the way);
/// returns the model of every acknowledged write.
fn write_unsynced(db: &Db, rng: &mut SimRng, n: usize, mode: Background) -> Model {
    let u = universe();
    let mut m = Model::new();
    for _ in 0..n {
        let (b, after) = rand_batch(rng, &u, &m);
        db.write(&b, false).unwrap();
        m = after;
        if mode == Background::Manual && db.shape().imms > 0 && rng.chance(1, 2) {
            // Some sealed memtables stay pending at close; never two, so a
            // write never waits for a flush nobody runs.
            db.run_background_once().unwrap();
        }
        if mode == Background::Manual && db.shape().imms > 1 {
            db.run_background_once().unwrap();
        }
    }
    // The last writes are surely unsynced: no rollover after them.
    for i in 0..8 {
        let k = format!("last{i}").into_bytes();
        let v = vec![b'z'; 20];
        db.put(&k, &v).unwrap();
        m.insert(k, v);
    }
    m
}

/// Every acknowledged write survives a clean `close` followed by a power
/// loss, with `sync_writes = false`, in every mode; several power-loss
/// images per run.
#[test]
fn close_makes_every_acknowledged_write_durable() {
    for_each_seed("close_makes_every_acknowledged_write_durable", 50, |seed| {
        for mode in MODES {
            let mut rng = SimRng::new(seed ^ 0x26_6000);
            let sim = SimFs::new();
            let db = Db::open(Arc::new(sim.clone()), dir(), opts(mode)).unwrap();
            let n = 20 + rng.below(120) as usize;
            let m = write_unsynced(&db, &mut rng, n, mode);
            db.close()
                .unwrap_or_else(|e| panic!("{mode:?}: close: {e}"));
            for i in 0..4 {
                let end = if i == 3 {
                    End::ProcessThenPowerLoss
                } else {
                    End::PowerLoss
                };
                let ctx = format!("{mode:?}, {n} writes, image {i} ({end:?})");
                let img = crash_image(&sim, end, &mut rng);
                let db = Db::open(Arc::new(img), dir(), opts(Background::Inline))
                    .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
                assert_db_eq(&db, &m, &universe(), &ctx);
            }
        }
    });
}

/// A planted failure of the WAL sync in `close` is returned, as an I/O
/// error carrying the planted cause, in every mode.
#[test]
fn close_returns_a_planted_wal_sync_failure() {
    for mode in MODES {
        let sim = SimFs::new();
        let hook = HookFs::over(&sim);
        let db = Db::open(hook.clone(), dir(), opts(mode)).unwrap();
        let m = write_unsynced(&db, &mut SimRng::new(0x26_6100), 30, mode);
        assert!(!m.is_empty());
        let syncs = Arc::new(AtomicUsize::new(0));
        {
            let syncs = Arc::clone(&syncs);
            hook.set_hook(move |ev| match ev {
                Ev::Sync(p) | Ev::SyncFile(p) if is_log(p) => {
                    syncs.fetch_add(1, Ordering::SeqCst);
                    Err(io::Error::other("planted WAL sync failure"))
                }
                _ => Ok(()),
            });
        }
        match db.close() {
            Err(Error::Io(e)) => assert!(
                e.to_string().contains("planted WAL sync failure"),
                "{mode:?}: close returned another I/O error: {e}"
            ),
            Err(e) => panic!("{mode:?}: close returned {e}, not the sync's I/O error"),
            Ok(()) => panic!(
                "{mode:?}: close returned Ok over unsynced writes whose WAL sync fails \
                 ({} WAL sync attempts)",
                syncs.load(Ordering::SeqCst)
            ),
        }
        assert!(syncs.load(Ordering::SeqCst) >= 1, "{mode:?}");
    }
}

/// The same with every sync of the file system failing
/// (`SimFs::set_fail_syncs`): `close` returns the error.
#[test]
fn close_returns_a_failing_sync_of_the_file_system() {
    for mode in [Background::Inline, Background::Manual] {
        let sim = SimFs::new();
        let db = Db::open(Arc::new(sim.clone()), dir(), opts(mode)).unwrap();
        write_unsynced(&db, &mut SimRng::new(0x26_6200), 30, mode);
        sim.set_fail_syncs(true);
        let r = db.close();
        assert!(
            matches!(r, Err(Error::Io(_))),
            "{mode:?}: close over a failing sync: {:?}",
            r.map_err(|e| e.to_string())
        );
    }
}

/// With nothing unsynced (every write synced, or `sync_wal` after the
/// last), `close` does not sync, so a sync that would fail is not reached
/// and `close` is `Ok`. (Green on main: `close` never syncs there.)
#[test]
fn guard_close_with_nothing_unsynced_does_not_sync() {
    for mode in [Background::Inline, Background::Manual] {
        for how in ["sync_wal", "synced writes", "no writes"] {
            let ctx = format!("{mode:?}, {how}");
            let sim = SimFs::new();
            let hook = HookFs::over(&sim);
            let db = Db::open(hook.clone(), dir(), opts(mode)).unwrap();
            match how {
                "sync_wal" => {
                    write_unsynced(&db, &mut SimRng::new(0x26_6300), 30, mode);
                    db.sync_wal().unwrap();
                }
                "synced writes" => {
                    for i in 0..20 {
                        let mut b = gluon_storage::WriteBatch::new();
                        b.put(format!("k{i}").as_bytes(), b"v");
                        db.write(&b, true).unwrap();
                    }
                }
                _ => {}
            }
            hook.set_hook(|ev| match ev {
                Ev::Sync(p) | Ev::SyncFile(p) if is_log(p) => {
                    Err(io::Error::other("a sync close should not need"))
                }
                _ => Ok(()),
            });
            db.close()
                .unwrap_or_else(|e| panic!("{ctx}: close with nothing unsynced: {e}"));
        }
    }
}

/// The worker's poison cause comes first: the flush worker's table create
/// fails and poisons the store, unsynced writes remain, and the WAL sync
/// fails too once the store is poisoned. `close` returns the worker's I/O
/// error, not a bare `Poisoned` and not the sync's error. (Green on main,
/// which returns the worker's error and never syncs.)
#[test]
fn guard_close_returns_the_worker_cause_before_the_sync_error() {
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let o = {
        // `Options` is `#[non_exhaustive]` (slice 028).
        let mut o = opts(Background::Threads);
        o.memtable_bytes = 2 << 10;
        o
    };
    let db = Db::open(hook.clone(), dir(), o).unwrap();
    hook.set_hook(|ev| match ev {
        Ev::Create(p) if is_table(p) => Err(io::Error::other("planted flush failure")),
        _ => Ok(()),
    });
    // Enough to seal one memtable (about a dozen entries); writes after the
    // worker poisoned the store fail, which is expected.
    for i in 0..15u32 {
        if db.put(format!("k{i:03}").as_bytes(), &[b'v'; 100]).is_err() {
            break;
        }
    }
    assert!(
        wait_until(Duration::from_secs(30), || db.put(b"probe", b"x").is_err()),
        "the failed flush never poisoned the store"
    );
    hook.set_hook(|ev| match ev {
        Ev::Create(p) if is_table(p) => Err(io::Error::other("planted flush failure")),
        Ev::Sync(p) | Ev::SyncFile(p) if is_log(p) => {
            Err(io::Error::other("planted WAL sync failure"))
        }
        _ => Ok(()),
    });
    match db.close() {
        Err(Error::Io(e)) => assert!(
            e.to_string().contains("planted flush failure"),
            "close returned another I/O error: {e}"
        ),
        r => panic!(
            "close must return the worker's cause: {:?}",
            r.map_err(|e| e.to_string())
        ),
    }
}

/// `Drop` without `close` keeps today's behaviour: no WAL sync. (Green on
/// main.)
#[test]
fn guard_drop_without_close_does_not_sync_the_wal() {
    for mode in MODES {
        let sim = SimFs::new();
        let hook = HookFs::over(&sim);
        let db = Db::open(hook.clone(), dir(), opts(mode)).unwrap();
        write_unsynced(&db, &mut SimRng::new(0x26_6400), 30, mode);
        let syncs = Arc::new(AtomicUsize::new(0));
        {
            let syncs = Arc::clone(&syncs);
            hook.set_hook(move |ev| {
                if let Ev::Sync(p) | Ev::SyncFile(p) = ev
                    && is_log(p)
                {
                    syncs.fetch_add(1, Ordering::SeqCst);
                }
                Ok(())
            });
        }
        drop(db);
        assert_eq!(
            syncs.load(Ordering::SeqCst),
            0,
            "{mode:?}: Drop synced the WAL"
        );
    }
}
