//! Slice 030, F5 (`the design notes`):
//! `close` and `sync_wal` must sync a healthy WAL even when a background
//! job poisoned the store. Only a WAL failure skips the sync.
//!
//! Each test acks writes with `sync = false`, then poisons the store
//! through a failure that does not touch the WAL (a compaction or flush
//! whose table write fails), then calls `close` or `sync_wal`, then loses
//! power with several seeds. Every acked write must survive every seed.
//! `close` still returns the original error.
//!
//! Spec ambiguity (reported): what `sync_wal` returns on a store poisoned
//! by a background job once it has synced the WAL (`Ok`, or `Poisoned`
//! after syncing). The tests check durability only.

mod audit_util;

use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::Arc;

use audit_util::is_table;
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, SimFs, SimOp, SimRng};
use gluon_storage::{Db, Error, Options, WriteBatch};

const DIR: &str = "/db";
type Model = BTreeMap<Vec<u8>, Vec<u8>>;
const POWER_LOSSES: u64 = 16;

fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.block_bytes = 256;
    o.block_cache_bytes = 0;
    o.l0_compaction_trigger = 8;
    o.background = Background::Manual;
    o
}

fn open(fs: &SimFs) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), opts())
}

fn put(db: &Db, m: &mut Model, k: &str, v: &str, sync: bool) {
    let mut b = WriteBatch::new();
    b.put(k.as_bytes(), v.as_bytes());
    db.write(&b, sync).unwrap();
    m.insert(k.as_bytes().to_vec(), v.as_bytes().to_vec());
}

/// An open store with two flushed L0 tables (durable), then `sync = false`
/// writes acked after them, only in the WAL and not synced.
fn store_with_unsynced_acks() -> (SimFs, Db, Model) {
    let fs = SimFs::new();
    let db = open(&fs).unwrap();
    let mut m = Model::new();
    for round in 0..2 {
        for i in 0..20 {
            put(&db, &mut m, &format!("t{round}-{i:02}"), "flushed", false);
        }
        db.flush().unwrap();
    }
    for i in 0..30 {
        put(
            &db,
            &mut m,
            &format!("late{i:02}"),
            &format!("unsynced-{i}"),
            false,
        );
    }
    (fs, db, m)
}

/// Poisons `db` through a compaction whose output table cannot be
/// created: the WAL is untouched and healthy.
fn poison_by_compaction(fs: &SimFs, db: &Db) {
    fs.fail_next(SimOp::Create, is_table, io::ErrorKind::StorageFull, 1);
    let r = db.compact();
    assert!(r.is_err(), "fixture: the compaction must fail: {r:?}");
    assert_eq!(fs.faults_fired(), 1, "fixture: the fault fired");
    assert!(
        matches!(db.put(b"x", b"y"), Err(Error::Poisoned)),
        "fixture: the failed compaction poisoned the store"
    );
}

/// Every power loss of `fs` keeps every key of `m`. Returns the failures.
fn survives_power_loss(fs: &SimFs, m: &Model, ctx: &str) -> Vec<String> {
    let mut failures = Vec::new();
    for s in 0..POWER_LOSSES {
        let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(s));
        let db = match open(&img) {
            Ok(db) => db,
            Err(e) => {
                failures.push(format!("{ctx} seed {s}: reopen: {e}"));
                continue;
            }
        };
        let missing = m
            .iter()
            .filter(|(k, v)| db.get(k).ok().flatten().as_ref() != Some(*v))
            .count();
        if missing > 0 {
            failures.push(format!(
                "{ctx} seed {s}: {missing} of {} acked keys lost",
                m.len()
            ));
        }
    }
    failures
}

/// F5: `close` after a background (compaction) failure must still sync the
/// healthy WAL, then return the original error.
#[test]
fn f5_close_after_a_background_poison_syncs_the_wal() {
    let (fs, db, m) = store_with_unsynced_acks();
    poison_by_compaction(&fs, &db);
    let r = db.close();
    assert!(r.is_err(), "close returns the original error: {r:?}");
    let failures = survives_power_loss(&fs, &m, "close");
    assert!(
        failures.is_empty(),
        "close did not make the acked writes durable: {failures:#?}"
    );
}

/// F5: `sync_wal` after a background failure must still sync the WAL.
#[test]
fn f5_sync_wal_after_a_background_poison_syncs_the_wal() {
    let (fs, db, m) = store_with_unsynced_acks();
    poison_by_compaction(&fs, &db);
    let _ = db.sync_wal();
    let failures = survives_power_loss(&fs, &m, "sync_wal");
    drop(db);
    assert!(
        failures.is_empty(),
        "sync_wal did not make the acked writes durable: {failures:#?}"
    );
}

/// F5, a flush failure: writes sealed into a memtable whose flush fails,
/// then more acked writes in the new segment. `close` must sync them.
#[test]
fn f5_close_after_a_failed_flush_syncs_the_wal() {
    let fs = SimFs::new();
    let mut o = opts();
    o.memtable_bytes = 64 << 10;
    let db = Db::open(Arc::new(fs.clone()), Path::new(DIR), o).unwrap();
    let mut m = Model::new();
    let mut i = 0;
    // Fill until a memtable is sealed (Manual: the flush waits).
    while db.shape().imms == 0 {
        put(&db, &mut m, &format!("a{i:05}"), &"x".repeat(200), false);
        i += 1;
    }
    for j in 0..20 {
        put(&db, &mut m, &format!("b{j:03}"), "after the seal", false);
    }
    fs.fail_next(SimOp::Sync, is_table, io::ErrorKind::Other, 1);
    let r = db.run_background_once();
    assert!(r.is_err(), "fixture: the flush must fail: {r:?}");
    assert_eq!(fs.faults_fired(), 1);
    let r = db.close();
    assert!(r.is_err(), "close returns the original error: {r:?}");
    let failures = survives_power_loss(&fs, &m, "close after a failed flush");
    assert!(
        failures.is_empty(),
        "close did not make the acked writes durable: {failures:#?}"
    );
}

/// Guard: a WAL sync failure still skips the sync and is reported; no
/// write after it is acked.
#[test]
fn guard_a_wal_failure_still_poisons_close() {
    let (fs, db, _) = store_with_unsynced_acks();
    let wal = |p: &Path| p.extension().is_some_and(|e| e == "log");
    fs.fail_next(SimOp::Sync, wal, io::ErrorKind::Other, 1);
    let mut b = WriteBatch::new();
    b.put(b"k", b"v");
    assert!(db.write(&b, true).is_err());
    assert!(matches!(db.write(&b, false), Err(Error::Poisoned)));
    assert!(db.close().is_err());
}
