//! Slice 028, implementer tests: WAL replay within the memtables share.
//!
//! Replay streams the log one segment at a time into memtables as the
//! write path filled them (sealed at `memtable_bytes`, queued for their
//! flush), and flushes the oldest sealed memtable during open whenever the
//! memtables pass their share. With unchanged options the log never holds
//! more than the share, so the flush path runs only when the log was
//! written with larger memtables; these tests reopen such a log with small
//! ones.
//!
//! - The reopened store holds every write, its memtables are within their
//!   share plus one segment, and the replay wrote L0 tables.
//! - A crash at every mutating step of that open (power loss), then a
//!   clean reopen, loses nothing: tables are synced and named before the
//!   manifest snapshot that references them, and the log below the new
//!   floor is deleted only after it.
//! - Without changed options, replay restores the sealed memtables as they
//!   were: the flush queue after a reopen in `Manual` mode is the one
//!   before.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

const DIR: &str = "/db";

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

fn open(fs: &SimFs, o: Options) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), o)
}

/// The first session's options: 64 KiB memtables, two sealed, 4 KiB WAL
/// segments, `Manual` so nothing flushes.
fn big() -> Options {
    let mut o = Options::default();
    o.memtable_bytes = 64 << 10;
    o.max_imms = 2;
    o.wal_segment_bytes = 4 << 10;
    o.block_bytes = 1024;
    o.table_bytes = 64 << 10;
    o.block_cache_bytes = 0;
    o.background = Background::Manual;
    o
}

/// The second session's: 8 KiB memtables, one sealed, so a 16 KiB share.
fn small(mode: Background) -> Options {
    let mut o = big();
    o.memtable_bytes = 8 << 10;
    o.max_imms = 1;
    o.background = mode;
    o
}

fn key(i: u64) -> Vec<u8> {
    format!("key{i:08}").into_bytes()
}

/// Writes until two memtables are sealed and the third holds about half
/// of `memtable_bytes`, every write synced. Returns the model.
fn session_one(fs: &SimFs) -> Model {
    let o = big();
    let db = open(fs, o.clone()).expect("open session one");
    let mut m = Model::new();
    let mut i = 0u64;
    let full = |db: &Db| db.memory_usage().memtables.live;
    while db.shape().imms < 2 || full(&db) < 2 * o.memtable_bytes as u64 + (32 << 10) {
        let mut b = WriteBatch::new();
        for _ in 0..4 {
            let v = format!("v{i}-").repeat(1 + (i % 7) as usize).into_bytes();
            b.put(&key(i % 700), &v);
            m.insert(key(i % 700), v);
            i += 1;
        }
        if i.is_multiple_of(9) {
            b.delete(&key((i * 7) % 700));
            m.remove(&key((i * 7) % 700));
        }
        db.write(&b, true).expect("write");
    }
    assert_eq!(db.shape().imms, 2, "fixture: two sealed memtables");
    assert_eq!(
        db.shape().tables.iter().sum::<usize>(),
        0,
        "fixture: no table"
    );
    drop(db);
    m
}

fn check(db: &Db, m: &Model, ctx: &str) {
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    let want: Vec<(Vec<u8>, Vec<u8>)> = m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    assert!(
        got == want,
        "{ctx}: {} pairs, want {}",
        got.len(),
        want.len()
    );
    for (k, v) in m.iter().step_by(37) {
        assert_eq!(db.get(k).unwrap().as_ref(), Some(v), "{ctx}: get {k:?}");
    }
}

/// A log larger than the share reopens with smaller memtables: the replay
/// flushes, the store holds every write, and its memtables are within the
/// share plus one segment's records.
#[test]
fn replay_flushes_a_log_larger_than_the_share() {
    for mode in [Background::Inline, Background::Manual, Background::Threads] {
        let fs = SimFs::new();
        let m = session_one(&fs);
        let o = small(mode);
        let db = open(&fs, o.clone()).expect("reopen with small memtables");
        let u = db.memory_usage();
        let share = u.memtables.limit;
        assert_eq!(share, 16 << 10);
        // One segment is 4 KiB of log, which the memtable charges at most
        // about twice (80 bytes a version against the log's ~30).
        assert!(
            u.memtables.live <= share + (8 << 10),
            "{mode:?}: memtables after replay {u:?}"
        );
        let l0 = db.shape().tables.first().copied().unwrap_or(0);
        assert!(l0 > 0, "{mode:?}: the replay flushed no table");
        check(&db, &m, &format!("{mode:?}: after the replay"));
        // The store goes on: writes, a flush, a reopen with either options.
        // The replay may leave L0 at its stop trigger: in `Manual` mode
        // the write would wait for a step only another thread can run.
        if mode == Background::Manual {
            while db.run_background_once().unwrap() {}
        }
        db.put(b"after", b"replay").unwrap();
        db.flush().unwrap();
        drop(db);
        let mut m2 = m.clone();
        m2.insert(b"after".to_vec(), b"replay".to_vec());
        let db = open(&fs, big()).expect("reopen with the first options");
        check(&db, &m2, &format!("{mode:?}: reopened"));
        drop(db);
    }
}

/// A power loss at every mutating step of the open that replays and
/// flushes, then a clean reopen with the same small options: nothing
/// acknowledged is lost, and a second clean reopen agrees.
#[test]
fn a_crash_anywhere_in_a_flushing_replay_loses_nothing() {
    // How many mutating steps the open takes.
    let fs = SimFs::new();
    let m = session_one(&fs);
    let before = fs.mutating_ops();
    let db = open(&fs, small(Background::Manual)).expect("reopen");
    let steps = fs.mutating_ops() - before;
    check(&db, &m, "uncrashed");
    drop(db);
    assert!(steps > 20, "fixture: the open took only {steps} steps");

    let stride = if cfg!(debug_assertions) { 3 } else { 1 };
    let mut rng = SimRng::new(0x0280_2E91);
    for k in (0..steps).step_by(stride) {
        let fs = SimFs::new();
        let m = session_one(&fs);
        fs.cut_power_after(k);
        let r = open(&fs, small(Background::Manual));
        assert!(r.is_err(), "step {k}: the open survived its power cut");
        drop(r);
        let kind = if rng.chance(1, 2) {
            CrashKind::PowerLoss
        } else {
            CrashKind::Process
        };
        let fs = fs.crash(kind, &mut rng);
        let ctx = format!("cut after step {k} of {steps}, {kind:?}");
        let db =
            open(&fs, small(Background::Manual)).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
        check(&db, &m, &ctx);
        drop(db);
        let fs = fs.crash(CrashKind::PowerLoss, &mut rng);
        let db = open(&fs, big()).unwrap_or_else(|e| panic!("{ctx}: second reopen: {e}"));
        check(&db, &m, &format!("{ctx}, second reopen"));
    }
}

/// With the options unchanged, replay restores the sealed memtables: the
/// same number await their flush in `Manual` mode, nothing is flushed at
/// open, and the memtables' live bytes are what they were.
#[test]
fn replay_restores_the_sealed_memtables() {
    let fs = SimFs::new();
    let m = session_one(&fs);
    let o = big();
    let live = {
        let db = open(&fs, o.clone()).expect("reopen");
        let u = db.memory_usage();
        assert_eq!(db.shape().imms, 2, "the two sealed memtables are back");
        assert_eq!(
            db.shape().tables.iter().sum::<usize>(),
            0,
            "nothing flushed"
        );
        check(&db, &m, "reopened");
        u.memtables.live
    };
    let db = open(&fs, o).expect("reopen again");
    assert_eq!(db.memory_usage().memtables.live, live);
    // The queue flushes oldest first, as before the reopen.
    assert!(db.run_background_once().unwrap());
    assert_eq!(db.shape().imms, 1);
    assert!(db.run_background_once().unwrap());
    assert_eq!(db.shape().imms, 0);
    check(&db, &m, "after the flushes");
    drop(db);
    let db = open(&fs, big()).expect("reopen after the flushes");
    check(&db, &m, "after the flushes and a reopen");
}
