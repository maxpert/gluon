//! Slice 028, implementer tests: WAL replay within the memory budget.
//!
//! Replay streams the log one segment at a time into one memtable and, at
//! a segment end, flushes it to an L0 table when the memtables would pass
//! their share plus the metadata share's unused bytes (`Ledger::
//! replay_over`). A log written under the same options never gets there;
//! these tests reopen a log written with large memtables under options
//! whose metadata share is at its 16 MiB floor (the block cache takes the
//! rest of the budget), so the replay must flush.
//!
//! - The reopened store holds every write, the replay wrote L0 tables, and
//!   the memtables and metadata stay within their shares plus one
//!   segment's records.
//! - A crash at every mutating step of that open (power loss or process),
//!   then a clean reopen, loses nothing: tables are synced and named
//!   before the manifest snapshot that references them, and the log below
//!   the new floor is deleted only after it.
//! - A log within the share replays into one memtable and flushes nothing,
//!   so the first write after open waits for no flush, in every mode.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::budget::{MIN_MEMORY_BUDGET, MIN_METADATA_BYTES, background_reserve};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

const DIR: &str = "/db";
const MIB: u64 = 1 << 20;

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

fn open(fs: &SimFs, o: Options) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), o)
}

/// The first session's options: 8 MiB memtables, two sealed, 1 MiB WAL
/// segments, `Manual` so nothing flushes: up to 24 MiB of memtables.
fn big() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 8 << 20;
    o.max_imms = 2;
    o.wal_segment_bytes = 1 << 20;
    o.block_bytes = 4096;
    o.table_bytes = 4 << 20;
    o.block_cache_bytes = 0;
    o.background = Background::Manual;
    o
}

/// The second session's: 64 KiB memtables, one sealed (a 128 KiB share),
/// and a block cache that leaves metadata its 16 MiB floor.
fn small(mode: Background) -> Options {
    let mut o = big();
    o.memtable_bytes = 64 << 10;
    o.max_imms = 1;
    o.background = mode;
    o.memory_budget = MIN_MEMORY_BUDGET;
    o.block_cache_bytes = MIN_MEMORY_BUDGET
        - (128 << 10)
        - background_reserve(&o)
        - gluon_storage::budget::decoder_pool_bytes(&o)
        - MIN_METADATA_BYTES;
    o
}

fn key(i: u64) -> Vec<u8> {
    format!("key{i:08}").into_bytes()
}

/// Writes until two memtables are sealed and the third holds about half
/// of `memtable_bytes`: about 20 MiB of memtables, every write in the log.
/// Returns the closed store and the model.
fn session_one() -> (SimFs, Model) {
    let o = big();
    session(o.clone(), 2 * o.memtable_bytes as u64 + (4 << 20), 2)
}

/// Writes under `o` until `imms` memtables are sealed and `goal` memtable
/// bytes are live, then closes the store.
fn session(o: Options, goal: u64, imms: usize) -> (SimFs, Model) {
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).expect("open session one");
    let mut m = Model::new();
    let mut i = 0u64;
    while db.shape().imms < imms || db.memory_usage().memtables.live < goal {
        let mut b = WriteBatch::new();
        for _ in 0..16 {
            let k = key(i % 150_000);
            let v = format!("v{i}-").repeat(1 + (i % 7) as usize).into_bytes();
            b.put(&k, &v);
            m.insert(k, v);
            i += 1;
        }
        if i.is_multiple_of(9) {
            let k = key((i * 7) % 150_000);
            b.delete(&k);
            m.remove(&k);
        }
        db.write(&b, false).expect("write");
    }
    db.sync_wal().expect("sync");
    assert_eq!(db.shape().imms, imms, "fixture: sealed memtables");
    assert_eq!(
        db.shape().tables.iter().sum::<usize>(),
        0,
        "fixture: no table"
    );
    db.close().expect("close");
    (fs, m)
}

/// A copy of `fs` as it is now, every byte kept.
fn copy(fs: &SimFs) -> SimFs {
    fs.crash(CrashKind::Process, &mut SimRng::new(0))
}

fn check(db: &Db, m: &Model, ctx: &str) {
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    assert!(
        got.len() == m.len() && got.iter().zip(m).all(|(g, (k, v))| g.0 == *k && g.1 == *v),
        "{ctx}: {} pairs, want {}",
        got.len(),
        m.len()
    );
    for (k, v) in m.iter().step_by(997) {
        assert_eq!(db.get(k).unwrap().as_ref(), Some(v), "{ctx}: get {k:?}");
    }
}

/// A log larger than the share and the metadata slack reopens with small
/// memtables: the replay flushes, the store holds every write, and the
/// memtables and metadata are within their shares plus one segment.
#[test]
fn replay_flushes_a_log_past_the_budget() {
    let (base, m) = session_one();
    for mode in [Background::Inline, Background::Manual, Background::Threads] {
        let fs = copy(&base);
        let o = small(mode);
        let db = open(&fs, o.clone()).expect("reopen with small memtables");
        let u = db.memory_usage();
        assert_eq!(u.memtables.limit, 128 << 10);
        assert_eq!(u.metadata.limit, MIN_METADATA_BYTES);
        // One segment is 1 MiB of log, which the memtable charges at most
        // about three times (80 bytes a version against the log's ~30).
        assert!(
            u.memtables.live + u.metadata.live <= u.memtables.limit + u.metadata.limit + 3 * MIB,
            "{mode:?}: after replay {u:?}"
        );
        let l0 = db.shape().tables.first().copied().unwrap_or(0);
        assert!(l0 > 0, "{mode:?}: the replay flushed no table");
        assert_eq!(db.shape().imms, 0, "{mode:?}: the replay seals nothing");
        check(&db, &m, &format!("{mode:?}: after the replay"));
        // The store goes on: the first write seals the replayed memtable
        // (over the share) and, but for Manual, waits for its flush.
        db.put(b"after", b"replay").unwrap();
        if mode == Background::Manual {
            while db.run_background_once().unwrap() {}
        }
        db.flush().unwrap();
        let u = db.memory_usage();
        assert!(
            u.memtables.live <= u.memtables.limit,
            "{mode:?}: after the flush {u:?}"
        );
        drop(db);
        let mut m2 = m.clone();
        m2.insert(b"after".to_vec(), b"replay".to_vec());
        let db = open(&fs, big()).expect("reopen with the first options");
        check(&db, &m2, &format!("{mode:?}: reopened"));
    }
}

/// A crash at every mutating step of the open that replays and flushes,
/// then a clean reopen with the same small options: nothing acknowledged
/// is lost, and a second reopen with the first options agrees.
#[test]
fn a_crash_anywhere_in_a_flushing_replay_loses_nothing() {
    let (base, m) = session_one();
    // How many mutating steps the open takes.
    let fs = copy(&base);
    let before = fs.mutating_ops();
    let db = open(&fs, small(Background::Manual)).expect("reopen");
    let steps = fs.mutating_ops() - before;
    assert!(db.shape().tables[0] > 0, "fixture: the replay flushed");
    drop(db);
    assert!(steps > 100, "fixture: the open took only {steps} steps");

    // The open's steps are mostly the table's appends: cut at the first
    // steps (directories, lock, table creation), the last ones (table
    // sync, directory sync, WAL seal and segment, manifest, CURRENT,
    // deletes), and at points spread through the table's appends.
    let (head, tail, spread) = if cfg!(debug_assertions) {
        (6, 24, 6)
    } else {
        (16, 48, 24)
    };
    let mut cuts: Vec<u64> = (0..head)
        .chain(steps.saturating_sub(tail)..steps)
        .chain((1..=spread).map(|i| i * steps / (spread + 1)))
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut rng = SimRng::new(0x0280_2E91);
    for k in cuts {
        let fs = copy(&base);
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

/// A log within the share replays into one memtable: nothing is flushed
/// or sealed at open, the memtables' live bytes are the same on every
/// reopen, and the first write after open goes in at once in every mode.
#[test]
fn a_log_within_the_share_replays_into_one_memtable() {
    let fs = SimFs::new();
    let mut o = big();
    o.memtable_bytes = 64 << 10;
    o.wal_segment_bytes = 4 << 10;
    let mut m = Model::new();
    {
        let db = open(&fs, o.clone()).unwrap();
        let mut i = 0u64;
        while db.shape().imms < 2 {
            let k = key(i % 900);
            let v = format!("v{i}").into_bytes();
            db.put(&k, &v).unwrap();
            m.insert(k, v);
            i += 1;
        }
        db.sync_wal().unwrap();
    }
    let mut live = None;
    for mode in [Background::Manual, Background::Inline, Background::Threads] {
        let fs = copy(&fs);
        o.background = mode;
        let db = open(&fs, o.clone()).expect("reopen");
        let u = db.memory_usage();
        assert_eq!(db.shape().imms, 0, "{mode:?}");
        assert_eq!(db.shape().tables.iter().sum::<usize>(), 0, "{mode:?}");
        assert!(u.memtables.live <= u.memtables.limit, "{mode:?}: {u:?}");
        assert_eq!(*live.get_or_insert(u.memtables.live), u.memtables.live);
        check(&db, &m, &format!("{mode:?}: reopened"));
        db.put(b"first", b"write").unwrap();
        assert_eq!(db.get(b"first").unwrap().as_deref(), Some(&b"write"[..]));
    }
}

fn wal_segments(fs: &SimFs) -> Vec<String> {
    let mut v = fs.list(&Path::new(DIR).join("wal")).unwrap();
    v.retain(|n| n.ends_with(".log"));
    v.sort();
    v
}

/// Review F4: a flushing replay raises the WAL floor. The segments it
/// flushed are deleted after open's manifest, a second reopen replays only
/// what is above the floor (it flushes no table again), and L0 holds no
/// table twice.
#[test]
fn a_flushing_replay_raises_the_floor() {
    let (base, m) = session_one();
    let fs = copy(&base);
    let before = wal_segments(&fs);
    let o = small(Background::Manual);
    let db = open(&fs, o.clone()).expect("reopen");
    let l0 = db.shape().tables[0];
    assert!(l0 > 0, "fixture: the replay flushed");
    drop(db);
    let after = wal_segments(&fs);
    assert!(
        after.len() < before.len(),
        "the flushed segments were kept: {} before, {} after",
        before.len(),
        after.len()
    );
    let db = open(&fs, o).expect("second reopen");
    assert_eq!(db.shape().tables[0], l0, "the second reopen flushed again");
    check(&db, &m, "second reopen");
    let mut numbers: Vec<u64> = Vec::new();
    for name in fs.list(Path::new(DIR)).unwrap() {
        if let Some(n) = name.strip_suffix(".gtb") {
            numbers.push(u64::from_str_radix(n, 16).unwrap());
        }
    }
    assert_eq!(numbers.len(), l0, "tables on disk: {numbers:?}");
}

/// Review F5: a log whose records all sit in its tail segment (one large
/// segment, no segment end before the tail's) is checked against the
/// budget at the tail's end too: the replay flushes, and the memtables and
/// metadata end within their shares plus the tail's records.
#[test]
fn a_replay_checks_the_budget_at_the_tail_end() {
    let (base, m) = tail_only();
    let fs = copy(&base);
    let small = small(Background::Manual);
    let db = open(&fs, small.clone()).expect("reopen");
    let u = db.memory_usage();
    let l0 = l0_of(&db);
    assert!(l0 > 0, "the replay did not flush at the tail's end: {u:?}");
    assert!(
        u.memtables.live + u.metadata.live <= u.memtables.limit + u.metadata.limit,
        "{u:?}"
    );
    check(&db, &m, "after the replay");
    drop(db);
    // Review round 2, M1: the tail's flush moved the floor to the segment
    // the open created, so a second open replays nothing again.
    let segs = wal_segments(&fs);
    let newest = segs.iter().map(|n| segment_number(n)).max().unwrap();
    assert_eq!(
        log_number(&fs),
        newest,
        "the floor is the new segment; {segs:?}"
    );
    let db = open(&fs, small).expect("second reopen");
    check(&db, &m, "second reopen");
    assert_eq!(l0_of(&db), l0, "the second reopen flushed again");
    assert_eq!(tables_on_disk(&fs), l0);
}

/// Review round 2, M1: a power loss or process crash at every step of the
/// open that flushes a log's only segment (its tail) at the tail's end,
/// then a clean reopen: the data is the model's, L0 holds what a clean
/// open's does and every table on disk is in it, the floor is at least
/// the clean open's, and a second reopen flushes nothing.
///
/// The open takes a few thousand steps (the table's appends); the test
/// cuts at the first and last ones and at points spread through the
/// table's appends, each with both kinds of crash. `GLUON_028_ALL_CUTS=1`
/// cuts at every step.
#[test]
fn a_crash_anywhere_in_a_tail_flushing_open_loses_nothing() {
    let (base, m) = tail_only();
    let small = small(Background::Manual);
    let fs = copy(&base);
    let before = fs.mutating_ops();
    let db = open(&fs, small.clone()).expect("clean reopen");
    let steps = fs.mutating_ops() - before;
    let clean_l0 = l0_of(&db);
    assert!(clean_l0 > 0, "fixture: the clean open flushed the tail");
    drop(db);
    let clean_floor = log_number(&fs);

    let all = std::env::var("GLUON_028_ALL_CUTS").is_ok_and(|v| v == "1");
    let (head, tail, spread) = if all {
        (steps, 0, 0)
    } else if cfg!(debug_assertions) {
        (4, 16, 4)
    } else {
        (12, 40, 16)
    };
    let mut cuts: Vec<u64> = (0..head.min(steps))
        .chain(steps.saturating_sub(tail)..steps)
        .chain((1..=spread).map(|i| i * steps / (spread + 1)))
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut rng = SimRng::new(0x0280_2E92);
    for k in cuts {
        for kind in [CrashKind::PowerLoss, CrashKind::Process] {
            let fs = copy(&base);
            fs.cut_power_after(k);
            let r = open(&fs, small.clone());
            assert!(r.is_err(), "step {k}: the open survived its power cut");
            drop(r);
            let fs = fs.crash(kind, &mut rng);
            let ctx = format!("cut after step {k} of {steps}, {kind:?}");
            let db = open(&fs, small.clone()).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
            check(&db, &m, &ctx);
            let l0 = l0_of(&db);
            assert_eq!(l0, clean_l0, "{ctx}: L0");
            drop(db);
            assert_eq!(tables_on_disk(&fs), l0, "{ctx}: tables on disk");
            assert!(log_number(&fs) >= clean_floor, "{ctx}: floor");
            let db =
                open(&fs, small.clone()).unwrap_or_else(|e| panic!("{ctx}: second reopen: {e}"));
            assert_eq!(l0_of(&db), l0, "{ctx}: the second reopen flushed");
            check(&db, &m, &format!("{ctx}, second reopen"));
        }
    }
}

/// A log whose only segment, its tail, holds about 20 MiB of memtable
/// charge: past the small options' share plus the metadata slack.
fn tail_only() -> (SimFs, Model) {
    let mut o = big();
    o.memtable_bytes = 32 << 20;
    o.wal_segment_bytes = 256 << 20;
    let (base, m) = session(o, 20 << 20, 0);
    assert_eq!(wal_segments(&base).len(), 1, "fixture: one segment");
    (base, m)
}

fn l0_of(db: &Db) -> usize {
    db.shape().tables.first().copied().unwrap_or(0)
}

fn segment_number(name: &str) -> u64 {
    u64::from_str_radix(name.strip_suffix(".log").unwrap(), 16).unwrap()
}

/// The manifest's WAL floor.
fn log_number(fs: &SimFs) -> u64 {
    let fs: Arc<dyn Fs> = Arc::new(fs.clone());
    gluon_storage::manifest::recover(&fs, Path::new(DIR))
        .expect("manifest")
        .log_number
}

/// Tables in the store directory (not `lost/`).
fn tables_on_disk(fs: &SimFs) -> usize {
    fs.list(Path::new(DIR))
        .unwrap()
        .iter()
        .filter(|n| n.ends_with(".gtb"))
        .count()
}
