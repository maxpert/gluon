//! Recovery that flushes: a replay writes tables, as any flush does.
//!
//! The first session writes about 20 MiB with large memtables and flushes
//! nothing, so all of it is in the log. The second has small memtables, so its
//! replay must flush. See `memory_budget_replay.rs`.

mod frame_store_util;

use std::path::Path;
use std::sync::Arc;

use frame_store_util::{DIR, Model, key, mix, value};
use gluon_storage::budget::{MIN_MEMORY_BUDGET, MIN_METADATA_BYTES, background_reserve};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::{Db, Options};

/// 8 MiB memtables, two sealed; nothing flushes by itself.
fn big() -> Options {
    let mut o = Options::plain();
    o.memtable_bytes = 8 << 20;
    o.max_imms = 2;
    o.wal_segment_bytes = 1 << 20;
    o.block_cache_bytes = 0;
    o.background = Background::Manual;
    o
}

/// 64 KiB memtables, one sealed, and a block cache that leaves metadata its
/// least.
fn small() -> Options {
    let mut o = big();
    o.memtable_bytes = 64 << 10;
    o.max_imms = 1;
    o.memory_budget = MIN_MEMORY_BUDGET;
    o.block_cache_bytes =
        MIN_MEMORY_BUDGET - (128 << 10) - background_reserve(&o) - MIN_METADATA_BYTES;
    o
}

fn open(fs: &SimFs, o: Options) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), o)
}

fn copy(fs: &SimFs) -> SimFs {
    fs.crash(CrashKind::Process, &mut SimRng::new(0))
}

/// In a frame, behind it, and above what a flush copies from its memtable.
fn len(i: u64) -> usize {
    match mix(i) % 200 {
        0 => 100_000,
        1..10 => 9_000,
        r => 20 + r as usize,
    }
}

/// Writes about 20 MiB, with some keys twice and some deleted. All of it stays
/// in the log.
fn fill(db: &Db, m: &mut Model) {
    let mut i = 0;
    while db.memory_usage().memtables.live < 20 << 20 {
        let k = key(2 * (i % 18_000));
        let v = value(i, len(i));
        db.put(&k, &v).unwrap();
        m.insert(k, v);
        if i % 11 == 0 {
            let k = key(2 * (i / 2));
            db.delete(&k).unwrap();
            m.remove(&k);
        }
        i += 1;
    }
    assert!(i > 18_000, "fixture: no key was written twice");
}

/// A closed store of `big()` whose writes are all in the log.
fn logged() -> (SimFs, Model) {
    let fs = SimFs::new();
    let mut m = Model::new();
    let db = open(&fs, big()).unwrap();
    fill(&db, &mut m);
    assert_eq!(db.shape().tables.iter().sum::<usize>(), 0, "fixture");
    db.close().unwrap();
    (fs, m)
}

fn check(db: &Db, m: &Model, ctx: &str) {
    for i in 0..2 * 18_000 {
        let k = key(i);
        assert!(db.get(&k).unwrap().as_ref() == m.get(&k), "{ctx}: get {i}");
    }
}

/// Level 0's tables, all of them loaded.
fn level0(db: &Db) -> u64 {
    let l0 = &db.stats().levels[0];
    assert_eq!(l0.tables_not_loaded, 0);
    l0.tables
}

fn tables_on_disk(fs: &SimFs) -> u64 {
    let names = fs.list(Path::new(DIR)).unwrap();
    names.iter().filter(|n| n.ends_with(".gtb")).count() as u64
}

#[test]
fn recovery_writes_tables() {
    let (fs, m) = logged();
    let db = open(&fs, small()).unwrap();
    let tables = level0(&db);
    assert!(tables > 0);
    check(&db, &m, "after the replay");
    assert!(db.verify().unwrap().is_clean());
    db.close().unwrap();
    let db = open(&fs, small()).unwrap();
    assert_eq!(level0(&db), tables);
    check(&db, &m, "opened again");
    assert!(db.verify().unwrap().is_clean());
    db.compact().unwrap();
    assert_eq!(level0(&db), 0);
    check(&db, &m, "compacted");
    assert!(db.verify().unwrap().is_clean());
}

#[test]
fn a_crash_in_recovery_leaves_the_same_tables() {
    let (base, m) = logged();
    let fs = copy(&base);
    let before = fs.mutating_ops();
    let db = open(&fs, small()).unwrap();
    let steps = fs.mutating_ops() - before;
    let clean = level0(&db);
    assert!(clean > 0);
    drop(db);
    assert!(steps > 40, "fixture: {steps} steps");
    // While the tables are written, and around their names, the manifest and
    // what is deleted after it.
    let cuts = (1..=6).map(|i| i * steps / 7).chain(steps - 10..steps);
    let mut rng = SimRng::new(0xF4A3);
    for (i, k) in cuts.enumerate() {
        let fs = copy(&base);
        fs.cut_power_after(k);
        assert!(open(&fs, small()).is_err(), "step {k} of {steps}");
        let kind = [CrashKind::PowerLoss, CrashKind::Process][i % 2];
        let fs = fs.crash(kind, &mut rng);
        let ctx = format!("cut after step {k} of {steps}, {kind:?}");
        let db = open(&fs, small()).unwrap_or_else(|e| panic!("{ctx}: {e}"));
        assert_eq!(level0(&db), clean, "{ctx}");
        assert_eq!(tables_on_disk(&fs), clean, "{ctx}");
        check(&db, &m, &ctx);
    }
}

/// One table below the log: a replay adds others above it, and a merge reads all.
#[test]
fn recovery_beside_a_table() {
    let fs = SimFs::new();
    let mut m = Model::new();
    let db = open(&fs, big()).unwrap();
    for i in 0..18_000 {
        let v = value(i + 7, 60);
        db.put(&key(2 * i), &v).unwrap();
        m.insert(key(2 * i), v);
    }
    db.flush().unwrap();
    fill(&db, &mut m);
    db.close().unwrap();
    let db = open(&fs, small()).unwrap();
    assert!(level0(&db) > 1);
    check(&db, &m, "after the replay");
    assert!(db.verify().unwrap().is_clean());
    assert_eq!(db.scan(b"", None, usize::MAX).unwrap().len(), m.len());
    db.compact().unwrap();
    db.compact_all().unwrap();
    check(&db, &m, "compacted");
}
