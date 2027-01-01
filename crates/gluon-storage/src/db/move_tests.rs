//! When a compaction moves its tables instead of rewriting them
//! (`compaction::moves`), one condition at a time.

use super::*;
use crate::fs::{CrashKind, SimFs, SimRng};

fn opts() -> Options {
    Options {
        memtable_bytes: 1 << 20,
        table_bytes: 4 << 10,
        background: Background::Manual,
        ..Options::default()
    }
}

fn open(fs: &SimFs, o: Options) -> Db {
    Db::open(Arc::new(fs.clone()), Path::new("/db"), o).unwrap()
}

fn key(i: u32) -> Vec<u8> {
    format!("k{i:05}").into_bytes()
}

fn value(i: u32) -> Vec<u8> {
    // Half of it does not compress.
    let mut rng = SimRng::new(u64::from(i));
    let mut v = vec![b'v'; 200];
    v[..100].fill_with(|| rng.below(256) as u8);
    v
}

fn put(db: &Db, keys: std::ops::Range<u32>) {
    for i in keys {
        db.put(&key(i), &value(i)).unwrap();
    }
}

fn check(db: &Db, keys: std::ops::Range<u32>) {
    for i in keys {
        assert_eq!(db.get(&key(i)).unwrap(), Some(value(i)), "key {i}");
    }
}

/// Everything into L1, then what the triggers ask for: nothing, here.
fn compact(db: &Db) {
    db.flush().unwrap();
    db.compact().unwrap();
}

/// The tables of level `l`.
fn level(db: &Db, l: usize) -> Vec<Arc<TableHandle>> {
    let v = Arc::clone(&db.core.current().version);
    v.levels.get(l).cloned().unwrap_or_default()
}

/// Compacts the whole of level `l` into the next one; returns the number of
/// tables moved.
fn down(db: &Db, l: usize) -> u64 {
    let before = db.stats().background;
    let job = db
        .core
        .begin_compaction(&mut db.core.state(), Want::Level(l));
    assert!(
        db.core
            .run_compaction(job.unwrap().unwrap())
            .unwrap()
            .is_none()
    );
    let after = db.stats().background;
    let moved = after.tables_moved - before.tables_moved;
    let written = |s: &BackgroundStats| s.compactions_total().bytes_written;
    let same = written(&after) == written(&before);
    assert_eq!(moved > 0, same, "a move writes nothing, a merge does");
    assert!(level(db, l).is_empty());
    moved
}

/// As a triggered compaction of the first table of level `l` does.
fn first_down(db: &Db, l: usize) -> u64 {
    let version = Arc::clone(&db.core.current().version);
    let pick = compaction::pick_table(&version, l, &version.levels[l][0]);
    let before = db.stats().background.tables_moved;
    db.core.state().compacting = true;
    let job = CompactionJob {
        table: Some(pick.upper[0].meta.number),
        asked: true,
        bottom: version.is_bottom(l + 1),
        deeper: deeper_tables(&version, &pick),
        followers: Vec::new(),
        settle: false,
        split: false,
        pick,
    };
    drop(version);
    assert!(db.core.run_compaction(job).unwrap().is_none());
    db.stats().background.tables_moved - before
}

/// A store with `keys` in L1, written with nothing below it.
fn in_l1(fs: &SimFs, keys: std::ops::Range<u32>) -> Db {
    let db = open(fs, opts());
    put(&db, keys);
    compact(&db);
    assert!(level(&db, 1).len() > 1);
    db
}

#[test]
fn settled_tables_move_with_their_handles_and_charges() {
    let fs = SimFs::new();
    let db = in_l1(&fs, 0..400);
    check(&db, 0..400);
    // It loads what it holds before the charges are read.
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek_to_first().unwrap();
    let tables = level(&db, 1);
    let files = || {
        let mut n = fs.list(Path::new("/db")).unwrap();
        n.retain(|n| n.ends_with(".gtb"));
        n
    };
    let (charge, opened, names) = (
        db.core.ledger.live(),
        db.core.tables.stats().opened,
        files(),
    );
    assert_eq!(down(&db, 1), tables.len() as u64);
    let moved = level(&db, 2);
    assert_eq!(moved.len(), tables.len());
    for (a, b) in tables.iter().zip(&moved) {
        assert!(Arc::ptr_eq(a, b), "the same handle");
    }
    assert_eq!(db.core.ledger.live().2, charge.2, "charged once");
    assert_eq!(db.core.tables.stats().opened, opened, "nothing loaded");
    assert_eq!(files(), names, "no file written or deleted");
    drop((tables, moved));

    // A later merge replaces them while the reader still has them.
    put(&db, 0..400);
    compact(&db);
    assert_eq!(down(&db, 1), 0);
    let mut n = 0;
    while it.valid() {
        assert_eq!(it.key().unwrap(), key(n));
        it.next().unwrap();
        n += 1;
    }
    assert_eq!(n, 400);
    drop(it);
    // Its step deletes what the iterator held back.
    db.run_background_once().unwrap();
    check(&db, 0..400);
    assert_eq!(
        files().len(),
        level(&db, 2).len(),
        "the moved ones are gone"
    );
    db.close().unwrap();
}

#[test]
fn a_move_survives_a_power_loss_and_a_reopen() {
    let fs = SimFs::new();
    let db = in_l1(&fs, 0..400);
    assert!(down(&db, 1) > 0);
    let n = level(&db, 2).len();
    let fs = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(7));
    drop(db);
    let db = open(&fs, opts());
    assert!(level(&db, 1).is_empty());
    assert_eq!(level(&db, 2).len(), n);
    check(&db, 0..400);
    // Their footers still say how they were written.
    assert_eq!(down(&db, 2), n as u64);
    check(&db, 0..400);
    db.close().unwrap();
}

#[test]
fn other_options_rewrite() {
    type Change = fn(&mut Options);
    let changes: [(&str, Change); 4] = [
        ("codec", |o| o.compression.codec = Codec::None),
        ("min_value_bytes", |o| o.compression.min_value_bytes = 64),
        ("lean pages", |o| o.lean_pages = false),
        ("table size", |o| o.table_bytes = 8 << 10),
    ];
    let fs = SimFs::new();
    in_l1(&fs, 0..400).close().unwrap();
    for (what, change) in changes {
        let mut o = opts();
        change(&mut o);
        let db = open(&fs.fork(), o);
        assert_eq!(down(&db, 1), 0, "{what}");
        check(&db, 0..400);
        // What it wrote is in the new form.
        assert!(down(&db, 2) > 0, "{what}");
        db.close().unwrap();
    }
}

#[test]
fn a_snapshot_at_the_write_leaves_something_to_clean() {
    // Each key has one version, but some kept their sequence.
    let fs = SimFs::new();
    let db = open(&fs, opts());
    put(&db, 0..200);
    let snap = db.snapshot();
    put(&db, 200..400);
    compact(&db);
    drop(snap);
    assert_eq!(down(&db, 1), 0);
    assert!(down(&db, 2) > 0, "settled now");

    // Two versions of each key.
    let db = open(&SimFs::new(), opts());
    put(&db, 0..400);
    let snap = db.snapshot();
    put(&db, 0..400);
    compact(&db);
    drop(snap);
    assert_eq!(down(&db, 1), 0);
    let entries: u64 = level(&db, 2).iter().map(|t| t.meta.entries).sum();
    assert_eq!(entries, 400);
}

#[test]
fn above_other_data_a_tombstone_moves_and_at_the_bottom_it_goes() {
    let fs = SimFs::new();
    let db = in_l1(&fs, 0..400);
    down(&db, 1);
    down(&db, 2);
    // Beside the data of L3: new keys, and a delete of one that never was.
    put(&db, 500..510);
    db.delete(&key(511)).unwrap();
    compact(&db);
    assert_eq!(first_down(&db, 1), 1, "L3 holds data: the delete stays");
    let deletes = level(&db, 2)[0].table().unwrap();
    assert_eq!(deletes.table().footer().tombstones, 1);
    drop(deletes);
    assert_eq!(first_down(&db, 2), 0, "into the bottom");
    let l3 = level(&db, 3);
    assert_eq!(l3.iter().map(|t| t.meta.entries).sum::<u64>(), 410);
    check(&db, 0..400);
    check(&db, 500..510);
    db.close().unwrap();
}

#[test]
fn overlap_and_range_tombstones_merge() {
    let fs = SimFs::new();
    let db = in_l1(&fs, 0..400);
    down(&db, 1);
    put(&db, 100..110);
    compact(&db);
    assert_eq!(first_down(&db, 1), 0, "overlaps L2");

    let db = open(&SimFs::new(), opts());
    put(&db, 0..400);
    let snap = db.snapshot();
    db.delete_range(&key(10), Some(&key(20))).unwrap();
    compact(&db);
    drop(snap);
    assert_eq!(down(&db, 1), 0, "a range tombstone");
    assert_eq!(db.get(&key(15)).unwrap(), None);
    check(&db, 20..400);
}

#[test]
fn compact_all_moves_the_level_it_just_wrote() {
    let fs = SimFs::new();
    let db = open(
        &fs,
        Options {
            level_base_bytes: 8 << 10,
            level_multiplier: 1000,
            l0_compaction_trigger: 100,
            ..opts()
        },
    );
    put(&db, 0..2000);
    db.compact_all().unwrap();
    let s = db.stats().background;
    assert!(level(&db, 1).is_empty());
    assert_eq!(s.tables_moved, level(&db, 2).len() as u64);
    assert!(s.compactions[1].bytes_written > 8 << 10);
    assert_eq!(s.compactions[2].bytes_written, 0);
    check(&db, 0..2000);
    let n = s.compactions_total().count;
    db.compact_all().unwrap();
    assert_eq!(db.stats().background.compactions_total().count, n);
    db.close().unwrap();
}

#[test]
fn a_manifest_roll_and_a_repair_keep_the_moved_tables() {
    let fs = SimFs::new();
    let mut o = opts();
    o.max_manifest_bytes = crate::manifest::MIN_MAX_MANIFEST_BYTES;
    let db = open(&fs, o);
    put(&db, 0..2000);
    compact(&db);
    let numbers = |db: &Db, l| -> Vec<u64> { level(db, l).iter().map(|t| t.meta.number).collect() };
    let tables = numbers(&db, 1);
    let manifest = || {
        let m = fs.list(Path::new("/db")).unwrap();
        m.into_iter().find(|n| n.starts_with("MANIFEST-"))
    };
    let mut rolls = 0;
    for l in 1..20 {
        let before = manifest();
        assert_eq!(down(&db, l), tables.len() as u64);
        rolls += u32::from(manifest() != before);
    }
    assert!(rolls > 0, "no roll");
    assert_eq!(numbers(&db, 20), tables);
    db.close().unwrap();
    let db = open(&fs, opts());
    assert_eq!(numbers(&db, 20), tables);
    check(&db, 0..2000);
    // Newer versions above them, which a repair must still prefer.
    db.put(&key(3), b"new").unwrap();
    db.delete(&key(4)).unwrap();
    compact(&db);
    db.close().unwrap();

    let mut how = crate::repair::RepairOptions::new(opts());
    how.rebuild_manifest = true;
    crate::repair::repair(Arc::new(fs.clone()), Path::new("/db"), &how).unwrap();
    let db = open(&fs, opts());
    assert_eq!(db.get(&key(3)).unwrap(), Some(b"new".to_vec()));
    assert_eq!(db.get(&key(4)).unwrap(), None);
    check(&db, 5..2000);
    db.close().unwrap();
}

/// Runs the step the triggers ask for; returns the number of tables moved.
fn triggered(db: &Db) -> u64 {
    let before = db.stats().background.tables_moved;
    let job = db
        .core
        .begin_compaction(&mut db.core.state(), Want::Triggered);
    let job = job.expect("a step is due").unwrap();
    assert!(db.core.run_compaction(job).unwrap().is_none());
    db.stats().background.tables_moved - before
}

/// L1 over its target, then `f`, on a store opened again with a target of
/// `base`: `keys` above whatever `below` left in L2.
fn over_target(below: std::ops::Range<u32>, fill: impl Fn(&Db), base: u64) -> Db {
    let fs = SimFs::new();
    let db = open(&fs, opts());
    if !below.is_empty() {
        put(&db, below);
        compact(&db);
        assert!(down(&db, 1) > 0);
    }
    fill(&db);
    compact(&db);
    db.close().unwrap();
    let mut o = opts();
    o.level_base_bytes = base;
    o.level_multiplier = 1 << 20;
    open(&fs, o)
}

#[test]
fn a_triggered_step_moves_what_is_over_the_target() {
    let bytes = |t: &[Arc<TableHandle>]| compaction::level_bytes(t);
    let size = bytes(&level(&over_target(0..0, |db| put(db, 0..400), 1 << 30), 1));
    let db = over_target(0..0, |db| put(db, 0..400), size / 2);
    let before = level(&db, 1);
    let moved = usize::try_from(triggered(&db)).unwrap();
    let (l1, l2) = (level(&db, 1), level(&db, 2));
    assert!(moved > 1 && moved < before.len(), "{moved}");
    assert_eq!((l1.len(), l2.len()), (before.len() - moved, moved));
    assert!(bytes(&l1) <= size / 2, "within the target");
    assert!(
        bytes(&l1) + l2[moved - 1].meta.size > size / 2,
        "and not one table more"
    );
    check(&db, 0..400);

    // The next step begins after the last one moved.
    put(&db, 400..800);
    compact(&db);
    let deepest = level(&db, 2);
    assert!(deepest.len() > moved);
    assert_eq!(deepest[moved].meta.smallest, before[moved].meta.smallest);
    check(&db, 0..800);
}

#[test]
fn a_triggered_step_stops_at_the_first_table_that_must_be_rewritten() {
    // An overlap with L2, a tombstone, a range tombstone, an old version.
    type Fill = fn(&Db);
    let cases: [(&str, std::ops::Range<u32>, Fill); 4] = [
        ("overlap", 200..201, |_| {}),
        ("tombstone", 900..910, |db| {
            db.delete(b"k00200x").unwrap();
        }),
        ("range tombstone", 900..910, |db| {
            std::mem::forget(db.snapshot());
            db.delete_range(b"k00200x", Some(b"k00200y")).unwrap();
        }),
        ("old version", 900..910, |db| {
            std::mem::forget(db.snapshot());
            db.put(&key(200), &value(200)).unwrap();
        }),
    ];
    for (what, below, dirt) in cases {
        let fill = |db: &Db| {
            put(db, 0..400);
            dirt(db);
        };
        let db = over_target(below, fill, 1);
        let holds = |t: &&Arc<TableHandle>| {
            t.meta.smallest.as_slice() <= &key(200)[..]
                && t.meta.largest.as_slice() >= &key(200)[..]
        };
        let l1 = level(&db, 1);
        let at = l1.iter().position(|t| holds(&t)).unwrap();
        assert!(at > 0 && at + 1 < l1.len(), "{what}: fixture");
        // A rewrite waits for the readers of its inputs.
        drop(l1);
        // The tables next to it may share the dirt's bounds.
        let moved = triggered(&db);
        assert!(
            moved <= at as u64 && moved + 1 >= at as u64,
            "{what}: {moved} moved, dirt at {at}"
        );
        while level(&db, 1).iter().any(|t| holds(&t)) {
            assert_eq!(triggered(&db), 0, "{what}: a rewrite moves nothing");
        }
        assert!(triggered(&db) > 0, "{what}: the rest");
        assert!(level(&db, 1).is_empty(), "{what}");
        check(&db, 0..400);
    }
}

#[test]
fn an_isolated_follower_stays() {
    let db = over_target(0..0, |db| put(db, 0..400), 1);
    let l1 = level(&db, 1);
    let bad = l1[2].meta.number;
    let planted = BadTable {
        number: bad,
        level: 1,
        error: "planted".to_string(),
        first_seen: 0,
    };
    db.core.state().bad.insert(bad, planted);
    assert_eq!(triggered(&db), 2);
    assert_eq!(level(&db, 1)[0].meta.number, bad);
}

/// The hash that a compaction writes into its tables under the default options
/// (footer 0x980). A change of it makes stores rewrite tables they could have
/// moved: change it only with the bytes of a table, or with a default.
#[test]
fn the_hash_of_the_default_options_is_pinned() {
    let o = Options {
        background: Background::Manual,
        reserve_bytes: Some(0),
        ..Options::default()
    };
    let db = open(&SimFs::new(), o);
    for bottom in [false, true] {
        let id = db.core.form_id(bottom);
        assert_eq!(id, 0x3043_90c3_380a_e931, "{id:#018x}, bottom {bottom}");
    }
}
