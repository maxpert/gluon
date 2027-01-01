//! One merge split by key range (`compaction::parts`) against the same merge in
//! one part, on a simulated file system, where the parts run one after the
//! other. `tests/compaction_parts.rs` runs them on threads.

use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::budget::Waits;
use crate::compaction::{LAST_PARTS, TRAINERS, TURNS, Trainers, WAITS};
use crate::fs::{CrashKind, SimFs, SimOp, SimRng};
use crate::key::Kind;

type Model = BTreeMap<Vec<u8>, Option<Vec<u8>>>;

fn opts(threads: u8) -> Options {
    Options {
        memtable_bytes: 4 << 20,
        table_bytes: 8 << 10,
        background: Background::Manual,
        compaction_threads: threads,
        compaction_split_bytes: 1,
        l0_compaction_trigger: 100,
        l0_stop_trigger: 100,
        reserve_bytes: Some(0),
        ..Options::default()
    }
}

fn open(fs: &SimFs, o: Options) -> Db {
    Db::open(Arc::new(fs.clone()), Path::new("/db"), o).unwrap()
}

fn key(i: u64) -> Vec<u8> {
    format!("key{i:06}").into_bytes()
}

/// One write: `None` deletes.
fn write(rng: &mut SimRng) -> (Vec<u8>, Option<Vec<u8>>) {
    // One key in eight is one of three that get many versions.
    let k = if rng.chance(1, 8) {
        key(100 * rng.below(3))
    } else {
        key(rng.below(400))
    };
    if rng.chance(1, 6) {
        return (k, None);
    }
    let n = match rng.below(100) {
        0 => 70_000,
        1..=9 => 3_000,
        _ => rng.below(400) as usize,
    };
    let mut v = vec![b'v'; n];
    for b in &mut v[..n / 2] {
        *b = rng.below(256) as u8;
    }
    (k, Some(v))
}

fn apply(db: &Db, m: &mut Model, (k, v): (Vec<u8>, Option<Vec<u8>>)) {
    match &v {
        Some(v) => db.put(&k, v).unwrap(),
        None => db.delete(&k).unwrap(),
    };
    m.insert(k, v);
}

fn pairs(m: &Model) -> Vec<(Vec<u8>, Vec<u8>)> {
    let live = m.iter().filter_map(|(k, v)| Some((k.clone(), v.clone()?)));
    live.collect()
}

/// Every version in level `l`, table by table: key, seq, whether it is a
/// tombstone.
fn versions(db: &Db, l: usize) -> Vec<Vec<(Vec<u8>, Seq, bool)>> {
    let v = Arc::clone(&db.core.current().version);
    let tables = v.levels.get(l).cloned().unwrap_or_default();
    let read = |t: &Arc<TableHandle>| {
        let rows = frame_merge_tests::rows(t).into_iter();
        rows.map(|(k, seq, kind)| (k, seq, kind == Kind::Tombstone))
            .collect()
    };
    tables.iter().map(read).collect()
}

/// The versions of `l` in order, once each table was checked to be non-empty
/// and to share no user key with the next.
fn checked(db: &Db, l: usize) -> Vec<(Vec<u8>, Seq, bool)> {
    let tables = versions(db, l);
    for w in tables.windows(2) {
        let (a, b) = (w[0].last().unwrap(), w[1].first().unwrap());
        assert!(a.0 < b.0, "a user key spans two tables");
    }
    tables.concat()
}

/// Two stores with the same writes, split and not split, after an L0 merge, a
/// merge with snapshots, and one at the bottom without: the same versions, and
/// the same reads at every snapshot.
#[test]
fn a_split_merge_writes_what_one_merge_writes() {
    let mut split = 0;
    for seed in 0..12u64 {
        let (fa, fb) = (SimFs::new(), SimFs::new());
        let mut o = opts(1);
        if seed % 3 == 0 {
            o.compression = crate::compress::CompressionOptions::off();
        }
        let a = open(&fa, o.clone());
        o.compaction_threads = [2, 4, 16][seed as usize % 3];
        let b = open(&fb, o);
        let (mut ma, mut mb) = (Model::new(), Model::new());
        let mut snaps = Vec::new();
        for round in 0..3u64 {
            for table in 0..3u64 {
                let mut rng = SimRng::new(seed * 100 + round * 10 + table);
                for i in 0..150 {
                    let w = write(&mut rng);
                    apply(&a, &mut ma, w.clone());
                    apply(&b, &mut mb, w);
                    if round < 2 && i % 70 == 69 {
                        snaps.push((a.snapshot(), b.snapshot(), pairs(&ma)));
                    }
                }
                a.flush().unwrap();
                b.flush().unwrap();
            }
            if round == 2 {
                snaps.truncate(1);
            }
            LAST_PARTS.set(0);
            a.compact().unwrap();
            assert_eq!(LAST_PARTS.get(), 0, "one thread never splits");
            b.compact().unwrap();
            split += u32::from(LAST_PARTS.get() > 1);
            assert!(LAST_PARTS.get() <= usize::from(b.core.opts.compaction_threads));
            assert_eq!(checked(&a, 1), checked(&b, 1), "seed {seed} round {round}");
            for (sa, sb, want) in &snaps {
                assert_eq!(&a.scan_at(sa, b"", None, usize::MAX).unwrap(), want);
                assert_eq!(&b.scan_at(sb, b"", None, usize::MAX).unwrap(), want);
            }
            assert_eq!(b.scan(b"", None, usize::MAX).unwrap(), pairs(&mb));
        }
        drop(snaps);
        a.put(b"zz", b"1").unwrap();
        b.put(b"zz", b"1").unwrap();
        a.compact_all().unwrap();
        b.compact_all().unwrap();
        let d = b.shape().tables.len() - 1;
        let bottom = checked(&b, d);
        assert_eq!(checked(&a, d), bottom, "seed {seed}");
        assert!(bottom.iter().all(|(_, seq, tomb)| *seq == 0 && !tomb));
        assert!(b.verify().unwrap().is_clean());
    }
    assert!(split > 30, "fixture: {split} of 36 merges were split");
}

/// The parts leave at most one small table more each.
#[test]
fn a_split_merge_adds_at_most_a_table_a_part() {
    let tables = |threads: u8| {
        let fs = SimFs::new();
        let db = open(&fs, opts(threads));
        for i in 0..2_000u64 {
            db.put(&key(i * 7 % 2_000), &[b'a' + (i % 23) as u8; 100])
                .unwrap();
            if i % 500 == 499 {
                db.flush().unwrap();
            }
        }
        LAST_PARTS.set(0);
        db.compact().unwrap();
        (versions(&db, 1).len(), LAST_PARTS.get())
    };
    let (one, _) = tables(1);
    let (four, parts) = tables(4);
    assert_eq!(parts, 4);
    assert!((one..one + 4).contains(&four), "{one} tables, then {four}");
}

/// A key with more versions than a table holds stays in one part, also as the
/// only key.
#[test]
fn a_hot_key_is_never_cut() {
    for others in [0, 200u64] {
        let fs = SimFs::new();
        let db = open(&fs, opts(4));
        let mut snaps = Vec::new();
        for round in 0..3 {
            for i in 0..200u64 {
                db.put(&key(500), &[i as u8; 200]).unwrap();
                snaps.push(db.snapshot());
                if i < others {
                    db.put(&key(i * 5 + 1), &[round; 100]).unwrap();
                }
            }
            db.flush().unwrap();
        }
        db.compact().unwrap();
        let all = checked(&db, 1);
        assert_eq!(all.iter().filter(|v| v.0 == key(500)).count(), 600);
        assert_eq!(
            all.len(),
            600 + others as usize * if others > 0 { 3 } else { 1 }
        );
    }
}

/// Range tombstones keep a merge in one part.
#[test]
fn range_tombstones_are_not_split() {
    let fs = SimFs::new();
    let db = open(&fs, opts(4));
    for i in 0..1_000u64 {
        db.put(&key(i), &[7; 100]).unwrap();
    }
    db.flush().unwrap();
    let keep = db.snapshot();
    db.delete_range(&key(100), Some(&key(900))).unwrap();
    db.flush().unwrap();
    LAST_PARTS.set(0);
    db.compact().unwrap();
    assert_eq!(LAST_PARTS.get(), 0);
    assert_eq!(db.scan(b"", None, usize::MAX).unwrap().len(), 200);
    assert_eq!(
        db.scan_at(&keep, b"", None, usize::MAX).unwrap().len(),
        1_000
    );
}

/// A store with four overlapping L0 tables, synced and closed.
fn l0_store() -> (SimFs, Model) {
    let fs = SimFs::new();
    let db = open(&fs, opts(4));
    let mut m = Model::new();
    let mut rng = SimRng::new(77);
    for _ in 0..4 {
        for _ in 0..120 {
            apply(&db, &mut m, write(&mut rng));
        }
        db.flush().unwrap();
    }
    db.close().unwrap();
    (fs, m)
}

fn builds(fs: &SimFs) -> usize {
    let names = fs.list(Path::new("/db")).unwrap();
    names.iter().filter(|n| n.starts_with("build-")).count()
}

/// Power is lost before every operation of a split merge in turn. The store
/// opens with every key, and the merge then runs to its end.
#[test]
fn power_loss_at_every_operation_of_a_split_merge() {
    let (base, m) = l0_store();
    let mut cuts = 0;
    for n in 0.. {
        let fs = base.fork();
        let db = open(&fs, opts(4));
        LAST_PARTS.set(0);
        fs.cut_power_after(n);
        let r = db.compact();
        let cut = fs.is_powered_off();
        assert_eq!(r.is_err(), cut, "cut {n}: {r:?}");
        assert!(LAST_PARTS.get() == 4 || cut);
        drop(db);
        if !cut {
            break;
        }
        cuts += 1;
        let fs = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(n));
        let db = open(&fs, opts(4));
        assert_eq!(builds(&fs), 0, "cut {n}: a leftover output");
        assert_eq!(
            db.scan(b"", None, usize::MAX).unwrap(),
            pairs(&m),
            "cut {n}"
        );
        db.compact().unwrap();
        assert_eq!(
            db.scan(b"", None, usize::MAX).unwrap(),
            pairs(&m),
            "cut {n}"
        );
        assert!(db.verify().unwrap().is_clean(), "cut {n}");
    }
    assert!(cuts > 30, "fixture: {cuts} cuts");
}

/// An error in the third part: the store is poisoned, no edit was written, and
/// the next open finds the inputs and deletes the outputs.
#[test]
fn an_io_error_in_a_part_poisons_the_store() {
    let (base, m) = l0_store();
    for op in [SimOp::Append, SimOp::Sync, SimOp::Create] {
        let fs = base.fork();
        let db = open(&fs, opts(4));
        // The outputs of a run without a fault, to aim at a late one.
        let created = {
            let fs = base.fork();
            let db = open(&fs, opts(4));
            db.compact().unwrap();
            versions(&db, 1).len() as u64
        };
        let first = db.core.next_file.load(Ordering::Relaxed);
        let late = compaction::build_path(Path::new("/db"), first + created / 2);
        fs.fail_next(op, move |p| p == late, io::ErrorKind::Other, 1);
        LAST_PARTS.set(0);
        db.compact().unwrap_err();
        assert_eq!(LAST_PARTS.get(), 4);
        assert_eq!(fs.faults_fired(), 1, "{op:?}");
        assert!(matches!(db.put(b"k", b"v"), Err(Error::Poisoned)));
        assert_eq!(db.scan(b"", None, usize::MAX).unwrap(), pairs(&m));
        drop(db);
        let db = open(&fs, opts(4));
        assert_eq!(db.shape().tables, [4], "{op:?}: no edit was written");
        assert_eq!(builds(&fs), 0);
        assert_eq!(db.scan(b"", None, usize::MAX).unwrap(), pairs(&m));
    }
}

/// A corrupt page of one input: every part's outputs are removed, the table is
/// isolated, and the store is not poisoned.
#[test]
fn a_corrupt_input_removes_the_outputs_of_every_part() {
    let (base, _) = l0_store();
    let mut found = BTreeSet::new();
    for seed in 0..12 {
        let fs = base.fork();
        let rot = fs.rot(&mut SimRng::new(seed), |p| {
            p.extension().is_some_and(|x| x == "gtb")
        });
        let rot = rot.unwrap();
        // Damage in the table's own metadata already fails the open.
        let Ok(db) = Db::open(Arc::new(fs.clone()), Path::new("/db"), opts(4)) else {
            continue;
        };
        let files = fs.list(Path::new("/db")).unwrap();
        LAST_PARTS.set(0);
        if db.compact().is_ok() {
            // In a version the merge dropped.
            continue;
        }
        found.insert(LAST_PARTS.get());
        assert_eq!(db.bad_tables().len(), 1, "{rot:?}");
        assert_eq!(builds(&fs), 0, "{rot:?}");
        assert_eq!(fs.list(Path::new("/db")).unwrap(), files, "{rot:?}");
        assert!(db.background_error().is_none());
        db.put(b"k", b"v").unwrap();
    }
    assert!(found.contains(&4), "fixture: {found:?}");
}

/// The number of parts: from the sizes, and what they may hold.
#[test]
fn small_merges_are_not_split() {
    let (fs, m) = l0_store();
    let mut o = opts(4);
    o.compaction_split_bytes = Options::default().compaction_split_bytes;
    let db = open(&fs, o);
    LAST_PARTS.set(0);
    db.compact().unwrap();
    assert_eq!(LAST_PARTS.get(), 0);
    assert_eq!(db.scan(b"", None, usize::MAX).unwrap(), pairs(&m));
}

/// A table rewritten in its own level stays one table, also when it is a bit
/// larger than `table_bytes`, as a full one is. So does what one and a half
/// tables hold.
#[test]
fn a_merge_is_not_cut_below_a_table_a_part() {
    let mut o = opts(4);
    o.compression = crate::compress::CompressionOptions::off();
    let fs = SimFs::new();
    let db = open(&fs, o.clone());
    db.put(&key(0), b"old").unwrap();
    // Keeps every seq above it, so the bottom level is not in its last form.
    let snap = db.snapshot();
    for i in 0..1_000u64 {
        db.put(&key(i), &[i as u8; 100]).unwrap();
    }
    db.compact_all().unwrap();
    let before = db.shape();
    drop(snap);
    LAST_PARTS.set(0);
    db.compact_all().unwrap();
    let after = db.shape();
    assert_eq!(LAST_PARTS.get(), 0, "a rewrite in place was split");
    assert!(checked(&db, 1).iter().all(|v| v.1 == 0), "not rewritten");
    assert_eq!(after.tables, before.tables);
    assert!(before.tables[1] > 10, "fixture: {before:?}");

    let fs = SimFs::new();
    o.table_bytes = 64 << 10;
    let db = open(&fs, o);
    for round in 0..2 {
        for i in 0..350u64 {
            db.put(&key(2 * i + round), &[i as u8; 100]).unwrap();
        }
        db.flush().unwrap();
    }
    let bytes = db.shape().bytes[0];
    assert!(bytes > 64 << 10 && bytes < 128 << 10, "fixture: {bytes}");
    db.compact().unwrap();
    assert_eq!(LAST_PARTS.get(), 0, "parts smaller than a table");
}

/// A step the triggers start is split only while L0 is at half its stop
/// trigger or above; one of `compact_all` always.
#[test]
fn a_triggered_merge_is_split_only_when_writes_may_wait() {
    for (tables, split) in [(4u64, false), (9, false), (10, true)] {
        let fs = SimFs::new();
        let mut o = opts(4);
        let db = open(&fs, o.clone());
        for t in 0..tables {
            for i in 0..300u64 {
                db.put(&key(i * 10 + t), &[i as u8; 100]).unwrap();
            }
            db.flush().unwrap();
        }
        drop(db);
        o.l0_compaction_trigger = 4;
        o.l0_stop_trigger = 20;
        let db = open(&fs, o);
        assert_eq!(db.shape().tables[0] as u64, tables);
        LAST_PARTS.set(0);
        assert!(db.run_background_once().unwrap());
        assert_eq!(db.shape().tables[0], 0);
        assert_eq!(LAST_PARTS.get() > 1, split, "{tables} tables in L0");
        LAST_PARTS.set(0);
        db.put(&key(5), b"new").unwrap();
        db.compact_all().unwrap();
        assert!(LAST_PARTS.get() > 1, "compact_all, {tables} tables");
    }
}

/// An output of a part of a merge of frames takes the turn before it holds the hashes of
/// more keys than are free, and gives it back at its end. That changes no table.
#[test]
fn an_output_past_the_free_keys_takes_the_turn() {
    let mut shapes = Vec::new();
    // A full output has about 70 keys.
    for (free, turns) in [(None, false), (Some(1_000), false), (Some(20), true)] {
        let mut o = opts(4);
        o.compression = crate::compress::CompressionOptions::off();
        let db = open(&SimFs::new(), o);
        for i in 0..2_000u64 {
            db.put(&key(i * 7 % 2_000), &[i as u8; 100]).unwrap();
        }
        WAITS.set(free.map(Waits::Hashes));
        TURNS.set(0);
        LAST_PARTS.set(0);
        db.compact_all().unwrap();
        WAITS.set(None);
        assert_eq!(LAST_PARTS.get(), 4);
        let tables = versions(&db, 1);
        let past = tables.iter().filter(|t| t.len() > 20).count();
        assert!(past > 10, "fixture: {} tables", tables.len());
        assert_eq!(TURNS.get(), if turns { past } else { 0 }, "{free:?}");
        shapes.push((db.shape(), tables));
    }
    assert!(shapes.iter().all(|s| *s == shapes[0]));
}

/// It is split too if flushes went on during the last merge so fast that L0 will be at
/// half its stop trigger before this one ends in one part.
#[test]
fn a_triggered_merge_is_split_when_the_last_one_let_many_tables_in() {
    let last = |bytes, flushes, parts| LastMerge {
        bytes,
        flushes,
        parts,
    };
    // Three times the bytes, three times the flushes; in one part, four times that.
    assert_eq!(last(100, 2, 1).expect(300), 6);
    assert_eq!(last(100, 2, 4).expect(300), 24);
    assert_eq!(last(0, u64::MAX, 4).expect(u64::MAX), u64::MAX);
    for (flushes, split) in [(0, false), (5, false), (6, true)] {
        let fs = SimFs::new();
        let mut o = opts(4);
        let db = open(&fs, o.clone());
        for t in 0..4 {
            for i in 0..300u64 {
                db.put(&key(i * 10 + t), &[i as u8; 100]).unwrap();
            }
            db.flush().unwrap();
        }
        drop(db);
        o.l0_compaction_trigger = 4;
        o.l0_stop_trigger = 20;
        let db = open(&fs, o);
        let bytes = db.shape().bytes[0];
        db.core.state().last_merge = Some(last(bytes, flushes, 1));
        LAST_PARTS.set(0);
        assert!(db.run_background_once().unwrap());
        assert_eq!(LAST_PARTS.get() > 1, split, "{flushes} flushes");
        let last = db.core.state().last_merge.unwrap();
        assert_eq!((last.bytes, last.flushes), (bytes, 0));
        assert_eq!(last.parts > 1, split);
    }
}

/// Parts whose memory was counted for it train their dictionaries at the same time. If
/// they have to wait, one does at a time, and the tables are the same.
#[test]
fn parts_train_at_the_same_time_when_there_is_room() {
    let mut tables = Vec::new();
    for (waits, want) in [(None, 2), (Some(Waits::Train), 1)] {
        let dir = std::env::temp_dir().join(format!("gluon-train-{want}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut o = opts(2);
        o.background = Background::Threads;
        o.memory_budget = 1 << 30;
        o.memtable_bytes = 16 << 20;
        o.table_bytes = 1 << 20;
        let db = Db::open(Arc::new(crate::fs::StdFs), &dir, o).unwrap();
        let mut rng = SimRng::new(1);
        let texts: Vec<u8> = (0..20_000).map(|_| rng.below(256) as u8).collect();
        for i in 0..20_000u64 {
            let i = i * 7 % 20_000;
            let at = i as usize * 31 % (texts.len() - 200);
            db.put(&key(i), &texts[at..at + 200]).unwrap();
        }
        let trainers = Trainers::new(want);
        TRAINERS.set(Some(Arc::clone(&trainers)));
        WAITS.set(waits);
        TURNS.set(0);
        LAST_PARTS.set(0);
        db.compact_all().unwrap();
        TRAINERS.set(None);
        WAITS.set(None);
        assert_eq!(LAST_PARTS.get(), 2);
        assert_eq!(trainers.most(), want, "{waits:?}");
        assert_eq!(TURNS.get() > 0, waits.is_some());
        tables.push((db.shape(), versions(&db, db.shape().tables.len() - 1)));
        db.close().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }
    assert!(tables[0] == tables[1]);
}

/// A part fails while it has the turn and another waits for it. The merge ends with that
/// error, and the store is as after any merge that failed: poisoned, with every row, and
/// whole when it is opened again.
#[test]
fn a_part_that_fails_with_the_turn_lets_the_others_go() {
    let dir = std::env::temp_dir().join(format!("gluon-turn-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut o = opts(2);
    o.background = Background::Threads;
    o.memory_budget = 1 << 30;
    o.memtable_bytes = 16 << 20;
    o.table_bytes = 1 << 20;
    let mut m = Vec::new();
    for i in 0..20_000 {
        m.push((key(i), vec![i as u8; 200]));
    }
    let open = {
        let dir = dir.clone();
        move || Db::open(Arc::new(crate::fs::StdFs), &dir, o.clone()).unwrap()
    };
    let db = Arc::new(open());
    for (k, v) in &m {
        db.put(k, v).unwrap();
    }
    db.flush().unwrap();
    let trainers = Trainers::that_fail();
    let (to, from) = std::sync::mpsc::channel();
    let merge = {
        let (db, trainers) = (Arc::clone(&db), Arc::clone(&trainers));
        thread::spawn(move || {
            TRAINERS.set(Some(trainers));
            WAITS.set(Some(Waits::Train));
            LAST_PARTS.set(0);
            let r = db.compact_all();
            to.send((r, LAST_PARTS.get())).unwrap();
        })
    };
    let end = from.recv_timeout(std::time::Duration::from_secs(60));
    let (r, parts) = end.expect("the merge does not end");
    merge.join().unwrap();
    let e = r.unwrap_err();
    assert!(e.to_string().contains("a part fails"), "{e}");
    assert_eq!((parts, trainers.waited()), (2, 1));
    assert!(matches!(db.put(b"k", b"v"), Err(Error::Poisoned)));
    assert!(db.scan(b"", None, usize::MAX).unwrap() == m);
    let _ = Arc::into_inner(db).unwrap().close();

    let db = open();
    assert_eq!(db.shape().tables, [1], "no edit was written");
    let names = std::fs::read_dir(&dir).unwrap();
    let mut names = names.map(|e| e.unwrap().file_name().into_string().unwrap());
    assert!(names.all(|n| !n.starts_with("build-")));
    db.compact_all().unwrap();
    assert!(db.scan(b"", None, usize::MAX).unwrap() == m);
    db.close().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The parts borrow only what the metadata share has unused: with none, tables
/// that readers loaded stay loaded, and there is one part.
#[test]
fn the_loan_evicts_no_table() {
    let dir = std::env::temp_dir().join(format!("gluon-split-loan-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut o = opts(2);
    o.background = Background::Threads;
    o.compression = crate::compress::CompressionOptions::off();
    o.table_bytes = 1 << 20;
    // A reserve that two parts pass by less than the idle tables hold.
    o.l0_compaction_trigger = 10;
    o.l0_stop_trigger = 10;
    let db = Db::open(Arc::new(crate::fs::StdFs), &dir, o).unwrap();
    let ledger = &db.core.ledger;
    // Past what the share pins, so that the tables loaded below L0 can go.
    let mut other = budget::Charge::new(ledger, budget::Kind::Metadata, 0);
    let half = ledger.limits.metadata / 2;
    db.core.tables.set_pin_reserve(u64::MAX);
    other.set(half);
    // Many tables in the bottom level that the next merge does not read.
    for i in 0..400_000u64 {
        db.put(format!("a{i:07}").as_bytes(), &[1; 40]).unwrap();
    }
    db.compact_all().unwrap();
    for full in [false, true] {
        for t in 0..4u64 {
            for i in 0..12_000u64 {
                db.put(format!("b{:07}", i * 4 + t).as_bytes(), &[2; 100])
                    .unwrap();
            }
            db.flush().unwrap();
        }
        other.set(half);
        for i in (0..400_000u64).step_by(1_000) {
            db.get(format!("a{i:07}").as_bytes()).unwrap().unwrap();
        }
        if full {
            other.set(half + ledger.limits.metadata - ledger.live().2);
        }
        let idle = db.core.tables.idle_bytes(u64::MAX);
        let need = budget::parts_need(None, 2, 4, 64, 9_000, Waits::Never);
        let want = need.saturating_sub(db.core.compaction_term());
        assert!(want > 0 && want < idle, "fixture: {want} of {idle} B");
        LAST_PARTS.set(0);
        db.compact().unwrap();
        assert_eq!(LAST_PARTS.get(), if full { 0 } else { 2 });
    }
    drop(other);
    db.close().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}
