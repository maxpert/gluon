//! Merges that write tables, where a test needs the store's insides: moves
//! without a rewrite, the split into parts, sequence numbers, faults.
//! `tests/frame_merge.rs` has the reads and the memory.

use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::compaction::LAST_PARTS;
use crate::fs::{CrashKind, SimFs, SimOp, SimRng};
use crate::key::Kind;

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

fn opts(threads: u8) -> Options {
    Options {
        memtable_bytes: 4 << 20,
        table_bytes: 32 << 10,
        background: Background::Manual,
        compaction_threads: threads,
        compaction_split_bytes: 1,
        l0_compaction_trigger: 100,
        l0_stop_trigger: 100,
        level_base_bytes: 1 << 30,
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

fn value(i: u64, len: usize) -> Vec<u8> {
    let mut rng = SimRng::new(i);
    let mut v = vec![b'v'; len];
    v[..len / 2].fill_with(|| rng.below(256) as u8);
    v
}

/// A version: key, sequence number, whether it is a delete.
type Version = (Vec<u8>, Seq, bool);

/// `n` writes over 600 keys: a few with many versions, some deletes, some long
/// values. Every version written, in turn.
fn writes(db: &Db, m: &mut Model, seed: u64, n: u64) -> Vec<Version> {
    let mut rng = SimRng::new(seed);
    let mut log = Vec::new();
    for i in 0..n {
        let k = match rng.below(8) {
            0 => key(100 * rng.below(3)),
            _ => key(rng.below(600)),
        };
        if rng.chance(1, 6) {
            db.delete(&k).unwrap();
            m.remove(&k);
            log.push((k, db.snapshot().seq(), true));
            continue;
        }
        let len = match rng.below(100) {
            0 => 70_000,
            1..=9 => 3_000,
            _ => rng.below(400) as usize,
        };
        let v = value(seed << 32 | i, len);
        db.put(&k, &v).unwrap();
        log.push((k.clone(), db.snapshot().seq(), false));
        m.insert(k, v);
    }
    log
}

/// What a merge into the last level keeps of `log`, by the rule at the top of
/// `compaction.rs`: every version above `oldest`; of the others, without those that a
/// range delete at or below `oldest` covers, the newest of each key if it is no delete,
/// with sequence number 0.
fn kept(log: &[Version], ranges: &[(Vec<u8>, Vec<u8>, Seq)], oldest: Seq) -> Vec<Version> {
    let covered = |(k, seq, _): &Version| {
        let mut of = ranges.iter().filter(|r| r.2 <= oldest);
        of.any(|(from, to, at)| seq < at && (from..to).contains(&k))
    };
    let (mut out, mut old) = (Vec::new(), BTreeMap::new());
    for v in log {
        if v.1 > oldest {
            out.push(v.clone());
        } else if !covered(v) {
            old.insert(&v.0, v.2);
        }
    }
    let stay = old.into_iter().filter(|(_, gone)| !gone);
    out.extend(stay.map(|(k, _)| (k.clone(), 0, false)));
    out.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    out
}

fn pairs(m: &Model) -> Vec<(Vec<u8>, Vec<u8>)> {
    m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

fn all(db: &Db) -> Vec<(Vec<u8>, Vec<u8>)> {
    db.scan(b"", None, usize::MAX).unwrap()
}

fn level(db: &Db, l: usize) -> Vec<Arc<TableHandle>> {
    let v = Arc::clone(&db.core.current().version);
    v.levels.get(l).cloned().unwrap_or_default()
}

/// Every version in the tables of level `l`: key, sequence number, whether it is a
/// delete. No table shares a key with the next.
fn versions(db: &Db, l: usize) -> Vec<Version> {
    let mut out: Vec<Version> = Vec::new();
    for t in level(db, l) {
        assert!(out.last().is_none_or(|o| o.0 < t.meta.smallest));
        out.extend(
            rows(&t)
                .into_iter()
                .map(|(k, s, d)| (k, s, d == Kind::Tombstone)),
        );
    }
    out
}

/// Every version in `t`: key, sequence number, kind.
pub(super) fn rows(t: &Arc<TableHandle>) -> Vec<(Vec<u8>, Seq, Kind)> {
    let mut set = crate::iter::ReadSet::compaction(1);
    set.table(t).unwrap();
    let sources = set.sources(std::iter::empty());
    let mut it = crate::iter::MergingIter::new_attributed(sources, None)
        .map_err(|e| e.0)
        .unwrap();
    let mut out = Vec::new();
    while let Some(i) = it.current() {
        let s = it.source(i);
        out.push((s.key().to_vec(), s.seq(), s.kind()));
        it.advance().unwrap();
    }
    out
}

/// Compacts all of level `l` into the next one. The tables moved.
fn down(db: &Db, l: usize) -> u64 {
    let before = db.stats().background;
    let job = db
        .core
        .begin_compaction(&mut db.core.state(), Want::Level(l));
    let ended = db.core.run_compaction(job.unwrap().unwrap()).unwrap();
    assert!(ended.is_none());
    let after = db.stats().background;
    let moved = after.tables_moved - before.tables_moved;
    let written = |s: &BackgroundStats| s.compactions_total().bytes_written;
    assert_eq!(moved > 0, written(&after) == written(&before));
    assert!(level(db, l).is_empty());
    moved
}

/// A settled table goes down as it is, with the same options only.
#[test]
fn settled_tables_move_and_others_are_rewritten() {
    let base = {
        let fs = SimFs::new();
        let db = open(&fs, opts(1));
        for i in 0..1_000 {
            db.put(&key(i), &value(i, 200)).unwrap();
        }
        db.flush().unwrap();
        db.compact().unwrap();
        assert!(level(&db, 1).len() > 1);
        db.close().unwrap();
        fs
    };
    let check = |db: &Db| {
        for i in 0..1_000 {
            assert_eq!(db.get(&key(i)).unwrap(), Some(value(i, 200)), "{i}");
        }
    };
    let db = open(&base.fork(), opts(1));
    let tables = level(&db, 1);
    assert!(tables.iter().all(|t| {
        let t = t.table().unwrap();
        t.table().footer().form.settled
    }));
    assert_eq!(down(&db, 1), tables.len() as u64);
    assert!(
        level(&db, 2)
            .iter()
            .zip(&tables)
            .all(|(a, b)| Arc::ptr_eq(a, b))
    );
    check(&db);
    let mut o = opts(1);
    o.table_bytes *= 2;
    let db = open(&base.fork(), o);
    assert_eq!(down(&db, 1), 0, "another table size");
    assert!(down(&db, 2) > 0, "what it wrote is in the new form");
    check(&db);
    // A snapshot kept some sequence numbers: there is something to clean.
    let db = open(&SimFs::new(), opts(1));
    db.put(&key(0), b"a").unwrap();
    let snap = db.snapshot();
    db.put(&key(1), b"b").unwrap();
    db.flush().unwrap();
    db.compact().unwrap();
    drop(snap);
    assert_eq!(down(&db, 1), 0);
    assert!(down(&db, 2) > 0);
}

/// What a merge drops: the versions that stay are those that the rule keeps of all
/// writes, whether it is split into parts or not, and every snapshot reads its rows.
#[test]
fn a_merge_keeps_the_versions_of_the_rule_in_one_part_and_in_several() {
    let mut split = 0;
    for seed in 0..4u64 {
        let mut o = opts(1);
        if seed == 3 {
            o.compression = crate::compress::CompressionOptions::off();
        }
        let a = open(&SimFs::new(), o.clone());
        o.compaction_threads = [1, 2, 4, 16][seed as usize];
        let b = open(&SimFs::new(), o);
        let (mut m, mut snaps) = (Model::new(), Vec::new());
        let (mut log, mut ranges) = (Vec::new(), Vec::new());
        for round in 0..3 {
            for t in 0..3 {
                let w = seed * 100 + round * 10 + t;
                let to_a = writes(&a, &mut m.clone(), w, 300);
                let to_b = writes(&b, &mut m, w, 300);
                assert_eq!(to_a, to_b, "fixture");
                log.extend(to_b);
                // Two merges carry a range delete, and so are not split.
                if t == 1 && round < 2 && seed % 2 == 0 {
                    let (from, to) = (key(50 * round), key(50 * round + 30));
                    for db in [&a, &b] {
                        db.delete_range(&from, Some(&to)).unwrap();
                    }
                    m.retain(|k, _| *k < from || *k >= to);
                    ranges.push((from, to, b.snapshot().seq()));
                }
                snaps.push((a.snapshot(), b.snapshot(), pairs(&m)));
                a.flush().unwrap();
                b.flush().unwrap();
            }
            LAST_PARTS.set(0);
            a.compact().unwrap();
            assert_eq!(LAST_PARTS.get(), 0);
            b.compact().unwrap();
            split += u32::from(LAST_PARTS.get() > 1);
            let want = kept(&log, &ranges, snaps[0].1.seq());
            assert_eq!(versions(&a, 1), want, "one part: {seed}, {round}");
            assert_eq!(versions(&b, 1), want, "in parts: {seed}, {round}");
            for (sa, sb, want) in &snaps {
                assert_eq!(&a.scan_at(sa, b"", None, usize::MAX).unwrap(), want);
                assert_eq!(&b.scan_at(sb, b"", None, usize::MAX).unwrap(), want);
            }
            snaps.truncate(2);
        }
        snaps.clear();
        for db in [&a, &b] {
            db.put(b"zz", b"1").unwrap();
            db.compact_all().unwrap();
        }
        log.push((b"zz".to_vec(), b.snapshot().seq(), false));
        let d = b.shape().tables.len() - 1;
        let want = kept(&log, &ranges, MAX_SEQ);
        assert_eq!(versions(&a, d), want, "one part: seed {seed}");
        assert_eq!(versions(&b, d), want, "in parts: seed {seed}");
        assert!(want.iter().all(|(_, seq, tomb)| *seq == 0 && !tomb));
        assert_eq!(want.len(), m.len() + 1);
    }
    assert!(split >= 4, "fixture: {split} merges were split");
}

/// An output with range tombstones and no row.
#[test]
fn a_range_delete_alone_is_carried_in_frames() {
    let fs = SimFs::new();
    let db = open(&fs, opts(1));
    for i in 0..600 {
        db.put(&key(i), &value(i, 100)).unwrap();
    }
    db.flush().unwrap();
    db.compact().unwrap();
    down(&db, 1);
    let snap = db.snapshot();
    db.delete_range(&key(100), Some(&key(500))).unwrap();
    db.flush().unwrap();
    db.compact().unwrap();
    let t = level(&db, 1);
    assert_eq!(t.len(), 1);
    let loaded = t[0].table().unwrap();
    assert_eq!(loaded.table().footer().entries, 0);
    assert!(t[0].meta.rd.is_some());
    assert_eq!(all(&db).len(), 200);
    assert_eq!(db.scan_at(&snap, b"", None, usize::MAX).unwrap().len(), 600);
    drop((snap, t, loaded));
    db.compact_all().unwrap();
    assert_eq!(all(&db).len(), 200);
    let kept: u64 = (level(&db, 2).iter()).map(|t| t.meta.entries).sum();
    assert_eq!(kept, 200, "the rows it covers are gone, and it too");
}

/// A merge is split by what its rows hold unpacked, not by its packed size. The
/// parts share the rows evenly, write what one part writes, and leave at most one
/// table more each.
#[test]
fn a_merge_of_rows_that_pack_well_is_split() {
    // 40,000 rows of 109 bytes are more than four tables unpacked. A table is larger
    // than what the writer packs at once, so that a part's rows fit in one.
    let merge = |threads, split_bytes| {
        let mut o = opts(threads);
        o.memtable_bytes = 16 << 20;
        o.table_bytes = 1 << 20;
        o.compaction_split_bytes = split_bytes;
        let db = open(&SimFs::new(), o);
        for i in 0..40_000u64 {
            let v = format!("{:-<100}", i * 7 % 40_000);
            db.put(&key(i * 7 % 40_000), v.as_bytes()).unwrap();
            if i % 20_000 == 19_999 {
                db.flush().unwrap();
            }
        }
        let bytes = db.shape().bytes[0];
        assert!(bytes < 2 << 20, "fixture: {bytes} are two tables");
        LAST_PARTS.set(0);
        db.compact().unwrap();
        let rows: Vec<u64> = level(&db, 1).iter().map(|t| t.meta.entries).collect();
        (LAST_PARTS.get(), rows, versions(&db, 1))
    };
    let (_, one, want) = merge(1, 4 << 20);
    let (parts, four, got) = merge(4, 4 << 20);
    assert_eq!(parts, 4);
    assert_eq!(got, want);
    assert!(four.len() < one.len() + 4, "{one:?}, then {four:?}");
    assert!(four.iter().all(|&n| n >= 5_000), "{four:?}");
    assert_eq!(merge(4, 8 << 20).0, 0, "less work than the option says");
}

/// Four overlapping tables of level 0, closed.
fn l0_store() -> (SimFs, Model) {
    let fs = SimFs::new();
    let db = open(&fs, opts(4));
    let mut m = Model::new();
    for seed in 0..4 {
        writes(&db, &mut m, seed, 150);
        db.flush().unwrap();
    }
    db.close().unwrap();
    (fs, m)
}

fn builds(fs: &SimFs) -> usize {
    let names = fs.list(Path::new("/db")).unwrap();
    names.iter().filter(|n| n.starts_with("build-")).count()
}

/// Power is lost before every operation of a merge in turn, in one part and in
/// several. The store opens with every key, and the merge then runs to its end.
#[test]
fn power_loss_at_every_operation_of_a_merge() {
    let (base, m) = l0_store();
    for threads in [1, 4] {
        let mut cuts = 0;
        for n in 0.. {
            let fs = base.fork();
            let db = open(&fs, opts(threads));
            LAST_PARTS.set(0);
            fs.cut_power_after(n);
            let r = db.compact();
            let cut = fs.is_powered_off();
            assert_eq!(r.is_err(), cut, "cut {n}: {r:?}");
            assert!(cut || (LAST_PARTS.get() > 1) == (threads > 1));
            drop(db);
            if !cut {
                break;
            }
            cuts += 1;
            let fs = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(n));
            let db = open(&fs, opts(threads));
            assert_eq!(builds(&fs), 0, "cut {n}: a leftover output");
            assert_eq!(all(&db), pairs(&m), "cut {n}");
            db.compact().unwrap();
            assert_eq!(all(&db), pairs(&m), "cut {n}");
        }
        assert!(cuts > 20, "fixture: {cuts} cuts");
    }
}

/// An error of an output poisons the store: no edit was written, and the next open
/// finds the inputs and deletes the outputs.
#[test]
fn an_io_error_of_an_output_poisons_the_store() {
    let (base, m) = l0_store();
    for op in [SimOp::Append, SimOp::Sync, SimOp::Create] {
        let fs = base.fork();
        let db = open(&fs, opts(4));
        let first = db.core.next_file.load(Ordering::Relaxed);
        let late = compaction::build_path(Path::new("/db"), first + 2);
        fs.fail_next(op, move |p| p == late, io::ErrorKind::Other, 1);
        db.compact().unwrap_err();
        assert_eq!(fs.faults_fired(), 1, "{op:?}");
        assert!(matches!(db.put(b"k", b"v"), Err(Error::Poisoned)));
        assert_eq!(db.memory_usage().background.live, 0, "{op:?}");
        assert_eq!(all(&db), pairs(&m));
        drop(db);
        let db = open(&fs, opts(4));
        assert_eq!(db.shape().tables, [4], "{op:?}: no edit was written");
        assert_eq!(builds(&fs), 0);
        assert_eq!(all(&db), pairs(&m));
    }
}

/// A damaged input: the outputs of every part are removed, the table is isolated,
/// and the store is not poisoned.
#[test]
fn a_corrupt_input_removes_the_outputs() {
    let (base, _) = l0_store();
    let mut found = BTreeSet::new();
    for seed in 0..12 {
        let fs = base.fork();
        let is_table = |p: &Path| p.extension().is_some_and(|x| x == "gtb");
        let rot = fs.rot(&mut SimRng::new(seed), is_table).unwrap();
        // Damage in the table's own metadata already fails the open.
        let Ok(db) = Db::open(Arc::new(fs.clone()), Path::new("/db"), opts(4)) else {
            continue;
        };
        let files = fs.list(Path::new("/db")).unwrap();
        LAST_PARTS.set(0);
        if db.compact().is_ok() {
            // In a version the merge dropped, or in room that is not used.
            continue;
        }
        found.insert(LAST_PARTS.get());
        assert_eq!(db.bad_tables().len(), 1, "{rot:?}");
        assert_eq!(fs.list(Path::new("/db")).unwrap(), files, "{rot:?}");
        assert!(db.background_error().is_none());
        db.put(b"k", b"v").unwrap();
    }
    assert!(found.contains(&4), "fixture: {found:?}");
}

/// A merge trains a dictionary for its outputs, and they have filters.
#[test]
fn outputs_have_dictionaries_and_filters() {
    let mut o = opts(1);
    o.memtable_bytes = 16 << 20;
    o.table_bytes = 1 << 20;
    let db = open(&SimFs::new(), o);
    // The first 300 bytes are one of 40 texts: few of them are twice in a block.
    let row = |i: u64| [value(i % 40, 600)[..300].to_vec(), value(i, 100)].concat();
    for i in 0..20_000u64 {
        db.put(&key(i * 7 % 20_000), &row(i * 7 % 20_000)).unwrap();
        if i % 10_000 == 9_999 {
            db.flush().unwrap();
        }
    }
    db.compact().unwrap();
    let tables = level(&db, 1);
    assert!(!tables.is_empty());
    let mut dicts = 0;
    for t in &tables {
        let t = t.table().unwrap();
        let f = t.table().footer();
        assert!(f.filter_pages_per_plane > 0 && f.codec.codec_mask != 0);
        dicts += u32::from(f.codec.dict_pages > 0);
    }
    assert!(dicts > 0, "no output has a dictionary");
    for i in 0..20_000 {
        assert!(db.get(&key(i)).unwrap() == Some(row(i)), "{i}");
    }
}

/// Small memtables that are flushed one after the other share a dictionary; one of
/// every 64 MiB of them is trained.
#[test]
fn small_flushes_that_follow_each_other_share_a_dictionary() {
    let mut o = opts(1);
    o.memtable_bytes = 16 << 20;
    let db = open(&SimFs::new(), o);
    let row = |i: u64| [value(i % 40, 600)[..300].to_vec(), value(i, 100)].concat();
    for i in 0..15_000u64 {
        db.put(&key(i), &row(i)).unwrap();
        if i % 2_500 == 2_499 {
            db.flush().unwrap();
        }
    }
    let id = |t: &Arc<TableHandle>| {
        let t = t.table().unwrap();
        t.table().footer().codec.dicts[0].dict_id
    };
    // The newest first: 5, 4, then 3, 2, 1, 0.
    let ids: Vec<_> = level(&db, 0).iter().map(id).collect();
    assert_eq!(ids.len(), 6);
    assert!(ids[..2].iter().all(|&d| d == ids[0]), "{ids:x?}");
    assert!(ids[2..].iter().all(|&d| d == ids[5]), "{ids:x?}");
    assert_ne!(ids[0], ids[5]);
    let want: Vec<_> = (0..15_000).map(|i| (key(i), row(i))).collect();
    assert!(all(&db) == want);
}

/// Small outputs of a merge have the dictionary of the one before them, until it no
/// longer fits their rows.
#[test]
fn small_outputs_that_follow_each_other_share_a_dictionary() {
    let mut o = opts(1);
    o.memtable_bytes = 32 << 20;
    o.table_bytes = 1 << 20;
    let db = open(&SimFs::new(), o);
    // The second half of the keys has other texts than the first.
    let text = |i: u64| i % 40 + 1_000 * (i / 30_000);
    let row = |i: u64| [value(text(i), 600)[..300].to_vec(), value(i, 100)].concat();
    for i in 0..60_000u64 {
        db.put(&key(i * 7 % 60_000), &row(i * 7 % 60_000)).unwrap();
        if i % 30_000 == 29_999 {
            db.flush().unwrap();
        }
    }
    db.compact().unwrap();
    let id = |t: &Arc<TableHandle>| {
        let t = t.table().unwrap();
        t.table().footer().codec.dicts.first().map(|d| d.dict_id)
    };
    let ids: Vec<_> = level(&db, 1).iter().map(id).collect();
    let of_all = ids.len();
    let ids: BTreeMap<_, _> = ids.into_iter().flatten().fold(BTreeMap::new(), |mut m, d| {
        *m.entry(d).or_insert(0) += 1;
        m
    });
    assert!(of_all >= 5, "fixture: {of_all} tables");
    assert_eq!(ids.len(), 2, "one for each half: {ids:x?} of {of_all}");
    assert!(ids.values().sum::<i32>() + 2 >= of_all as i32, "{ids:x?}");
    let want: Vec<_> = (0..60_000).map(|i| (key(i), row(i))).collect();
    assert!(all(&db) == want);
}

/// While a dictionary is trained, the ledger has the trainer's copy of the samples, in a
/// flush and in a merge, and no more than was reserved for each.
#[test]
fn what_training_holds_is_charged() {
    use crate::compress::{PREFIX_BYTES, TRAINER_BYTES};
    // The samples, their copy, and the trainer.
    let least = 2 * PREFIX_BYTES as u64 + TRAINER_BYTES;
    for threads in [1, 4] {
        let fs = SimFs::new();
        let mut o = opts(1);
        o.memtable_bytes = 16 << 20;
        o.table_bytes = 64 << 20;
        o.compression.threads = threads;
        let (flush, merge) = budget::reserve_terms(&o);
        let db = open(&fs, o.clone());
        for i in 0..20_000 {
            db.put(&key(i), &value(i, 400)).unwrap();
        }
        db.flush().unwrap();
        let peak = db.core.ledger.background_peak();
        assert!((least..=flush).contains(&peak), "a flush: {peak}");
        db.close().unwrap();

        let db = open(&fs, o);
        assert_eq!(db.core.ledger.background_peak(), 0);
        LAST_PARTS.set(0);
        db.compact_all().unwrap();
        assert_eq!(LAST_PARTS.get(), 0);
        let peak = db.core.ledger.background_peak();
        assert!((least..=merge).contains(&peak), "a merge: {peak}");
        assert_eq!(db.memory_usage().background.live, 0);
    }
}

/// A flush that packs nothing, or without dictionaries, does not look for the dictionary
/// of the table before.
#[test]
fn a_flush_without_dictionaries_reads_none() {
    let fs = SimFs::new();
    let mut o = opts(1);
    o.memtable_bytes = 16 << 20;
    let db = open(&fs, o.clone());
    for i in 0..2_500 {
        let row = [value(i % 40, 600)[..300].to_vec(), value(i, 100)].concat();
        db.put(&key(i), &row).unwrap();
    }
    db.flush().unwrap();
    assert!(db.core.newest_dict().is_some());
    db.close().unwrap();
    for packs in [true, false] {
        if !packs {
            o.compression.codec = crate::compress::Codec::None;
        }
        let db = open(&fs, o.clone());
        // As after a flush of this open; else none is looked for.
        db.core.state().flushed = 1;
        assert_eq!(db.core.newest_dict().is_some(), packs);
        db.close().unwrap();
    }
}
