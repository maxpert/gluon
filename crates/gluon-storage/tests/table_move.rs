//! Table move: a compaction whose input tables overlap neither each other nor
//! any table of the output level, and whose rewrite would clean up nothing,
//! puts the same tables one level down with one synced manifest edit. No table
//! file is written, renamed or deleted.
//!
//! The first tests pin the saved rewrite, for `Db::compact_all` and for a level
//! over its target. The guards after them pin when a compaction must still
//! rewrite, because it has something to merge, to drop or to convert:
//!
//! - an input overlaps a table of the output level, even by one key;
//! - an input holds an old version, a point tombstone or a range tombstone that
//!   no reader needs any more;
//! - an input was written while a table lay below it, so not in the form of the
//!   bottom level (the bottommost codec, and for `compact_all` sequence 0);
//! - the store was opened again with another codec or value layout.
//!
//! The rest checks what a moved table may break: open readers, a power loss, a
//! reopen, a checkpoint and `gluon-fsck`.
//!
//! What a table holds is read through its own reader, and its layout from
//! `Db::verify`'s reports: no test depends on manifest or footer bytes.
//!
//! `GLUON_TABLE_MOVE_SEEDS` (default 6) crash images per cut and crash kind;
//! `GLUON_TABLE_MOVE_SEED` replays one.

mod bg_util;
mod compact_all_util;
mod flush_drop_util;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};

use bg_util::{Ev, HookFs, Model, assert_db_eq, drain, is_table, seeds};
use compact_all_util::{
    LogEntry, Phases, check_entries, check_sorted_disjoint, dir, level_entries, non_empty,
    numbers_by_level, show_log, sim, surviving, table_file_numbers,
};
use flush_drop_util::{History, V, check_reads_at, manifest};
use gluon_storage::compress::Codec;
use gluon_storage::db::{Background, IterOptions, ValueLayout};
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng, StdFs};
use gluon_storage::{Db, Options, Snapshot};

// ───────────────────────────── options, keys, values ─────────────────────────────

/// L1's target. L2's is 100 times that, so L2 holds every store here.
const BASE: u64 = 32 << 10;
const NO_TRIGGER: usize = 1000;

/// Small tables and levels. Sequences and values are stored as written: a
/// rewrite of clean tables gives the same entries whatever lies below.
fn plain(mode: Background) -> Options {
    small(Options::legacy_runs(), mode)
}

/// The same sizes over the default options: interleaved and compressed values,
/// sequence 0 at the bottom.
fn defaults(mode: Background) -> Options {
    small(Options::default(), mode)
}

fn small(mut o: Options, mode: Background) -> Options {
    o.memtable_bytes = 1 << 20;
    o.table_bytes = 16 << 10;
    o.l0_compaction_trigger = NO_TRIGGER;
    o.l0_stop_trigger = NO_TRIGGER;
    o.level_base_bytes = BASE;
    o.level_multiplier = 100;
    o.sync_writes = false;
    o.background = mode;
    o.reserve_bytes = Some(0);
    o
}

fn key(prefix: char, i: usize) -> Vec<u8> {
    format!("{prefix}{i:04}").into_bytes()
}

/// 400 bytes, half of them the same: long enough to be compressed, and long
/// enough stored that 300 keys pass L1's target under every codec.
fn val(i: usize, round: u64) -> Vec<u8> {
    let mut rng = SimRng::new(round << 32 | i as u64);
    let mut v = format!("r{round}-{i}-").into_bytes();
    v.resize_with(200, || rng.next_u64() as u8);
    v.resize(400, b'=');
    v
}

fn open(fs: Arc<dyn Fs>, d: &Path, o: &Options, ctx: &str) -> Db {
    Db::open(fs, d, o.clone()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"))
}

/// Puts `prefix`'s keys `ids`, and records them.
fn put(db: &Db, h: &mut History, prefix: char, ids: impl IntoIterator<Item = usize>, round: u64) {
    for i in ids {
        let (k, v) = (key(prefix, i), val(i, round));
        let s = db.put(&k, &v).expect("put");
        h.record(&k, s, Some(&v));
    }
}

fn check_reads(db: &Db, h: &History, ctx: &str) {
    let keys: Vec<Vec<u8>> = h.keys.keys().cloned().collect();
    check_reads_at(db, None, h.last, h, &keys, ctx);
}

/// Checks that every level from L1 on is sorted and disjoint, that the files in
/// the directory are the manifest's tables, and that a table is in one level.
/// Returns the tables per level.
fn check_tables(fs: &Arc<dyn Fs>, d: &Path, ctx: &str) -> Vec<Vec<u64>> {
    let levels = manifest(fs, d).levels;
    for (l, metas) in levels.iter().enumerate().skip(1) {
        check_sorted_disjoint(metas, &format!("{ctx}: L{l}"));
    }
    let numbers: Vec<Vec<u64>> = levels
        .iter()
        .map(|l| l.iter().map(|m| m.number).collect())
        .collect();
    let mut seen = BTreeSet::new();
    for n in numbers.iter().flatten() {
        assert!(seen.insert(*n), "{ctx}: table {n} twice: {numbers:?}");
    }
    let names = fs.list(d).expect("list");
    let on_disk: BTreeSet<u64> = names
        .iter()
        .filter_map(|n| n.strip_suffix(".gtb"))
        .map(|n| u64::from_str_radix(n, 16).unwrap_or_else(|_| panic!("{ctx}: a file {n}.gtb")))
        .collect();
    assert_eq!(on_disk, seen, "{ctx}: files on disk (left), manifest");
    numbers
}

fn sorted(n: impl IntoIterator<Item = u64>) -> Vec<u64> {
    let mut v: Vec<u64> = n.into_iter().collect();
    v.sort_unstable();
    v
}

// ───────────────────────────── the rewrite is saved ─────────────────────────────

/// Two overlapping L0 tables whose merged data is over L1's target, nothing
/// below, then `call` with every file operation logged. Its first edit is the
/// merge into L1; from then on it may only write the manifest.
///
/// Returns the manifest edits after the merge's.
fn saves_the_rewrite(o: Options, ctx: &str, call: impl Fn(&Db)) -> (u64, Vec<Vec<u64>>) {
    let (raw, plain_fs) = sim();
    let fs = HookFs::over(&raw);
    let db = open(fs.clone(), dir(), &o, ctx);
    let mut h = History::default();
    put(&db, &mut h, 'k', 0..300, 0);
    db.flush().expect("flush");
    put(&db, &mut h, 'k', (0..300).step_by(2), 1);
    db.flush().expect("flush");
    let before = db.shape();
    assert_eq!(before.tables, vec![2], "{ctx}: fixture");

    let log = Arc::new(Mutex::new(Phases::default()));
    let l = Arc::clone(&log);
    fs.set_hook(move |ev| {
        l.lock().expect("log").on(ev, None);
        Ok(())
    });
    call(&db);
    fs.clear_hook();

    let log = log.lock().expect("log").clone();
    let merged = log.created_in(0);
    assert!(merged.len() > 2, "{ctx}: fixture: {merged:?}");
    let after = db.shape();
    assert!(
        after.tables.len() == 3 && after.tables[2] > 0,
        "{ctx}: want data in L2: {after:?}"
    );
    assert!(
        after.bytes[1] <= BASE,
        "{ctx}: L1 over its target: {after:?}"
    );

    // The first removals after the merge's edit are its own L0 inputs.
    let l0 = log.removed_in(1);
    assert_eq!(l0.len(), 2, "{ctx}: tables removed: {l0:?}");
    let touched: Vec<&LogEntry> = log
        .log
        .iter()
        .filter(|(e, what, p)| {
            *e > 0 && is_table(p) && matches!(*what, "create" | "append" | "sync" | "rename")
        })
        .collect();
    assert!(
        touched.is_empty(),
        "{ctx}: tables were written after the merge into L1; the step down must move them: {}",
        show_log(touched)
    );
    let levels = check_tables(&plain_fs, dir(), ctx);
    assert_eq!(
        sorted(levels.iter().flatten().copied()),
        sorted(merged),
        "{ctx}: want the tables of the merge, moved"
    );
    check_reads(&db, &h, ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    let db = open(plain_fs.clone(), dir(), &o, ctx);
    assert_eq!(numbers_by_level(&plain_fs), levels, "{ctx}: reopened");
    check_reads(&db, &h, &format!("{ctx}: reopened"));
    (log.edits - 1, levels)
}

/// `compact_all` merges into L1, which is then over its target: the whole level
/// goes to L2 as it is, in one edit.
#[test]
fn compact_all_moves_the_merged_level_down() {
    for (o, ctx) in [
        (plain(Background::Inline), "plain"),
        (defaults(Background::Inline), "defaults"),
        (defaults(Background::Threads), "defaults, threads"),
    ] {
        let (edits, levels) = saves_the_rewrite(o, ctx, |db| db.compact_all().expect(ctx));
        assert_eq!(edits, 1, "{ctx}: manifest edits after the merge");
        assert!(levels[1].is_empty(), "{ctx}: want only L2: {levels:?}");
    }
}

/// `compact` merges into L1, then the size trigger takes tables out of L1 until
/// it is within its target: one step moves several tables in one edit.
#[test]
fn a_level_over_its_target_moves_tables_down() {
    for (o, ctx) in [
        (plain(Background::Inline), "plain"),
        (defaults(Background::Inline), "defaults"),
    ] {
        let (edits, _) = saves_the_rewrite(o, ctx, |db| db.compact().expect(ctx));
        assert_eq!(edits, 1, "{ctx}: one edit for the step");
    }
}

// ───────────────────────────── a rewrite is still needed ─────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Call {
    CompactAll,
    Compact,
}

const CALLS: [Call; 2] = [Call::CompactAll, Call::Compact];

impl Call {
    fn run(self, db: &Db, ctx: &str) {
        match self {
            Call::CompactAll => db.compact_all(),
            Call::Compact => db.compact(),
        }
        .unwrap_or_else(|e| panic!("{ctx}: {self:?}: {e}"));
    }
}

/// Every version from L1 on, in table order.
fn deep_entries(fs: &Arc<dyn Fs>) -> Vec<V> {
    let n = numbers_by_level(fs).len();
    let mut all: Vec<V> = (1..n).flat_map(|l| level_entries(fs, l).0).collect();
    all.sort_by(|a, b| a.key.cmp(&b.key).then(b.seq.cmp(&a.seq)));
    all
}

/// L1 over its target, over an L2 whose key range it meets: between L2's keys,
/// or only in L2's last key. Catches a move that checks the inputs against each
/// other alone, and one that takes a shared end for no overlap.
#[test]
fn an_overlap_with_the_output_level_is_merged() {
    let (even, odd) = ((0..600).step_by(2), (1..600).step_by(2));
    let cases = [
        ("between", even.collect::<Vec<_>>(), odd.collect::<Vec<_>>()),
        ("one shared key", (0..300).collect(), (299..600).collect()),
    ];
    for (what, below, above) in cases {
        for call in CALLS {
            let ctx = format!("{what}, {call:?}");
            let (_, fs) = sim();
            let db = open(fs.clone(), dir(), &plain(Background::Inline), &ctx);
            let mut h = History::default();
            put(&db, &mut h, 'k', below.iter().copied(), 0);
            db.compact_all().expect("compact_all");
            assert_eq!(non_empty(&db.shape()), vec![2], "{ctx}: fixture");
            put(&db, &mut h, 'k', above.iter().copied(), 1);
            db.flush().expect("flush");
            call.run(&db, &ctx);

            let levels = check_tables(&fs, dir(), &ctx);
            check_reads(&db, &h, &ctx);
            if call == Call::CompactAll {
                assert_eq!(non_empty(&db.shape()), vec![2], "{ctx}: {levels:?}");
                check_entries(&deep_entries(&fs), &surviving(&h, h.last), &ctx);
            }
        }
    }
}

/// What a snapshot keeps in L1 and a later rewrite drops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dirt {
    OldVersion,
    PointTombstone,
    RangeTombstone,
}

const DIRT: [Dirt; 3] = [Dirt::OldVersion, Dirt::PointTombstone, Dirt::RangeTombstone];

impl Dirt {
    /// Writes one piece of dirt among `a`'s keys. Each deletes nothing that is
    /// there, so a table holds this kind of dirt and no other.
    fn write(self, db: &Db, h: &mut History) {
        match self {
            Dirt::OldVersion => put(db, h, 'a', [7], 9),
            Dirt::PointTombstone => {
                let s = db.delete(b"a0007-none").expect("delete");
                h.record(b"a0007-none", s, None);
            }
            Dirt::RangeTombstone => {
                let r = db.delete_range(b"a0007-1", Some(b"a0007-2"));
                h.last = r.expect("delete_range");
            }
        }
    }

    /// Whether level `level` holds this dirt.
    fn is_in(self, fs: &Arc<dyn Fs>, level: usize) -> bool {
        let (entries, metas) = level_entries(fs, level);
        match self {
            Dirt::OldVersion => entries.windows(2).any(|w| w[0].key == w[1].key),
            Dirt::PointTombstone => entries.iter().any(|v| v.value.is_none()),
            Dirt::RangeTombstone => metas.iter().any(|m| m.rd.is_some()),
        }
    }
}

fn check_no_dirt(fs: &Arc<dyn Fs>, h: &History, dirt: Dirt, ctx: &str) {
    for level in 1..numbers_by_level(fs).len() {
        assert!(!dirt.is_in(fs, level), "{ctx}: L{level} still holds it");
    }
    check_entries(&deep_entries(fs), &surviving(h, h.last), ctx);
}

/// The snapshot that kept the dirt goes between `compact_all`'s merge into L1
/// and its step into L2, which must then drop the dirt. Catches a move of a
/// whole level that does not look at one of the three kinds.
#[test]
fn compact_all_drops_what_a_snapshot_kept_in_the_first_step() {
    for dirt in DIRT {
        let ctx = format!("{dirt:?}");
        let (raw, plain_fs) = sim();
        let fs = HookFs::over(&raw);
        let db = open(fs.clone(), dir(), &plain(Background::Inline), &ctx);
        let mut h = History::default();
        put(&db, &mut h, 'a', 0..300, 0);
        db.flush().expect("flush");
        let snap = Mutex::new(Some(db.snapshot()));
        dirt.write(&db, &mut h);
        db.flush().expect("flush");

        // The merge's first removal of an input: its edit is synced, the next
        // step has not begun.
        let seen = Arc::new(Mutex::new(None));
        let (s, f) = (Arc::clone(&seen), plain_fs.clone());
        fs.set_hook(move |ev| {
            if matches!(ev, Ev::Remove(p) if is_table(p))
                && snap.lock().expect("snap").take().is_some()
            {
                *s.lock().expect("seen") = Some(dirt.is_in(&f, 1));
            }
            Ok(())
        });
        db.compact_all().expect("compact_all");
        fs.clear_hook();
        assert_eq!(*seen.lock().expect("seen"), Some(true), "{ctx}: fixture");

        assert_eq!(non_empty(&db.shape()), vec![2], "{ctx}");
        check_tables(&plain_fs, dir(), &ctx);
        check_no_dirt(&plain_fs, &h, dirt, &ctx);
        check_reads(&db, &h, &ctx);
    }
}

/// The same for the size trigger: L1's first table holds dirt that nothing
/// needs any more, and is the first to go to L2. Catches a move of one table
/// that does not look at one of the three kinds.
#[test]
fn a_triggered_compaction_drops_what_no_snapshot_needs() {
    for dirt in DIRT {
        let ctx = format!("{dirt:?}");
        let (_, fs) = sim();
        let db = open(fs.clone(), dir(), &plain(Background::Inline), &ctx);
        let mut h = History::default();
        put(&db, &mut h, 'a', 0..20, 0);
        db.flush().expect("flush");
        let snap = db.snapshot();
        dirt.write(&db, &mut h);
        db.flush().expect("flush");
        db.compact().expect("compact");
        let s = db.shape();
        assert_eq!(s.tables, vec![0, 1], "{ctx}: fixture");
        assert!(dirt.is_in(&fs, 1), "{ctx}: fixture");
        drop(snap);

        put(&db, &mut h, 'b', 0..300, 0);
        db.flush().expect("flush");
        db.compact().expect("compact");
        let (l2, _) = level_entries(&fs, 2);
        assert_eq!(l2[0].key, key('a', 0), "{ctx}: fixture: L2's first key");
        check_tables(&fs, dir(), &ctx);
        check_no_dirt(&fs, &h, dirt, &ctx);
        check_reads(&db, &h, &ctx);
    }
}

/// `packed` and `ilv` per table, by file name, for the tables of level `level`.
fn layouts(db: &Db, fs: &Arc<dyn Fs>, level: usize, ctx: &str) -> BTreeMap<String, (bool, bool)> {
    let r = db.verify().unwrap_or_else(|e| panic!("{ctx}: verify: {e}"));
    assert!(r.is_clean(), "{ctx}: {:?}", r.problems);
    let all: BTreeMap<String, (bool, bool)> = r
        .table_reports
        .into_iter()
        .map(|t| (t.file, (t.packed_values > 0, t.ilv)))
        .collect();
    numbers_by_level(fs)[level]
        .iter()
        .map(|n| format!("{n:016x}.gtb"))
        .map(|f| (f.clone(), all[&f]))
        .collect()
}

/// L1's tables were written while L2 held one, so with their sequences and with
/// `codec`. Their keys are not L2's, yet as part of the bottom level they need
/// `bottommost_codec`, and sequence 0 after `compact_all`. Catches a move that checks overlap and
/// dirt only.
#[test]
fn tables_written_above_others_take_the_bottom_form() {
    for lean in [true, false] {
        for call in CALLS {
            let ctx = format!("{}, {call:?}", if lean { "sequence 0" } else { "codec" });
            let mut o = plain(Background::Inline);
            o.lean_pages = lean;
            if !lean {
                o.compression.bottommost_codec = Some(Codec::Simdlz);
            }
            let (_, fs) = sim();
            let db = open(fs.clone(), dir(), &o, &ctx);
            let mut h = History::default();
            put(&db, &mut h, 'z', 0..300, 0);
            db.compact_all().expect("compact_all");
            assert_eq!(non_empty(&db.shape()), vec![2], "{ctx}: fixture");
            let old = db.shape().tables[2];
            put(&db, &mut h, 'a', 0..300, 0);
            db.flush().expect("flush");
            call.run(&db, &ctx);

            assert!(db.shape().tables[2] > old, "{ctx}: nothing went to L2");
            check_tables(&fs, dir(), &ctx);
            if lean {
                let (l2, _) = level_entries(&fs, 2);
                let kept = l2.iter().filter(|v| v.seq != 0).count();
                // A triggered step moves them, with their sequences.
                let moved = call == Call::Compact;
                assert_eq!(kept > 0, moved, "{ctx}: L2's entries with a sequence");
            } else {
                for (f, (packed, _)) in layouts(&db, &fs, 2, &ctx) {
                    assert!(packed, "{ctx}: {f} is in L2 without the bottommost codec");
                }
            }
            check_reads(&db, &h, &ctx);
        }
    }
}

/// `compact_all` converts a store in L1 to the options it was opened with, by
/// taking it to L2, whether L1 is within its target or over it. Catches a move
/// that does not compare the tables with the options.
#[test]
fn compact_all_after_a_reopen_converts_the_tables() {
    let with = |packed: bool, ilv: bool, base: u64| {
        let mut o = plain(Background::Inline);
        o.level_base_bytes = base;
        if packed {
            o.compression.codec = Codec::Simdlz;
        }
        if ilv {
            o.value_layout = ValueLayout::Interleaved { max_back: 4 };
        }
        o
    };
    // (packed, ilv) before and after.
    for (from, to) in [
        ((false, false), (true, false)),
        ((true, false), (false, false)),
        ((false, false), (false, true)),
        ((false, true), (false, false)),
    ] {
        for base in [1 << 30, BASE] {
            let ctx = format!("(packed, ilv) {from:?} to {to:?}, L1's target {base}");
            let (_, fs) = sim();
            let db = open(fs.clone(), dir(), &with(from.0, from.1, 1 << 30), &ctx);
            let mut h = History::default();
            put(&db, &mut h, 'k', 0..300, 0);
            db.flush().expect("flush");
            db.compact().expect("compact");
            assert_eq!(non_empty(&db.shape()), vec![1], "{ctx}: fixture");
            assert!(db.shape().bytes[1] > BASE, "{ctx}: fixture");
            let l1 = layouts(&db, &fs, 1, &ctx);
            assert!(l1.values().all(|l| *l == from), "{ctx}: fixture: {l1:?}");
            db.close().expect("close");

            let db = open(fs.clone(), dir(), &with(to.0, to.1, base), &ctx);
            db.compact_all().expect("compact_all");
            assert_eq!(non_empty(&db.shape()), vec![2], "{ctx}");
            let l2 = layouts(&db, &fs, 2, &ctx);
            assert!(l2.values().all(|l| *l == to), "{ctx}: {l2:?}");
            check_tables(&fs, dir(), &ctx);
            check_reads(&db, &h, &ctx);
        }
    }
}

// ───────────────────────────── stores whose next step is a move ─────────────────────────────

/// Default options, no background thread: `run_background_once` runs one step.
/// Two sealed memtables trigger the merge into L1.
fn stepping() -> Options {
    let mut o = defaults(Background::Manual);
    o.memtable_bytes = 64 << 10;
    o.max_imms = 4;
    o.l0_compaction_trigger = 2;
    o.sync_writes = true;
    o
}

/// The options that reopen such a store and leave its tables where they are.
fn resting() -> Options {
    let mut o = stepping();
    o.memtable_bytes = 1 << 20;
    o.l0_compaction_trigger = NO_TRIGGER;
    o.level_base_bytes = 1 << 30;
    o
}

/// Merged tables in L1, over its target, nothing below: every step from here on
/// takes one of them to L2. Returns the store, what it holds and L1's tables.
fn before_the_moves(fs: &Arc<dyn Fs>, d: &Path) -> (Db, Model, Vec<u64>) {
    let db = open(fs.clone(), d, &stepping(), "fixture");
    let mut m = Model::new();
    // The even keys, then the odd ones: the two L0 tables overlap.
    for round in 0..2 {
        let mut i = round;
        while db.shape().imms == round {
            let (k, v) = (key('k', i), val(i, 0));
            db.put(&k, &v).expect("put");
            m.insert(k, v);
            i += 2;
        }
    }
    for step in ["flush", "flush", "merge"] {
        assert!(db.run_background_once().expect(step), "fixture: {step}");
    }
    let s = db.shape();
    assert!(
        s.imms == 0 && s.tables.len() == 2 && s.tables[0] == 0 && s.tables[1] > 2,
        "fixture: want merged tables in L1 only: {s:?}"
    );
    assert!(s.bytes[1] > BASE, "fixture: L1 is within its target: {s:?}");
    let l1 = manifest(fs, d).levels[1].iter().map(|t| t.number).collect();
    (db, m, l1)
}

/// Runs every step that is due, and checks that they moved tables of `l1`.
fn run_the_moves(db: &Db, fs: &Arc<dyn Fs>, d: &Path, l1: &[u64], ctx: &str) -> Vec<Vec<u64>> {
    assert!(drain(db, 100, ctx) > 0, "{ctx}: no step was due");
    let levels = check_tables(fs, d, ctx);
    assert!(
        levels.len() == 3 && !levels[2].is_empty(),
        "{ctx}: {levels:?}"
    );
    assert_eq!(
        sorted(levels.iter().flatten().copied()),
        sorted(l1.iter().copied()),
        "{ctx}: want the tables of L1, moved"
    );
    levels
}

// ───────────────────────────── readers ─────────────────────────────

/// A snapshot and an iterator, both opened before the moves, one of them half
/// read. The moved files must outlive the step, the last old reader and two
/// opens, and go when a later compaction rewrites them. Catches a move that
/// deletes its inputs as a rewrite does.
#[test]
fn old_readers_keep_reading_and_moved_files_stay() {
    let (raw, fs) = sim();
    let (db, mut m, l1) = before_the_moves(&fs, dir());
    let old = m.clone();
    let snap: Snapshot = db.snapshot();
    let mut it = db
        .iter(IterOptions::default().snapshot(&snap))
        .expect("iter");
    it.seek_to_first().expect("seek_to_first");
    let mut got = Model::new();
    let mut read = |it: &mut gluon_storage::db::DbIter<'_>, n: usize| {
        for _ in 0..n {
            if !it.valid() {
                break;
            }
            let (k, v) = (it.key().expect("key"), it.value().expect("value"));
            got.insert(k.to_vec(), v.to_vec());
            it.next().expect("next");
        }
    };
    read(&mut it, 10);
    let (k, v) = (key('k', 200), b"written after the snapshot".to_vec());
    db.put(&k, &v).expect("put");
    m.insert(k, v);

    run_the_moves(&db, &fs, dir(), &l1, "readers open");
    read(&mut it, usize::MAX);
    assert!(got == old, "the iterator read other data after the moves");
    let at_snap = db.scan_at(&snap, b"", None, usize::MAX).expect("scan_at");
    assert!(
        at_snap.into_iter().collect::<Model>() == old,
        "the snapshot reads other data after the moves"
    );
    assert_db_eq(&db, &m, &[], "readers open");

    drop(it);
    drop(snap);
    // Runs the deletions that waited for the readers.
    drain(&db, 100, "readers gone");
    let want: BTreeSet<u64> = l1.iter().copied().collect();
    assert_eq!(table_file_numbers(&raw), want, "readers gone: files");
    assert_db_eq(&db, &m, &[], "readers gone");
    db.close().expect("close");

    for open_no in 1..=2 {
        let ctx = format!("open {open_no} after the moves");
        let db = open(fs.clone(), dir(), &resting(), &ctx);
        let files = table_file_numbers(&raw);
        assert!(files.is_superset(&want), "{ctx}: {files:?}, want {want:?}");
        check_tables(&fs, dir(), &ctx);
        assert_db_eq(&db, &m, &[], &ctx);
        db.close().expect("close");
    }

    // A moved table is an ordinary input later: rewritten, its file goes.
    let db = open(fs.clone(), dir(), &resting(), "rewrite");
    for (i, k) in old.keys().enumerate() {
        let v = val(i, 5);
        db.put(k, &v).expect("put");
        m.insert(k.clone(), v);
    }
    db.compact_all().expect("compact_all");
    check_tables(&fs, dir(), "rewrite");
    let left = table_file_numbers(&raw);
    assert!(left.is_disjoint(&want), "rewrite: {left:?} of {want:?}");
    assert_db_eq(&db, &m, &[], "rewrite");
}

// ───────────────────────────── crashes ─────────────────────────────

/// A crash at every file operation of the moves, a second one in what is left
/// of them, then the rest. After each: every key reads right, and L1's tables
/// are all there, each in one level, with its file. Catches a move in two
/// edits, one to remove the table and one to add it, and a file deleted by the
/// step or by the recovery.
#[test]
fn a_crash_at_any_operation_of_a_move_loses_no_table() {
    let seeds = seeds("GLUON_TABLE_MOVE_SEEDS", "GLUON_TABLE_MOVE_SEED", 6);
    let (raw, fs) = sim();
    let (db, _, l1) = before_the_moves(&fs, dir());
    let start = raw.mutating_ops();
    run_the_moves(&db, &fs, dir(), &l1, "no crash");
    let ops = raw.mutating_ops() - start;
    drop(db);

    // Opens an image and checks it; returns the store, still to move the rest.
    let recover = |img: &SimFs, m: &Model, ctx: &str| {
        let fs: Arc<dyn Fs> = Arc::new(img.clone());
        let db = open(fs.clone(), dir(), &stepping(), ctx);
        let levels = check_tables(&fs, dir(), ctx);
        assert_eq!(
            sorted(levels.iter().skip(1).flatten().copied()),
            sorted(l1.iter().copied()),
            "{ctx}: L1's tables: {levels:?}"
        );
        assert_db_eq(&db, m, &[], ctx);
        (db, fs)
    };
    let step_until_cut = |db: &Db| while let Ok(true) = db.run_background_once() {};

    for cut in 0..=ops {
        let (raw, fs) = sim();
        let (db, m, _) = before_the_moves(&fs, dir());
        raw.cut_power_after(cut);
        step_until_cut(&db);
        drop(db);
        for kind in [CrashKind::PowerLoss, CrashKind::Process] {
            for &seed in &seeds {
                let ctx = format!("seed {seed}, {kind:?} at operation {cut} of {ops}");
                let mut rng = SimRng::new(seed << 16 | cut);
                let img = raw.crash(kind, &mut rng);
                let (db, _) = recover(&img, &m, &ctx);
                img.cut_power_after(rng.below(ops + 1));
                step_until_cut(&db);
                drop(db);

                let ctx = format!("{ctx}, crashed again");
                let img = img.crash(kind, &mut rng);
                let (db, fs) = recover(&img, &m, &ctx);
                drain(&db, 100, &ctx);
                check_tables(&fs, dir(), &ctx);
                assert_db_eq(&db, &m, &[], &ctx);
            }
        }
    }
}

// ───────────────────────────── several tables, one edit ─────────────────────────────

/// One step takes every table that L1 holds over its target, in one edit: a
/// power loss anywhere in it leaves them all in L1 or all in L2. Catches one
/// edit per table, and a step that empties the level.
#[test]
fn a_step_moves_all_that_is_over_the_target_in_one_edit() {
    let seeds = seeds("GLUON_TABLE_MOVE_SEEDS", "GLUON_TABLE_MOVE_SEED", 6);
    let (raw, fs) = sim();
    let (db, m, l1) = before_the_moves(&fs, dir());
    let start = raw.mutating_ops();
    assert!(db.run_background_once().expect("step"));
    let ops = raw.mutating_ops() - start;
    let after = check_tables(&fs, dir(), "one step");
    let s = db.shape();
    assert!(after[2].len() > 1, "one step moved {:?}", after[2]);
    assert!(s.bytes[1] <= BASE, "L1 is still over its target: {s:?}");
    assert!(!after[1].is_empty(), "the step emptied L1: {s:?}");
    assert!(!db.run_background_once().expect("idle"), "a second step");
    assert_db_eq(&db, &m, &[], "one step");
    drop(db);

    let (mut stayed, mut moved) = (0, 0);
    for cut in 0..=ops {
        let (raw, fs) = sim();
        let (db, m, _) = before_the_moves(&fs, dir());
        raw.cut_power_after(cut);
        let _ = db.run_background_once();
        drop(db);
        for &seed in &seeds {
            let ctx = format!("seed {seed}, power loss at operation {cut} of {ops}");
            let img = raw.crash(CrashKind::PowerLoss, &mut SimRng::new(seed << 16 | cut));
            let fs: Arc<dyn Fs> = Arc::new(img);
            let levels = manifest(&fs, dir()).levels;
            let numbers = |l: usize| -> Vec<u64> {
                let l = levels.get(l).into_iter().flatten();
                l.map(|t| t.number).collect()
            };
            if numbers(1) == l1 {
                assert_eq!(numbers(2), Vec::<u64>::new(), "{ctx}");
                stayed += 1;
            } else {
                assert_eq!(
                    (numbers(1), numbers(2)),
                    (after[1].clone(), after[2].clone()),
                    "{ctx}"
                );
                moved += 1;
            }
            let db = open(fs.clone(), dir(), &stepping(), &ctx);
            assert_db_eq(&db, &m, &[], &ctx);
            drain(&db, 100, &ctx);
            assert_eq!(check_tables(&fs, dir(), &ctx), after, "{ctx}: finished");
            assert_db_eq(&db, &m, &[], &ctx);
        }
    }
    assert!(stayed > 0 && moved > 0, "{stayed} stayed, {moved} moved");
}

// ───────────────────────────── moved into the bottom level ─────────────────────────────

/// Tables that a compaction wrote into L1 while L2 held one, over none of its
/// keys: a triggered step moves them into the bottom level as they are, with
/// their sequences. `compact_all` then gives the level its own form, though no
/// other level holds a table, and a second call writes nothing.
#[test]
fn a_triggered_move_into_the_bottom_is_settled_by_compact_all() {
    for lean in [true, false] {
        let ctx = format!("lean pages {lean}");
        let mut o = plain(Background::Inline);
        // L1 keeps nothing, L2 everything.
        o.level_base_bytes = 2 << 10;
        o.lean_pages = lean;
        let (raw, fs) = sim();
        let db = open(fs.clone(), dir(), &o, &ctx);
        let mut h = History::default();
        put(&db, &mut h, 'z', 0..100, 0);
        db.compact_all().expect("compact_all");
        assert_eq!(non_empty(&db.shape()), vec![2], "{ctx}: fixture");
        let old = numbers_by_level(&fs)[2].clone();
        put(&db, &mut h, 'a', 0..100, 0);
        db.flush().expect("flush");
        let before = db.stats().background;
        db.compact().expect("compact");
        let after = db.stats().background;
        assert_eq!(non_empty(&db.shape()), vec![2], "{ctx}");
        assert_eq!(
            after.compactions[2].bytes_written, before.compactions[2].bytes_written,
            "{ctx}: the step into L2 wrote tables"
        );
        let moved = numbers_by_level(&fs)[2].clone();
        assert!(old.iter().all(|n| moved.contains(n)), "{ctx}: {moved:?}");
        let kept = |fs: &Arc<dyn Fs>| {
            level_entries(fs, 2)
                .0
                .iter()
                .filter(|v| v.seq > 100)
                .count()
        };
        assert_eq!(kept(&fs), 100, "{ctx}: entries with their sequence");
        check_tables(&fs, dir(), &ctx);
        check_reads(&db, &h, &ctx);

        // A reopen still tells them apart.
        db.close().expect("close");
        let db = open(fs.clone(), dir(), &o, &ctx);
        db.compact_all().expect("compact_all");
        assert_eq!(non_empty(&db.shape()), vec![2], "{ctx}: settled");
        let settled = numbers_by_level(&fs)[2].clone();
        for n in moved {
            assert_eq!(settled.contains(&n), old.contains(&n), "{ctx}: table {n}");
        }
        if lean {
            assert_eq!(kept(&fs), 0, "{ctx}: entries with a sequence");
        }
        check_tables(&fs, dir(), &ctx);
        check_reads(&db, &h, &ctx);

        let ops = raw.mutating_ops();
        db.compact_all().expect("second compact_all");
        assert_eq!(raw.mutating_ops(), ops, "{ctx}: the second call wrote");
        assert_eq!(numbers_by_level(&fs)[2], settled, "{ctx}: second call");
    }
}

/// A snapshot older than what a move brought keeps the tables from the bottom
/// form: `compact_all` leaves them alone, call after call, and settles them
/// once the snapshot is gone. Catches a call that rewrites them every time.
#[test]
fn compact_all_leaves_what_a_snapshot_keeps_from_settling() {
    let mut o = plain(Background::Inline);
    o.level_base_bytes = 2 << 10;
    o.lean_pages = true;
    let (raw, fs) = sim();
    let db = open(fs.clone(), dir(), &o, "snapshot");
    let mut h = History::default();
    put(&db, &mut h, 'z', 0..100, 0);
    db.compact_all().expect("compact_all");
    put(&db, &mut h, 'a', 0..50, 0);
    let snap = db.snapshot();
    put(&db, &mut h, 'a', 50..100, 0);
    db.flush().expect("flush");
    db.compact().expect("compact");
    assert_eq!(non_empty(&db.shape()), vec![2], "fixture");
    db.compact_all().expect("compact_all");
    let ops = raw.mutating_ops();
    db.compact_all().expect("compact_all");
    assert_eq!(raw.mutating_ops(), ops, "a second call wrote");
    let kept = |fs: &Arc<dyn Fs>| level_entries(fs, 2).0.iter().filter(|v| v.seq != 0).count();
    assert!(kept(&fs) >= 50);
    drop(snap);
    db.compact_all().expect("compact_all");
    assert_eq!(kept(&fs), 0, "settled");
    check_reads(&db, &h, "snapshot gone");
}

// ───────────────────────────── checkpoint, verify, fsck ─────────────────────────────

/// The directory of the test on the real file system, removed when dropped.
struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A store with moved tables, and a checkpoint of it, verify clean, pass
/// `gluon-fsck` and hold the data. Catches a copy taken from the levels before
/// the move, and tables left out of the manifest or listed twice.
#[test]
fn a_checkpoint_and_fsck_after_a_move_are_clean() {
    let tmp = std::env::temp_dir().join(format!("gluon-table-move-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create the test's directory");
    let tmp = TempDir(tmp);
    let (store, copy) = (tmp.0.join("store"), tmp.0.join("copy"));
    let fs: Arc<dyn Fs> = Arc::new(StdFs);

    let (db, m, l1) = before_the_moves(&fs, &store);
    let levels = run_the_moves(&db, &fs, &store, &l1, "store");
    let verify = |db: &Db, ctx: &str| {
        let r = db.verify().unwrap_or_else(|e| panic!("{ctx}: verify: {e}"));
        assert!(
            r.is_clean() && r.bad.is_empty() && r.lost.is_empty() && r.orphans.is_empty(),
            "{ctx}: {r:?}"
        );
        assert_eq!(r.tables, l1.len() as u64, "{ctx}: tables verified");
    };
    verify(&db, "store");
    // Flushes the memtable first, so both stores get a table in L0.
    db.checkpoint(&copy).expect("checkpoint");
    db.close().expect("close");
    for (d, ctx) in [(&store, "store"), (&copy, "copy")] {
        let now = check_tables(&fs, d, ctx);
        assert_eq!(now[1..], levels[1..], "{ctx}: the moved tables' levels");
    }

    for (d, ctx) in [(&store, "store"), (&copy, "copy")] {
        let o = Command::new(env!("CARGO_BIN_EXE_gluon-fsck"))
            .arg(d)
            .output()
            .expect("run gluon-fsck");
        assert!(
            o.status.success(),
            "{ctx}: gluon-fsck: {:?}\n{}{}",
            o.status.code(),
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        );
        let db = open(fs.clone(), d, &resting(), ctx);
        assert_db_eq(&db, &m, &[], ctx);
        db.close().expect("close");
    }
}
