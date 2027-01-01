//! `Db::compact_all` over several levels merges them all into the deepest one
//! at once: every entry is written once, whatever number of levels its data
//! lies above the output, and one manifest edit commits the merge.
//!
//! It goes a level at a time, as it did for every store, only where one merge
//! cannot do: too many inputs at once, more range deletes than one compaction
//! holds, or an isolated table among the inputs.
//!
//! `GLUON_COMPACT_ONCE_SEEDS` (default 2) crash images per cut and crash kind;
//! `GLUON_COMPACT_ONCE_SEED` replays one.

mod audit_util;
mod bg_util;
mod compact_all_util;
mod flush_drop_util;
mod verify_util;

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use bg_util::{Ev, HookFs, Model, assert_db_eq, is_table, seeds};
use compact_all_util::{
    Phases, all_numbers, check_one_level, dir, non_empty, numbers_by_level, show_log,
    table_file_numbers,
};
use flush_drop_util::{History, table_path};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::{Db, Error, Options};

const NO_TRIGGER: usize = 1000;
const KEYS: usize = 300;

/// No level reaches its target: only the call compacts.
fn opts(mode: Background) -> Options {
    let mut o = Options::plain();
    o.memtable_bytes = 1 << 20;
    o.table_bytes = 16 << 10;
    o.l0_compaction_trigger = NO_TRIGGER;
    o.l0_stop_trigger = NO_TRIGGER;
    // A merge of that many tables has a large reserve.
    o.memory_budget = 512 << 20;
    o.level_base_bytes = 1 << 30;
    o.level_multiplier = 1000;
    o.block_cache_bytes = 0;
    o.reserve_bytes = Some(0);
    o.background = mode;
    o
}

/// Options under which `compact` takes L0 to `level`, 1 to 3, and stops there:
/// the targets above it are smaller than any table.
fn sinks_to(level: usize) -> Options {
    let mut o = opts(Background::Inline);
    (o.level_base_bytes, o.level_multiplier) = match level {
        1 => (1 << 30, 1000),
        2 => (1, 1 << 40),
        3 => (1, 4000),
        _ => panic!("no options for L{level}"),
    };
    o
}

fn key(i: usize) -> Vec<u8> {
    format!("k{i:04}").into_bytes()
}

fn open(fs: Arc<dyn Fs>, o: &Options, ctx: &str) -> Db {
    Db::open(fs, dir(), o.clone()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"))
}

struct Store {
    sim: SimFs,
    h: History,
}

impl Store {
    fn raw(&self) -> Arc<dyn Fs> {
        Arc::new(self.sim.clone())
    }

    /// Writes one round over the keys: a new value for each `every`-th, a
    /// delete for each 11th, but in round 0.
    fn write(&mut self, db: &Db, round: usize, every: usize) {
        for i in 0..KEYS {
            let k = key(i);
            if round > 0 && i % 11 == round {
                let s = db.delete(&k).expect("delete");
                self.h.record(&k, s, None);
            } else if i % every == 0 {
                let mut rng = SimRng::new((round << 32 | i) as u64);
                let mut v = format!("r{round}-{i}-").into_bytes();
                v.resize_with(120, || rng.next_u64() as u8);
                let s = db.put(&k, &v).expect("put");
                self.h.record(&k, s, Some(&v));
            }
        }
    }

    /// A closed store with data in each of `levels` (ascending) and nowhere
    /// else, each level newer than those below, and `l0` tables in L0 if it
    /// is one of them. The keys of all of them interleave.
    fn build(levels: &[usize], l0: usize) -> Store {
        let mut st = Store {
            sim: SimFs::new(),
            h: History::default(),
        };
        let ctx = format!("build {levels:?}");
        for (round, &level) in levels.iter().rev().enumerate() {
            let db = open(st.raw(), &sinks_to(level.max(1)), &ctx);
            let every = if round == 0 { 1 } else { 2 };
            for n in 0..if level == 0 { l0 } else { 1 } {
                st.write(&db, round + n, every);
                db.flush().expect("flush");
            }
            if level > 0 {
                db.compact().expect("compact");
            }
            db.close().expect("close");
        }
        let got = numbers_by_level(&st.raw());
        let got: Vec<usize> = (0..got.len()).filter(|&l| !got[l].is_empty()).collect();
        assert_eq!(got, levels, "{ctx}: test bug: levels with tables");
        st
    }
}

/// What a call did to the files: its phases and the bytes appended to tables.
#[derive(Debug, Default)]
struct Log {
    phases: Phases,
    table_bytes: u64,
}

/// Runs `compact_all` on `db`, over `fs`, and logs what it does.
fn compact_all(db: &Db, fs: &HookFs) -> (Result<(), Error>, Log) {
    let log = Arc::new(Mutex::new(Log::default()));
    let l = Arc::clone(&log);
    fs.set_hook(move |ev| {
        let mut l = l.lock().expect("log");
        l.phases.on(ev, None);
        if let Ev::Append { path, len } = ev
            && is_table(path)
        {
            l.table_bytes += *len as u64;
        }
        Ok(())
    });
    let r = db.compact_all();
    fs.clear_hook();
    let log = std::mem::take(&mut *log.lock().expect("log"));
    (r, log)
}

/// Data in two to four levels: one edit, every table written is one that
/// stays, and no byte more. A second call writes nothing.
#[test]
fn each_entry_is_written_once() {
    for levels in [&[0, 1, 2][..], &[0, 1, 2, 3], &[0, 2], &[1, 3]] {
        for mode in [Background::Inline, Background::Manual, Background::Threads] {
            let ctx = format!("{mode:?}, {levels:?}");
            let st = Store::build(levels, 2);
            let before = all_numbers(&st.raw());
            let d = *levels.last().expect("a level");
            let hook = HookFs::over(&st.sim);
            let db = open(hook.clone(), &opts(mode), &ctx);

            let (r, log) = compact_all(&db, &hook);
            r.unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
            assert_eq!(
                log.phases.edits,
                1,
                "{ctx}: manifest edits: {}",
                show_log(&log.phases.log)
            );
            log.phases.check_rule_3(0, &ctx);
            let shape = db.shape();
            let raw = st.raw();
            check_one_level(&shape, &raw, &st.sim, d, &st.h, st.h.last, &ctx);
            let created: BTreeSet<u64> = log.phases.created_in(0).into_iter().collect();
            assert_eq!(created, all_numbers(&raw), "{ctx}: tables written");
            assert!(created.is_disjoint(&before), "{ctx}: {created:?}");
            assert_eq!(
                log.table_bytes,
                shape.bytes.iter().sum::<u64>(),
                "{ctx}: bytes written to tables, and what the store holds"
            );

            let (r, log) = compact_all(&db, &hook);
            r.unwrap_or_else(|e| panic!("{ctx}: second compact_all: {e}"));
            let log = &log.phases.log;
            assert!(log.is_empty(), "{ctx}: second call: {}", show_log(log));
            db.close().expect("close");
        }
    }
}

/// The merge reads one source per L0 table and one per deeper level, and the
/// compaction's reserve holds buffers for `l0_stop_trigger + max_imms + 1`. One
/// source more, and the call goes level by level.
#[test]
fn more_sources_than_the_reserve_holds_go_level_by_level() {
    for (l0, edits) in [(4, 1), (5, 2)] {
        let ctx = format!("{l0} L0 tables, L1, L2");
        let st = Store::build(&[0, 1, 2], l0);
        let hook = HookFs::over(&st.sim);
        let mut o = opts(Background::Manual);
        (o.l0_compaction_trigger, o.l0_stop_trigger, o.max_imms) = (4, 4, 1);
        let db = open(hook.clone(), &o, &ctx);
        assert_eq!(db.shape().tables[0], l0, "{ctx}: test bug");
        let (r, log) = compact_all(&db, &hook);
        r.unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        assert_eq!(log.phases.edits, edits, "{ctx}: manifest edits");
        let raw = st.raw();
        check_one_level(&db.shape(), &raw, &st.sim, 2, &st.h, st.h.last, &ctx);
    }
}

/// A power loss or a process crash at every file operation of the call: the
/// store is as before it or merged, never between, no key changes, and a
/// second call finishes the work.
#[test]
fn a_crash_at_any_operation_leaves_all_levels_or_one() {
    let seeds = seeds("GLUON_COMPACT_ONCE_SEEDS", "GLUON_COMPACT_ONCE_SEED", 2);
    let mut o = opts(Background::Inline);
    o.sync_writes = true;
    // The same store each time: its nonces come from the simulator's seed.
    let build = || Store::build(&[0, 1, 2], 2);
    let ops = {
        let st = build();
        let db = open(st.raw(), &o, "no crash");
        let start = st.sim.mutating_ops();
        db.compact_all().expect("no crash");
        st.sim.mutating_ops() - start
    };
    let mut merged = 0;
    for cut in 0..=ops {
        let st = build();
        let m = st.h.latest();
        let before = numbers_by_level(&st.raw());
        let db = open(st.raw(), &o, "before the cut");
        st.sim.cut_power_after(cut);
        let _ = db.compact_all();
        drop(db);
        for kind in [CrashKind::PowerLoss, CrashKind::Process] {
            for &seed in &seeds {
                let ctx = format!("seed {seed}, {kind:?} at operation {cut} of {ops}");
                let img = st.sim.crash(kind, &mut SimRng::new(seed << 16 | cut));
                let fs: Arc<dyn Fs> = Arc::new(img.clone());
                let hook = HookFs::over(&img);
                let db = open(hook.clone(), &o, &ctx);
                let levels = numbers_by_level(&fs);
                let one = non_empty(&db.shape()) == [2];
                assert!(one || levels == before, "{ctx}: {levels:?}, {before:?}");
                merged += usize::from(one);
                assert_eq!(table_file_numbers(&img), all_numbers(&fs), "{ctx}: files");
                assert_db_eq(&db, &m, &[], &ctx);
                let (r, log) = compact_all(&db, &hook);
                r.unwrap_or_else(|e| panic!("{ctx}: compact_all after it: {e}"));
                assert_eq!(log.phases.edits, u64::from(!one), "{ctx}: edits after it");
                check_one_level(&db.shape(), &fs, &img, 2, &st.h, st.h.last, &ctx);
            }
        }
    }
    assert!(merged > 0, "no cut fell after the edit");
}

/// The same for a call that goes level by level over four levels, L0 its own
/// flush: the store is as one of the steps left it, no key changes, none that
/// was deleted comes back, no table is lost and none is left behind.
#[test]
fn a_crash_at_any_operation_of_the_steps_leaves_what_a_step_left() {
    let seeds = seeds("GLUON_COMPACT_ONCE_SEEDS", "GLUON_COMPACT_ONCE_SEED", 2);
    let mut o = opts(Background::Inline);
    o.sync_writes = true;
    // Room for three sources: the flush, L1, L2 and L3 are four.
    (o.l0_compaction_trigger, o.l0_stop_trigger, o.max_imms) = (1, 1, 1);
    // The same store each time, as above.
    let start = || {
        let mut st = Store::build(&[1, 2, 3], 0);
        let hook = HookFs::over(&st.sim);
        let db = open(hook.clone(), &o, "before the call");
        st.write(&db, 3, 2);
        (st, hook, db)
    };

    // No cut: the tables of each level before the call and after each edit.
    let (ops, states) = {
        let (st, hook, db) = start();
        let raw = st.raw();
        let phases = Arc::new(Mutex::new(Phases::default()));
        let states = Arc::new(Mutex::new(vec![numbers_by_level(&raw)]));
        let note = |states: &mut Vec<Vec<Vec<u64>>>, now: Vec<Vec<u64>>| {
            if states.last() != Some(&now) {
                states.push(now);
            }
        };
        let (p, s, r) = (Arc::clone(&phases), Arc::clone(&states), Arc::clone(&raw));
        hook.set_hook(move |ev| {
            p.lock().expect("phases").on(ev, None);
            note(&mut s.lock().expect("states"), numbers_by_level(&r));
            Ok(())
        });
        let before = st.sim.mutating_ops();
        db.compact_all().expect("no cut");
        let ops = st.sim.mutating_ops() - before;
        hook.clear_hook();
        let mut states = states.lock().expect("states").clone();
        note(&mut states, numbers_by_level(&raw));
        let phases = phases.lock().expect("phases");
        assert_eq!(phases.edits, 4, "a flush and three steps");
        for e in 0..phases.edits {
            phases.check_rule_3(e, "no cut");
        }
        check_one_level(&db.shape(), &raw, &st.sim, 3, &st.h, st.h.last, "no cut");
        (ops, states)
    };
    let holds = |s: &Vec<Vec<u64>>| -> Vec<usize> {
        let levels = s.iter().enumerate();
        levels
            .filter(|(_, t)| !t.is_empty())
            .map(|(l, _)| l)
            .collect()
    };
    assert_eq!(
        states.iter().map(holds).collect::<Vec<_>>(),
        [
            vec![1, 2, 3],
            vec![0, 1, 2, 3],
            vec![1, 2, 3],
            vec![2, 3],
            vec![3]
        ],
        "the levels that hold tables, before the call and after each edit"
    );

    let mut seen = vec![0; states.len()];
    for cut in 0..=ops {
        let (st, _hook, db) = start();
        let m = st.h.latest();
        let deleted: Vec<Vec<u8>> = (0..KEYS).map(key).filter(|k| !m.contains_key(k)).collect();
        assert!(!deleted.is_empty(), "test bug: no deleted key");
        st.sim.cut_power_after(cut);
        let r = db.compact_all();
        assert_eq!(
            r.is_err(),
            cut < ops,
            "cut at operation {cut} of {ops}: {r:?}"
        );
        drop(db);
        for kind in [CrashKind::PowerLoss, CrashKind::Process] {
            for &seed in &seeds {
                let ctx = format!("seed {seed}, {kind:?} at operation {cut} of {ops}");
                let img = st.sim.crash(kind, &mut SimRng::new(seed << 16 | cut));
                let fs: Arc<dyn Fs> = Arc::new(img.clone());
                let levels = numbers_by_level(&fs);
                let at = states.iter().position(|s| *s == levels);
                let at = at.unwrap_or_else(|| panic!("{ctx}: {levels:?}, not of {states:?}"));
                seen[at] += 1;
                for n in all_numbers(&fs) {
                    let kept = img.synced_len(&table_path(dir(), n)).is_some();
                    assert!(kept, "{ctx}: table {n} is listed and its file is lost");
                }

                let db = open(Arc::clone(&fs), &o, &ctx);
                assert_eq!(table_file_numbers(&img), all_numbers(&fs), "{ctx}: files");
                assert_db_eq(&db, &m, &deleted, &ctx);
                db.compact_all()
                    .unwrap_or_else(|e| panic!("{ctx}: compact_all after it: {e}"));
                check_one_level(&db.shape(), &fs, &img, 3, &st.h, st.h.last, &ctx);
                assert_db_eq(&db, &m, &deleted, &ctx);
            }
        }
    }
    assert!(!seen.contains(&0), "a state no cut left: {seen:?}");
    eprintln!("{ops} operations, images per state: {seen:?}");
}

/// L0's range delete covers whole tables of L1 and of L2: the merge reads none
/// of them, and the keys are gone.
#[test]
fn tables_a_range_delete_covers_are_not_read_on_any_level() {
    let st = Store::build(&[1, 2], 0);
    let mut m = st.h.latest();
    let hook = HookFs::over(&st.sim);
    let db = open(hook.clone(), &opts(Background::Inline), "open");
    let (lo, hi) = (key(1), key(KEYS - 1));
    db.delete_range(&lo, Some(&hi)).expect("delete_range");
    m.retain(|k, _| *k < lo || *k >= hi);
    db.flush().expect("flush");

    let skipped = Arc::new(Mutex::new(numbers_by_level(&st.raw())));
    let inputs = skipped.lock().expect("inputs").clone();
    let left = Arc::clone(&skipped);
    hook.set_hook(move |ev| {
        if let Ev::Read { path, .. } = ev
            && is_table(path)
        {
            let n = compact_all_util::table_number(path);
            for level in left.lock().expect("left").iter_mut() {
                level.retain(|t| *t != n);
            }
        }
        Ok(())
    });
    db.compact_all().expect("compact_all");
    hook.clear_hook();
    let left = skipped.lock().expect("left").clone();
    for level in [1, 2] {
        let left = &left[level];
        assert!(!left.is_empty(), "L{level} all read, of {inputs:?}");
    }
    assert_eq!(non_empty(&db.shape()), [2]);
    assert_db_eq(&db, &m, &[key(1), key(150)], "after");
}

/// More range deletes than one merge holds: the call goes level by level, as
/// far as the parts of a level fit, and answers stay right.
#[test]
fn range_deletes_that_do_not_fit_go_level_by_level() {
    let long = |i: usize, c: u8| {
        let mut k = format!("r{i:08}").into_bytes();
        k.resize(1_000, c);
        k
    };
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let mut o = sinks_to(2);
    (o.memtable_bytes, o.memtable_range_del_bytes) = (2 << 20, 128 << 10);
    (o.table_range_del_bytes, o.metadata_limit) = (64 << 10, Some(1));
    let mut m = Model::new();
    let db = open(hook.clone(), &o, "L2");
    for i in 0..2_000 {
        db.put(&long(i, b'a'), b"old").expect("put");
        db.put(&long(i, b'c'), b"kept").expect("put");
        m.insert(long(i, b'c'), b"kept".to_vec());
    }
    db.flush().expect("flush");
    db.compact().expect("compact");
    db.close().expect("close");
    o.level_base_bytes = 1 << 40;
    o.l0_compaction_trigger = 2;
    let db = open(hook.clone(), &o, "L1 and L0");
    let snap = db.snapshot();
    for i in 0..2_000 {
        db.delete_range(&long(i, b'a'), Some(&long(i, b'b')))
            .expect("delete_range");
    }
    db.flush().expect("flush");
    db.compact().expect("compact");
    db.delete_range(&long(0, b'a'), Some(&long(0, b'b')))
        .expect("delete_range");
    db.flush().expect("flush");
    let shape = db.shape();
    assert_eq!(non_empty(&shape), [0, 1, 2], "test bug: {shape:?}");

    let (r, log) = compact_all(&db, &hook);
    r.expect("compact_all");
    assert!(log.phases.edits > 2, "{} edits", log.phases.edits);
    assert_eq!(non_empty(&db.shape()).len(), 1, "{:?}", db.shape());
    let gone: Vec<Vec<u8>> = (0..2_000).step_by(97).map(|i| long(i, b'a')).collect();
    assert_db_eq(&db, &m, &gone, "after");
    drop(snap);
    db.compact_all().expect("without the snapshot");
    assert_db_eq(&db, &m, &gone, "without the snapshot");
}

/// A corrupt table in a level between the first and the last, then in the last:
/// the merge isolates it under its own level, and changes nothing else. The
/// next call goes level by level, down to that table.
#[test]
fn a_corrupt_input_of_any_level_is_isolated_and_nothing_is_lost() {
    for level in [1, 2] {
        let ctx = format!("corrupt table in L{level}");
        let st = Store::build(&[0, 1, 2], 2);
        let before = numbers_by_level(&st.raw());
        let bad = before[level][0];
        verify_util::rot_in(&st.sim, &table_path(dir(), bad), 100..4000);
        let hook = HookFs::over(&st.sim);
        let db = open(hook.clone(), &opts(Background::Inline), &ctx);

        let (r, _) = compact_all(&db, &hook);
        assert!(matches!(r, Err(Error::Corruption(_))), "{ctx}: {r:?}");
        let listed: Vec<_> = db
            .bad_tables()
            .iter()
            .map(|b| (b.number, b.level))
            .collect();
        assert_eq!(listed, [(bad, level)], "{ctx}: isolated");
        assert_eq!(numbers_by_level(&st.raw()), before, "{ctx}: tables");
        assert_eq!(
            table_file_numbers(&st.sim),
            all_numbers(&st.raw()),
            "{ctx}: files"
        );

        let (r, log) = compact_all(&db, &hook);
        assert!(matches!(r, Err(Error::Corruption(_))), "{ctx}: again {r:?}");
        // L0 and L1 still merge above a corrupt table of L2.
        assert_eq!(log.phases.edits, level as u64 - 1, "{ctx}: steps");
        let after = numbers_by_level(&st.raw());
        assert!(after[level].contains(&bad), "{ctx}: {after:?}");
        assert_eq!(after[2], before[2], "{ctx}: L2");
        db.put(b"still", b"writable").expect("put");
    }
}
