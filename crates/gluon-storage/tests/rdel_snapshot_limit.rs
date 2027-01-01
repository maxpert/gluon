//! A compaction refused for its range deletes moves tables of the next level
//! down first, so a store full of range deletes goes on taking writes and gets
//! itself out.
//!
//! - `past_the_limit_at_the_defaults`: at the default options, more range
//!   deletes under a snapshot than one compaction can hold (without the moves,
//!   the 323,202nd delete is refused, and so is `compact_all` once the
//!   snapshot is gone).
//! - `key_order_at_the_defaults`: L0 never meets L1, so no L0 compaction is
//!   refused, and L1 grows past what one compaction can drop.
//! - `small_store_*`: a store whose compactions hold a few hundred deletes,
//!   in each mode: background steps, `compact_all` with the snapshot held
//!   and after it, no retry while nothing changes.
//! - `compact_all_beside_the_workers_refusal`: the call and the worker try
//!   the same compaction.
//! - `own_l0_tables_are_not_a_transient_shortage`: the text of L0's refusal,
//!   and `compact`, which merges the same tables in parts.
//! - `a_refused_merge_is_not_retried_after_every_move`: refusals per level.
//! - `the_depth_does_not_rise_*`: `compact_all`, called again and again under
//!   a snapshot, leaves the data where it is.
//! - `a_pair_that_cannot_be_merged_does_not_sink_the_store`: two tables that
//!   no compaction can merge end `compact_all`; the store stays where it is.
//! - `what_a_dropped_snapshot_kept_goes_everywhere`: after a last step in
//!   parts, the tables that no part met are rewritten too.
//!
//! Run: `cargo test -p gluon-storage --release --test rdel_snapshot_limit`.

mod rdel_e2e_util;
mod rdel_gc_util;
mod rdel_util;

use std::time::{Duration, Instant};

use gluon_storage::budget::reserve_terms;
use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Error, Options, Snapshot};

use rdel_e2e_util::{Model, disk, open_ok, put, range, small};
use rdel_gc_util::{self as gc, dkey, shuffled, watch};

const SEED: u64 = 1_001;
/// Every `SPOT`th delete has a key under it and one beside it.
const SPOT: u64 = 100;

fn fragments(db: &Db) -> u64 {
    let s = db.range_del_stats();
    s.tables.iter().map(|t| u64::from(t.rd_fragments)).sum()
}

/// `dkey(i, c)` padded to `len` bytes.
fn key(i: u64, c: u8, len: usize) -> Vec<u8> {
    let mut k = dkey(i, c);
    k.resize(k.len().max(len), c);
    k
}

fn puts(db: &Db, n: u64, len: usize) {
    for i in (0..n).step_by(SPOT as usize) {
        db.put(&key(i, b'a', len), b"dead").unwrap();
        db.put(&key(i, b'c', len), b"live").unwrap();
    }
}

fn delete(db: &Db, i: u64, len: usize) -> gluon_storage::Result<()> {
    db.delete_range(&key(i, b'a', len), Some(&key(i, b'b', len)))
        .map(|_| ())
}

/// Every delete done, and seen by the latest reads only: a key under one is
/// gone now and there at `snap`, taken before them all.
fn reads(db: &Db, n: u64, len: usize, snap: Option<&Snapshot>, ctx: &str) {
    for i in (0..n).step_by(SPOT as usize) {
        let (a, c) = (key(i, b'a', len), key(i, b'c', len));
        assert_eq!(db.get(&a).unwrap(), None, "{ctx}: delete {i}");
        assert_eq!(
            db.get(&c).unwrap().as_deref(),
            Some(&b"live"[..]),
            "{ctx}: beside delete {i}"
        );
        if let Some(s) = snap {
            for (k, v) in [(&a, &b"dead"[..]), (&c, &b"live"[..])] {
                assert_eq!(
                    db.get_at(s, k).unwrap().as_deref(),
                    Some(v),
                    "{ctx}: at the snapshot, {i}"
                );
            }
        }
    }
}

/// The store holds no fragment and takes writes and a full compaction.
fn clean(db: &Db, n: u64, len: usize, ctx: &str) {
    gc::no_fragments(db, ctx);
    reads(db, n, len, None, ctx);
    db.put(b"after", b"v").unwrap();
    db.delete_range(b"after", Some(b"aftes")).unwrap();
    db.compact_all().unwrap();
    assert_eq!(db.get(b"after").unwrap(), None, "{ctx}");
    gc::no_fragments(db, ctx);
}

fn defaults_case(name: &'static str, n: u64, order: Vec<u64>) {
    watch(name, Duration::from_secs(240), move |step| {
        let ctx = name;
        let fs = SimFs::new();
        let db = open_ok(&fs, &Options::default(), ctx);
        puts(&db, n, 0);
        let snap = db.snapshot();
        step.at("range deletes");
        let t = Instant::now();
        for (j, &i) in order.iter().enumerate() {
            delete(&db, i, 0).unwrap_or_else(|e| {
                panic!(
                    "{ctx}: delete {j} of {n} refused: {e}; {:?}; {:?}",
                    db.shape(),
                    db.memory_usage()
                )
            });
        }
        eprintln!(
            "{ctx}: {n} deletes in {:?}; {:?}; {} fragments; {} carries refused",
            t.elapsed(),
            db.shape(),
            fragments(&db),
            db.memory_usage().carry_refusals
        );
        reads(&db, n, 0, Some(&snap), ctx);
        step.at("the snapshot drops, compact_all");
        drop(snap);
        let t = Instant::now();
        db.compact_all().unwrap();
        eprintln!(
            "{ctx}: compact_all in {:?}; {:?}; {} carries refused",
            t.elapsed(),
            db.shape(),
            db.memory_usage().carry_refusals
        );
        clean(&db, n, 0, ctx);
        assert!(db.background_error().is_none(), "{ctx}");
    });
}

#[test]
fn past_the_limit_at_the_defaults() {
    const N: u64 = 500_000;
    defaults_case("random order, defaults", N, shuffled(N, SEED));
}

#[test]
fn key_order_at_the_defaults() {
    const N: u64 = 400_000;
    defaults_case("key order, defaults", N, (0..N).collect());
}

/// Nothing to borrow, so a compaction holds what the background share has
/// free: some hundred deletes of 1,000-byte bounds.
fn small_opts(mode: Background) -> Options {
    let mut o = small(mode);
    o.memtable_bytes = 2 << 20;
    o.memtable_range_del_bytes = 128 << 10;
    o.table_range_del_bytes = 64 << 10;
    o.wal_segment_bytes = 8 << 20;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 3;
    // The triggers never move L1 down.
    o.level_base_bytes = 1 << 40;
    o.metadata_limit = Some(1);
    o
}

fn small_case(mode: Background) {
    let name = format!("a small store ({mode:?})");
    watch(&name.clone(), Duration::from_secs(120), move |step| {
        const N: u64 = 4_000;
        const LEN: usize = 1_000;
        let ctx = name.as_str();
        let fs = SimFs::new();
        let db = open_ok(&fs, &small_opts(mode), ctx);
        // Only this thread runs a `Manual` store's steps.
        let background = || {
            let mut steps = 0;
            while mode == Background::Manual
                && db
                    .run_background_once()
                    .unwrap_or_else(|e| panic!("{ctx}: a step: {e}; {:?}", db.shape()))
            {
                steps += 1;
                assert!(steps < 10_000, "{ctx}: the steps do not end");
            }
        };
        puts(&db, N, LEN);
        let snap = db.snapshot();
        step.at("range deletes");
        for (j, &i) in shuffled(N, SEED).iter().enumerate() {
            delete(&db, i, LEN)
                .unwrap_or_else(|e| panic!("{ctx}: delete {j}: {e}; {:?}", db.shape()));
            background();
        }
        db.flush().unwrap();
        background();
        let shape = db.shape();
        let refusals = db.memory_usage().carry_refusals;
        eprintln!("{ctx}: {shape:?}; {refusals} carries refused");
        assert!(refusals > 0, "{ctx}: fixture: no carry was refused");
        assert!(
            shape.tables.iter().skip(2).any(|&n| n > 0),
            "{ctx}: no table moved below L1: {shape:?}"
        );
        assert!(fragments(&db) >= N, "{ctx}: the snapshot keeps them all");
        reads(&db, N, LEN, Some(&snap), ctx);

        step.at("compact_all with the snapshot held");
        db.compact_all().unwrap();
        let shape = db.shape();
        eprintln!("{ctx}: compact_all, snapshot held: {shape:?}");
        assert!(shape.tables.len() <= 8, "{ctx}: sank too deep: {shape:?}");
        reads(&db, N, LEN, Some(&snap), ctx);
        let refusals = db.memory_usage().carry_refusals;
        for _ in 0..5 {
            assert!(!db.run_background_once().unwrap(), "{ctx}: nothing is due");
        }
        assert_eq!(db.memory_usage().carry_refusals, refusals, "{ctx}: a retry");

        step.at("the snapshot drops, compact_all");
        drop(snap);
        // A store in one level is left as it is (`Db::compact_all`): a write
        // makes it merge again.
        db.put(b"again", b"v").unwrap();
        db.compact_all().unwrap();
        eprintln!("{ctx}: compact_all: {:?}", db.shape());
        clean(&db, N, LEN, ctx);
        assert!(db.background_error().is_none(), "{ctx}");
    });
}

#[test]
fn small_store_inline() {
    small_case(Background::Inline);
}

#[test]
fn small_store_manual() {
    small_case(Background::Manual);
}

#[test]
fn small_store_threads() {
    small_case(Background::Threads);
}

/// `Threads`: `compact_all` right after a flush, while the worker's own try
/// of the same L0 compaction runs or was just refused. The call must try for
/// itself and report the refusal, never take the worker's for "nothing to
/// do" and return `Ok` with L0 left out.
#[test]
fn compact_all_beside_the_workers_refusal() {
    let name = "compact_all beside the worker's refusal (Threads)";
    watch(name, Duration::from_secs(60), move |_| {
        for round in 0..5 {
            let ctx = format!("{name}, round {round}");
            let mut o = small(Background::Threads);
            o.memtable_bytes = 8 << 20;
            o.memtable_range_del_bytes = 1 << 20;
            o.wal_segment_bytes = 8 << 20;
            o.l0_compaction_trigger = 2;
            let db = open_ok(&SimFs::new(), &o, &ctx);
            let snap = db.snapshot();
            // 1,500 deletes of everything in one table, 1,500 small ones in
            // the other: merged, each of 3,000 fragments has 1,500 seqs.
            for _ in 0..1_500 {
                db.delete_range(b"a", Some(b"z")).unwrap();
            }
            db.flush().unwrap();
            for i in 0..1_500 {
                delete(&db, i, 0).unwrap();
            }
            db.flush().unwrap();
            let r = db.compact_all();
            assert!(
                matches!(r, Err(Error::OverBudget(_))),
                "{ctx}: {r:?}; {:?}",
                db.shape()
            );
            drop(snap);
            db.compact_all().unwrap();
            assert_eq!(db.shape().tables.first().copied().unwrap_or(0), 0, "{ctx}");
        }
    });
}

/// L0 alone, and only its own tables hold the room its merge lacks: with
/// 200-byte bounds the merge takes about 490 B a fragment, and the pinned
/// tables keep about 880 B, which fills the metadata share. Nobody else can
/// give that back, so neither the refused step nor the write behind it may
/// call the shortage transient, and both name the snapshot. `compact` then
/// merges the same tables a few at a time.
#[test]
fn own_l0_tables_are_not_a_transient_shortage() {
    let name = "the refusal's text: L0's own tables";
    watch(name, Duration::from_secs(60), move |_| {
        const LEN: usize = 200;
        let ctx = name;
        let mut o = small(Background::Manual);
        o.memtable_bytes = 4 << 20;
        o.memtable_range_del_bytes = 512 << 10;
        o.memory_budget = 1 << 30;
        o.wal_segment_bytes = 8 << 20;
        // Every memtable stays sealed until the steps below.
        o.max_imms = 64;
        o.l0_compaction_trigger = 2;
        o.l0_stop_trigger = 2;
        let bg = open_ok(&SimFs::new(), &o, ctx)
            .memory_usage()
            .background
            .limit;
        o.metadata_limit = Some(bg / 5 * 8);
        let db = open_ok(&SimFs::new(), &o, ctx);
        // The merge needs more than the shares have beside L0's tables, and
        // less than they have without them (`need <= most`, below).
        let n = bg / 510;
        puts(&db, n, LEN);
        let snap = db.snapshot();
        for &i in &shuffled(n, SEED) {
            delete(&db, i, LEN).unwrap();
        }
        // The steps flush every sealed memtable, then try L0's merge.
        let r = loop {
            match db.run_background_once() {
                Ok(true) => {}
                r => break r,
            }
        };
        let (u, l0) = (db.memory_usage(), db.shape().tables[0]);
        let most = bg + (bg - reserve_terms(&o).1);
        eprintln!(
            "{ctx}: {n} deletes, {l0} tables in L0, background share {bg} B, {most} B at most \
             for a carry, metadata {} of {} B: {r:?}",
            u.metadata.live, u.metadata.limit
        );
        let Err(Error::OverBudget(step)) = r else {
            panic!("{ctx}: fixture: L0's merge is refused: {r:?}")
        };
        let need: u64 = step
            .split_once("carry needs ")
            .and_then(|(_, m)| m.split_once(" B"))
            .and_then(|(n, _)| n.parse().ok())
            .expect("the text says what the carry needs");
        assert!(need <= most, "{ctx}: fixture: {need} B of {most} B");
        let r = db.put(b"refused", b"v");
        let Err(Error::OverBudget(write)) = r else {
            panic!("{ctx}: a write with L0 at its stop trigger is refused: {r:?}")
        };
        for text in [step, write] {
            assert!(!text.contains("transient"), "{ctx}: {text}");
            assert!(text.contains("1 snapshot(s)"), "{ctx}: {text}");
        }

        let refused = db.memory_usage().carry_refusals;
        db.compact().unwrap();
        let shape = db.shape();
        assert_eq!(shape.tables[0], 0, "{ctx}: {shape:?}");
        assert!(
            db.memory_usage().carry_refusals > refused,
            "{ctx}: fixture: all of L0 fits now"
        );
        reads(&db, n, LEN, Some(&snap), ctx);
        assert_eq!(db.get(b"refused").unwrap(), None, "{ctx}");
        db.put(b"after", b"v").unwrap();
        assert!(db.verify().unwrap().is_clean(), "{ctx}");
    });
}

/// A merge that cannot fit is not tried again after every small move. The same
/// ranges are deleted three times under a snapshot, so every level overlaps
/// the next.
#[test]
fn a_refused_merge_is_not_retried_after_every_move() {
    let name = "the same ranges three times";
    watch(name, Duration::from_secs(120), move |step| {
        const N: u64 = 4_000;
        const LEN: usize = 1_000;
        let ctx = name;
        let db = open_ok(&SimFs::new(), &small_opts(Background::Inline), ctx);
        puts(&db, N, LEN);
        let snap = db.snapshot();
        for round in 0..3 {
            step.at(format!("deletes, round {round}"));
            for &i in &shuffled(N, SEED + round) {
                delete(&db, i, LEN).unwrap_or_else(|e| panic!("{ctx}: round {round}: {e}"));
            }
        }
        db.flush().unwrap();
        drop(snap);
        step.at("compact_all");
        let (shape, before) = (db.shape(), db.memory_usage().carry_refusals);
        db.compact_all().unwrap();
        let refused = db.memory_usage().carry_refusals - before;
        let levels = shape.tables.len().max(db.shape().tables.len()) as u64;
        eprintln!(
            "{ctx}: {before} carries refused by the writes, {refused} by compact_all: {shape:?} \
             to {:?}",
            db.shape()
        );
        // Once per level for each step of the carry that can be the one that
        // does not fit: the pruned inputs, the merge, its pruned list, the
        // output list.
        let allowed = 4 * levels;
        assert!(
            refused <= allowed,
            "{ctx}: {refused} refused, {allowed} allowed"
        );
        clean(&db, N, LEN, ctx);
    });
}

/// The deepest level after each of ten rounds of a few new deletes and a
/// `compact_all`, over many deletes made first: each round's one table
/// overlaps more of the deepest level than a compaction can hold. `rolling`:
/// each round's snapshot replaces the last one's, so the fragments of earlier
/// rounds can go; and each round deletes many ranges beside the last round's,
/// so that its tables leave some of the deepest level's alone.
fn depth_case(name: &'static str, rolling: bool) {
    watch(name, Duration::from_secs(120), move |step| {
        const ROUNDS: usize = 10;
        const FIRST: usize = 4_000;
        const LEN: usize = 1_000;
        let ctx = name;
        let per = if rolling { 800 } else { 30 };
        let n = (FIRST + ROUNDS * per) as u64;
        let fs = SimFs::new();
        let db = open_ok(&fs, &small_opts(Background::Inline), ctx);
        puts(&db, n, LEN);
        let mut snap = db.snapshot();
        let mut depths = Vec::new();
        let order = if rolling {
            (0..n).collect()
        } else {
            shuffled(n, SEED)
        };
        let (first, rest) = order.split_at(FIRST);
        for (round, ids) in std::iter::once(first).chain(rest.chunks(per)).enumerate() {
            step.at(format!("round {round}"));
            if rolling {
                snap = db.snapshot();
            }
            for &i in ids {
                delete(&db, i, LEN).unwrap_or_else(|e| panic!("{ctx}: round {round}: {e}"));
            }
            db.compact_all().unwrap();
            let shape = db.shape();
            eprintln!(
                "{ctx}: round {round}: {:?}; {} fragments; {} carries refused",
                shape.tables,
                fragments(&db),
                db.memory_usage().carry_refusals
            );
            depths.push(shape.tables.iter().rposition(|&t| t > 0).unwrap_or(0));
        }
        reads(&db, n, LEN, (!rolling).then_some(&snap), ctx);
        drop(snap);
        // The targets ask for L1; one more level makes room for L0's merge.
        assert!(
            depths.iter().all(|&d| d <= 3),
            "{ctx}: it sinks: {depths:?}"
        );
        db.put(b"again", b"v").unwrap();
        db.close().unwrap();
        step.at("reopened");
        let db = open_ok(&fs, &small_opts(Background::Inline), ctx);
        assert!(db.verify().unwrap().is_clean(), "{ctx}");
        reads(&db, n, LEN, None, ctx);
        db.compact_all().unwrap();
        clean(&db, n, LEN, ctx);
    });
}

#[test]
fn the_depth_does_not_rise_with_the_calls() {
    depth_case("ten rounds, one snapshot", false);
}

#[test]
fn the_depth_does_not_rise_with_rolling_snapshots() {
    depth_case("ten rounds, rolling snapshots", true);
}

/// The deepest level that holds a table.
fn deepest(db: &Db) -> usize {
    db.shape().tables.iter().rposition(|&t| t > 0).unwrap_or(0)
}

/// Thousands of narrow deletes in one level, and above them one range over
/// them all, deleted `WIDE` times under a snapshot. Each side fits a
/// compaction; merged, about 2 x `NARROW` fragments hold `WIDE` sequences
/// each: 32 MB, where a compaction has 1.6 MB. No split helps. Every call must
/// leave the store at most one level below the deeper of where it was and what
/// its size asks for (L1 here).
#[test]
fn a_pair_that_cannot_be_merged_does_not_sink_the_store() {
    let name = "one wide range over many narrow ones";
    watch(name, Duration::from_secs(120), move |step| {
        const NARROW: u64 = 2_000;
        const WIDE: u64 = 1_000;
        let ctx = name;
        let mut o = small(Background::Inline);
        o.level_base_bytes = 1 << 40;
        o.metadata_limit = Some(1);
        let fs = SimFs::new();
        let db = open_ok(&fs, &o, ctx);
        let mut m = Model::default();
        for i in (0..NARROW).step_by(50) {
            put(&db, &mut m, &dkey(i, b'a'), b"under a narrow one", ctx);
            put(&db, &mut m, &dkey(i, b'c'), b"beside it", ctx);
        }
        let (snap, at) = (db.snapshot(), m.last);
        for i in shuffled(NARROW, SEED) {
            range(&db, &mut m, &dkey(i, b'a'), Some(&dkey(i, b'b')), ctx);
        }
        // Into L1, so that the wide ones come to lie in the level above.
        db.flush().unwrap();
        db.compact().unwrap();
        step.at("the wide deletes");
        for _ in 0..WIDE {
            range(&db, &mut m, b"d", Some(b"e"), ctx);
        }
        put(&db, &mut m, &dkey(7, b'c'), b"after them", ctx);
        let check = |snap: Option<&Snapshot>, ctx: &str| {
            for k in m.keys() {
                assert_eq!(db.get(k).unwrap(), m.get(k, m.last), "{ctx}: {k:?}");
                if let Some(s) = snap {
                    assert_eq!(db.get_at(s, k).unwrap(), m.get(k, at), "{ctx}: old {k:?}");
                }
            }
        };
        for call in 0..4 {
            step.at(format!("compact_all, call {call}"));
            let (before, tables) = (deepest(&db), numbers(&fs));
            let r = db.compact_all();
            let after = deepest(&db);
            eprintln!(
                "{ctx}: call {call}: L{before} to L{after}, {:?}; {} carries refused; {r:?}",
                db.shape().tables,
                db.memory_usage().carry_refusals
            );
            assert!(
                matches!(r, Ok(()) | Err(Error::OverBudget(_))),
                "{ctx}: call {call}: {r:?}"
            );
            assert!(after <= before.max(1) + 1, "{ctx}: L{before} to L{after}");
            assert!(after <= 2, "{ctx}: call {call}: it sinks: L{after}");
            if call > 0 {
                assert_eq!(tables, numbers(&fs), "{ctx}: call {call} wrote");
            }
            check(Some(&snap), ctx);
        }
        step.at("the snapshot drops");
        drop(snap);
        db.put(b"z", b"v").unwrap();
        db.compact_all().unwrap();
        gc::no_fragments(&db, ctx);
        check(None, ctx);
        assert!(db.background_error().is_none(), "{ctx}");
        assert!(db.verify().unwrap().is_clean(), "{ctx}");
    });
}

/// The store's tables, by number.
fn numbers(fs: &SimFs) -> Vec<u64> {
    disk::tables(fs).iter().map(|(_, t)| t.number).collect()
}

/// Under a snapshot, old versions and point tombstones in one region, and in
/// another more range deletes than one compaction holds. Once the snapshot is
/// gone, a `compact_all` whose last step runs in parts, none of which meets
/// the first region, must clean that region too, as an ordinary one does.
#[test]
fn what_a_dropped_snapshot_kept_goes_everywhere() {
    let name = "old versions beside many range deletes";
    watch(name, Duration::from_secs(120), move |step| {
        const KEYS: u64 = 400;
        const DELETES: u64 = 4_000;
        const LEN: usize = 1_000;
        let ctx = name;
        let fs = SimFs::new();
        let db = open_ok(&fs, &small_opts(Background::Inline), ctx);
        let a = |i: u64| format!("a{i:06}").into_bytes();
        for i in 0..KEYS {
            db.put(&a(i), &[b'1'; 200]).unwrap();
        }
        let snap = db.snapshot();
        for i in 0..KEYS {
            if i % 2 == 0 {
                db.put(&a(i), &[b'2'; 200]).unwrap();
            } else {
                db.delete(&a(i)).unwrap();
            }
        }
        step.at("range deletes");
        for i in shuffled(DELETES, SEED) {
            delete(&db, i, LEN).unwrap();
        }
        db.compact_all().unwrap();
        assert_eq!(deepest(&db), 2, "{ctx}: fixture: {:?}", db.shape());
        assert_eq!(gc::entries(&fs), 2 * KEYS, "{ctx}: the snapshot's versions");

        step.at("the snapshot drops, compact_all");
        drop(snap);
        // Beside both regions.
        db.put(b"b", b"v").unwrap();
        let refused = db.memory_usage().carry_refusals;
        db.compact_all().unwrap();
        eprintln!(
            "{ctx}: {:?}; {} entries, {} bytes",
            db.shape().tables,
            gc::entries(&fs),
            db.shape().bytes.iter().sum::<u64>()
        );
        assert!(
            db.memory_usage().carry_refusals > refused,
            "{ctx}: fixture: the last step was not done in parts"
        );
        gc::no_fragments(&db, ctx);
        assert_eq!(gc::entries(&fs), KEYS / 2 + 1, "{ctx}: old versions stay");
        for i in 0..KEYS {
            let want = (i % 2 == 0).then(|| vec![b'2'; 200]);
            assert_eq!(db.get(&a(i)).unwrap(), want, "{ctx}: key {i}");
        }
        let before = numbers(&fs);
        db.compact_all().unwrap();
        assert_eq!(before, numbers(&fs), "{ctx}: nothing new, yet it wrote");
        assert!(db.verify().unwrap().is_clean(), "{ctx}");
    });
}
