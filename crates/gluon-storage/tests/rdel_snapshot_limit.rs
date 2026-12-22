//! Slice RD-1 (`the design notes`): a
//! compaction refused for its range deletes moves tables of the next level
//! down first, so a store full of range deletes goes on taking writes and
//! gets itself out.
//!
//! - `past_the_limit_at_the_defaults`: the measured case. Before the slice
//!   the 323,202nd delete was refused, and so was `compact_all` once the
//!   snapshot was gone.
//! - `key_order_at_the_defaults`: L0 never meets L1, so no L0 compaction is
//!   refused, and L1 grows past what one compaction can drop.
//! - `small_store_*`: a store whose compactions hold a few hundred deletes,
//!   in each mode: background steps, `compact_all` with the snapshot held
//!   and after it, no retry while nothing changes.
//! - `compact_all_beside_the_workers_refusal`: the call and the worker try
//!   the same compaction.
//! - `own_l0_tables_are_not_a_transient_shortage`: the refusal's text.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_snapshot_limit`.

mod rdel_e2e_util;
mod rdel_gc_util;
mod rdel_util;

use std::time::{Duration, Instant};

use gluon_storage::budget::reserve_terms;
use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Error, Options, Snapshot};

use rdel_e2e_util::{open_ok, small};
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
/// give that back, so the text must not call it transient, and it names the
/// snapshot.
#[test]
fn own_l0_tables_are_not_a_transient_shortage() {
    let name = "the refusal's text: L0's own tables";
    watch(name, Duration::from_secs(60), move |_| {
        let ctx = name;
        let mut o = small(Background::Manual);
        o.memtable_bytes = 2 << 20;
        o.memtable_range_del_bytes = 256 << 10;
        o.wal_segment_bytes = 8 << 20;
        o.max_imms = 64;
        o.l0_compaction_trigger = 1_000;
        o.l0_stop_trigger = 1_000;
        let bg = open_ok(&SimFs::new(), &o, ctx)
            .memory_usage()
            .background
            .limit;
        o.metadata_limit = Some(bg / 5 * 8);
        let fs = SimFs::new();
        let db = open_ok(&fs, &o, ctx);
        let _snap = db.snapshot();
        // The merge needs more than the shares have beside L0's tables, and
        // less than they have without them (`need <= most`, below).
        let n = bg / 510;
        for (j, &i) in shuffled(n, SEED).iter().enumerate() {
            delete(&db, i, 200).unwrap();
            if j % 1_000 == 999 {
                db.flush().unwrap();
            }
        }
        let u = db.memory_usage();
        let r = db.compact();
        let most = bg + (bg - reserve_terms(&o).1);
        eprintln!(
            "{ctx}: {n} deletes, background share {bg} B, {most} B at most for a carry, metadata \
             {} of {} B: {r:?}",
            u.metadata.live, u.metadata.limit
        );
        let Err(Error::OverBudget(msg)) = r else {
            panic!("{ctx}: fixture: compact() is refused: {r:?}")
        };
        let need: u64 = msg
            .split_once("carry needs ")
            .and_then(|(_, m)| m.split_once(" B"))
            .and_then(|(n, _)| n.parse().ok())
            .expect("the text says what the carry needs");
        assert!(need <= most, "{ctx}: fixture: {need} B of {most} B");
        assert!(!msg.contains("transient"), "{ctx}: {msg}");
        assert!(msg.contains("1 snapshot(s)"), "{ctx}: {msg}");
    });
}
