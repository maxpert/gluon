//! Slice 059c §4 test 4 (`the design notes`): the WAL.
//!
//! - Unflushed acknowledged writes (synced, in the live WAL only) survive
//!   the repair, `wal.records_merged` counts the live chain's records, and
//!   a write after the repair gets a seq above the report's `last_seq`.
//! - A bad WAL record (one flipped byte in the middle record of the last
//!   segment, later records present, so `Db::open` with `paranoid_checks`
//!   would refuse the store): the records before it are kept, the rest is
//!   reported in `wal.bytes_lost` (at least the bad and later records'
//!   bytes, at most the chain's bytes from the bad record on), and their
//!   keys (written nowhere else) read `None`.

mod audit_util;
mod bg_util;
mod repair_util;
mod verify_util;

use std::collections::BTreeSet;

use gluon_storage::fs::SimFs;

use repair_util::{
    Model, arc, check_reads, dir, fill, key, live_wal, model, opts, reopen, ropts, run_repair,
};
use verify_util::{live_segments, wal_records};

/// Synced writes on a fork of the fixture, one record each: `count`
/// batches of `per` fresh keys from `first` (values of 300 bytes), plus,
/// when `overwrite`, an overwrite and a delete of fixture keys. Returns the
/// fork and the model, and the key indices of each batch.
fn with_writes(first: u64, count: u64, per: u64, overwrite: bool) -> (SimFs, Model, Vec<Vec<u64>>) {
    let fs = repair_util::fresh();
    let mut m = model().clone();
    let db = gluon_storage::Db::open(arc(&fs), dir(), opts()).expect("test: open");
    let mut batches = Vec::new();
    for b in 0..count {
        let mut wb = gluon_storage::WriteBatch::new();
        let mut ks = Vec::new();
        for j in 0..per {
            let i = first + b * per + j;
            let v = fill(i ^ 0x0059_C4A1, 300);
            wb.put(&key(i), &v);
            m.insert(i, Some(v));
            ks.push(i);
        }
        db.write(&wb, true).expect("test: write");
        batches.push(ks);
    }
    if overwrite {
        let v = fill(0xAB, 120);
        db.put(&key(17), &v).expect("test: put");
        m.insert(17, Some(v));
        db.delete(&key(18)).expect("test: delete");
        m.insert(18, None);
        db.sync_wal().expect("test: sync_wal");
    }
    db.close().expect("test: close");
    (fs, m, batches)
}

#[test]
fn unflushed_writes_survive() {
    let (fs, m, _) = with_writes(7_000, 20, 5, true);
    let (records, _) = live_wal(&fs);
    let ctx = "unflushed writes";
    let r = run_repair(&fs, &ropts(), ctx);
    let show = format!("{ctx}; report {r:?}");
    assert_eq!(
        r.wal.records_merged, records,
        "{show}: the live chain's records"
    );
    assert_eq!(r.wal.bytes_lost, 0, "{show}: WAL bytes lost");
    assert!(!r.lost(), "{show}: lost()");
    let db = reopen(&fs, ctx);
    let none = BTreeSet::<u64>::new();
    check_reads(
        &db,
        &|i| m.get(&i).cloned().flatten(),
        &|i| none.contains(&i),
        ctx,
    );
    for i in 7_000..7_100u64 {
        let got = db
            .get(&key(i))
            .unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}"));
        assert_eq!(
            got,
            m.get(&i).cloned().flatten(),
            "{ctx}: unflushed key {i}"
        );
    }
    let s = db
        .put(&key(7), b"after-repair")
        .unwrap_or_else(|e| panic!("{ctx}: put after repair: {e}"));
    assert!(
        s > r.last_seq,
        "{ctx}: new seq {s} not above last_seq {}",
        r.last_seq
    );
    assert_eq!(
        db.get(&key(7)).expect("get").as_deref(),
        Some(&b"after-repair"[..]),
        "{ctx}: the write after the repair wins"
    );
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

#[test]
fn bad_record_keeps_the_prefix() {
    const COUNT: u64 = 10;
    const BAD: usize = 5;
    let (fs, m, batches) = with_writes(8_000, COUNT, 4, false);
    let (records, _) = live_wal(&fs);
    let segs = live_segments(&arc(&fs), dir());
    let (name, seg) = segs.last().cloned().expect("test bug: no live segment");
    let recs = wal_records(&seg);
    assert_eq!(
        recs.len() as u64,
        COUNT,
        "test bug: the last live segment {name} holds {} records, want the {COUNT} written",
        recs.len()
    );
    let (bad_at, bad_end) = recs[BAD];
    let flip_at = (bad_at + bad_end) / 2;
    let path = dir().join("wal").join(&name);
    repair_util::flip(&*arc(&fs), &path, flip_at as u64);
    let ctx = format!("bad WAL record {BAD} of {COUNT} in {name} (byte {flip_at})");

    let r = run_repair(&fs, &ropts(), &ctx);
    let show = format!("{ctx}; report {r:?}");
    let later = COUNT - BAD as u64;
    assert_eq!(
        r.wal.records_merged,
        records - later,
        "{show}: records before the bad one"
    );
    let min = (recs[BAD..].iter().map(|(a, b)| b - a).sum::<usize>()) as u64;
    let max = (seg.len() - bad_at) as u64;
    assert!(
        (min..=max).contains(&r.wal.bytes_lost),
        "{show}: bytes_lost {} not in {min}..={max} (the bad and later records, up to the \
         chain's end)",
        r.wal.bytes_lost
    );
    assert!(r.lost(), "{show}: lost() with WAL bytes lost");

    let db = reopen(&fs, &ctx);
    let lost: BTreeSet<u64> = batches[BAD..].iter().flatten().copied().collect();
    let want = |i: u64| {
        if lost.contains(&i) {
            None
        } else {
            m.get(&i).cloned().flatten()
        }
    };
    let none = BTreeSet::<u64>::new();
    check_reads(&db, &want, &|i| none.contains(&i), &ctx);
    for i in batches.iter().flatten() {
        let got = db
            .get(&key(*i))
            .unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}"));
        assert_eq!(
            got,
            want(*i),
            "{ctx}: key {i} (kept: before the bad record; lost: from it on)"
        );
    }
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}
