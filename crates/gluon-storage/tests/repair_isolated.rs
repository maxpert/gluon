//! Repair after online isolation: a running store isolates a damaged table,
//! and repair then fixes it offline.
//!
//! The store is the one of `isolate_review1_util`: 4,000 keys in several L1
//! tables, `Inline`, L0 triggers 2 and 4, with one key page of the middle L1
//! table rotted at rest. Writes and flushes go on until L0 is at its stop
//! trigger and a write is refused with `Corruption` (the L0 pick includes the
//! isolated table). Then the store is closed, repaired and reopened with the
//! same options:
//!
//! - the report names the isolated table, with one lost key range holding
//!   the rotted page's keys, and `lost()`;
//! - the bad set is empty, L0 is empty (one level after repair), writes go
//!   through, and `compact_all` succeeds;
//! - every acknowledged write reads back, and every base key outside the
//!   rotted page reads its base value.

mod audit_util;
mod bg_util;
mod isolate_review1_util;
mod isolate_util;
mod verify_util;

use std::collections::{BTreeMap, BTreeSet};

use gluon_storage::db::Background;
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Db, Error};

use isolate_review1_util::{KEYS, STOP, fresh, l0, l1_tables, opts, round_value, value};
use isolate_util::{guarded, is_corruption, key_index, open_with, page_keys, write_synced};
use verify_util::{PAGE, arc, dir, in_page, key, key_page_near, rot_in};

type Model = BTreeMap<u64, Vec<u8>>;

const PER_BATCH: u64 = 50;

/// Batch `b`: `PER_BATCH` keys spread over `0..KEYS`, shifted by `b`.
fn batch(b: u64) -> Vec<(u64, Vec<u8>)> {
    let stride = KEYS / PER_BATCH;
    (0..PER_BATCH)
        .map(|j| {
            let i = j * stride + b % stride;
            (i, round_value(i, b + 1))
        })
        .collect()
}

fn write_batch(db: &Db, pairs: &[(u64, Vec<u8>)]) -> gluon_storage::Result<u64> {
    let kv: Vec<_> = pairs
        .iter()
        .map(|(i, v)| (key(*i), Some(v.clone())))
        .collect();
    write_synced(db, &kv)
}

#[test]
fn repair_after_isolation() {
    guarded("repair after isolation", body);
}

fn body() {
    let fs = fresh();
    let ts = l1_tables(&fs);
    assert!(ts.len() >= 5, "test bug: {} L1 tables", ts.len());
    let t = ts[ts.len() / 2].clone();
    let p = key_page_near(&t, 0.5);
    let page: BTreeSet<u64> = page_keys(&t, p)
        .iter()
        .filter_map(|k| key_index(k))
        .collect();
    let rot = rot_in(&fs, &t.path, in_page(p, 0, PAGE));
    let ctx = format!(
        "repair after isolation: {rot:?}: key page {p} of L1 table {}",
        t.name
    );
    let o = opts(Background::Inline);

    // Online: isolate, then reach the stop trigger.
    let db = open_with(&fs, o.clone()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let mut model = Model::new();
    let mut b = 0u64;
    while l0(&db) < STOP {
        assert!(
            b < 3 * STOP as u64,
            "{ctx}: L0 never reached the stop trigger: {:?}",
            db.shape()
        );
        let pairs = batch(b);
        write_batch(&db, &pairs).unwrap_or_else(|e| panic!("{ctx}: round {b}: write: {e}"));
        model.extend(pairs);
        db.flush()
            .unwrap_or_else(|e| panic!("{ctx}: round {b}: flush: {e}"));
        b += 1;
    }
    let e: Error = write_batch(&db, &batch(b)).expect_err(&format!(
        "{ctx}: a write at the stop trigger must be refused"
    ));
    assert!(is_corruption(&e), "{ctx}: want Corruption, got {e:?}");
    assert!(
        db.bad_tables().iter().any(|x| x.number == t.meta.number),
        "test bug: {} is not isolated: {:?}",
        t.name,
        db.bad_tables()
    );
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: close behind the refusal: {e}"));

    // Offline: repair.
    let r = repair(arc(&fs), dir(), &RepairOptions::new(o.clone()))
        .unwrap_or_else(|e| panic!("{ctx}: repair returned Err: {e:?}"));
    let show = format!("{ctx}; report {r:?}");
    let tr = r
        .tables
        .iter()
        .find(|x| x.number == t.meta.number)
        .unwrap_or_else(|| panic!("{show}: the isolated table is not in the report"));
    assert_eq!(
        tr.lost_ranges.len(),
        1,
        "{show}: one key page lost, one lost range"
    );
    for &i in &page {
        let k = key(i);
        let inside = |r: &gluon_storage::repair::KeyRange| {
            r.lower.as_deref().is_none_or(|l| l <= k.as_slice())
                && r.upper.as_deref().is_none_or(|u| k.as_slice() <= u)
        };
        assert!(
            inside(&tr.lost_ranges[0]),
            "{show}: key {i} of the rotted page is not in the lost range"
        );
        assert!(
            r.possible_resurrection.iter().any(inside),
            "{show}: key {i} of the rotted page is in no possible_resurrection range"
        );
    }
    assert!(r.lost(), "{show}: lost() after a lost key page");

    // Reopened: writes go through, compact_all succeeds.
    let db = open_with(&fs, o.clone()).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    assert!(
        db.bad_tables().is_empty(),
        "{ctx}: bad set after repair: {:?}",
        db.bad_tables()
    );
    assert_eq!(l0(&db), 0, "{ctx}: L0 after repair: {:?}", db.shape());
    for extra in 0..(2 * STOP as u64) {
        let pairs = batch(b + 1 + extra);
        write_batch(&db, &pairs)
            .unwrap_or_else(|e| panic!("{ctx}: write {extra} after repair: {e}"));
        model.extend(pairs);
        db.flush()
            .unwrap_or_else(|e| panic!("{ctx}: flush {extra} after repair: {e}"));
    }
    db.compact_all()
        .unwrap_or_else(|e| panic!("{ctx}: compact_all after repair: {e}"));
    for i in 0..KEYS {
        let got = db
            .get(&key(i))
            .unwrap_or_else(|e| panic!("{ctx}: get {i} after repair: {e}"));
        match model.get(&i) {
            Some(v) => assert_eq!(got.as_deref(), Some(&v[..]), "{ctx}: acknowledged key {i}"),
            None if page.contains(&i) => {}
            None => assert_eq!(got, Some(value(i)), "{ctx}: base key {i}"),
        }
    }
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}
