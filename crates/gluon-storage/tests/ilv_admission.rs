//! Slice IL8 (design 06 revision 7, §I.3.3, §I.8 IL8): the cache class of
//! each page an ILV read admits, read through the page cache's trace
//! (`Db::page_cache`: `trace_start` / `trace_take`, as slice 062's tests
//! read it), one test per row of §I.3.3's table, on the IL5 fixture
//! (`tests/ilv_path_util::fx_get`) unless named:
//!
//! | Row | Test |
//! |---|---|
//! | ILV key page, point read: `Normal`, with or without `HAS_RUN` | `point_reads_admit_ilv_key_pages_normal` (every key page: K0 with own pages, K1 with no range, K2 with only a carried page, ...) |
//! | ILV key page, scan: `Normal` | `scans_admit_ilv_key_pages_normal` |
//! | Value page the get needed: `Normal` | `point_reads_admit_needed_value_pages_normal` (K0's e00: pages 1, 2) |
//! | Value page of a group a scan loaded: `Low`, a shared page once | `scans_admit_value_pages_low_once` |
//! | Hole filled on demand: `Low` | pinned by `tests/ilv_scan_holes.rs` `holes_past_the_hint_are_filled_one_page_each` (`named::holes_past_hint`), not repeated here |
//! | Read-through page: never admitted | `read_through_key_pages_are_never_admitted` (K2's get reads `[2, 5)`: key page 3, K1, lies between the carried page and its user; the value-page case is IL5's `read_through_pages_are_neither_admitted_nor_verified`) |
//! | Compaction input: `Bypass` | `compaction_inputs_admit_nothing` |
//! | Runs table key page, point read: `Protected` with run pages, as today | `runs_table_key_pages_keep_their_rule` (the same entries under `Runs`) |
//!
//! And `protected_usage_stays_zero_under_point_reads`: an ILV-only store
//! holds no protected byte after point reads of every key.
//!
//! Not tested: `Bypass` for verify and backup (verify refuses an ILV table
//! until IL9; no backup exists) and `fill_cache = false` (no such option
//! on `main`).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ilv_admission`.

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_path_util;
mod ilv_read_util;
mod ilv_util;
mod verify_util;

use std::collections::BTreeMap;

use gluon_storage::cache::Priority;
use ilv_path_util::*;

/// The first key of each key page of the IL5 fixture.
fn first_keys() -> Vec<Vec<u8>> {
    (0..6).map(|g| get_key(g, 0)).collect()
}

#[test]
fn point_reads_admit_ilv_key_pages_normal() {
    let fx = fx_get();
    let (db, log) = fx.open(|_| {});
    let r = fx.read();
    assert!(
        r.keys[0].covered > 0 && r.keys[1].covered == 0 && r.keys[2].run_pages == 0,
        "fixture: K0 has a range, K1 none, K2 only a carried page"
    );
    for (o, k) in first_keys().iter().enumerate() {
        let what = format!("cold get of {} (key page {})", show(k), fx.page_of(o));
        trace_start(&db);
        fx.cold_get(&db, &log, k, &what);
        let ins = inserts(&db, fx.cache_id());
        let key: Vec<Priority> = ins
            .iter()
            .filter(|i| i.1 == 0 && i.0 == fx.page_of(o))
            .map(|i| i.2)
            .collect();
        assert_eq!(
            key,
            vec![Priority::Normal],
            "{what}: an ILV key page a point read loads is admitted Normal (inserts {ins:?})"
        );
    }
}

#[test]
fn scans_admit_ilv_key_pages_normal() {
    let fx = fx_get();
    let (db, _log) = fx.open(|_| {});
    trace_start(&db);
    scan_fwd(&db, None).unwrap_or_else(|e| panic!("scan: {e}"));
    let ins = inserts(&db, fx.cache_id());
    let keys: BTreeMap<u32, Vec<Priority>> =
        ins.iter()
            .filter(|i| i.1 == 0)
            .fold(BTreeMap::new(), |mut m, i| {
                m.entry(i.0).or_default().push(i.2);
                m
            });
    let want: BTreeMap<u32, Vec<Priority>> = fx
        .level0
        .iter()
        .map(|k| (k.0, vec![Priority::Normal]))
        .collect();
    assert_eq!(keys, want, "a scan admits each key page once, Normal");
}

#[test]
fn point_reads_admit_needed_value_pages_normal() {
    let fx = fx_get();
    let (db, log) = fx.open(|_| {});
    trace_start(&db);
    fx.cold_get(&db, &log, &gkey(0, 0), "K0's e00");
    let runs: Vec<(u32, Priority)> = inserts(&db, fx.cache_id())
        .into_iter()
        .filter(|i| i.1 == 1)
        .map(|i| (i.0, i.2))
        .collect();
    assert_eq!(
        runs,
        vec![(1, Priority::Normal), (2, Priority::Normal)],
        "the value pages a get needed are admitted Normal"
    );
}

#[test]
fn scans_admit_value_pages_low_once() {
    let fx = fx_get();
    let (db, _log) = fx.open(|_| {});
    trace_start(&db);
    scan_fwd(&db, None).unwrap_or_else(|e| panic!("scan: {e}"));
    let ins = inserts(&db, fx.cache_id());
    let runs: BTreeMap<u32, Vec<Priority>> =
        ins.iter()
            .filter(|i| i.1 == 1)
            .fold(BTreeMap::new(), |mut m, i| {
                m.entry(i.0).or_default().push(i.2);
                m
            });
    let want: BTreeMap<u32, Vec<Priority>> = fx
        .value_pages()
        .into_iter()
        .map(|p| (p, vec![Priority::Low]))
        .collect();
    assert_eq!(
        runs, want,
        "a scan admits each value page once, Low (shared pages 2, 6 and 17 included)"
    );
}

#[test]
fn read_through_key_pages_are_never_admitted() {
    let fx = fx_get();
    let (db, log) = fx.open(|_| {});
    trace_start(&db);
    let reads = fx.cold_get(&db, &log, &gkey(2, 3), "K2's e03");
    assert_eq!(
        reads,
        vec![(2, 3)],
        "fixture (IL5): K2's get reads [2, 5), K1's key page 3 between"
    );
    let mut ins: Vec<(u32, u8)> = inserts(&db, fx.cache_id())
        .into_iter()
        .map(|i| (i.0, i.1))
        .collect();
    ins.sort_unstable();
    assert_eq!(
        ins,
        vec![(2, 1), (4, 0)],
        "only K2's key page and its value page 2 are admitted; key page 3 is read-through"
    );
}

#[test]
fn compaction_inputs_admit_nothing() {
    let fx = fx_get();
    let (db, _log) = fx.open(|_| {});
    trace_start(&db);
    db.compact_all()
        .unwrap_or_else(|e| panic!("compact_all: {e}"));
    let ins = inserts(&db, fx.cache_id());
    assert!(
        ins.is_empty(),
        "a compaction admits nothing of its input (Bypass): {ins:?}"
    );
}

#[test]
fn runs_table_key_pages_keep_their_rule() {
    let fx = fx_get_with(ValueLayout::Runs);
    let kp = fx.level0.clone();
    assert!(
        kp[0].1 > 0 && kp[1].1 == 0,
        "fixture: under Runs, K0's group has run pages and K1's none: {kp:?}"
    );
    let (db, _log) = fx.open(|_| {});
    for (o, key, want) in [
        (0usize, gkey(0, 0), Priority::Protected),
        (1, gkey(1, 5), Priority::Normal),
    ] {
        if let Some(c) = db.page_cache() {
            c.erase_files(&[fx.cache_id()]);
        }
        trace_start(&db);
        let got = db
            .get(&key)
            .unwrap_or_else(|e| panic!("get {}: {e}", show(&key)));
        assert_eq!(got.as_ref(), fx.model.get(&key), "get {}", show(&key));
        let ins = inserts(&db, fx.cache_id());
        let k: Vec<Priority> = ins
            .iter()
            .filter(|i| i.1 == 0 && i.0 == kp[o].0)
            .map(|i| i.2)
            .collect();
        assert_eq!(
            k,
            vec![want],
            "a runs table's key page {} keeps today's point-read class (inserts {ins:?})",
            kp[o].0
        );
    }
}

#[test]
fn protected_usage_stays_zero_under_point_reads() {
    let fx = fx_get();
    let (db, log) = fx.open(|_| {});
    for k in fx.model.keys() {
        fx.cold_get(&db, &log, k, "point reads");
        assert_eq!(
            db.cache_protected_usage(),
            0,
            "after the get of {}: an ILV-only store holds no protected page",
            show(k)
        );
    }
    for k in fx.model.keys() {
        db.get(k)
            .unwrap_or_else(|e| panic!("warm get {}: {e}", show(k)));
    }
    assert_eq!(
        db.cache_protected_usage(),
        0,
        "after warm point reads: no protected page"
    );
}
