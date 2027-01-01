//! Regression tests for paged table metadata.
//!
//! - **Verified at registration:** a compaction output loaded at `register`
//!   is verified whole (every filter and index page, and the whole-tree
//!   rules), whatever form it is then held in. An output with a damaged
//!   filter page, and separately a damaged (non-root) index page, at a share
//!   so small that outputs load as shells: the compaction fails with
//!   `Corruption`, the inputs stay on disk, and every key reads its value (a
//!   fresh open of the same files). The damage is injected by
//!   `LogFs::damage_new`: a table file numbered above the inputs, opened once
//!   written and synced, gets one bit of that page flipped in every read
//!   through the wrapper (the bytes on disk are unchanged).
//! - **A failed promotion:** a failed promotion is counted
//!   (`promote_failures`) and not retried. The promotion's region read fails
//!   once (`LogFs::fail_once`): `promote_failures` is 1, the get returns the
//!   right value, and later gets on the table read no region (`region_bytes`
//!   and the logged region reads unchanged).
//! - **The exact charge decides:** a Full form is installed only if its exact
//!   charge fits (a load: without eviction; a promotion: with the `limit /
//!   16` margin). Mostly short keys with runs of long ones at frame ends
//!   make the exact charge exceed `full_estimate` (level 0's key buffer,
//!   sized by the mean key): at a share where the estimate fits and the exact
//!   charge does not, the store is within its share and not `over` after open
//!   (with no eviction or demotion) and after a promotion attempt.
//!
//! Run: `cargo test -p gluon-storage --release --test meta_review`.

mod meta_util;

use std::sync::Arc;

use gluon_storage::WriteBatch;
use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::table_cache::TableForm;

use meta_util::named::{key_in, shells, unpinned_full};
use meta_util::*;

// ---------------------------------------------------------------------------
// Verified at registration

/// Keys of the store above.
fn f1_keys() -> u64 {
    if RELEASE { 100_000 } else { 40_000 }
}

/// L0 tables only (no compaction): memtables of 512 KiB flushed into
/// 2 MiB-capped tables, compaction triggers out of reach.
fn f1_options(limit: Option<u64>) -> gluon_storage::Options {
    let mut o = options(limit, Cache::Warm);
    o.memtable_bytes = 512 << 10;
    o.table_bytes = 2 << 20;
    o.l0_compaction_trigger = 1000;
    o.l0_stop_trigger = 1000;
    // A merge of that many tables has a large reserve.
    o.memory_budget = 512 << 20;
    o.background = Background::Inline;
    o
}

fn f1_store() -> SimFs {
    let sim = SimFs::new();
    let db = open(Arc::new(sim.clone()), f1_options(None));
    let mut i = 0;
    while i < f1_keys() {
        let mut b = WriteBatch::new();
        for j in i..(i + 1000).min(f1_keys()) {
            let k = key(j);
            b.put(&k, &value(&k, 1, 100));
        }
        db.write(&b, false).unwrap();
        i += 1000;
    }
    db.flush().unwrap();
    db.close().unwrap();
    sim
}

fn compaction_with_a_damaged_output(which: Damage) {
    let ctx = format!("compaction output with a damaged {which:?} page");
    let sim = f1_store();
    let inputs: Vec<u64> = tables(&sim).iter().map(|t| t.number).collect();
    assert!(
        inputs.len() >= 4,
        "{ctx}: fixture: {} L0 tables",
        inputs.len()
    );
    let top = *inputs.iter().max().unwrap();
    // A 1-byte share: no output fits Full, so each loads as a shell.
    let fs = LogFs::over(Arc::new(sim.clone()));
    let db = open(fs.arc(), f1_options(Some(1)));
    db.flush().unwrap();
    fs.damage_new(top, which);
    let r = db.compact_all();
    fs.stop_damage();
    let damaged = fs.damaged();
    assert!(
        !damaged.is_empty(),
        "{ctx}: fixture: no output was damaged (none opened, or none with a non-root index \
         page); compaction: {r:?}"
    );
    assert!(
        is_corruption(&r),
        "{ctx}: compact_all: {r:?}, want Corruption (damaged (table, page): {damaged:?}): \
         an output was installed unverified"
    );
    let left: Vec<u64> = tables(&sim).iter().map(|t| t.number).collect();
    for n in &inputs {
        assert!(
            left.contains(n),
            "{ctx}: input table {n} was deleted after the failed compaction (left: {left:?})"
        );
    }
    drop(db);
    let db = open(Arc::new(sim.clone()), f1_options(None));
    for i in 0..f1_keys() {
        let k = key(i);
        let got = db
            .get(&k)
            .unwrap_or_else(|e| panic!("{ctx}: reopened: get {}: {e}", show(&k)));
        assert_eq!(
            got,
            Some(value(&k, 1, 100)),
            "{ctx}: reopened: get {}",
            show(&k)
        );
    }
    db.close().unwrap();
}

#[test]
fn f1_a_compaction_output_with_a_bad_filter_page_is_not_installed() {
    compaction_with_a_damaged_output(Damage::Filter);
}

#[test]
fn f1_a_compaction_output_with_a_bad_index_page_is_not_installed() {
    compaction_with_a_damaged_output(Damage::Index);
}

// ---------------------------------------------------------------------------
// A failed promotion

#[test]
fn f2_a_failed_promotion_is_counted_and_not_retried() {
    let s = big();
    let (db, fs) = s.open(Share::TwoX, Cache::Warm);
    db.check_table_cache().unwrap();
    for &n in &unpinned_full(&db)[..3] {
        assert!(db.demote_table(n).unwrap(), "demote {n}");
    }
    let b = shells(&db)[0];
    let tb = s.tables.iter().find(|t| t.number == b).unwrap().clone();
    let tr = tb.clone();
    fs.fail_once(move |r| r.table == b && tr.is_region(r));
    let a = db.table_cache_stats();
    get_ok(s, &db, key_in(s, b), "the get whose promotion fails");
    assert_eq!(
        fs.failed(),
        1,
        "fixture: no promotion of table {b} read its region; {:?}",
        db.table_cache_stats()
    );
    let d = delta(&a, &db.table_cache_stats());
    assert_eq!(
        d.promote_failures, 1,
        "the failed promotion is not counted: {d:?}"
    );
    assert_eq!(d.promotions, 0, "{d:?}");
    // Later accesses: no retry.
    let a = db.table_cache_stats();
    let m = fs.mark();
    let (lo, hi) = s.range_of(&tb);
    for i in (lo..hi).step_by(((hi - lo) / 50).max(1) as usize) {
        get_ok(s, &db, i, "a get after the failed promotion");
    }
    let d = delta(&a, &db.table_cache_stats());
    let cl = classify(std::slice::from_ref(&tb), &fs.since(m));
    assert!(
        cl.regions == 0 && d.region_bytes == 0 && d.full_loads == 0 && d.promotions == 0,
        "table {b}: the failed promotion was retried: {cl:?}; {d:?}"
    );
    assert_eq!(charges(&db)[&b].form, TableForm::Shell, "table {b}");
    assert_eq!(d.promote_failures, 0, "{d:?}");
}

// ---------------------------------------------------------------------------
// The exact charge decides

/// Keys of the fixture, in periods of 65 short keys (16 B) then 3 long ones (1,000
/// B), about 4.3 KB a period with 4 B values. The mean key is about 60 B, but most
/// frames end with a long key, which the index holds.
fn f3_key(i: u64) -> Vec<u8> {
    let (p, j) = (i / 68, i % 68);
    if j < 65 {
        format!("{p:08}a{j:07}").into_bytes()
    } else {
        let mut k = format!("{p:08}b{j:07}").into_bytes();
        k.resize(1000, b'.');
        k
    }
}

fn f3_store() -> &'static Store {
    static S: std::sync::OnceLock<Store> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let periods = 700;
        let s = build("f3", periods * 68, f3_key, 4, 1 << 20, false);
        assert!(
            s.tables.len() >= 2,
            "f3: fixture: {} tables",
            s.tables.len()
        );
        s
    })
}

/// A table whose charge does not fit is not Full, at open and when it is promoted,
/// whatever its estimate says. The limits go from the shells alone up to where the
/// first table fits with room to spare.
#[test]
fn f3_a_table_is_full_only_if_its_charge_fits() {
    let s = f3_store();
    let full = full_charges(s);
    let staging = Cache::Warm.staging();
    let shells = s.shell_sum_each();
    let most = *full.values().max().unwrap();
    let (mut whole, mut promoted) = (0, 0);
    for step in 0..=24 {
        let limit = staging + shells + most * step / 16;
        let (db, _fs) = s.open(Share::Bytes(limit), Cache::Warm);
        db.check_table_cache().unwrap();
        let at = |what: &str| {
            let (u, st) = (db.memory_usage(), db.table_cache_stats());
            let ctx = format!("limit {limit} B, {what}: {:?}; {st:?}", u.metadata);
            assert!(u.metadata.live <= limit + READER, "over: {ctx}");
            assert_eq!(u.over, u.metadata.live > limit, "{ctx}");
            assert!(st.evicted == 0 && st.demotions == 0, "evicted: {ctx}");
            for c in db.table_charges() {
                // The estimate of a shell is never less than what it takes Full.
                assert!(c.wanted >= full[&c.number], "estimate of {c:?}: {ctx}");
            }
            unpinned_full(&db).len()
        };
        let opened = at("after open");
        whole += opened;
        for t in &s.tables {
            get_ok(s, &db, key_in(s, t.number), "a get");
            db.promote_table(t.number).unwrap();
            promoted += at("after a promotion").saturating_sub(opened);
        }
        if step == 0 {
            assert_eq!(
                at("at the end"),
                0,
                "a table is Full in the room of the shells"
            );
        }
        db.close().unwrap();
    }
    assert!(whole > 0, "fixture: no table was Full at open");
    eprintln!("{whole} tables Full after open, {promoted} promoted");
}
