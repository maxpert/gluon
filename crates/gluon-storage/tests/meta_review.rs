//! Slice 050 review rulings, red tests.
//!
//! - **F1:** a compaction output loaded at `register` is verified whole
//!   (every filter and index page, and the whole-tree rules), whatever form
//!   it is then held in. An output with a damaged filter page, and
//!   separately a damaged (non-root) index page, at a share so small that
//!   outputs load as shells: the compaction fails with `Corruption`, the
//!   inputs stay on disk, and every key reads its value (a fresh open of
//!   the same files). The damage is injected by `LogFs::damage_new`: a
//!   table file numbered above the inputs, opened once written and synced,
//!   gets one bit of that page flipped in every read through the wrapper
//!   (the bytes on disk are unchanged).
//! - **F2:** a failed promotion is counted (`promote_failures`) and not
//!   retried. The promotion's region read fails once (`LogFs::fail_once`):
//!   `promote_failures` is 1, the get returns the right value, and later
//!   gets on the table read no region (`region_bytes` and the logged region
//!   reads unchanged).
//! - **F3:** a Full form is installed only if its exact charge fits (F1:
//!   without eviction; a promotion: with the `limit / 16` margin). Long
//!   keys make the exact charge exceed `full_estimate` (level 0's keys):
//!   at a share where the estimate fits and the exact charge does not, the
//!   store is within its share and not `over` after open (with no eviction
//!   or demotion) and after a promotion attempt.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test meta_review`.

mod meta_util;

use std::sync::Arc;

use gluon_storage::WriteBatch;
use gluon_storage::db::Background;
use gluon_storage::table_cache::TableForm;

use meta_util::named::{key_in, shells, unpinned_full};
use meta_util::*;

// ---------------------------------------------------------------------------
// F1

/// Keys of the F1 store.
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
// F2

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
// F3

/// The long-key store's tables in key order (the order open loads them),
/// with each one's shell estimate (`wanted`), its exact Full charge, and
/// the shell charge.
fn f3_shape() -> (&'static Store, Vec<(TableInfo, u64, u64)>, u64) {
    let s = long();
    let (db, _fs) = s.open(Share::ShellsOnly, Cache::Warm);
    db.check_table_cache().unwrap();
    let cs = charges(&db);
    db.close().unwrap();
    let exact = full_charges(s);
    let mut order: Vec<&TableInfo> = s.tables.iter().collect();
    order.sort_by(|a, b| a.smallest.cmp(&b.smallest));
    let rows: Vec<(TableInfo, u64, u64)> = order
        .into_iter()
        .map(|t| {
            let c = &cs[&t.number];
            assert_eq!(
                c.form,
                TableForm::Shell,
                "fixture: {c:?} at the shells-only share"
            );
            (t.clone(), c.wanted, exact[&t.number])
        })
        .collect();
    for (t, est, ex) in &rows {
        assert!(
            ex > est,
            "fixture: table {}: exact Full charge {ex} B not above its estimate {est} B",
            t.number
        );
    }
    (s, rows, shell_charge(s))
}

/// F1 at open: the first table's estimate fits with the reserve for the
/// others, its exact charge does not.
#[test]
fn f3_open_installs_full_only_if_the_exact_charge_fits() {
    let (s, rows, sc) = f3_shape();
    let n = rows.len() as u64;
    let (t0, est, ex) = &rows[0];
    let limit = est + (n - 1) * sc + (ex - est) / 2;
    let ctx = format!(
        "table {} (first): estimate {est} B, exact {ex} B; {n} tables, shell {sc} B, limit \
         {limit} B",
        t0.number
    );
    let (db, _fs) = s.open(Share::Bytes(limit), Cache::Warm);
    db.check_table_cache().unwrap();
    let u = db.memory_usage();
    let st = db.table_cache_stats();
    let form = charges(&db).get(&t0.number).map(|c| c.form);
    assert!(
        u.metadata.live <= limit && !u.over,
        "{ctx}: after open: live {} B, over {} (first table {form:?}); {st:?}",
        u.metadata.live,
        u.over
    );
    assert!(
        st.evicted == 0 && st.demotions == 0,
        "{ctx}: open evicted or demoted (first table {form:?}): {st:?}"
    );
    db.close().unwrap();
}

/// A promotion whose estimate fits with the `limit / 16` margin and whose
/// exact charge does not: the table stays a shell, within the share.
#[test]
fn f3_a_promotion_installs_full_only_if_the_exact_charge_fits() {
    let (s, rows, sc) = f3_shape();
    let n = rows.len() as u64;
    assert!(n >= 2, "fixture: {n} tables");
    // Not the first table (open may pin what it loads first): the one
    // whose estimate misses most.
    let (t, est, ex) = rows[1..]
        .iter()
        .max_by_key(|(_, est, ex)| ex - est)
        .unwrap()
        .clone();
    let base = (n - 1) * sc;
    let limit = ((base + est) * 16).div_ceil(15) + 16;
    let ctx = format!(
        "table {}: estimate {est} B, exact {ex} B; {n} tables, shell {sc} B, limit {limit} B \
         (limit/16 {} B)",
        t.number,
        limit / 16
    );
    assert!(
        base + ex > limit,
        "{ctx}: fixture: the exact charge fits, so the case tests nothing"
    );
    let (db, _fs) = s.open(Share::Bytes(limit), Cache::Warm);
    db.check_table_cache().unwrap();
    // Every table a shell, so the promotion has its room.
    for (u, _, _) in &rows {
        if charges(&db)
            .get(&u.number)
            .is_some_and(|c| c.form == TableForm::Full)
        {
            db.demote_table(u.number).unwrap();
        }
    }
    let (lo, hi) = s.range_of(&t);
    for i in (lo..hi).step_by(((hi - lo) / 20).max(1) as usize) {
        get_ok(s, &db, i, &ctx);
    }
    let _ = db.promote_table(t.number).unwrap();
    let u = db.memory_usage();
    let st = db.table_cache_stats();
    let form = charges(&db).get(&t.number).map(|c| c.form);
    assert!(
        u.metadata.live <= limit && !u.over,
        "{ctx}: after the promotion attempt: live {} B, over {} (table {form:?}); {st:?}",
        u.metadata.live,
        u.over
    );
    db.close().unwrap();
}
