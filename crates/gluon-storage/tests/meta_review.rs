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
//!   16` margin). Mostly short keys with runs of long ones at key page ends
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

/// Keys of the exact-charge fixture, in periods of 65 short keys (16 B) then
/// 3 long ones (1,000 B), about 4.3 KB a period with 4 B values: a little
/// more than a key page, so most key pages end inside a run of long keys. The
/// mean key (what `full_estimate` sizes level 0's key buffer by) is about 60
/// B; level 0 holds each key page's last key, most of them 1,000 B.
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

/// One table of the exact-charge store, in key order (the order open loads
/// them).
#[derive(Debug, Clone)]
struct Row {
    t: TableInfo,
    /// Its shell charge.
    shell: u64,
    /// `full_estimate` (its shell's `wanted`).
    est: u64,
    /// Its Full charge.
    exact: u64,
}

fn f3_shape() -> (&'static Store, Vec<Row>) {
    let s = f3_store();
    // Every table a shell: 1 KiB above the shells, below any estimate (plus
    // the staging slots, charged at open before the tables).
    let limit = Cache::Warm.staging() + s.shell_sum_each() + KIB;
    let (db, _fs) = s.open(Share::Bytes(limit), Cache::Warm);
    db.check_table_cache().unwrap();
    let cs = charges(&db);
    db.close().unwrap();
    let exact = full_charges(s);
    let mut order: Vec<&TableInfo> = s.tables.iter().collect();
    order.sort_by(|a, b| a.smallest.cmp(&b.smallest));
    let rows: Vec<Row> = order
        .into_iter()
        .map(|t| {
            let c = &cs[&t.number];
            assert_eq!(
                c.form,
                TableForm::Shell,
                "fixture: {c:?} at the shells' share"
            );
            Row {
                t: t.clone(),
                shell: c.charge,
                est: c.wanted,
                exact: exact[&t.number],
            }
        })
        .collect();
    for r in &rows {
        eprintln!(
            "f3: table {}: {} key pages, shell {} B, estimate {} B, exact {} B",
            r.t.number, r.t.key_pages, r.shell, r.est, r.exact
        );
    }
    (s, rows)
}

/// At open: the first table's estimate fits with the reserve for the others,
/// its exact charge does not.
#[test]
fn f3_open_installs_full_only_if_the_exact_charge_fits() {
    let (s, rows) = f3_shape();
    let n = rows.len() as u64;
    let r0 = &rows[0];
    assert!(
        r0.exact > r0.est,
        "fixture: table {}: exact {} B not above the estimate {} B",
        r0.t.number,
        r0.exact,
        r0.est
    );
    // The share holds the staging slots on top.
    let staging = Cache::Warm.staging();
    let limit = staging + r0.est + (n - 1) * r0.shell + (r0.exact - r0.est) / 2;
    let ctx = format!(
        "table {} (first): estimate {} B, exact {} B; {n} tables, shell {} B, staging \
         {staging} B, limit {limit} B",
        r0.t.number, r0.est, r0.exact, r0.shell
    );
    let (db, _fs) = s.open(Share::Bytes(limit), Cache::Warm);
    db.check_table_cache().unwrap();
    let u = db.memory_usage();
    let st = db.table_cache_stats();
    let form = charges(&db).get(&r0.t.number).map(|c| c.form);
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
///
/// The limit (from the fixture's measured charges): the first table's
/// exact charge, every other table's shell charge, and one more shell's
/// worth. So open loads the first table Full (its exact charge fits with
/// the reserve) and every other as a plain shell (no estimate fits the
/// room left), whose `wanted` is its estimate. The first table is demoted;
/// gets on the target `T` (the other table with the largest exact charge)
/// promote it: its estimate fits with the margin, its exact charge does
/// not.
#[test]
fn f3_a_promotion_installs_full_only_if_the_exact_charge_fits() {
    let (s, rows) = f3_shape();
    let r0 = &rows[0];
    let others: u64 = rows[1..].iter().map(|r| r.shell).sum();
    let max_shell = rows.iter().map(|r| r.shell).max().unwrap();
    // The share holds the staging slots on top; they are live through the
    // promotion, so they count in its room.
    let staging = Cache::Warm.staging();
    let limit = staging + r0.exact + others + max_shell;
    let shells: u64 = rows.iter().map(|r| r.shell).sum();
    let r = rows[1..].iter().max_by_key(|r| r.exact).unwrap().clone();
    let ctx = format!(
        "table {}: estimate {} B, exact {} B; first table {} exact {} B; {} tables, shells \
         {shells} B, staging {staging} B, limit {limit} B (limit/16 {} B)",
        r.t.number,
        r.est,
        r.exact,
        r0.t.number,
        r0.exact,
        rows.len(),
        limit / 16
    );
    let room = |charge: u64| staging + shells - r.shell + charge + limit / 16;
    assert!(
        room(r.est) <= limit && room(r.exact) > limit,
        "{ctx}: fixture: the estimate must fit with the margin ({} B) and the exact charge \
         not ({} B)",
        room(r.est),
        room(r.exact)
    );
    let (db, fs) = s.open(Share::Bytes(limit), Cache::Warm);
    db.check_table_cache().unwrap();
    let cs = charges(&db);
    let first = cs.get(&r0.t.number).copied();
    assert!(
        first.is_some_and(|c| c.form == TableForm::Full && !c.pinned),
        "{ctx}: fixture: the first table after open: {first:?}, want Full and unpinned; {cs:?}"
    );
    for u in &rows[1..] {
        let c = cs.get(&u.t.number).copied();
        assert!(
            c.is_some_and(|c| c.form == TableForm::Shell && c.wanted == u.est),
            "{ctx}: fixture: table {} after open: {c:?}, want a shell wanting its estimate {} B",
            u.t.number,
            u.est
        );
    }
    assert!(
        db.demote_table(r0.t.number).unwrap(),
        "{ctx}: fixture: the first table did not demote"
    );
    let a = db.table_cache_stats();
    let m = fs.mark();
    let (lo, hi) = s.range_of(&r.t);
    for i in (lo..hi).step_by(((hi - lo) / 20).max(1) as usize) {
        get_ok(s, &db, i, &ctx);
    }
    let _ = db.promote_table(r.t.number).unwrap();
    let u = db.memory_usage();
    let st = db.table_cache_stats();
    let cl = classify(std::slice::from_ref(&r.t), &fs.since(m));
    assert!(
        cl.regions >= 1,
        "{ctx}: fixture: no promotion of table {} read its region: {cl:?}; {:?}",
        r.t.number,
        delta(&a, &st)
    );
    let form = charges(&db).get(&r.t.number).map(|c| c.form);
    assert!(
        u.metadata.live <= limit && !u.over,
        "{ctx}: after the promotion attempt: live {} B, over {} (table {form:?}); {:?}",
        u.metadata.live,
        u.over,
        delta(&a, &st)
    );
    // The exact charge does not fit with the margin: no Full form.
    assert_eq!(
        form,
        Some(TableForm::Shell),
        "{ctx}: the promotion installed Full though its exact charge does not fit with \
         the limit/16 margin (it needs {} B); {:?}",
        room(r.exact),
        delta(&a, &st)
    );
    db.close().unwrap();
}
