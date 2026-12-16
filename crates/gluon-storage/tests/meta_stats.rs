//! Slice 050, acceptance 8 (item G): **every new `TableCacheStats` counter
//! equals what the logged reads and the scripted scenario imply.**
//!
//! The scenario (small fixture, `LogFs` logging every table read):
//!
//! - **Open at an unlimited share:** every table Full: `full` = tables,
//!   `full_loads` = tables = logged region reads, `region_bytes` = their
//!   bytes, `shells` = `shell_loads` = 0, `opened` = logged tail reads.
//! - **Open at 2×:** `full + shells` = tables; `full_loads` = logged
//!   region reads, `region_bytes` = their bytes; `shell_loads` = `shells`;
//!   `opened` = `full_loads + shell_loads` = logged tail reads. (Slice
//!   058: the share is the 2x share raised to give the hooks' promotion
//!   its `limit / 16` margin, staging slots included; the open takes the
//!   2x share's forms: `two_x_with_promotion_room`.)
//! - **Gets** of present keys (8 MiB cache): `meta_page_reads` = logged
//!   4 KiB metadata page reads; `meta_page_reads + meta_page_hits` = the
//!   pages the walks probe (`index_levels - 1 + planes` a get on a shell,
//!   none on a Full table); a repeat of the same gets: all hits, no reads.
//! - **The hooks:** `demote_table` counts one demotion and reads nothing;
//!   `promote_table` counts one promotion and one Full load, with one
//!   logged region read of `region_bytes`.
//! - **Below the shells:** each load of a shell is one logged tail read
//!   and one `shell_loads`; each shell evicted one `shell_evictions`.
//! - **Gauges** in a read-only run: `full = full_loads - demotions`,
//!   `shells = shell_loads + demotions - promotions - shell_evictions`.
//!
//! Not settled by the spec (so not asserted): whether a promotion counts
//! in `opened` ("one per load of either form").
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test meta_stats`.

mod meta_util;

use gluon_storage::table_cache::{TableCacheStats, TableForm};

use meta_util::named::{key_in, shells, unpinned_full};
use meta_util::*;

/// The gauges against the counters, in a run with no table installed or
/// deleted.
#[track_caller]
fn gauges_balance(st: &TableCacheStats, ctx: &str) {
    assert_eq!(st.full, st.full_loads - st.demotions, "{ctx}: full; {st:?}");
    assert_eq!(
        st.shells,
        st.shell_loads + st.demotions - st.promotions - st.shell_evictions,
        "{ctx}: shells; {st:?}"
    );
}

#[test]
fn open_unlimited_counts_full_loads() {
    let s = small();
    let (db, fs) = s.open(Share::Unlimited, Cache::Warm);
    db.check_table_cache().unwrap();
    let st = db.table_cache_stats();
    let log = classify(&s.tables, &fs.since(0));
    let n = s.tables.len() as u64;
    assert_eq!(st.full, n, "{st:?}");
    assert_eq!(st.shells, 0, "{st:?}");
    assert_eq!(st.full_loads, n, "{st:?}");
    assert_eq!(st.full_loads, log.regions, "{st:?}; logged {log:?}");
    assert_eq!(st.region_bytes, log.region_bytes, "{st:?}; logged {log:?}");
    assert_eq!(st.shell_loads, 0, "{st:?}");
    assert_eq!(st.opened, log.tails, "{st:?}; logged {log:?}");
    assert_eq!(st.meta_page_reads + st.meta_page_hits, 0, "{st:?}");
    gauges_balance(&st, "unlimited");
}

/// The share of [`scripted_scenario_at_two_x`] (slice 058), and the forms
/// the tables take at the 2x share (`M / 2` plus the staging slots `S`):
/// the 2x share, raised if need be to the smallest limit `L` that leaves
/// the promotion of a demoted Full table its margin.
///
/// F2 promotes a shell when `live + wanted <= L - L/16 + shell`, the
/// shell's charge counted as free. After the scenario's demotion `live`
/// is `S`, plus `P` (the tables' charges at the open), less the victim's
/// Full charge plus its shell charge, and `wanted` is the victim's Full
/// charge: so the promotion fits when `L - L/16 >= S + P`, which
/// `L = ceil(16 (S + P) / 15)` meets. The margin is of the whole share,
/// the staging slots included, so at the plain 2x share it is `S / 16`
/// (16 KiB) larger than before slice 058 and the promotion does not fit.
/// (Raising the share by `ceil(S / 15)` instead, which gives the
/// promotion the room it had before slice 058, gives the open that much
/// more room too, and another table loads Full there.) The scenario
/// asserts that its open takes these forms.
fn two_x_with_promotion_room(s: &Store) -> (u64, Vec<(u64, TableForm)>) {
    let (db, _fs) = s.open(Share::TwoX, Cache::Warm);
    db.check_table_cache().unwrap();
    let cs = db.table_charges();
    db.close().unwrap();
    let p: u64 = cs.iter().map(|c| c.charge).sum();
    let staging = Cache::Warm.staging();
    let two_x = s.limit(Share::TwoX, Cache::Warm).unwrap();
    let limit = two_x.max((16 * (staging + p)).div_ceil(15));
    (limit, cs.iter().map(|c| (c.number, c.form)).collect())
}

#[test]
fn scripted_scenario_at_two_x() {
    let s = small();
    let (limit, forms) = two_x_with_promotion_room(s);
    let (db, fs) = s.open(Share::Bytes(limit), Cache::Warm);
    db.check_table_cache().unwrap();
    let n = s.tables.len() as u64;
    let at_open: Vec<(u64, TableForm)> = db
        .table_charges()
        .iter()
        .map(|c| (c.number, c.form))
        .collect();
    assert_eq!(
        at_open, forms,
        "fixture: the open at {limit} B does not take the forms of the 2x share"
    );

    // Open.
    let st = db.table_cache_stats();
    let log = classify(&s.tables, &fs.since(0));
    assert_eq!(st.full + st.shells, n, "open: {st:?}");
    assert!(st.full > 0 && st.shells > 0, "fixture: open at 2x: {st:?}");
    assert_eq!(st.full_loads, log.regions, "open: {st:?}; logged {log:?}");
    assert_eq!(
        st.region_bytes, log.region_bytes,
        "open: {st:?}; logged {log:?}"
    );
    assert_eq!(st.shell_loads, st.shells, "open: {st:?}");
    assert_eq!(st.opened, st.full_loads + st.shell_loads, "open: {st:?}");
    assert_eq!(st.opened, log.tails, "open: {st:?}; logged {log:?}");
    assert_eq!(log.odd_meta, 0, "open: {log:?}");
    gauges_balance(&st, "open");

    // Gets of present keys, then the same again.
    let cs = charges(&db);
    let keys = uniform(s, 0x57A7, 2_000);
    let probes: u64 = keys
        .iter()
        .map(|&i| {
            let t = s.table_of(i);
            if cs[&t.number].form == TableForm::Shell {
                t.meta_pages_per_get()
            } else {
                0
            }
        })
        .sum();
    assert!(probes > 0, "fixture: no get on a shell");
    for pass in 0..2 {
        let a = db.table_cache_stats();
        let m = fs.mark();
        for &i in &keys {
            get_ok(s, &db, i, &format!("pass {pass}"));
        }
        let d = delta(&a, &db.table_cache_stats());
        let log = classify(&s.tables, &fs.since(m));
        assert_eq!(
            d.meta_page_reads, log.meta_pages,
            "pass {pass}: {d:?}; logged {log:?}"
        );
        assert_eq!(
            d.meta_page_reads + d.meta_page_hits,
            probes,
            "pass {pass}: metadata page probes; {d:?}"
        );
        assert_eq!(
            d.opened + d.full_loads + d.shell_loads,
            0,
            "pass {pass}: {d:?}"
        );
        assert_eq!(log.tails + log.regions, 0, "pass {pass}: {log:?}");
        if pass == 1 {
            assert_eq!(d.meta_page_reads, 0, "the repeat pass read pages: {d:?}");
        }
    }

    // Demote one Full table: no I/O.
    let victim = unpinned_full(&db)[0];
    let a = db.table_cache_stats();
    let m = fs.mark();
    assert!(db.demote_table(victim).unwrap());
    let d = delta(&a, &db.table_cache_stats());
    assert_eq!(fs.since(m).len(), 0, "a demotion read the file");
    assert_eq!(
        (d.demotions, d.promotions, d.full_loads),
        (1, 0, 0),
        "demote: {d:?}"
    );
    assert_eq!(
        (d.full, d.shells),
        (a.full - 1, a.shells + 1),
        "demote: {d:?}"
    );

    // Promote it back: one region read.
    let a = db.table_cache_stats();
    let m = fs.mark();
    assert!(
        db.promote_table(victim).unwrap(),
        "the promotion after a demotion declined"
    );
    let d = delta(&a, &db.table_cache_stats());
    let log = classify(&s.tables, &fs.since(m));
    assert_eq!(
        (d.promotions, d.demotions, d.full_loads),
        (1, 0, 1),
        "promote: {d:?}"
    );
    assert_eq!(log.regions, 1, "promote: {log:?}");
    assert_eq!(d.region_bytes, log.region_bytes, "promote: {d:?}; {log:?}");
    assert_eq!(
        (d.full, d.shells),
        (a.full + 1, a.shells - 1),
        "promote: {d:?}"
    );
    gauges_balance(&db.table_cache_stats(), "after the hooks");
    assert_eq!(db.table_cache_stats().shell_evictions, 0);
    db.close().unwrap();
}

#[test]
fn below_the_shells_counts_shell_loads_and_evictions() {
    let s = small();
    let (db, fs) = s.open(Share::BelowShells, Cache::Warm);
    let a = db.table_cache_stats();
    let m = fs.mark();
    // Round robin over the tables: each get loads a shell another evicted.
    for round in 0..5 {
        for t in &s.tables {
            get_ok(s, &db, key_in(s, t.number), &format!("round {round}"));
        }
    }
    let b = db.table_cache_stats();
    let d = delta(&a, &b);
    let log = classify(&s.tables, &fs.since(m));
    assert!(d.shell_loads > 0 && d.shell_evictions > 0, "{d:?}");
    assert_eq!(d.full_loads + d.promotions + d.demotions, 0, "{d:?}");
    assert_eq!(d.shell_loads, log.tails, "{d:?}; logged {log:?}");
    assert_eq!(d.opened, d.shell_loads, "{d:?}");
    assert_eq!(log.regions, 0, "{log:?}");
    assert_eq!(b.full, 0, "{b:?}");
    assert_eq!(b.shells as usize, shells(&db).len(), "{b:?}");
    gauges_balance(&b, "below the shells");
    let u = db.memory_usage();
    // Slice 058: `metadata_wanted` is the tables'; the limit holds the
    // staging slots on top of them.
    let staging = Cache::Warm.staging();
    assert!(
        u.metadata_wanted > u.metadata.limit - staging,
        "metadata_wanted {} B is not above the limit {} B less the staging slots {staging} B \
         while paging",
        u.metadata_wanted,
        u.metadata.limit
    );
}

#[test]
fn shell_pages_are_cached_as_meta() {
    meta_util::named::shell_pages_are_cached_as_meta();
}
