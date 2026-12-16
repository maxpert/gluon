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
//!   `opened` = `full_loads + shell_loads` = logged tail reads.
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

#[test]
fn scripted_scenario_at_two_x() {
    let s = small();
    let (db, fs) = s.open(Share::TwoX, Cache::Warm);
    db.check_table_cache().unwrap();
    let n = s.tables.len() as u64;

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
