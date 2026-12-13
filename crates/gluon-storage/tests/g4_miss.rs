//! Slice 043, acceptance 2 and Contents 3: **after a point miss on a group
//! with runs, only the key page and the needed run pages are resident,
//! and the verification count is 1 + the needed run pages.**
//!
//! "Needed" is design 04 §2.4's: for a `get`, the run pages of the value's
//! interval (one or two for a 1,500 B value); for a `multi_get`, the pages
//! of any value of the batch. The needed pages of a key come from the
//! table itself (`g4_util::Store::needed`: `Table2::get`'s `ValueLoc`).
//!
//! - **Table level** (`Table2::get_value` through `g3d_util::CountCache`,
//!   which logs every insert): on an empty cache, a `get_value` inserts
//!   exactly the key page (`Key`) and the needed run pages (`Run`), and
//!   `table2::page_checks` grows by exactly 1 + the needed run pages. An
//!   inline value or a tombstone: the key page alone, one check.
//! - **Engine level** (`Db::get`, `Db::multi_get` on a cold 8 MiB cache,
//!   nothing evicted): each `get` of a key in a cold group adds exactly
//!   1 + needed entries (`Db::cache_entries`) and as many verifications;
//!   the same `get` again reads nothing; a `get` of another key of the
//!   group adds exactly its needed run pages that were not resident, and
//!   verifies only those. A `multi_get` adds and verifies exactly the
//!   union of its keys' key pages and needed run pages.
//!
//! The slice says a miss "still reads the group in one request" (G5
//! decides partial reads). How many requests a miss makes is not pinned
//! here: `main` reads the key page and then each needed run page, which
//! the slice text does not describe; the reads a test asserts are only
//! that a repeated `get` reads nothing.
//!
//! **On `main` these pass** (guards): the point path reads the key page
//! alone and then only the run pages the value needs, and verifies and
//! inserts just those. The slice's evidence ("a miss reads and verifies
//! the whole group") describes the scan path (`Table2Iter::fill`), not
//! `get_value`. They pin the rule against a change that reads the whole
//! group in one request and then admits or verifies pages no operation
//! asked for.

mod g3c_util;
mod g3d_util;
mod g4_util;

use std::collections::BTreeSet;

use gluon_storage::key::MAX_SEQ;
use gluon_storage::table2::page_checks;

use g3c_util::show;
use g3d_util::{CountCache, PageClass2};
use g4_util::*;

fn store() -> Store {
    fn deleted(i: usize) -> bool {
        i % 13 == 6
    }
    Store::build(
        "miss",
        &[
            Region::new("i", 800, all_inline),
            Region {
                deleted,
                ..Region::new("m", 1_500, mixed)
            },
            Region::new("r", 2_000, all_run),
        ],
    )
}

/// The pages a cold `get` of `key` must leave: its key page and its
/// needed run pages.
fn want_pages(s: &Store, key: &[u8]) -> BTreeSet<(u32, PageClass2)> {
    let o = s.group(key);
    let mut w = BTreeSet::new();
    w.insert((s.key_page(o), PageClass2::Key));
    for p in s.needed(key) {
        w.insert((p, PageClass2::Run));
    }
    w
}

/// Table level: every key of the store, each on an empty `CountCache`.
#[test]
fn a_cold_get_value_inserts_and_verifies_only_the_key_page_and_the_needed_run_pages() {
    let s = store();
    let t = &s.live.table;
    let mut straddling = 0;
    let mut runs = 0;
    for key in &s.keys {
        let ctx = format!("table level: get_value {}", show(key));
        let want = want_pages(&s, key);
        let needed = want.len() as u64 - 1;
        runs += u64::from(needed > 0);
        straddling += u64::from(needed > 1);
        let mut cache = CountCache::new();
        let mut out = Vec::new();
        let c0 = page_checks();
        let f = t
            .get_value(key, MAX_SEQ, &mut cache, &mut out)
            .unwrap_or_else(|e| panic!("{ctx}: {e}"))
            .unwrap_or_else(|| panic!("{ctx}: found nothing"));
        let checks = page_checks() - c0;
        match s.model.get(key) {
            Some(v) => assert!(out == *v, "{ctx}: a wrong value"),
            None => assert!(
                out.is_empty() && f.kind == gluon_storage::table2::ValueKind::Tombstone,
                "{ctx}: a deleted key is not a tombstone"
            ),
        }
        let got = cache.inserted();
        assert_eq!(
            got, want,
            "{ctx}: inserted pages (page, class) {got:?}, want the key page and the needed \
             run pages {want:?}"
        );
        assert_eq!(
            cache.inserts.len(),
            want.len(),
            "{ctx}: {} inserts for {} pages",
            cache.inserts.len(),
            want.len()
        );
        assert_eq!(
            checks,
            1 + needed,
            "{ctx}: {checks} page verifications, want 1 + {needed} needed run pages"
        );
    }
    assert!(
        runs > 1_000 && straddling > 100,
        "test bug: {runs} run values, {straddling} across two run pages"
    );
}

/// Engine level: `Db::get` on a cold cache, a key per group, then a
/// neighbour in the same group.
#[test]
fn a_cold_get_leaves_only_the_key_page_and_the_needed_run_pages() {
    let s = store();
    let cache = 8 << 20;
    let ctx0 = "engine get";
    let (db, log) = s.open(read_opts(cache), ctx0);
    let mut groups_with_runs = 0;
    for o in 0..s.geo.groups() {
        let keys: Vec<Vec<u8>> = s.keys_of(o);
        let first = &keys[0];
        let ctx = format!(
            "{ctx0}: group {o} ({} run pages), {}",
            s.run_pages(o),
            show(first)
        );
        groups_with_runs += u32::from(s.run_pages(o) > 0);
        let want = want_pages(&s, first);
        let (e0, c0) = (db.cache_entries(), page_checks());
        get_logged(&db, &log, &s, first, &ctx);
        let (added, checks) = (db.cache_entries() - e0, page_checks() - c0);
        assert!(
            added == want.len() as u64 && checks == want.len() as u64,
            "{ctx}: a cold get added {added} pages and ran {checks} verifications; want \
             exactly the key page and {} needed run pages ({want:?})",
            want.len() - 1
        );
        let again = get_logged(&db, &log, &s, first, &ctx);
        assert!(
            again.is_empty(),
            "{ctx}: the same get again read {again:?}: the key page or a needed run page \
             is not resident"
        );
        // A neighbour whose value is on run pages the first did not need.
        let mut resident = want.clone();
        if let Some(n) = keys.iter().find(|k| {
            s.needed(k)
                .iter()
                .all(|p| !resident.contains(&(*p, PageClass2::Run)))
                && !s.needed(k).is_empty()
        }) {
            let ctx = format!("{ctx}: neighbour {}", show(n));
            let more: Vec<u32> = s.needed(n);
            let (e0, c0) = (db.cache_entries(), page_checks());
            let reads = get_logged(&db, &log, &s, n, &ctx);
            let (added, checks) = (db.cache_entries() - e0, page_checks() - c0);
            assert!(
                added == more.len() as u64 && checks == more.len() as u64,
                "{ctx}: with the key page resident, a get of a value on run pages {more:?} \
                 added {added} pages and ran {checks} verifications; want {} of each \
                 (the run pages the first get did not need were not admitted)",
                more.len()
            );
            assert!(
                !reads.iter().any(|r| covers(r, s.key_page(o))),
                "{ctx}: the key page was read again: {reads:?}"
            );
            for p in more {
                resident.insert((p, PageClass2::Run));
            }
        }
        assert_charge(&db, cache, &ctx);
    }
    assert!(
        groups_with_runs >= 20,
        "test bug: {groups_with_runs} groups with runs"
    );
    db.close().unwrap();
}

/// Engine level: `Db::multi_get` of keys of several cold groups (two keys
/// in some groups) adds and verifies exactly the union of their key pages
/// and needed run pages.
#[test]
fn a_cold_multi_get_leaves_only_the_key_pages_and_the_needed_run_pages() {
    let s = store();
    let cache = 8 << 20;
    let groups: Vec<u32> = (0..s.geo.groups()).collect();
    for (b, chunk) in groups.chunks(5).enumerate() {
        let ctx = format!("engine multi_get, batch {b} (groups {chunk:?})");
        let (db, log) = s.open(read_opts(cache), &ctx);
        let mut batch: Vec<Vec<u8>> = Vec::new();
        for &o in chunk {
            let keys = s.keys_of(o);
            batch.push(keys[0].clone());
            if o.is_multiple_of(2) {
                batch.push(keys[keys.len() / 2].clone());
            }
        }
        let mut want = BTreeSet::new();
        for k in &batch {
            want.extend(want_pages(&s, k));
        }
        let c0 = page_checks();
        g3c_util::check_multi_get(&db, &s.model, &batch, &ctx);
        let checks = page_checks() - c0;
        let added = db.cache_entries();
        assert!(
            added == want.len() as u64 && checks == want.len() as u64,
            "{ctx}: a cold multi_get of {} keys added {added} pages and ran {checks} \
             verifications; want exactly the {} key and needed run pages {want:?}",
            batch.len(),
            want.len()
        );
        log.take();
        g3c_util::check_multi_get(&db, &s.model, &batch, &ctx);
        let again = table_reads(&log, &s.file);
        assert!(
            again.is_empty(),
            "{ctx}: the same multi_get again read {again:?}"
        );
        assert_charge(&db, cache, &ctx);
        db.close().unwrap();
    }
}
