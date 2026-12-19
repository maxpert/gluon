//! Slice 043, maintainer ruling 2 (implementer tests): **a deleted
//! table's cached pages leave the block cache**, their charges released.
//!
//! Without that, at `key_page_share` 100, the protected key pages of
//! tables a compaction deleted kept their protection until other key pages
//! displaced them: a cache filled with them bypassed every run page, so a
//! store that compacts stopped caching values.
//!
//! - **Dead key pages give their room back:** at share 100 (explicit since
//!   slice 061 made the default 50), every group's
//!   key page of a table is read until the cache holds nothing else (all
//!   protected); the store compacts, deleting that table; then `get`s of
//!   run values of the new table, twice. The second pass must read nothing
//!   (run pages cached), the deleted tables must have no page left, and
//!   the protected charge must be the live tables' alone.
//! - **Readers during deletions:** 4 threads of `get`, `multi_get` and
//!   scans, checked against the model, while the writer rewrites keys,
//!   flushes and compacts (each compaction deletes its inputs). At
//!   quiescence the charge is the resident pages', and no deleted table has
//!   a page left.

mod g3c_util;
mod g3d_util;
mod g4_util;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};

use gluon_storage::Db;
use gluon_storage::fs::Fs;

use g3c_util::show;
use g4_util::*;

const CACHE: u64 = 512 << 10;

/// [`read_opts`] at an explicit `key_page_share` of 100, the share this
/// target was written for (slice 043's default; slice 061 made the default
/// 50, which `kps_default.rs` tests).
fn opts_at_full_share(cache: u64) -> gluon_storage::Options {
    let mut o = read_opts(cache);
    o.key_page_share = 100;
    o
}

/// The table numbers in the store's directory.
fn table_numbers(s: &Store) -> BTreeSet<u64> {
    s.sim
        .list(g3c_util::dir())
        .unwrap()
        .iter()
        .filter_map(|n| n.strip_suffix(".gtb"))
        .filter_map(|h| u64::from_str_radix(h, 16).ok())
        .collect()
}

/// Rewrites every `step`th key with its own value (the model is
/// unchanged) and flushes: an L0 table overlapping the others, so the next
/// `compact_all` rewrites (and deletes) every table.
fn rewrite_and_flush(db: &Db, s: &Store, step: usize, ctx: &str) {
    for k in s.keys.iter().step_by(step) {
        if let Some(v) = s.model.get(k) {
            db.put(k, v).unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
        }
    }
    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
}

/// `get(key)` checked against the model; the table reads it made, of any
/// table (`get_logged` counts the first table's only).
fn get_reads(db: &Db, log: &g3d_util::LogFs, s: &Store, key: &[u8], ctx: &str) -> usize {
    log.take();
    let got = db
        .get(key)
        .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(key)));
    assert!(
        got.as_ref() == s.model.get(key),
        "{ctx}: get {}: not the model's",
        show(key)
    );
    log.take().len()
}

/// Live tables' protected charge, the deleted tables' pages.
fn check_only_live(db: &Db, s: &Store, dead: &BTreeSet<u64>, ctx: &str) {
    let live = table_numbers(s);
    for n in dead.difference(&live) {
        assert_eq!(
            db.cache_usage_of_table(*n),
            (0, 0),
            "{ctx}: deleted table {n:x} still has (entries, protected bytes) in the cache"
        );
    }
    let live_protected: u64 = live.iter().map(|&n| db.cache_usage_of_table(n).1).sum();
    assert_eq!(
        db.cache_protected_usage(),
        live_protected,
        "{ctx}: protected bytes are not the live tables' ({live:x?})"
    );
}

#[test]
fn a_compactions_dead_key_pages_leave_the_cache_and_run_pages_are_cached_again() {
    let ctx = "erase";
    let s = Store::build(ctx, &[Region::new("a", 6_000, quarter_runs)]);
    let cap = capacity_pages(CACHE);
    let groups: Vec<u32> = (0..s.geo.groups())
        .filter(|&o| s.run_pages(o) > 0)
        .collect();
    assert!(
        groups.len() as u64 > cap,
        "{ctx}: test bug: {} key pages with runs do not fill {cap} pages",
        groups.len()
    );
    let (db, log) = s.open(opts_at_full_share(CACHE), ctx);

    // 1. The cache full of protected key pages (share 100, explicit).
    let keys = inline_key_per_group(&s, &groups, usize::MAX);
    for _ in 0..2 {
        for k in &keys {
            get_logged(&db, &log, &s, k, ctx);
        }
    }
    assert_eq!(
        db.cache_entries(),
        cap,
        "{ctx}: test bug: the cache is not full"
    );
    assert_eq!(
        db.cache_protected_usage(),
        cap * PAGE_COST,
        "{ctx}: test bug: the cache is not all protected key pages"
    );

    // 2. Compact: every table so far is rewritten and deleted.
    let before = table_numbers(&s);
    rewrite_and_flush(&db, &s, 97, ctx);
    let dead: BTreeSet<u64> = table_numbers(&s);
    db.compact_all()
        .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
    let after = table_numbers(&s);
    assert!(
        dead.iter().all(|n| !after.contains(n)) && before.is_subset(&dead),
        "{ctx}: test bug: tables {dead:x?} not all deleted ({after:x?} remain)"
    );
    assert_charge(&db, CACHE, ctx);

    // 3. Run values of the new table, twice: the second pass is all hits.
    let run_keys: Vec<Vec<u8>> = groups
        .iter()
        .step_by(4)
        .filter_map(|&o| {
            s.keys_of(o)
                .into_iter()
                .find(|k| s.model.contains_key(k) && !s.inline(k))
        })
        .take(40)
        .collect();
    assert!(
        run_keys.len() >= 30,
        "{ctx}: test bug: {} run keys",
        run_keys.len()
    );
    let mut first = 0;
    for k in &run_keys {
        first += get_reads(&db, &log, &s, k, ctx);
    }
    assert!(first > 0, "{ctx}: test bug: the first pass read nothing");
    let mut missed = Vec::new();
    for k in &run_keys {
        if get_reads(&db, &log, &s, k, ctx) > 0 {
            missed.push(show(k));
        }
    }
    assert!(
        missed.is_empty(),
        "{ctx}: {} of {} run-value gets read again on the second pass (their pages were \
         not cached: {} B protected, {} entries, of {cap} pages): {missed:?}",
        missed.len(),
        run_keys.len(),
        db.cache_protected_usage(),
        db.cache_entries()
    );

    // 4. Only live tables' pages, protected or not.
    check_only_live(&db, &s, &dead, ctx);
    assert_charge(&db, CACHE, &format!("{ctx}: at the end"));
    g3c_util::check_gets(&db, &s.model, &s.keys, &format!("{ctx}: every key"));
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

#[test]
fn readers_stay_correct_while_compactions_delete_their_tables() {
    const READERS: usize = 4;
    let s = Store::build(
        "erase-concurrent",
        &[
            Region::new("a", 3_000, quarter_runs),
            Region::new("b", 1_500, mixed),
            Region::new("c", 800, all_run),
        ],
    );
    for seed in g4_seeds(2) {
        let ctx = format!("erase-concurrent, seed {seed}");
        let (db, _log) = s.open(read_opts(CACHE), &ctx);
        let stop = AtomicBool::new(false);
        let mut dead = BTreeSet::new();
        std::thread::scope(|sc| {
            for t in 0..READERS {
                let (db, s, stop, ctx) = (&db, &s, &stop, &ctx);
                sc.spawn(move || {
                    let mut rng = Rng::new(seed * 100 + t as u64);
                    let n = s.keys.len() as u64;
                    let mut op = 0u64;
                    // At least 500 ops, and on until the writer is done.
                    while op < 500 || !stop.load(Ordering::Acquire) {
                        let ctx = format!("{ctx}, reader {t}, op {op}");
                        let k = s.keys[rng.below(n) as usize].clone();
                        match rng.below(10) {
                            0..=5 => {
                                let got = db.get(&k).unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
                                assert!(
                                    got.as_ref() == s.model.get(&k),
                                    "{ctx}: get {}: not the model's",
                                    show(&k)
                                );
                            }
                            6 | 7 => {
                                let batch: Vec<Vec<u8>> = (0..1 + rng.below(16))
                                    .map(|_| s.keys[rng.below(n) as usize].clone())
                                    .collect();
                                g3c_util::check_multi_get(db, &s.model, &batch, &ctx);
                            }
                            _ => {
                                let limit = 1 + rng.below(300) as usize;
                                g3c_util::check_scan(db, &s.model, &k, None, limit, &ctx);
                            }
                        }
                        op += 1;
                    }
                });
            }
            for round in 0..3 {
                let ctx = format!("{ctx}, round {round}");
                rewrite_and_flush(&db, &s, 7 + round, &ctx);
                dead.extend(table_numbers(&s));
                db.compact_all()
                    .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
            }
            stop.store(true, Ordering::Release);
        });
        assert_charge(&db, CACHE, &format!("{ctx}: at quiescence"));
        check_only_live(&db, &s, &dead, &format!("{ctx}: at quiescence"));
        g3c_util::check_gets(&db, &s.model, &s.keys, &format!("{ctx}: after"));
        assert_charge(&db, CACHE, &format!("{ctx}: at the end"));
        db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    }
}
