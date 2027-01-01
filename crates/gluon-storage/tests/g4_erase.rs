//! **A deleted table's cached entries leave the block cache**, their charges
//! released.
//!
//! - **Dead entries give their room back:** every row of a table is read until its
//!   entries fill the cache; the store compacts, deleting that table; then rows of
//!   the new table are read twice. The second pass must read nothing, and the
//!   deleted tables must have no entry left.
//! - **Readers during deletions:** 4 threads of `get`, `multi_get` and
//!   scans, checked against the model, while the writer rewrites keys,
//!   flushes and compacts (each compaction deletes its inputs). At
//!   quiescence the charge is the resident pages', and no deleted table has
//!   a page left.

mod g3c_util;
mod g4_util;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};

use gluon_storage::Db;
use gluon_storage::fs::Fs;

use g3c_util::show;
use g4_util::*;

const CACHE: u64 = 512 << 10;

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

/// `get(key)` checked against the model; the table reads it made.
fn get_reads(db: &Db, log: &LogFs, s: &Store, key: &[u8], ctx: &str) -> usize {
    log.take_log();
    let got = db
        .get(key)
        .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(key)));
    assert!(
        got.as_ref() == s.model.get(key),
        "{ctx}: get {}: not the model's",
        show(key)
    );
    log.take_log().len()
}

/// No entry of a table that is gone: those of the live tables are all.
fn check_only_live(db: &Db, s: &Store, dead: &BTreeSet<u64>, ctx: &str) {
    let live = table_numbers(s);
    for n in dead.difference(&live) {
        assert_eq!(
            db.cache_entries_of_table(*n),
            0,
            "{ctx}: entries of the deleted table {n:x}"
        );
    }
    let entries: u64 = live.iter().map(|&n| db.cache_entries_of_table(n)).sum();
    assert_eq!(
        db.cache_entries(),
        entries,
        "{ctx}: entries of the live tables"
    );
}

#[test]
fn a_compactions_dead_entries_leave_the_cache_and_new_ones_are_cached() {
    let ctx = "erase";
    let s = Store::build(ctx, &[Region::new("a", 6_000, quarter_long)]);
    let (db, log) = s.open(read_opts(CACHE), ctx);

    // 1. The cache full of the entries of one table.
    for _ in 0..2 {
        for k in &s.keys {
            get_logged(&db, &log, &s, k, ctx);
        }
    }
    let full = db.cache_usage();
    assert!(full * 10 > CACHE * 8, "{ctx}: test bug: {full} B cached");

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
    check_only_live(&db, &s, &dead, ctx);
    assert_charge(&db, CACHE, ctx);

    // 3. Rows of the new table, twice: the second pass is all hits.
    let some: Vec<_> = s.keys.iter().step_by(150).collect();
    let pass = || -> usize { some.iter().map(|k| get_reads(&db, &log, &s, k, ctx)).sum() };
    assert!(pass() > 0, "{ctx}: test bug: the first pass read nothing");
    assert_eq!(pass(), 0, "{ctx}: reads of the second pass");

    // 4. Only live tables' entries.
    check_only_live(&db, &s, &dead, ctx);
    g3c_util::check_gets(&db, &s.model, &s.keys, &format!("{ctx}: every key"));
    assert_charge(&db, CACHE, &format!("{ctx}: at the end"));
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

#[test]
fn readers_stay_correct_while_compactions_delete_their_tables() {
    const READERS: usize = 4;
    let s = Store::build(
        "erase-concurrent",
        &[
            Region::new("a", 3_000, quarter_long),
            Region::new("b", 1_500, mixed),
            Region::new("c", 800, all_long),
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
