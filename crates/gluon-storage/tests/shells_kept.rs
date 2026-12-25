//! **Shells stay loaded while evicting them would not help.**
//!
//! A table's smallest loaded form, its shell, takes about 5.5 KB. A get that
//! finds it evicted opens the file and reads its footer again. So shells of up
//! to an eighth of the metadata share are kept:
//!
//! - while an iterator holds a flushed memtable larger than the share, which no
//!   eviction can free;
//! - while pinned tables fill the share: tables are pinned for speed only where
//!   that leaves room for L0's tables and the shells.
//!
//! Shells past that part are evicted, so the memory for them does not grow with
//! the number of tables.
//!
//! Deterministic: `Inline`, one thread, a `SimFs`. Every limit is computed from
//! the charges a probe store reports.
//!
//! Run: `cargo test -p gluon-storage --release --test shells_kept`.

mod meta_util;

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use gluon_storage::table_cache::TableForm;
use gluon_storage::{Db, IterOptions, Options};

use meta_util::*;

/// Keys below L0, and in the memtable flushed to L0 (keys between them).
const N: u64 = 160_000;
const MEM: u64 = 140_000;
/// The share kept for shells is `limit / PART`.
const PART: u64 = 8;

struct Fixture {
    sim: Sim,
    /// Tables below L0.
    tables: u64,
    /// Their largest Full charge.
    full: u64,
    /// Their largest shell charge.
    shell: u64,
    /// The charge of the L0 table [`fill`] and a flush make.
    l0: u64,
}

fn opts(limit: Option<u64>) -> Options {
    let mut o = options(limit, Cache::Off);
    o.memtable_bytes = 48 << 20;
    o.max_imms = 1;
    o.table_bytes = 2 << 20;
    o
}

/// Fills the memtable with keys no table below L0 holds.
fn fill(db: &Db) {
    for i in 0..MEM {
        let k = absent_key(i * N / MEM);
        db.put(&k, &value(&k, 2, 100)).unwrap();
    }
}

fn fixture() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let sim = Sim::new();
        let db = open(Arc::new(sim.clone()), opts(None));
        for i in 0..N {
            db.put(&key(i), &value(&key(i), 1, 100)).unwrap();
        }
        db.compact_all().unwrap();
        db.close().unwrap();
        let below: Vec<u64> = tables(&sim).iter().map(|t| t.number).collect();

        // Full charges with room for all; shell charges with room for none.
        let db = open(Arc::new(sim.fork()), opts(None));
        fill(&db);
        db.flush().unwrap();
        pass(&db);
        let (mut full, mut l0) = (0, 0);
        for c in db.table_charges() {
            assert_eq!(c.form, TableForm::Full, "fixture: {c:?}");
            if below.contains(&c.number) {
                full = full.max(c.charge);
            } else {
                l0 += c.charge;
            }
        }
        db.close().unwrap();
        let db = open(Arc::new(sim.fork()), opts(Some(1)));
        db.get(&key(0)).unwrap().unwrap();
        let c = db.table_charges();
        assert!(c.iter().all(|c| c.form == TableForm::Shell), "{c:?}");
        let shell = c.iter().map(|c| c.charge).max().unwrap();
        db.close().unwrap();
        Fixture {
            sim,
            tables: below.len() as u64,
            full,
            shell,
            l0,
        }
    })
}

/// Gets over every table below L0, in key order.
fn pass(db: &Db) {
    for i in (0..N).step_by(N as usize / 200) {
        assert_eq!(db.get(&key(i)).unwrap().unwrap(), value(&key(i), 1, 100));
    }
}

fn shell_sum(db: &Db) -> u64 {
    db.table_charges()
        .iter()
        .filter(|c| c.form == TableForm::Shell)
        .map(|c| c.charge)
        .sum()
}

/// Holds L0's table, every shell and one Full table more.
fn limit_for_all_shells(f: &Fixture) -> u64 {
    let limit = f.l0 + f.tables * f.shell + f.full;
    assert!(
        f.tables * f.shell <= limit / PART && 2 * f.full <= limit / 4,
        "fixture: the shells fit their part, and two Full tables a quarter: {} tables, \
         full {}, shell {}, l0 {}",
        f.tables,
        f.full,
        f.shell,
        f.l0
    );
    limit
}

/// Three passes load no table twice after `before` was taken.
fn no_table_loads_twice(db: &Db, before: &BTreeMap<u64, u64>, ctx: &str) {
    for _ in 0..3 {
        pass(db);
    }
    let again: Vec<(u64, u64)> = db
        .table_load_counts()
        .into_iter()
        .map(|(t, n)| (t, n - before.get(&t).copied().unwrap_or(0)))
        .filter(|&(_, n)| n > 1)
        .collect();
    assert!(
        again.is_empty(),
        "{ctx}: tables loaded again and again (table, loads): {again:?}; {:?}, {:?}",
        db.memory_usage().metadata,
        db.table_cache_stats()
    );
}

/// An iterator holds the flushed memtable: far more than the share.
#[test]
fn iterator_across_a_flush_keeps_the_shells() {
    let f = fixture();
    let limit = limit_for_all_shells(f);
    let db = open(Arc::new(f.sim.fork()), opts(Some(limit)));
    pass(&db);
    fill(&db);
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek_to_first().unwrap();
    let before = db.table_load_counts();
    db.flush().unwrap();
    let u = db.memory_usage();
    assert!(u.metadata.live > 2 * limit && u.over, "fixture: {u:?}");
    no_table_loads_twice(&db, &before, "an iterator across a flush");
    drop(it);
    // The iterator gone, the next growths bring the share back within.
    pass(&db);
    let u = db.memory_usage();
    assert!(u.metadata.live <= limit && !u.over, "{u:?}");
    db.close().unwrap();
}

/// No iterator: L0's table takes most of the share, and tables pinned for
/// speed before it came must not take the rest from the shells.
#[test]
fn pinned_tables_leave_the_shells_their_part() {
    let f = fixture();
    let limit = limit_for_all_shells(f);
    let db = open(Arc::new(f.sim.fork()), opts(Some(limit)));
    pass(&db);
    fill(&db);
    let before = db.table_load_counts();
    db.flush().unwrap();
    no_table_loads_twice(&db, &before, "pinned tables fill the share");
    let u = db.memory_usage();
    assert!(u.metadata.live <= limit && !u.over, "{u:?}");
    db.close().unwrap();
}

/// More tables than the shells' part holds, under an iterator that holds the
/// share: shells are evicted, down to their part, and `live` stays within what
/// cannot be evicted, the part, and the shell just loaded.
#[test]
fn shells_past_their_part_are_evicted() {
    let f = fixture();
    // The part holds half the tables' shells.
    let limit = PART * (f.tables * f.shell / 2);
    let db = open(Arc::new(f.sim.fork()), opts(Some(limit)));
    fill(&db);
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek_to_first().unwrap();
    db.flush().unwrap();
    let start = db.table_cache_stats();
    let fixed = db.memory_usage().metadata.live - shell_sum(&db);
    assert!(fixed > limit, "fixture: {fixed} B of {limit} B");
    let mut most = 0;
    for i in (0..N).step_by(N as usize / 200) {
        db.get(&key(i)).unwrap().unwrap();
        let shells = shell_sum(&db);
        most = most.max(shells);
        assert!(
            shells <= limit / PART + f.shell,
            "{shells} B of shells, their part {} B",
            limit / PART
        );
        let live = db.memory_usage().metadata.live;
        assert!(
            live <= fixed + limit / PART + f.shell,
            "live {live} B: {fixed} B that cannot go, and a part of {} B",
            limit / PART
        );
    }
    let end = db.table_cache_stats();
    assert!(end.shell_evictions > start.shell_evictions, "{end:?}");
    assert!(most > limit / PART / 2, "the part is used: {most} B");
    drop(it);
    db.close().unwrap();
}

/// The same with no iterator and room for two shells beside L0's table: the
/// share's limit holds, whatever the shells' part.
#[test]
fn the_limit_comes_before_the_shells_part() {
    let f = fixture();
    let limit = f.l0 + 2 * f.shell + f.shell / 2;
    assert!(limit / PART > 3 * f.shell, "fixture");
    let db = open(Arc::new(f.sim.fork()), opts(Some(limit)));
    fill(&db);
    db.flush().unwrap();
    for i in (0..N).step_by(N as usize / 200) {
        db.get(&key(i)).unwrap().unwrap();
        let u = db.memory_usage();
        assert!(u.metadata.live <= limit && !u.over, "{u:?}");
    }
    assert!(db.table_cache_stats().shell_evictions > 0);
    db.close().unwrap();
}
