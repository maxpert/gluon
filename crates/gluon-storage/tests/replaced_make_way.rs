//! **Replaced tables make way for the current ones.**
//!
//! Iterators opened long ago still name tables that compactions replaced. Idle
//! ones do not read them, yet their filters and indexes could fill the metadata
//! share, and the current tables would be read a page at a time.
//!
//! Deterministic: one thread, a `SimFs`. The share is computed from the charge
//! a probe store reports.
//!
//! Run: `cargo test -p gluon-storage --release --test replaced_make_way`.

mod meta_util;

use std::sync::Arc;

use gluon_storage::table_cache::TableForm;
use gluon_storage::{Db, IterOptions, Options};

use meta_util::*;

const N: u64 = 50_000;
/// Iterators, one per round.
const ROUNDS: u64 = 20;

fn opts(limit: Option<u64>) -> Options {
    let mut o = options(limit, Cache::Off);
    o.background = gluon_storage::db::Background::Manual;
    o.memtable_bytes = 32 << 20;
    o.max_imms = 1;
    o
}

fn fill(db: &Db, round: u64) {
    for i in 0..N {
        db.put(&key(i), &value(&key(i), round, 20)).unwrap();
    }
}

fn gets(db: &Db) {
    for i in (0..N).step_by(97) {
        let want = value(&key(i), ROUNDS - 1, 20);
        assert_eq!(db.get(&key(i)).unwrap(), Some(want));
    }
}

fn all_full(db: &Db) -> bool {
    let c = db.table_charges();
    c.len() == db.shape().tables.iter().sum::<usize>()
        && c.iter().all(|c| c.form == TableForm::Full)
}

#[test]
fn current_tables_are_full_beside_idle_iterators() {
    let table = {
        let db = open(Arc::new(Sim::new()), opts(None));
        fill(&db, 0);
        db.flush().unwrap();
        db.table_charges()[0].charge
    };
    let limit = ROUNDS / 2 * table;
    let within = |db: &Db, when: &str| {
        let u = db.memory_usage();
        let live = u.metadata.live;
        assert!(live <= limit && !u.over, "{when}: {live} B of {limit} B");
    };
    let db = open(Arc::new(Sim::new()), opts(Some(limit)));
    let mut its = Vec::new();
    for round in 0..ROUNDS {
        fill(&db, round);
        db.flush().unwrap();
        its.push(db.iter(IterOptions::default()).unwrap());
        db.compact_all().unwrap();
        within(&db, "load");
    }
    assert!(!all_full(&db), "fixture: the share is full of old tables");

    // One pass promotes them; then no get reads a metadata page.
    gets(&db);
    assert!(all_full(&db), "{:?}", db.table_charges());
    within(&db, "promoted");
    let a = db.table_cache_stats();
    for _ in 0..3 {
        gets(&db);
    }
    let b = db.table_cache_stats();
    assert_eq!(b, a, "nothing read, loaded, promoted or demoted");

    // An old iterator that does read its tables gets its data, and takes
    // nothing from the current ones.
    let old = 3;
    for _ in 0..5 {
        for i in (0..N).step_by(5_003) {
            its[old].seek(&key(i)).unwrap();
            assert_eq!(its[old].key(), Some(&key(i)[..]));
            let want = value(&key(i), old as u64, 20);
            assert_eq!(its[old].value(), Some(&want[..]));
        }
        gets(&db);
        assert!(all_full(&db));
        within(&db, "an old iterator reads");
    }
    let c = db.table_cache_stats();
    assert_eq!(c.promotions, b.promotions, "no table was pushed out");

    drop(its);
    db.run_background_once().unwrap();
    let charges: u64 = db.table_charges().iter().map(|c| c.charge).sum();
    assert_eq!(db.memory_usage().metadata.live, charges);
    db.close().unwrap();
}
