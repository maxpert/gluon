//! **An old iterator does not keep replaced tables' metadata in memory.**
//!
//! The filter and index of an L0 table are pinned in memory while the table is
//! in the current version. An iterator names its tables until it drops, so
//! idle iterators, one per flush, would otherwise fill the metadata share with
//! tables that compactions replaced long ago, and push out the current ones.
//!
//! Deterministic: one thread, a `SimFs`. The share is computed from the charge
//! a probe store reports.
//!
//! Run: `cargo test -p gluon-storage --release --test replaced_tables`.

mod meta_util;

use std::sync::Arc;

use gluon_storage::{Db, DbIter, IterOptions, Options};

use meta_util::*;

const N: u64 = 50_000;
/// Iterators, one per flush. The first stands in its tables.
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

/// Every pair of `it`, forward or backward, is `round`'s.
fn check(it: &mut DbIter<'_>, round: u64, back: bool) {
    if back {
        it.seek_to_last()
    } else {
        it.seek_to_first()
    }
    .unwrap();
    for n in 0..N {
        let i = if back { N - 1 - n } else { n };
        let k = key(i);
        assert_eq!(it.key(), Some(&k[..]), "round {round}, entry {n}");
        assert_eq!(it.value(), Some(&value(&k, round, 20)[..]), "{round}, {n}");
        if back { it.prev() } else { it.next() }.unwrap();
    }
    assert!(!it.valid(), "round {round}");
}

#[test]
fn old_iterators_leave_the_share_to_the_current_tables() {
    let table = {
        let db = open(Arc::new(Sim::new()), opts(None));
        fill(&db, 0);
        db.flush().unwrap();
        let c = db.table_charges();
        assert!(c.len() == 1 && c[0].pinned, "fixture: {c:?}");
        c[0].charge
    };
    // Half the replaced L0 tables. It holds the current ones, a merge's, those
    // the standing iterator holds, and the quarter for pins below L0.
    let limit = ROUNDS / 2 * table;
    let sim = Sim::new();
    let db = open(Arc::new(sim.clone()), opts(Some(limit)));
    let mut its = Vec::new();
    for round in 0..ROUNDS {
        fill(&db, round);
        // Opened in the memtable or in the table: both end up in the table.
        if round % 2 == 0 {
            its.push(db.iter(IterOptions::default()).unwrap());
        }
        db.flush().unwrap();
        if round % 2 == 1 {
            its.push(db.iter(IterOptions::default()).unwrap());
        }
        if round == 0 {
            its[0].seek(&key(N / 2)).unwrap();
        }
        db.compact_all().unwrap();
        let u = db.memory_usage();
        assert!(
            u.metadata.live <= limit && !u.over,
            "round {round}: {} B of {limit} B, {table} B a table",
            u.metadata.live
        );
    }

    // The current tables stay loaded.
    let get = || {
        for i in (0..N).step_by(97) {
            let want = value(&key(i), ROUNDS - 1, 20);
            assert_eq!(db.get(&key(i)).unwrap(), Some(want));
        }
    };
    get();
    let before = db.table_cache_stats();
    for _ in 0..3 {
        get();
    }
    let after = db.table_cache_stats();
    assert_eq!(after.opened, before.opened, "tables loaded again");
    assert_eq!(after.shells, before.shells);

    // Each iterator loads its tables again, whose files are still there.
    let held = db.stats().retention.obsolete_table_bytes;
    assert!(held > 0, "fixture: replaced tables stay on disk");
    for (it, round) in its.iter_mut().zip(0..) {
        check(it, round, round % 3 == 0);
    }
    assert!(db.table_cache_stats().opened > after.opened, "loaded again");
    get();

    // Nothing is left of the replaced tables.
    drop(its);
    db.run_background_once().unwrap();
    assert_eq!(db.stats().retention.obsolete_table_bytes, 0);
    let live = db.shape().tables.iter().sum::<usize>();
    assert_eq!(tables(&sim).len(), live);
    let charges: u64 = db.table_charges().iter().map(|c| c.charge).sum();
    assert_eq!(db.memory_usage().metadata.live, charges);
    db.close().unwrap();
}
