//! Slice 059 review 1, L2 (`the design notes` §8):
//! the named tests (included by path, not a module of `verify_mem_util`).
//! `tests/verify_review1.rs` runs each as a test;
//! `tests/verify_canary_review1.rs` plants a bug in the checker
//! (`gluon_storage::verify::canary`) and requires the named test to fail
//! with it and pass without it.
//!
//! Both run `verify` on the open fixture store (`verify_util::base`: L0
//! and L1+ tables, value and run pages, range deletes, a live WAL) opened
//! over a [`WatchFs`].

use std::sync::Arc;

use gluon_storage::Db;
use gluon_storage::fs::control::IoClass;
use gluon_storage::verify::SCRATCH_BYTES;

use crate::verify_mem_util::{Observed, Watch, WatchFs, is_table, is_wal};
use crate::verify_util::{arc, dir, fresh, opts, sim_tables};

/// The fixture, opened read-write over a [`WatchFs`]; verified once.
fn fixture_verify() -> (gluon_storage::verify::VerifyReport, Observed, u64) {
    let fs = fresh();
    let largest_table = sim_tables(&fs)
        .iter()
        .map(|t| t.bytes.len() as u64)
        .max()
        .expect("fixture: tables");
    let (wfs, watch): (_, Arc<Watch>) = WatchFs::wrap(arc(&fs));
    let db = Arc::new(Db::open(wfs, dir(), opts()).unwrap_or_else(|e| panic!("open: {e}")));
    let (r, o) = watch.verify(&db);
    assert!(
        r.is_clean(),
        "the fixture verifies clean, got {:?}",
        r.problems
    );
    (r, o, largest_table)
}

/// L2 (I/O class): every read `verify` makes, of the tables and of the
/// WAL, runs in the background class (`fs::gate::with_class(Background,
/// ..)`), none in the foreground class.
pub fn reads_are_background() {
    let (_, o, _) = fixture_verify();
    let table_bg = o.reads_of(IoClass::Background, is_table);
    let wal_bg = o.reads_of(IoClass::Background, is_wal);
    let fg: Vec<_> = o
        .reads
        .iter()
        .filter(|r| r.class == IoClass::Foreground)
        .take(5)
        .collect();
    let fg_n = o
        .reads
        .iter()
        .filter(|r| r.class == IoClass::Foreground)
        .count();
    assert!(
        fg_n == 0,
        "verify made {fg_n} of its {} reads in the foreground class (first: {fg:?})",
        o.reads.len()
    );
    assert!(
        table_bg > 0,
        "verify read no table in the background class ({} reads in all)",
        o.reads.len()
    );
    assert!(
        wal_bg > 0,
        "verify read no WAL segment in the background class ({} reads in all)",
        o.reads.len()
    );
}

/// L2 (charges): the background charge seen during `verify` is above
/// what was charged before it by at least the scratch ([`SCRATCH_BYTES`],
/// charged for the whole verify), and bounded: at most the scratch, plus
/// the largest table file of the store (a bound on anything one table's
/// check holds at once beside the scratch). It is all released when
/// `verify` returns.
pub fn charge_observed() {
    let (_, o, largest_table) = fixture_verify();
    let bound = SCRATCH_BYTES + largest_table;
    eprintln!(
        "charge: base {} peak {} after {} (delta {}, scratch {SCRATCH_BYTES}, bound {bound}, \
         {} reads)",
        o.base,
        o.peak,
        o.after,
        o.delta(),
        o.reads.len()
    );
    assert!(
        o.delta() >= SCRATCH_BYTES,
        "verify charged at most {} B to the background share above the {} B before it; its \
         scratch alone is {SCRATCH_BYTES} B",
        o.delta(),
        o.base
    );
    assert!(
        o.delta() <= bound,
        "verify charged {} B to the background share, above the bound {bound} B (the scratch \
         {SCRATCH_BYTES} B plus the largest table, {largest_table} B)",
        o.delta()
    );
    assert_eq!(
        o.after, o.base,
        "the background charge after verify is not what it was before it"
    );
}
