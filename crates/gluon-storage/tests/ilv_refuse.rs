//! Slice IL2, IL1 review finding 3 (maintainer's ruling): until IL9 and
//! IL10, `Db::verify` and repair **refuse** a table whose footer has
//! `ILV_TABLE`, explicitly, rather than misclassify it. The four sites that
//! build a `TableContext` with `ilv: false` (`table2.rs` `verify_inner`,
//! `repair.rs` three times) must not read such a table as a runs table.
//!
//! The store: two L0 tables of 4,000 keys with 8-byte inline values, `A`
//! (`a/..`, a runs table) and `B` (`b/..`), with `B`'s file replaced by its
//! ILV twin (`ilv_map_util::ilv_twin`: `FLAG_ILV` on every key page, one
//! filter page traded for a map page of `0x00` records; same pages and
//! identity, so the manifest still describes it).
//!
//! - **Verify:** `Db::verify` returns a report (not an error); `B`'s file
//!   has at least one problem and every problem on it says the table is
//!   unsupported (the ruling's "unsupported until IL9"), so no key page is
//!   reported against rule I1 as a misread runs table; `A` has none.
//! - **Repair (through the manifest and with `rebuild_manifest`):** returns
//!   `Ok`, does not abort; `A` is salvaged whole (every entry, no lost
//!   range); `B` is unsupported: nothing salvaged from it (`entries_recovered`
//!   and `values_lost` 0, so no inline entry is read through a runs-table
//!   context) and every key of `B` lies in one of its lost ranges; the
//!   repaired store opens, reads every key of `A` and none of `B`.
//! - **Control:** the same store without the swap verifies clean and
//!   repairs losing nothing.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ilv_refuse`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;

use std::path::Path;

use gluon_storage::db::Db;
use gluon_storage::repair::{RepairOptions, RepairReport, TableRepair, repair};

use ilv_map_util::store::{self, KEYS, Store};
use ilv_map_util::*;

fn verify(s: &Store) -> gluon_storage::verify::VerifyReport {
    let db = Db::open(s.fs(), Path::new(DIR), store::options()).expect("open");
    let r = no_panic(|| db.verify())
        .unwrap_or_else(|p| panic!("verify panicked: {p}"))
        .unwrap_or_else(|e| panic!("verify returned an error, not a report: {e}"));
    db.close().expect("close");
    r
}

#[test]
fn verify_of_the_store_without_an_ilv_table_is_clean() {
    let s = store::build();
    let r = verify(&s);
    assert_eq!(r.tables, 2, "tables checked");
    assert!(r.problems.is_empty(), "problems: {:?}", r.problems);
}

#[test]
fn verify_refuses_an_ilv_table_until_il9() {
    let s = store::build();
    s.make_b_ilv();
    let r = verify(&s);
    let on =
        |f: &store::File| -> Vec<_> { r.problems.iter().filter(|p| p.file == f.name).collect() };
    assert!(
        on(&s.a).is_empty(),
        "the runs table has problems: {:?}",
        on(&s.a)
    );
    let b = on(&s.b);
    assert!(
        !b.is_empty(),
        "verify reports nothing on the ILV table: {r:?}"
    );
    for p in &b {
        assert!(
            p.detail.to_lowercase().contains("unsupported"),
            "a problem on the ILV table that is not the refusal: {p:?} (all: {b:?})"
        );
    }
}

fn run_repair(s: &Store, rebuild: bool) -> RepairReport {
    let mut o = RepairOptions::new(store::options());
    o.rebuild_manifest = rebuild;
    no_panic(|| repair(s.fs(), Path::new(DIR), &o))
        .unwrap_or_else(|p| panic!("repair panicked: {p}"))
        .unwrap_or_else(|e| panic!("repair aborted: {e}"))
}

fn table<'a>(r: &'a RepairReport, f: &store::File) -> &'a TableRepair {
    r.tables
        .iter()
        .find(|t| t.number == f.number)
        .unwrap_or_else(|| panic!("table {} is not in the report: {r:?}", f.name))
}

fn check_repair(s: &Store, r: &RepairReport, what: &str) {
    assert_eq!(r.wal.records_merged, 0, "{what}: fixture: WAL records");
    let a = table(r, &s.a);
    assert_eq!(
        (a.entries_recovered, a.values_lost, a.lost_ranges.len()),
        (u64::from(KEYS), 0, 0),
        "{what}: the runs table is not salvaged whole: {a:?}"
    );
    let b = table(r, &s.b);
    assert_eq!(
        (b.entries_recovered, b.values_lost),
        (0, 0),
        "{what}: entries were read from the ILV table: {b:?}"
    );
    for k in &s.b.keys {
        assert!(
            b.lost_ranges.iter().any(|lr| lr.contains(k)),
            "{what}: key {} of the ILV table is in no lost range: {:?}",
            String::from_utf8_lossy(k),
            b.lost_ranges
        );
    }
    assert!(r.lost(), "{what}: the report says nothing was lost");
    // The repaired store: A's keys, none of B's.
    let db = Db::open(s.fs(), Path::new(DIR), store::options()).expect("reopen after repair");
    store::check_all(&db, 'a', what);
    for i in (0..KEYS).step_by(97) {
        assert_eq!(
            db.get(&store::key('b', i)).expect("get"),
            None,
            "{what}: key b/{i} came back from an unsupported table"
        );
    }
    db.close().expect("close");
}

#[test]
fn repair_refuses_an_ilv_table_and_goes_on() {
    let s = store::build();
    s.make_b_ilv();
    let r = run_repair(&s, false);
    check_repair(&s, &r, "through the manifest");
}

#[test]
fn repair_rebuilding_the_manifest_refuses_an_ilv_table_and_goes_on() {
    let s = store::build();
    s.make_b_ilv();
    let r = run_repair(&s, true);
    check_repair(&s, &r, "rebuild_manifest");
}

#[test]
fn repair_of_the_store_without_an_ilv_table_loses_nothing() {
    let s = store::build();
    let r = run_repair(&s, false);
    assert!(!r.lost(), "control: {r:?}");
    for f in [&s.a, &s.b] {
        assert_eq!(
            table(&r, f).entries_recovered,
            u64::from(KEYS),
            "control: {}",
            f.name
        );
    }
}
