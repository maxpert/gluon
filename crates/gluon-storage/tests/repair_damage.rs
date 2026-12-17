//! Slice 059c §4 tests 1 and 3 (`the design notes`):
//! repair with the manifest intact.
//!
//! - **Test 1, each damage case** (`repair_util::named::damage_case`): one
//!   flipped byte in a key page, a run page, the index root, an index page,
//!   the footer, a filter page, a range-delete page, a large directory page
//!   or a large segment page of one table of the fixture (`repair_util`),
//!   at rest; repair; `Db::open`. Every key outside the damaged part reads
//!   the model, a lost value with a known key reads `None` (unless a newer
//!   version exists), the lost key page's keys lie in a reported range
//!   bounded by its neighbours, `verify()` is clean, `compact_all`
//!   succeeds, every original (the damaged one included) is in `lost/`
//!   byte for byte, and the report's counts match what the test reads from
//!   the clean table.
//! - **Test 3, a clean store:** the same contents, `lost()` false,
//!   `possible_resurrection` empty, and the output holds only the newest
//!   visible version of each key: as many entries as visible keys, and no
//!   range tombstones.

mod audit_util;
mod bg_util;
mod repair_util;
mod verify_util;

use std::collections::BTreeSet;

use repair_util::named::{DamageKind, damage_case};
use repair_util::{
    N, assert_inputs, assert_layout, assert_moved_to_lost, assert_verify_and_compact, assert_whole,
    check_reads, expected_last_seq, live_wal, model, reopen, ropts, run_repair, sim_tables,
    store_uuid, table_bytes, table_report,
};

#[test]
fn key_page() {
    damage_case(DamageKind::KeyPage);
}

#[test]
fn run_page() {
    damage_case(DamageKind::RunPage);
}

#[test]
fn index_root() {
    damage_case(DamageKind::IndexRoot);
}

#[test]
fn index_page() {
    damage_case(DamageKind::IndexPage);
}

#[test]
fn footer() {
    damage_case(DamageKind::Footer);
}

#[test]
fn filter_page() {
    damage_case(DamageKind::Filter);
}

#[test]
fn range_delete_page() {
    damage_case(DamageKind::RangeDelPage);
}

#[test]
fn large_directory_page() {
    damage_case(DamageKind::LargeDir);
}

#[test]
fn large_segment_page() {
    damage_case(DamageKind::LargeSegment);
}

/// §4 test 3.
#[test]
fn clean_store() {
    let fs = repair_util::fresh();
    let ts = sim_tables(&fs);
    let uuid = store_uuid(&fs);
    let (records, _) = live_wal(&fs);
    let last_seq = expected_last_seq(&fs);
    let originals = table_bytes(&ts);
    let inputs_max = ts.iter().map(|t| t.meta.number).max().unwrap_or(0);
    let ctx = "clean store";

    let r = run_repair(&fs, &ropts(), ctx);
    let show = format!("{ctx}; report {r:?}");
    assert!(!r.lost(), "{show}: lost() on a clean store");
    assert!(
        r.possible_resurrection.is_empty(),
        "{show}: possible_resurrection on a clean store"
    );
    assert!(
        !r.manifest_rebuilt && !r.dry_run && !r.leftover_risk,
        "{show}: flags"
    );
    assert!(r.left_out.is_empty(), "{show}: left_out");
    assert_inputs(&r, &ts, true, &show);
    for t in &ts {
        assert_whole(table_report(&r, t.meta.number, &show), t, &show);
    }
    assert_eq!(r.wal.records_merged, records, "{show}: WAL records merged");
    assert_eq!(r.wal.bytes_lost, 0, "{show}: WAL bytes lost");
    assert_eq!(r.last_seq, last_seq, "{show}: last_seq");
    assert_moved_to_lost(&fs, &r, &originals, &show);
    assert_layout(&fs, &r, uuid, inputs_max, &show);

    // Only the newest visible version of each key, no range tombstones.
    let m = model();
    let visible = m.values().filter(|v| v.is_some()).count() as u64;
    let outs = sim_tables(&fs);
    let entries: u64 = outs.iter().map(|t| t.footer.entries).sum();
    assert_eq!(
        entries, visible,
        "{show}: the output holds {entries} entries for {visible} visible keys"
    );
    let with_rd: Vec<&str> = outs
        .iter()
        .filter(|t| t.footer.rd.is_some() || t.meta.rd.is_some())
        .map(|t| t.name.as_str())
        .collect();
    assert!(
        with_rd.is_empty(),
        "{show}: output tables with range tombstones (none is needed in one bottom level): \
         {with_rd:?}"
    );

    let db = reopen(&fs, ctx);
    let none = BTreeSet::<u64>::new();
    check_reads(
        &db,
        &|i| m.get(&i).cloned().flatten(),
        &|i| none.contains(&i),
        ctx,
    );
    assert_eq!(m.len() as u64, N, "test bug: the model's size");
    let s = db
        .put(b"after-repair", b"v")
        .unwrap_or_else(|e| panic!("{ctx}: put after repair: {e}"));
    assert!(
        s > r.last_seq,
        "{ctx}: new seq {s} not above {}",
        r.last_seq
    );
    assert_verify_and_compact(&db, ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}
