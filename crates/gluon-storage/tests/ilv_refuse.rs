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
//! - **Refused explicitly, not misread** (review round 1, finding 3): read
//!   accounting (`meta_util::LogFs`) shows that repair, through the
//!   manifest and with `rebuild_manifest`, reads no byte of the ILV table
//!   but its footer page: no key page, no index page, no section page.
//! - **With range tombstones** (finding 3): an ILV table whose footer has
//!   `HAS_RANGE_DELS` (`ilv_rd_util`: the golden ILV table with a section,
//!   at L1 over a runs table at L2) is refused the same way, and its
//!   fragments are reported lost: `range_dels_lost`; the repair's
//!   `last_seq` covers the section's `rd_max_seq`; `possible_resurrection`
//!   holds a span over every fragment, and with `rebuild_manifest` (no
//!   manifest record, and the section is not read) that span is unbounded
//!   on both sides. The runs table is salvaged whole.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ilv_refuse`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_rd_util;
mod meta_util;
mod rdel_fmt_util;
mod rdel_util;

use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::Db;
use gluon_storage::repair::{KeyRange, RepairOptions, RepairReport, TableRepair, repair};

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

// ─────────────────── review round 1, finding 3 ───────────────────

/// Repair of the store in `dir` over `fs` (a logging wrapper), with
/// `rebuild_manifest` or not.
fn repair_on(
    fs: Arc<dyn Fs>,
    dir: &Path,
    o: gluon_storage::Options,
    rebuild: bool,
    what: &str,
) -> RepairReport {
    let mut o = RepairOptions::new(o);
    o.rebuild_manifest = rebuild;
    no_panic(|| repair(fs, dir, &o))
        .unwrap_or_else(|p| panic!("{what}: repair panicked: {p}"))
        .unwrap_or_else(|e| panic!("{what}: repair aborted: {e}"))
}

/// The reads of table `number` (a file of `pages` pages) in `reads`: at
/// least one, and every one inside its footer page.
fn only_the_footer_read(reads: &[meta_util::Read], number: u64, pages: usize, what: &str) {
    let foot = (pages as u64 - 1) * PAGE as u64;
    let mine: Vec<(u64, u64)> = reads
        .iter()
        .filter(|r| r.table == number)
        .map(|r| (r.offset, r.len))
        .collect();
    assert!(
        !mine.is_empty(),
        "{what}: repair never read the ILV table's footer"
    );
    let past: Vec<(u64, u64)> = mine
        .iter()
        .copied()
        .filter(|&(o, l)| o < foot || o + l > foot + PAGE as u64)
        .collect();
    assert!(
        past.is_empty(),
        "{what}: repair read bytes of the ILV table other than its footer page \
         (page {}): {past:?} (every read of it: {mine:?})",
        pages - 1
    );
}

/// Finding 3: the refusal comes before anything of the ILV table is read
/// as a runs table: repair reads its footer page and nothing else of it.
#[test]
fn repair_reads_nothing_of_an_ilv_table_but_its_footer() {
    for rebuild in [false, true] {
        let what = if rebuild {
            "rebuild_manifest"
        } else {
            "through the manifest"
        };
        let s = store::build();
        let twin = s.make_b_ilv();
        let log = meta_util::LogFs::over(s.fs());
        log.set_logging(true);
        let r = repair_on(log.arc(), Path::new(DIR), store::options(), rebuild, what);
        let reads = log.since(0);
        only_the_footer_read(&reads, s.b.number, twin.len(), what);
        // Control: the runs table was read past its footer (salvaged).
        assert!(
            reads
                .iter()
                .any(|x| x.table == s.a.number && x.offset < (s.a.pages.len() as u64 - 1) * 4096),
            "{what}: control: the runs table's key pages were not read"
        );
        check_repair(&s, &r, what);
    }
}

/// The fragments of the range-tombstone case: bounded above, so the
/// manifest's span of them is bounded.
fn bounded_frags() -> Vec<RdFrag> {
    vec![
        rd_frag(b"k0050", Some(b"k0060"), &[5000, 4000]),
        rd_frag(b"k0150", Some(b"k0170"), &[5100]),
    ]
}

/// Finding 3: an ILV table with range tombstones is refused, reading only
/// its footer, and its fragments are reported lost: `range_dels_lost`,
/// `last_seq` at or above `rd_max_seq`, and a resurrection span over every
/// fragment (unbounded on both sides with `rebuild_manifest`).
#[test]
fn repair_refuses_an_ilv_table_with_range_tombstones() {
    for rebuild in [false, true] {
        let what = if rebuild {
            "rebuild_manifest"
        } else {
            "through the manifest"
        };
        let s = ilv_rd_util::build(bounded_frags());
        let rd = s.t.footer.rd.expect("fixture: rd");
        let log = meta_util::LogFs::over(Arc::new(s.sim.clone()));
        log.set_logging(true);
        let r = repair_on(
            log.arc(),
            ilv_rd_util::dir(),
            ilv_rd_util::opts(),
            rebuild,
            what,
        );
        only_the_footer_read(&log.since(0), ilv_rd_util::ILV_N, s.pages.len(), what);

        let t = r
            .tables
            .iter()
            .find(|t| t.number == ilv_rd_util::ILV_N)
            .unwrap_or_else(|| panic!("{what}: the ILV table is not in the report: {r:?}"));
        assert_eq!(
            (t.entries_recovered, t.values_lost),
            (0, 0),
            "{what}: entries were read from the ILV table: {t:?}"
        );
        assert!(
            t.range_dels_lost,
            "{what}: the ILV table's range tombstones are not reported lost: {t:?}"
        );
        for e in s.t.spec.key_pages.iter().flatten() {
            assert!(
                t.lost_ranges.iter().any(|lr| lr.contains(&e.key)),
                "{what}: key {} of the ILV table is in no lost range: {:?}",
                String::from_utf8_lossy(&e.key),
                t.lost_ranges
            );
        }
        assert!(
            r.last_seq >= rd.max_seq,
            "{what}: last_seq {} is below the section's rd_max_seq {}",
            r.last_seq,
            rd.max_seq
        );
        // Every key a lost fragment covered may resurrect: some reported
        // span holds each fragment's start and the last key below its end.
        let spans = &r.possible_resurrection;
        for f in &s.frags {
            let below_end = f.end.as_ref().map(|e| {
                let mut k = e.clone();
                *k.last_mut().unwrap() -= 1;
                k
            });
            assert!(
                spans
                    .iter()
                    .any(|sp| sp.contains(&f.start)
                        && below_end.as_ref().is_none_or(|k| sp.contains(k))),
                "{what}: no possible_resurrection span holds the lost fragment {f:?}: {spans:?}"
            );
        }
        if rebuild {
            let unbounded = KeyRange {
                lower: None,
                upper: None,
            };
            assert!(
                spans.contains(&unbounded),
                "rebuild_manifest: the lost section's span is not unbounded: {spans:?}"
            );
        }
        // The runs table at L2 is salvaged whole.
        let d = r
            .tables
            .iter()
            .find(|t| t.number == ilv_rd_util::DEEP_N)
            .unwrap_or_else(|| panic!("{what}: the runs table is not in the report: {r:?}"));
        assert_eq!(
            (
                d.entries_recovered,
                d.values_lost,
                d.lost_ranges.len(),
                d.range_dels_lost
            ),
            (ilv_rd_util::DEEP_KEYS, 0, 0, false),
            "{what}: the runs table is not salvaged whole: {d:?}"
        );
        // The repaired store opens and reads the runs table's keys.
        let db = ilv_rd_util::open_on(Arc::new(s.sim.clone()), ilv_rd_util::opts())
            .unwrap_or_else(|e| panic!("{what}: reopen after repair: {e}"));
        for i in [0, 49, 100, 199] {
            assert_eq!(
                db.get(&ilv_rd_util::deep_key(i))
                    .unwrap_or_else(|e| panic!("{what}: get k{i:04}: {e}")),
                Some(format!("value-{i:010}").into_bytes()),
                "{what}: k{i:04} after repair"
            );
        }
        db.close().expect("close");
    }
}
