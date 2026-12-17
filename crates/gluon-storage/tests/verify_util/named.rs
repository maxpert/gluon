//! Slice 059 §3 tests 3 and 10: the named tests. `tests/verify_regions.rs`
//! runs each as a test; `tests/verify_canary.rs` plants a bug in the
//! checker (`gluon_storage::verify::canary`) and requires the named test
//! to fail with it and pass without it.
//!
//! Each region test rots one byte of one region of the open fixture store
//! in place (so the open store's handles see it, as with rot on a disk)
//! and requires `verify` to report a problem of the right kind for that
//! file and none for any other file.

use std::ops::Range;

use gluon_storage::WriteBatch;
use gluon_storage::fs::Fs;
use gluon_storage::page::{PAGE_SIZE, PAGE_TYPE_LARGE_DIR};
use gluon_storage::verify::ProblemKind;

use super::{
    PAGE, TableInfo, arc, assert_detected, dir, fresh, in_page, key, key_page_near, live_segments,
    of, open_rw, rewrite, rot_in, show, sim_tables, table_where, val, verify, wal_records,
};

/// A sealed page's trailer `page_type`.
const T_PAGE_TYPE: usize = 0xFF4;
/// A v2 WAL record's header and link lengths (slice 033).
const WAL_RECORD_HEADER_LEN: usize = 32;
const WAL_LINK_LEN: usize = 8;

/// A region of a table v2 (see the module docs of `verify_util` for the
/// names the format does not have).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Region {
    /// A key page near 40% of an L1+ table (no run pages).
    KeyPage,
    /// The first 512 bytes of the first run page of a group.
    RunPage,
    /// The first 512 bytes of the first data page of a large extent (the
    /// large region: "value pages").
    ValuePage,
    /// The root index page of a table with two index levels or more.
    IndexRun,
    /// Index level 0's first page, from which the fence is built.
    Fence,
    /// The first filter page of an L1+ table.
    FilterRun,
    /// The first page of a range-delete section.
    RangeDel,
    /// The footer page's payload (`0x000..0xFE8`).
    Footer,
    /// The footer page's trailer (`0xFE8..0x1000`).
    Trailer,
}

pub const REGIONS: [Region; 9] = [
    Region::KeyPage,
    Region::RunPage,
    Region::ValuePage,
    Region::IndexRun,
    Region::Fence,
    Region::FilterRun,
    Region::RangeDel,
    Region::Footer,
    Region::Trailer,
];

/// The table that holds `region` and the byte range to rot in it.
pub fn locate(ts: &[TableInfo], region: Region) -> (TableInfo, Range<u64>) {
    let deep = |t: &TableInfo| t.level > 0;
    match region {
        Region::KeyPage => {
            let t = table_where(ts, "L1+", deep);
            let p = key_page_near(&t, 0.4);
            (t, in_page(p, 0, PAGE))
        }
        Region::RunPage => {
            let t = table_where(ts, "run pages", TableInfo::has_runs);
            let (p, _) = t
                .key_pages()
                .into_iter()
                .find(|&(_, run)| run >= 1)
                .unwrap_or_else(|| panic!("test bug: {} has no group with run pages", t.name));
            (t, in_page(p + 1, 0, 512))
        }
        Region::ValuePage => {
            let t = table_where(ts, "a large region", |t| t.footer.large_pages >= 2);
            let first = t.large_pages().start;
            assert_eq!(
                t.page(first)[T_PAGE_TYPE],
                PAGE_TYPE_LARGE_DIR,
                "test bug: {}'s large region does not start with a directory page",
                t.name
            );
            (t, in_page(first + 1, 0, 512))
        }
        Region::IndexRun => {
            let t = table_where(ts, "two index levels", |t| t.footer.index_levels >= 2);
            let root = t.footer.index_root;
            assert_ne!(root, t.footer.index_first, "test bug: one index page");
            (t, in_page(root, 0, PAGE))
        }
        Region::Fence => {
            let t = table_where(ts, "two index levels", |t| t.footer.index_levels >= 2);
            let first = t.footer.index_first;
            (t, in_page(first, 0, PAGE))
        }
        Region::FilterRun => {
            let t = table_where(ts, "L1+", deep);
            let first = t.filter_pages().start;
            (t, in_page(first, 0, PAGE))
        }
        Region::RangeDel => {
            let t = table_where(ts, "a range-delete section", |t| t.footer.rd.is_some());
            let first = t.rd_pages().start;
            (t, in_page(first, 0, PAGE))
        }
        Region::Footer => {
            let t = table_where(ts, "L1+", deep);
            let p = t.footer_page();
            (t, in_page(p, 0, 0xFE8))
        }
        Region::Trailer => {
            let t = table_where(ts, "L1+", deep);
            let p = t.footer_page();
            (t, in_page(p, 0xFE8, PAGE))
        }
    }
}

/// One bit of `region` rots under an open store: `verify` reports a
/// `Checksum` problem for that table and nothing for any other file.
pub fn flip_region(region: Region) {
    let fs = fresh();
    let db = open_rw(&fs);
    let ts = sim_tables(&fs);
    let (t, range) = locate(&ts, region);
    let rot = rot_in(&fs, &t.path, range);
    let r = verify(&db);
    assert_detected(
        &r,
        &t.name,
        ProblemKind::Checksum,
        &format!("{region:?}: {rot:?} in {} (L{})", t.name, t.level),
    );
}

pub fn key_page_flip() {
    flip_region(Region::KeyPage);
}

pub fn run_page_flip() {
    flip_region(Region::RunPage);
}

pub fn value_page_flip() {
    flip_region(Region::ValuePage);
}

pub fn index_flip() {
    flip_region(Region::IndexRun);
}

pub fn fence_flip() {
    flip_region(Region::Fence);
}

pub fn filter_flip() {
    flip_region(Region::FilterRun);
}

pub fn range_del_flip() {
    flip_region(Region::RangeDel);
}

pub fn footer_flip() {
    flip_region(Region::Footer);
}

pub fn trailer_flip() {
    flip_region(Region::Trailer);
}

/// A bit of a record body rots in the live WAL segment, before its synced
/// end (every write synced, and later records prove it): `verify` reports
/// `Wal` for that segment and nothing else.
pub fn wal_flip() {
    let fs = fresh();
    let db = open_rw(&fs);
    for i in 0..20u64 {
        let mut b = WriteBatch::new();
        b.put(&key(7_000 + i), &val(7_000 + i, 4));
        db.write(&b, true).expect("test: synced write");
    }
    let segs = live_segments(&arc(&fs), dir());
    let (name, bytes) = segs.last().cloned().expect("test bug: no live segment");
    let recs = wal_records(&bytes);
    assert!(
        recs.len() >= 3,
        "test bug: the live segment {name} holds {} records",
        recs.len()
    );
    let (lo, hi) = recs[recs.len() / 2];
    let path = dir().join("wal").join(&name);
    let body = (lo + WAL_RECORD_HEADER_LEN) as u64..(hi - WAL_LINK_LEN) as u64;
    let rot = rot_in(&fs, &path, body);
    let r = verify(&db);
    assert_detected(
        &r,
        &name,
        ProblemKind::Wal,
        &format!("WAL record {} of {}: {rot:?}", recs.len() / 2, recs.len()),
    );
}

/// A table the version names is removed under the open store: `Missing`.
pub fn missing_table() {
    let fs = fresh();
    let db = open_rw(&fs);
    let ts = sim_tables(&fs);
    let t = table_where(&ts, "L1+", |t| t.level > 0);
    fs.remove(&t.path).expect("test: remove");
    let r = verify(&db);
    assert_detected(&r, &t.name, ProblemKind::Missing, "a removed table");
    assert!(
        of(&r, &t.name)
            .iter()
            .all(|p| p.kind == ProblemKind::Missing),
        "a removed table: only Missing; {}",
        show(&r)
    );
}

/// A table the version names loses its last page under the open store:
/// its size is not the manifest's, `Mismatch`.
pub fn truncated_table() {
    let fs = fresh();
    let db = open_rw(&fs);
    let ts = sim_tables(&fs);
    let t = table_where(&ts, "L1+", |t| t.level > 0);
    rewrite(&fs, &t.path, &t.bytes[..t.bytes.len() - PAGE_SIZE]);
    let r = verify(&db);
    assert_detected(
        &r,
        &t.name,
        ProblemKind::Mismatch,
        "a table short by one page",
    );
}

/// One key page of every table rots (before open, which reads no key
/// page): every one is reported, with its table and an offset in its page,
/// and `problems_total` counts them all.
pub fn every_table_flip_reported() {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let mut flipped = Vec::new();
    for (i, t) in ts.iter().enumerate() {
        let p = key_page_near(t, 0.2 + 0.6 * i as f64 / ts.len() as f64);
        let rot = rot_in(&fs, &t.path, in_page(p, 0, PAGE));
        flipped.push((t.name.clone(), p, rot));
    }
    let db = open_rw(&fs);
    let r = verify(&db);
    for (name, p, rot) in &flipped {
        let page = in_page(*p, 0, PAGE);
        assert!(
            of(&r, name).iter().any(|x| {
                x.kind == ProblemKind::Checksum && x.offset.is_some_and(|o| page.contains(&o))
            }),
            "{rot:?} (key page {p} of {name}) not reported as Checksum in its page; {}",
            show(&r)
        );
    }
    assert!(
        r.problems_total >= flipped.len() as u64,
        "{} flips, problems_total {}; {}",
        flipped.len(),
        r.problems_total,
        show(&r)
    );
    assert_eq!(
        r.problems.len() as u64,
        r.problems_total,
        "below the cap every problem is listed; {}",
        show(&r)
    );
    assert!(!r.is_clean(), "{}", show(&r));
}
