//! Slices IL9+IL10 (design 06 revision 7, §I.5.1-§I.5.3, §I.4.1 step 7,
//! §I.4.5, §I.8): shared support for `tests/ilv_verify.rs`,
//! `tests/ilv_fsck.rs`, `tests/ilv_repair.rs` and
//! `tests/ilv_verify_canary.rs`.
//!
//! # The interface under test (this red commit)
//!
//! ```text
//! gluon_storage::verify
//!   Problem { .., rule: Option<RuleFault> }          the first failing I-, M- or P-rule of an ILV table
//!   Rule { I1..I8, M1..M7, P1..P5 }
//!   RuleFault { rule, key_page, other_key_page, page, count }   (see its doc table)
//!   VerifyReport { .., table_reports: Vec<TableReport> }
//!   TableReport { file, ilv, key_pages, value_pages, shared_pages, padded_bytes, map_pages,
//!       .., inline_values, out_of_line_values, raw_fallback_values, packed_stored_bytes }
//! gluon_storage::table2::ilv_value_hashes()        counts verify's value-page hashes too
//! gluon-fsck: text `table <file> ilv|runs key_pages=N value_pages=N shared_pages=N
//!   padded_bytes=N map_pages=N` per table, the rule on each problem line;
//!   JSON `table_reports` (those keys) and, per problem, `rule`, `key_page`, `page`.
//! repair: ILV tables salvaged per key page (§I.5.3); the window 16 pages more (§I.5.3).
//! ```
//!
//! # The shared fixture ([`shared_base`])
//!
//! One L0 table flushed by the engine under `Interleaved { max_back: 4 }`
//! (`ilv_read_util::opts`: tie lever 0, so each 16-entry group is one key
//! page; `(C, O)` = (512, 0)):
//!
//! ```text
//! K0 p0   5,000 B: own pages 1, 2; page 2 partial at 904
//! K1 p3     600 B: carried page 2, d 1
//! K2 p4     600 B: carried page 2, d 2
//! K3 p5     600 B: carried page 2, d 3
//! K4 p6   3,000 B: carried page 2, d 4, own page 7 (ends at 1,608)
//! K5 p8     600 B: carried page 7, d 1
//! K6 p9     600 B: carried page 7, d 2 (ends at 2,808)
//! K7 p10  inline only; page 7 padded at table end (1,288 B)
//! ```
//!
//! Page 2 is shared by `max_back` + 1 = 5 key pages (0, 3, 4, 5, 6), page 7
//! by 3 (6, 8, 9); page 1 is K0's alone. Both the reference writer
//! (`ilv_util::ref_ilv`) and the reference reader of the engine's table
//! (`ilv_util::ref_read`) must agree, or the fixture fails loudly.
//!
//! # Plants
//!
//! A plant rewrites the table file **after** `Db::open` (the open loads an
//! L0 table Full, which would refuse a bad map or footer); `Db::verify`
//! opens the file afresh, so it reads the planted bytes. Every plant keeps
//! every checksum and hash valid except the one it breaks.
//!
//! Seeds: `GLUON_ILV9_SEED` replays one; otherwise `0..GLUON_ILV9_SEEDS`
//! (default per test). Every failure names its seed.

#![allow(dead_code, unused_imports)]

pub mod named;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, WriteBatch};

pub use crate::ilv_read_util::*;
use crate::verify_util::{self, TableInfo};
pub use gluon_storage::verify::{Problem, ProblemKind, Rule, RuleFault, TableReport, VerifyReport};

// ───────────────────────────── seeds ─────────────────────────────

pub fn il9_seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_ILV9_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_ILV9_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

// ───────────────────────────── raw page access ─────────────────────────────

pub fn rd16(b: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([b[at], b[at + 1]]))
}

pub fn rd32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

pub fn rd64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

pub fn wr16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

pub fn wr32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

pub fn wr64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

/// Key page header fields (D04 §1.3, §I.2.3).
pub const H_FLAGS: usize = 0x02;
pub const H_N: usize = 0x04;
pub const H_RUN_PAGES: usize = 0x16;
pub const H_REND_OFF: usize = 0x2C;
pub const H_RHASH_OFF: usize = 0x2E;
/// Footer fields (D03 §1.5, §I.2.5).
pub const FT_FLAGS: usize = 0x0C;
pub const FT_KEY_PAGES: usize = 0x34;
pub const FT_GROUP_PAGES: usize = 0x38;
pub const FT_INDEX_FIRST: usize = 0x64;
pub const FT_RUN_BYTES: usize = 0xB0;
pub const FT_ILV_MAP_PAGES: usize = 0xF4;
/// A map page (§I.2.4).
pub const M_USED: usize = 0x000;
pub const M_ZERO: usize = 0x004;
pub const M_DATA: usize = 0x008;

/// The byte offset of a `FLAG_ILV` key page's 8-byte head.
pub fn head_off(b: &PageBuf) -> usize {
    rd16(b, H_REND_OFF) + 4 * rd16(b, H_N)
}

/// The byte offset of `rhash[j]`.
pub fn rhash_off(b: &PageBuf, j: usize) -> usize {
    rd16(b, H_RHASH_OFF) + 8 * j
}

/// `rend[n − 1]`: the key page's range bytes.
pub fn rend_last(b: &PageBuf) -> usize {
    let n = rd16(b, H_N);
    rd32(b, rd16(b, H_REND_OFF) + 4 * (n - 1)) as usize
}

/// XXH3-64 of a whole value page under `SEED_FILE` (an `rhash` entry).
pub fn page_hash(p: &PageBuf) -> u64 {
    crate::ilv_page_util::xxh3(p, SEED_FILE)
}

/// The get map's first page and page count, from the footer.
pub fn map_section(pages: &[PageBuf]) -> (u32, u32) {
    let f = pages.last().expect("a footer");
    let n = rd32(f, FT_ILV_MAP_PAGES);
    (rd32(f, FT_INDEX_FIRST) - n, n)
}

/// The offsets in map page `page` of each record it holds (from byte 8).
pub fn record_offsets(page: &PageBuf) -> Vec<usize> {
    let used = rd32(page, M_USED) as usize;
    let mut out = Vec::new();
    let mut at = M_DATA;
    while at < M_DATA + used {
        out.push(at);
        at += crate::ilv_map_util::rec_len(&page[at..M_DATA + used])
            .expect("test bug: a record cut short in the fixture's map");
    }
    out
}

/// One key page of a table as its raw bytes say: where its range is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RangeEnd {
    /// The key page.
    pub key_page: u32,
    pub base: u32,
    pub head: usize,
    /// Its last covered page and the offset just past its last byte there.
    pub last_page: u32,
    pub end: usize,
}

/// The ranges of a table's key pages (those with `HAS_RUN`), from the
/// reference reader's key list and the raw `rend`.
pub fn ranges(pages: &[PageBuf], r: &Read) -> Vec<RangeEnd> {
    r.keys
        .iter()
        .filter(|k| k.covered > 0)
        .map(|k| {
            let b = &pages[k.page as usize];
            let total = k.head as usize + rend_last(b);
            let j = k.covered as usize - 1;
            let last_page = if j == 0 {
                k.base
            } else if k.head > 0 {
                k.page + j as u32
            } else {
                k.base + j as u32
            };
            RangeEnd {
                key_page: k.page,
                base: k.base,
                head: k.head as usize,
                last_page,
                end: total - j * PAGE,
            }
        })
        .collect()
}

/// What a correct verify reports for an ILV table (§I.5.1 item 7),
/// computed from the bytes by the reference reader.
pub fn want_report(t: &TableInfo) -> TableReport {
    let pages = pages_of(t);
    let r = read_table(t, None);
    let rs = ranges(&pages, &r);
    // Where each range starts mid-page: (page, offset).
    let continued: BTreeSet<(u32, usize)> = rs
        .iter()
        .filter(|x| x.head > 0)
        .map(|x| (x.base, x.head))
        .collect();
    // The last range ending in each page.
    let mut last_end: BTreeMap<u32, usize> = BTreeMap::new();
    for x in &rs {
        last_end.insert(x.last_page, x.end);
    }
    // A page whose last range end no later range continues ends padded.
    let padded: u64 = last_end
        .iter()
        .filter(|&(&p, &e)| !continued.contains(&(p, e)))
        .map(|(_, &e)| (PAGE - e) as u64)
        .sum();
    TableReport {
        file: t.name.clone(),
        ilv: true,
        key_pages: u64::from(t.footer.key_pages),
        value_pages: u64::from(t.footer.group_pages - t.footer.key_pages),
        shared_pages: r.covering.values().filter(|c| c.len() >= 2).count() as u64,
        padded_bytes: padded,
        map_pages: u64::from(r.ilv_map_pages),
        // Slice CC (C6): the packed values verify decoded; none here.
        packed_values: 0,
        // Slice OPT1 (§I.6, the kind counts moved from `Db::stats` to the
        // verify report): the reference reader's entries by kind (0
        // inline, 3 large and 4 stream out of line); the reference reader
        // reads codec-0 tables only, so no raw fallback and no packed
        // bytes.
        inline_values: r.entries.iter().filter(|e| e.code == 0).count() as u64,
        out_of_line_values: r.entries.iter().filter(|e| matches!(e.code, 3 | 4)).count() as u64,
        raw_fallback_values: 0,
        packed_stored_bytes: 0,
    }
}

// ───────────────────────────── the shared fixture ─────────────────────────────

pub const MAX_BACK: u8 = 4;
/// The fixture's key pages.
pub const KEY_PAGES: [u32; 8] = [0, 3, 4, 5, 6, 8, 9, 10];
/// The value page shared by `max_back` + 1 key pages, and its sharers.
pub const PAGE_5: u32 = 2;
pub const SHARERS_5: [u32; 5] = [0, 3, 4, 5, 6];
/// The value page shared by 3 key pages, and its sharers.
pub const PAGE_3: u32 = 7;
pub const SHARERS_3: [u32; 3] = [6, 8, 9];
/// K0's own page, covered by K0 alone.
pub const OWN_PAGE: u32 = 1;
/// The key page with inline values only (no `HAS_RUN`).
pub const INLINE_KP: u32 = 10;
/// A key page whose range lies in a carried page (K2).
pub const CARRIED_KP: u32 = 4;
/// The last key page with a range (K6): nothing continues after it.
pub const LAST_RANGED_KP: u32 = 9;
pub const GROUP_PAGES: u32 = 11;
pub const ENTRIES: u64 = 128;

pub fn shared_spec() -> Vec<Vec<(usize, usize)>> {
    vec![
        vec![(0, 5000)],
        vec![(3, 600)],
        vec![(5, 600)],
        vec![(7, 600)],
        vec![(0, 3000)],
        vec![(9, 600)],
        vec![(15, 600)],
        vec![],
    ]
}

pub fn shared_ins() -> Vec<In> {
    groups(&shared_spec(), 0x119_0001)
}

/// Writes the fixture into a new store at `dir` of `fs` (one flush),
/// closes it, and returns the model.
pub fn build_shared_on(fs: Arc<dyn Fs>, dir: &Path) -> Model {
    let db = Db::open(fs, dir, opts(ilv(MAX_BACK))).expect("fixture: open");
    let mut model = Model::new();
    let mut b = WriteBatch::new();
    for e in shared_ins() {
        b.put(&e.key, &e.value);
        model.insert(e.key, e.value);
    }
    db.write(&b, true).expect("fixture: write");
    db.flush().expect("fixture: flush");
    db.close().expect("fixture: close");
    model
}

/// Asserts the fixture's layout (module docs) on `t`.
#[track_caller]
pub fn check_shared_layout(t: &TableInfo) {
    let reference = ref_ilv(&shared_ins(), &RefCfg::new(0, u32::from(MAX_BACK)));
    let kp: Vec<u32> = reference.key_specs.iter().map(|s| s.page_no).collect();
    assert_eq!(kp, KEY_PAGES, "fixture (reference): key pages");
    assert_eq!(reference.covering(PAGE_5), SHARERS_5, "fixture (reference)");
    assert_eq!(reference.covering(PAGE_3), SHARERS_3, "fixture (reference)");
    assert!(is_ilv(t), "fixture: {} is not an ILV table", t.name);
    let r = read_table(t, Some(u32::from(MAX_BACK)));
    let kp: Vec<u32> = r.keys.iter().map(|k| k.page).collect();
    assert_eq!(kp, KEY_PAGES, "fixture: key pages");
    assert_eq!(r.covering[&PAGE_5], SHARERS_5, "fixture: page {PAGE_5}");
    assert_eq!(r.covering[&PAGE_3], SHARERS_3, "fixture: page {PAGE_3}");
    assert_eq!(r.covering[&OWN_PAGE], vec![0], "fixture: page {OWN_PAGE}");
    assert_eq!(t.footer.group_pages, GROUP_PAGES, "fixture: group_pages");
    assert_eq!(t.footer.entries, ENTRIES, "fixture: entries");
    assert_eq!(r.keys[7].covered, 0, "fixture: K7 has no range");
}

/// The shared fixture, built once per test binary (closed).
pub fn shared_base() -> &'static (SimFs, Model) {
    static B: OnceLock<(SimFs, Model)> = OnceLock::new();
    B.get_or_init(|| {
        let fs = SimFs::new();
        let model = build_shared_on(verify_util::arc(&fs), verify_util::dir());
        let ts = verify_util::sim_tables(&fs);
        assert_eq!(ts.len(), 1, "fixture: one table");
        check_shared_layout(&ts[0]);
        (fs, model)
    })
}

/// A private copy of the shared fixture, its table and its model.
pub fn shared() -> (SimFs, TableInfo, Model) {
    let (fs, model) = shared_base();
    let fs = fs.fork();
    let t = verify_util::sim_tables(&fs).remove(0);
    (fs, t, model.clone())
}

// ───────────────────────────── verify with a plant ─────────────────────────────

/// Verifies `fs` (opened under `Interleaved { max_back: 4 }`), counting the
/// value-page hashes the verify ran on this thread.
pub fn verify_counted(fs: &SimFs) -> (VerifyReport, u64) {
    let db = open(fs, opts(ilv(MAX_BACK))).expect("open");
    let before = gluon_storage::table2::ilv_value_hashes();
    let r = crate::ilv_map_util::no_panic(|| db.verify())
        .unwrap_or_else(|p| panic!("verify panicked: {p}"))
        .unwrap_or_else(|e| panic!("verify returned Err, not a report: {e}"));
    let hashes = gluon_storage::table2::ilv_value_hashes() - before;
    db.close().expect("close");
    (r, hashes)
}

/// Opens a copy of the shared fixture, rewrites its table with `plant`
/// applied (pages, the table's seed), and verifies: the report, and the
/// table as it was before the plant.
pub fn verify_planted(plant: impl FnOnce(&mut Vec<PageBuf>, u64)) -> (VerifyReport, TableInfo) {
    let (fs, t, _) = shared();
    let db = open(&fs, opts(ilv(MAX_BACK))).expect("open");
    edit_table(&fs, plant);
    let r = crate::ilv_map_util::no_panic(|| db.verify())
        .unwrap_or_else(|p| panic!("verify panicked: {p}"))
        .unwrap_or_else(|e| panic!("verify returned Err, not a report: {e}"));
    db.close().expect("close");
    (r, t)
}

/// What a planted fault must be reported as. `None` fields are not
/// checked.
#[derive(Debug, Clone, Copy)]
pub struct Want {
    pub rule: Rule,
    pub key_page: Option<u32>,
    pub page: Option<u32>,
    pub count: Option<u32>,
}

pub fn want(rule: Rule) -> Want {
    Want {
        rule,
        key_page: None,
        page: None,
        count: None,
    }
}

impl Want {
    pub fn key_page(mut self, p: u32) -> Want {
        self.key_page = Some(p);
        self
    }
    pub fn page(mut self, p: u32) -> Want {
        self.page = Some(p);
        self
    }
    pub fn count(mut self, n: u32) -> Want {
        self.count = Some(n);
        self
    }
}

pub fn show(r: &VerifyReport) -> String {
    let mut s = crate::verify_util::show(r);
    for p in &r.problems {
        s.push_str(&format!("\n  rule {:?}", p.rule));
    }
    s
}

/// The problems of `r` are exactly `wants`, in order, all on `t`'s file,
/// each with its rule (and the fields a [`Want`] gives). Nothing else is
/// reported, on any file.
#[track_caller]
pub fn only(r: &VerifyReport, t: &TableInfo, wants: &[Want], what: &str) {
    assert_eq!(
        r.problems.len(),
        wants.len(),
        "{what}: want exactly {} problem(s) {wants:?}; {}",
        wants.len(),
        show(r)
    );
    assert_eq!(r.problems_total, wants.len() as u64, "{what}; {}", show(r));
    for (i, (p, w)) in r.problems.iter().zip(wants).enumerate() {
        assert!(
            p.file.ends_with(&t.name),
            "{what}: problem {i} names {}, not the table {}; {}",
            p.file,
            t.name,
            show(r)
        );
        let f = p.rule.as_ref().unwrap_or_else(|| {
            panic!(
                "{what}: problem {i} names no rule (want {:?}); {}",
                w.rule,
                show(r)
            )
        });
        assert_eq!(f.rule, w.rule, "{what}: problem {i}'s rule; {}", show(r));
        if let Some(kp) = w.key_page {
            assert_eq!(
                f.key_page,
                Some(kp),
                "{what}: problem {i}'s key page; {}",
                show(r)
            );
        }
        if let Some(pg) = w.page {
            assert_eq!(f.page, Some(pg), "{what}: problem {i}'s page; {}", show(r));
        }
        if let Some(n) = w.count {
            assert_eq!(f.count, Some(n), "{what}: problem {i}'s count; {}", show(r));
        }
    }
}

/// The report of `t` in `r`.
#[track_caller]
pub fn table_report<'a>(r: &'a VerifyReport, name: &str) -> &'a TableReport {
    r.table_reports
        .iter()
        .find(|x| x.file.ends_with(name))
        .unwrap_or_else(|| panic!("no table report for {name}: {:?}", r.table_reports))
}

// ───────────────────────────── plants ─────────────────────────────

/// Rewrites `rhash[j]` of key page `kp` with `v` and reseals it.
pub fn set_rhash(pages: &mut [PageBuf], seed: u64, kp: u32, j: usize, v: u64) {
    let b = &mut pages[kp as usize];
    let at = rhash_off(b, j);
    wr64(b, at, v);
    reseal(b, seed);
}

/// Every `rhash` entry of every key page that covers `page`, as (key page,
/// j).
pub fn covering_entries(pages: &[PageBuf], page: u32) -> Vec<(u32, usize)> {
    let mut out = Vec::new();
    let f = pages.last().unwrap();
    let group_pages = rd32(f, FT_GROUP_PAGES);
    let mut p = 0u32;
    while p < group_pages {
        let b = &pages[p as usize];
        let run = rd16(b, H_RUN_PAGES) as u32;
        if rd16(b, H_FLAGS) as u16 & crate::ilv_page_util::HAS_RUN != 0 {
            let ho = head_off(b);
            let base = rd32(b, ho);
            let head = rd16(b, ho + 4);
            let covered = (head + rend_last(b)).div_ceil(PAGE);
            for j in 0..covered {
                let pg = if j == 0 {
                    base
                } else if head > 0 {
                    p + j as u32
                } else {
                    base + j as u32
                };
                if pg == page {
                    out.push((p, j));
                }
            }
        }
        p += 1 + run;
    }
    out
}

/// Rewrites value page `page` with `f` and every covering `rhash` entry
/// with its new hash (so I5 and I8 still hold).
pub fn rewrite_value_page(
    pages: &mut [PageBuf],
    seed: u64,
    page: u32,
    f: impl FnOnce(&mut PageBuf),
) {
    f(&mut pages[page as usize]);
    let h = page_hash(&pages[page as usize]);
    for (kp, j) in covering_entries(pages, page) {
        set_rhash(pages, seed, kp, j, h);
    }
}

/// Changes map page `m`'s payload with `f`, then reseals it.
pub fn edit_map(pages: &mut [PageBuf], seed: u64, f: impl FnOnce(&mut PageBuf)) {
    let (first, n) = map_section(pages);
    assert_eq!(n, 1, "test bug: the fixture's map is one page");
    let b = &mut pages[first as usize];
    f(b);
    reseal(b, seed);
}

/// The offset in the map page of key page ordinal `ord`'s record.
pub fn record_at(pages: &[PageBuf], ord: usize) -> usize {
    let (first, _) = map_section(pages);
    record_offsets(&pages[first as usize])[ord]
}

/// Changes the footer's payload with `f`, then reseals it.
pub fn edit_footer(pages: &mut [PageBuf], seed: u64, f: impl FnOnce(&mut PageBuf)) {
    let b = pages.last_mut().unwrap();
    f(b);
    reseal(b, seed);
}

/// The footer page's number.
pub fn footer_page(t: &TableInfo) -> u32 {
    t.pages() - 1
}

/// Table `name` of `fs`'s store rewritten with `f` applied (pages, seed).
pub fn edit_named(fs: &SimFs, name: &str, f: impl FnOnce(&mut Vec<PageBuf>, u64)) {
    let t = verify_util::sim_tables(fs)
        .into_iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("test bug: no table {name}"));
    let mut pages = pages_of(&t);
    f(&mut pages, t.identity().seed());
    verify_util::rewrite(fs, &t.path, pages.as_flattened());
}

// ───────────────────────────── the region fixture under ILV ─────────────────────────────

/// `verify_util`'s fixture (every region: run values, large values, range
/// deletes, two index levels, a live WAL), built under `Interleaved {
/// max_back: 4 }`, so every table is an ILV table.
pub fn ilv_regions_opts() -> gluon_storage::Options {
    let mut o = verify_util::opts();
    o.value_layout = ilv(MAX_BACK);
    o
}

pub fn build_ilv_regions(fs: Arc<dyn Fs>, dir: &Path) {
    use crate::verify_util::{key, put_range};
    let db = Db::open(fs, dir, ilv_regions_opts()).expect("fixture: open");
    put_range(&db, 0..6_000, 0, false);
    db.delete_range(&key(1_000), Some(&key(1_010)))
        .expect("fixture: delete_range");
    db.flush().expect("fixture: flush");
    db.compact_all().expect("fixture: compact_all");
    put_range(&db, 3_000..3_600, 1, false);
    db.delete_range(&key(3_100), Some(&key(3_120)))
        .expect("fixture: delete_range");
    db.flush().expect("fixture: flush");
    put_range(&db, 4_000..4_400, 2, false);
    db.flush().expect("fixture: flush");
    put_range(&db, 5_000..5_100, 3, true);
    db.delete_range(&key(5_050), Some(&key(5_060)))
        .expect("fixture: delete_range");
    db.sync_wal().expect("fixture: sync_wal");
    db.close().expect("fixture: close");
}

pub fn ilv_regions_base() -> &'static SimFs {
    static B: OnceLock<SimFs> = OnceLock::new();
    B.get_or_init(|| {
        let fs = SimFs::new();
        build_ilv_regions(verify_util::arc(&fs), verify_util::dir());
        let ts = verify_util::sim_tables(&fs);
        assert!(
            ts.iter().all(is_ilv),
            "fixture: every table of the ILV region fixture is an ILV table"
        );
        let db = open(&fs, ilv_regions_opts()).expect("fixture: open");
        verify_util::fixture_report(&fs, &db);
        db.close().expect("fixture: close");
        fs
    })
}

pub fn ilv_regions() -> SimFs {
    ilv_regions_base().fork()
}
