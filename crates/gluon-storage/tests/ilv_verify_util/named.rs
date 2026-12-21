//! Slices IL9+IL10: the named test bodies. `tests/ilv_verify.rs` and
//! `tests/ilv_repair.rs` run each as a test; `tests/ilv_verify_canary.rs`
//! plants a bug (`verify::canary`, `page::canary`) and requires the named
//! body to fail with it and pass without it.

use std::collections::BTreeSet;
use std::path::Path;

use gluon_storage::budget::background_reserve;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::repair::{RepairOptions, RepairReport, repair};
use gluon_storage::verify::ProblemKind;
use gluon_storage::{Db, Options, WriteBatch};

use super::*;
use crate::verify_util::named::{Region, locate};
use crate::verify_util::{self, TableInfo};

// ───────────────────────────── verify ─────────────────────────────

/// A clean ILV table verifies clean, its report has the counts of §I.5.1
/// item 7, and every value page is hashed exactly once (3 value pages,
/// two of them shared).
pub fn clean_hashed_once() {
    let (fs, t, _) = shared();
    let (r, hashes) = verify_counted(&fs);
    assert!(r.is_clean(), "a clean ILV store: {}", show(&r));
    assert_eq!(r.tables, 1, "tables checked; {}", show(&r));
    let want = want_report(&t);
    assert_eq!(
        (want.value_pages, want.shared_pages, want.padded_bytes),
        (3, 2, 1288),
        "test bug: the fixture's counts"
    );
    assert_eq!(
        table_report(&r, &t.name),
        &want,
        "the table's report (§I.5.1 item 7)"
    );
    assert_eq!(
        hashes, want.value_pages,
        "every value page is hashed exactly once (§I.5.1 item 3): {hashes} hashes for {} \
         value pages",
        want.value_pages
    );
}

/// The last sharer of `page` (one of [`PAGE_5`], [`PAGE_3`]) holds a wrong
/// `rhash` entry for it, every other sharer the right one: I5 (that key
/// page, one entry differs), then I8 for the same page (two covering key
/// pages whose entries differ, one of them the last sharer), and nothing
/// else.
pub fn last_sharer_wrong(page: u32) {
    let sharers: &[u32] = if page == PAGE_5 {
        &SHARERS_5
    } else {
        &SHARERS_3
    };
    let last = *sharers.last().unwrap();
    let (r, t) = verify_planted(|pages, seed| {
        let (kp, j) = *covering_entries(pages, page)
            .last()
            .expect("test bug: no covering entry");
        assert_eq!(kp, last, "test bug: the last sharer");
        let at = rhash_off(&pages[kp as usize], j);
        let v = rd64(&pages[kp as usize], at) ^ 1;
        set_rhash(pages, seed, kp, j, v);
    });
    let what = format!(
        "page {page} shared by {} key pages, the last one's entry wrong",
        sharers.len()
    );
    only(
        &r,
        &t,
        &[
            want(Rule::I5).key_page(last).page(page).count(1),
            want(Rule::I8).page(page),
        ],
        &what,
    );
    let i5 = r.problems[0].rule.as_ref().unwrap();
    let i8 = r.problems[1].rule.as_ref().unwrap();
    assert_eq!(
        r.problems[0].kind,
        ProblemKind::Checksum,
        "{what}: I5 is a hash that does not verify; {}",
        show(&r)
    );
    let (a, b) = (i8.key_page, i8.other_key_page);
    let ok = |k: Option<u32>| k.is_some_and(|k| sharers.contains(&k));
    assert!(
        ok(a) && ok(b) && a != b && (a == Some(last)) != (b == Some(last)),
        "{what}: I8 must name two covering key pages whose entries differ, one of them {last}: \
         {i8:?} (I5 {i5:?})"
    );
}

/// I6: the last key page with a range starts it one byte past where the
/// range before ended (its pages, hashes and record unchanged).
pub fn plant_i6() {
    let (r, t) = verify_planted(|pages, seed| {
        let b = &mut pages[LAST_RANGED_KP as usize];
        let ho = head_off(b);
        let head = rd16(b, ho + 4) as u16;
        assert!(head > 0, "test bug: K6 continues a page");
        wr16(b, ho + 4, head + 1);
        reseal(b, seed);
    });
    only(
        &r,
        &t,
        &[want(Rule::I6).key_page(LAST_RANGED_KP)],
        "I6: a one-byte gap before the last range",
    );
}

/// I7: a non-zero byte in the table-end pad of page 7, every covering
/// `rhash` entry updated to the page's new hash.
pub fn plant_i7() {
    let (r, t) = verify_planted(|pages, seed| {
        rewrite_value_page(pages, seed, PAGE_3, |p| {
            assert_eq!(p[4000], 0, "test bug: the pad");
            p[4000] = 0x5A;
        });
    });
    only(
        &r,
        &t,
        &[want(Rule::I7).page(PAGE_3)],
        "I7: a non-zero pad byte after the stream's end",
    );
}

/// M7: K0's record names a tag one off (every open check still passes).
pub fn plant_m7() {
    let mut map_page = 0;
    let (r, t) = verify_planted(|pages, seed| {
        map_page = map_section(pages).0;
        let at = record_at(pages, 0);
        edit_map(pages, seed, |b| {
            assert_eq!(b[at], 1, "test bug: K0's record lists one tag");
            b[at + 2] ^= 1;
        });
    });
    only(
        &r,
        &t,
        &[want(Rule::M7).key_page(0).page(map_page)],
        "M7: a record that is not the one its key page gives",
    );
}

/// A bit of `region` of a table of the ILV region fixture rots under an
/// open store: `verify` reports `Checksum` for that table and nothing for
/// any other file (the ILV form of `verify_util::named::flip_region`).
pub fn ilv_flip_region(region: Region) {
    let fs = ilv_regions();
    let db = open(&fs, ilv_regions_opts()).expect("open");
    let ts = verify_util::sim_tables(&fs);
    let (t, range) = locate(&ts, region);
    assert!(is_ilv(&t), "test bug: {} is not an ILV table", t.name);
    let rot = verify_util::rot_in(&fs, &t.path, range);
    let r = verify_util::verify(&db);
    verify_util::assert_detected(
        &r,
        &t.name,
        ProblemKind::Checksum,
        &format!("ILV {region:?}: {rot:?} in {} (L{})", t.name, t.level),
    );
}

pub fn ilv_run_page_flip() {
    ilv_flip_region(Region::RunPage);
}

pub fn ilv_value_page_flip() {
    ilv_flip_region(Region::ValuePage);
}

pub fn ilv_filter_flip() {
    ilv_flip_region(Region::FilterRun);
}

pub fn ilv_index_flip() {
    ilv_flip_region(Region::IndexRun);
}

pub fn ilv_range_del_flip() {
    ilv_flip_region(Region::RangeDel);
}

/// One key page of every ILV table rots before open: every one is
/// reported as `Checksum` in its page (the ILV form of
/// `every_table_flip_reported`).
pub fn ilv_every_table_flip_reported() {
    let fs = ilv_regions();
    let ts = verify_util::sim_tables(&fs);
    let mut flipped = Vec::new();
    for (i, t) in ts.iter().enumerate() {
        let p = verify_util::key_page_near(t, 0.2 + 0.6 * i as f64 / ts.len() as f64);
        let rot = verify_util::rot_in(&fs, &t.path, verify_util::in_page(p, 0, verify_util::PAGE));
        flipped.push((t.name.clone(), p, rot));
    }
    let db = open(&fs, ilv_regions_opts()).expect("open");
    let r = verify_util::verify(&db);
    for (name, p, rot) in &flipped {
        let page = verify_util::in_page(*p, 0, verify_util::PAGE);
        assert!(
            verify_util::of(&r, name).iter().any(|x| {
                x.kind == ProblemKind::Checksum && x.offset.is_some_and(|o| page.contains(&o))
            }),
            "{rot:?} (key page {p} of ILV table {name}) not reported as Checksum in its page; {}",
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
}

// ───────────────────────────── repair ─────────────────────────────

/// A real repair of `fs` with `o`, which must not panic or fail.
#[track_caller]
pub fn run_repair(fs: &SimFs, o: Options, rebuild: bool, what: &str) -> RepairReport {
    let mut ro = RepairOptions::new(o);
    ro.rebuild_manifest = rebuild;
    crate::ilv_map_util::no_panic(|| repair(verify_util::arc(fs), verify_util::dir(), &ro))
        .unwrap_or_else(|p| panic!("{what}: repair panicked: {p}"))
        .unwrap_or_else(|e| panic!("{what}: repair returned Err: {e:?}"))
}

/// The repaired store `fs` reads `model` (every key of `probe`, and
/// scans), and verifies clean.
#[track_caller]
pub fn check_repaired(fs: &SimFs, model: &Model, probe: &[Vec<u8>], what: &str) {
    let db = open(fs, opts(ilv(MAX_BACK))).unwrap_or_else(|e| panic!("{what}: reopen: {e}"));
    check_reads(&db, model, None, probe, what);
    let r = crate::ilv_map_util::no_panic(|| db.verify())
        .unwrap_or_else(|p| panic!("{what}: verify panicked: {p}"))
        .unwrap_or_else(|e| panic!("{what}: verify: {e}"));
    assert!(r.is_clean(), "{what}: the repaired store: {}", show(&r));
    db.close().expect("close");
}

/// One byte of value page `page` of the shared fixture flipped (its
/// covering entries left as they were): repair loses exactly the values
/// that touch it, on every sharer, and salvages every other entry; the
/// repaired store reads the others and none of the lost ones, and
/// verifies clean (§I.5.3 rows 1 and 3).
pub fn repair_damaged_page(page: u32) {
    let (fs, t, model) = shared();
    let hit = touching(&fs, page);
    let what = format!("value page {page} damaged ({} values touch it)", hit.len());
    edit_table(&fs, |pages, _| pages[page as usize][100] ^= 0x10);
    let r = run_repair(&fs, opts(ilv(MAX_BACK)), false, &what);
    let tr = r
        .tables
        .iter()
        .find(|x| x.number == t.meta.number)
        .unwrap_or_else(|| panic!("{what}: the table is not in the report: {r:?}"));
    assert_eq!(
        (tr.entries_recovered, tr.values_lost, tr.lost_ranges.len()),
        (ENTRIES - hit.len() as u64, hit.len() as u64, 0),
        "{what}: (entries_recovered, values_lost, lost ranges): {tr:?}"
    );
    assert!(r.lost(), "{what}: lost() is false");
    let mut after = model.clone();
    for k in &hit {
        after.remove(k);
    }
    let probe: Vec<Vec<u8>> = model.keys().cloned().collect();
    check_repaired(&fs, &after, &probe, &what);
}

/// Options whose background share is near its floor (about 3.2 MiB), as
/// `tests/repair_refusals.rs` has them; `Runs`.
pub fn small_opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 8 << 20;
    o.max_imms = 1;
    o.l0_compaction_trigger = 1;
    o.l0_stop_trigger = 1;
    o.table_bytes = 64 << 10;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o
}

/// A store of `tables` L0 tables, each one flush of 16 entries (keys
/// `w{t}/e{i}`) of which `big` entries (the first ones) hold a value of
/// `len` bytes and the rest 1 byte, written under `layout`.
pub fn l0_store(layout: ValueLayout, tables: u64, big: usize, len: usize) -> SimFs {
    let fs = SimFs::new();
    let mut o = small_opts();
    o.l0_compaction_trigger = 128;
    o.l0_stop_trigger = 128;
    o.table_bytes = 64 << 20;
    o.value_layout = layout;
    let db = Db::open(verify_util::arc(&fs), verify_util::dir(), o).expect("test: open");
    for t in 0..tables {
        let mut b = WriteBatch::new();
        for i in 0..16usize {
            let n = if i < big { len } else { 1 };
            b.put(
                format!("w{t:04}/e{i:02}").as_bytes(),
                &verify_util::fill(t << 8 | i as u64, n),
            );
        }
        db.write(&b, true).expect("test: write");
        db.flush().expect("test: flush");
    }
    assert_eq!(
        db.shape().tables.first().copied(),
        Some(tables as usize),
        "test bug: want {tables} L0 tables: {:?}",
        db.shape()
    );
    db.close().expect("test: close");
    fs
}

/// Today's runs window (`repair.rs` `window_pages`): one group at least,
/// 16 pages at least, no more than the group region.
pub fn window_pages(runs: u32, group_pages: u32) -> u32 {
    let group = 1 + runs.min(64);
    group.max(16).min(group_pages.max(group))
}

/// The window §I.5.3 gives each input of `fs`, in pages: `16 +
/// window_pages(runs, group_pages)` on an ILV table, `window_pages` on a
/// runs table.
pub fn windows(fs: &SimFs) -> Vec<u32> {
    verify_util::sim_tables(fs)
        .iter()
        .map(|t| {
            let f = &t.footer;
            let w = window_pages(f.group_pages - f.key_pages, f.group_pages);
            if is_ilv(t) { 16 + w } else { w }
        })
        .collect()
}

/// Repair of `fs` under `o` must return `OverBudget` and change nothing.
#[track_caller]
pub fn over_budget(fs: &SimFs, o: Options, what: &str) {
    let before = verify_util::image(fs, verify_util::dir());
    match repair(
        verify_util::arc(fs),
        verify_util::dir(),
        &RepairOptions::new(o),
    ) {
        Err(gluon_storage::Error::OverBudget(_)) => {}
        other => panic!("{what}: want OverBudget, got {:?}", other.map(|r| r.lost())),
    }
    assert!(
        verify_util::image(fs, verify_util::dir()) == before,
        "{what}: a repair refused OverBudget changed the store"
    );
}

/// §I.5.3 (the window): ILV tables of 64 value pages or more count 81
/// pages each; slice CC (IL10 minor 6) adds the cursor's `owned` buffer,
/// at most 64 KiB (16 pages), the bytes of a value that straddles a
/// carried page and the key page's own pages: 97 pages per ILV cursor. A
/// runs cursor never joins pages, so it counts its 65-page window alone.
/// With as many L0 tables (one cursor each) as make 97 pages each pass the
/// background share while 81 (the window without the buffer) and 65 (a
/// runs table's window) do not, repair of the ILV store returns
/// `OverBudget` before any write; the same data written as runs tables
/// repairs; and one table fewer of the ILV store repairs.
pub fn window_over_budget() {
    let o = small_opts();
    let share = background_reserve(&o);
    let page = 4096u64;
    let n_ok = share / (97 * page);
    let n_over = n_ok + 1;
    assert!(
        n_over * 81 * page <= share && n_ok >= 2,
        "test bug: share {share} B: {n_over} windows of 81 pages (65 + 16) must fit"
    );
    // Five 60,000-byte values: 74 value pages or more.
    let ilv_over = l0_store(ilv(MAX_BACK), n_over, 5, 60_000);
    let w = windows(&ilv_over);
    assert!(
        w.iter().all(|&x| x == 81),
        "test bug: every table has 64 value pages or more: windows {w:?}"
    );
    let what = format!(
        "{n_over} ILV tables of 81-page windows and a 16-page owned buffer each, share {share} B"
    );
    over_budget(&ilv_over, o.clone(), &what);
    let runs = l0_store(ValueLayout::Runs, n_over, 5, 60_000);
    let w = windows(&runs);
    assert!(w.iter().all(|&x| x == 65), "test bug: runs windows {w:?}");
    run_repair(&runs, o.clone(), false, "the same data as runs tables");
    let ilv_ok = l0_store(ilv(MAX_BACK), n_ok, 5, 60_000);
    run_repair(
        &ilv_ok,
        o,
        false,
        &format!("{n_ok} ILV tables of 97-page cursors"),
    );
}
