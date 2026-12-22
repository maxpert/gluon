//! `repair` on interleaved (ILV) tables. The fixture is
//! `tests/ilv_verify_util`'s (read its module docs first); every repaired store
//! must read its model and verify clean.
//!
//! What repair saves and loses, by the kind of damage:
//!
//! - **A key page parses:** its inline entries are salvaged, and an
//!   out-of-line one only if every covered page it touches passes `rhash`
//!   (the clean store loses nothing; a damaged own page loses exactly the
//!   values touching it).
//! - **A key page does not parse:** its entries are lost as one key range;
//!   every other key page is salvaged, the ones whose ranges continue the
//!   same carried page included.
//! - **A shared page is damaged:** exactly the values that touch it are
//!   lost, on every sharer (the page shared by `max_back` + 1 key pages
//!   and the one shared by 3), and every other value of those key pages is
//!   salvaged.
//! - **A map page is damaged (verify rule M1), or the map is not the one its key
//!   pages give (rule M7):** no entry is lost, and the repaired table's new map
//!   verifies.
//! - **The footer is lost:** the walk salvages the ILV table whole, with
//!   `FLAG_ILV` read per page; a footer-less table whose key pages disagree
//!   on the flag is exactly one lost range (the manifest record's smallest
//!   to largest), nothing of it salvaged, while repair returns `Ok` and
//!   salvages the other table whole.
//!
//! And: a carried page 16 pages behind its key page (`max_back` 16) is salvaged;
//! the read window is 16 pages more than a runs table's, sized from the table's
//! page counts (81 pages for 64 value pages or more, `16 + window_pages(runs,
//! group_pages)` below), and a plan whose windows pass the background share is
//! `OverBudget` before any write; the twin store (an ILV table of inline values
//! only, beside a runs table) and an ILV table with range tombstones are
//! salvaged whole; flipped bytes never make repair panic; and crash cycles of a
//! repair of a damaged ILV store (`PowerLoss` and `Process`, several cycles per
//! seed) leave the old store or the repaired one, never anything else.
//!
//! Seeds: `GLUON_ILV9_SEEDS` / `GLUON_ILV9_SEED` (flips),
//! `GLUON_CRASH_SEEDS` / `GLUON_CRASH_SEED` (crash cycles; default 6).
//!
//! Run: `cargo test -p gluon-storage --release --test ilv_repair`.

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_rd_util;
mod ilv_read_util;
mod ilv_util;
mod ilv_verify_util;
mod meta_util;
mod rdel_fmt_util;
mod rdel_util;
mod verify_util;

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::budget::background_reserve;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::repair::{KeyRange, RepairOptions, RepairReport, TableRepair, repair};
use gluon_storage::{Db, WriteBatch};

use ilv_verify_util::named::{
    self, check_repaired, l0_store, over_budget, run_repair, small_opts, window_pages, windows,
};
use ilv_verify_util::*;
use verify_util::TableInfo;

fn table<'a>(r: &'a RepairReport, number: u64, what: &str) -> &'a TableRepair {
    r.tables
        .iter()
        .find(|t| t.number == number)
        .unwrap_or_else(|| panic!("{what}: table {number} is not in the report: {r:?}"))
}

fn all_keys(m: &Model) -> Vec<Vec<u8>> {
    m.keys().cloned().chain([b"g9999".to_vec()]).collect()
}

// ───────────────────────────── a key page parses ─────────────────────────────

/// The clean fixture repairs whole, through the manifest and with
/// `rebuild_manifest`.
#[test]
fn clean_ilv_store_repairs_whole() {
    for rebuild in [false, true] {
        let (fs, t, model) = shared();
        let what = format!("clean, rebuild_manifest {rebuild}");
        let r = run_repair(&fs, opts(ilv(MAX_BACK)), rebuild, &what);
        let tr = table(&r, t.meta.number, &what);
        assert_eq!(
            (
                tr.entries_recovered,
                tr.values_lost,
                tr.lost_ranges.len(),
                tr.range_dels_lost
            ),
            (ENTRIES, 0, 0, false),
            "{what}: {tr:?}"
        );
        assert!(!r.lost(), "{what}: lost() {r:?}");
        check_repaired(&fs, &model, &all_keys(&model), &what);
    }
}

#[test]
fn damaged_own_page_loses_only_its_value() {
    named::repair_damaged_page(OWN_PAGE);
}

// ───────────────────────────── a shared page is damaged ─────────────────────────────

#[test]
fn damaged_page_shared_by_max_back_plus_one_loses_the_values_touching_it() {
    named::repair_damaged_page(PAGE_5);
}

#[test]
fn damaged_page_shared_by_three_loses_the_values_touching_it() {
    named::repair_damaged_page(PAGE_3);
}

// ───────────────────────────── a key page does not parse ─────────────────────────────

/// K2 (p4, its range in the carried page 2) damaged: its 16 entries are
/// lost as a key range; K3 and K4, whose ranges continue the same carried
/// page, and every other key page are salvaged.
#[test]
fn unparsable_key_page_loses_its_entries_only() {
    let (fs, t, model) = shared();
    let lost: BTreeSet<Vec<u8>> = (0..16).map(|i| gkey(2, i)).collect();
    edit_table(&fs, |pages, _| pages[CARRIED_KP as usize][0x300] ^= 0x04);
    let what = "key page 4 damaged";
    let r = run_repair(&fs, opts(ilv(MAX_BACK)), false, what);
    let tr = table(&r, t.meta.number, what);
    assert_eq!(
        (tr.entries_recovered, tr.values_lost),
        (ENTRIES - 16, 0),
        "{what}: {tr:?}"
    );
    for k in &lost {
        assert!(
            tr.lost_ranges.iter().any(|lr| lr.contains(k)),
            "{what}: key {} of the damaged key page is in no lost range: {:?}",
            String::from_utf8_lossy(k),
            tr.lost_ranges
        );
    }
    let mut after = model.clone();
    after.retain(|k, _| !lost.contains(k));
    check_repaired(&fs, &after, &all_keys(&model), what);
}

// ───────────────────────────── the map ─────────────────────────────

/// A damaged map page (rule M1) and a record its key page does not give (rule
/// M7): nothing lost; the repaired store's new map verifies, rule M7 included.
#[test]
fn damaged_map_loses_nothing() {
    for m7 in [false, true] {
        let (fs, t, model) = shared();
        let what = if m7 { "M7 record" } else { "M1 map page" };
        edit_table(&fs, |pages, seed| {
            let (first, _) = map_section(pages);
            if m7 {
                let at = record_at(pages, 0);
                edit_map(pages, seed, |b| b[at + 2] ^= 1);
            } else {
                pages[first as usize][M_DATA] ^= 0x01;
            }
        });
        let r = run_repair(&fs, opts(ilv(MAX_BACK)), false, what);
        let tr = table(&r, t.meta.number, what);
        assert_eq!(
            (tr.entries_recovered, tr.values_lost, tr.lost_ranges.len()),
            (ENTRIES, 0, 0),
            "{what}: {tr:?}"
        );
        assert!(!r.lost(), "{what}: lost() {r:?}");
        check_repaired(&fs, &model, &all_keys(&model), what);
    }
}

// ───────────────────────────── the footer is lost ─────────────────────────────

/// The footer page damaged: the page-by-page walk, with `FLAG_ILV` read
/// per page, salvages the ILV table whole.
#[test]
fn lost_footer_salvages_the_ilv_table() {
    let (fs, t, model) = shared();
    edit_table(&fs, |pages, _| pages.last_mut().unwrap()[0x200] ^= 0x01);
    let what = "footer damaged";
    let r = run_repair(&fs, opts(ilv(MAX_BACK)), false, what);
    let tr = table(&r, t.meta.number, what);
    assert_eq!(
        (tr.entries_recovered, tr.values_lost, tr.lost_ranges.len()),
        (ENTRIES, 0, 0),
        "{what}: {tr:?}"
    );
    assert!(!r.lost(), "{what}: lost() {r:?}");
    check_repaired(&fs, &model, &all_keys(&model), what);
}

/// The footer damaged and K7 sealed again without `FLAG_ILV` (it has no
/// range, so it still parses as a runs key page): the parsed key pages
/// disagree, so the whole table is one lost range, from the manifest
/// record's smallest key to its largest, with no entry salvaged. Repair
/// returns `Ok` and salvages the other ILV table whole.
#[test]
fn lost_footer_with_disagreeing_flags_is_one_lost_range() {
    let (fs, t1, model) = shared();
    let mut seq = 5000;
    let mut mix = Mix(0x119_0003);
    let mut other = Model::new();
    {
        let db = open(&fs, opts(ilv(MAX_BACK))).expect("open");
        let mut b = WriteBatch::new();
        for g in 20..24 {
            for e in group(g, &[(1, 2000), (8, 900)], &mut seq, &mut mix) {
                b.put(&e.key, &e.value);
                other.insert(e.key, e.value);
            }
        }
        db.write(&b, true).expect("write");
        db.flush().expect("flush");
        db.close().expect("close");
    }
    let t2 = verify_util::sim_tables(&fs)
        .into_iter()
        .find(|t| t.name != t1.name)
        .expect("test bug: the second table");
    assert!(is_ilv(&t2), "test bug: the second table is ILV");
    edit_named(&fs, &t1.name, |pages, seed| {
        let b = &mut pages[INLINE_KP as usize];
        let f = rd16(b, H_FLAGS) as u16;
        assert!(f & ilv_page_util::HAS_RUN == 0, "test bug: K7 has no range");
        wr16(b, H_FLAGS, f & !ilv_page_util::FLAG_ILV);
        reseal(b, seed);
        pages.last_mut().unwrap()[0x200] ^= 0x01;
    });
    let what = "footer lost, key pages disagreeing on FLAG_ILV";
    let r = run_repair(&fs, opts(ilv(MAX_BACK)), false, what);
    let a = table(&r, t1.meta.number, what);
    assert_eq!(
        (a.entries_recovered, a.values_lost),
        (0, 0),
        "{what}: entries were salvaged from the disagreeing table: {a:?}"
    );
    assert_eq!(
        a.lost_ranges,
        vec![KeyRange {
            lower: Some(t1.meta.smallest.clone()),
            upper: Some(t1.meta.largest.clone()),
        }],
        "{what}: the table must be exactly one lost range, the manifest record's"
    );
    let b = table(&r, t2.meta.number, what);
    assert_eq!(
        (b.entries_recovered, b.values_lost, b.lost_ranges.len()),
        (other.len() as u64, 0, 0),
        "{what}: the other table is not salvaged whole: {b:?}"
    );
    let probe: Vec<Vec<u8>> = model.keys().chain(other.keys()).cloned().collect();
    check_repaired(&fs, &other, &probe, what);
}

// ───────────────────────────── the window ─────────────────────────────

/// `max_back` 16: K0's range ends mid page 2, 15 key pages of inline
/// values follow, and the key page at 18 continues page 2, 16 pages back.
/// Repair salvages every entry, that value included.
#[test]
fn carried_page_16_back_is_salvaged() {
    let mut spec = vec![vec![(0usize, 5000usize)]];
    spec.extend(inline_groups(15));
    spec.push(vec![(3, 600)]);
    let ins = groups(&spec, 0x119_0016);
    let fs = SimFs::new();
    let mut model = Model::new();
    {
        let db = open(&fs, opts(ilv(16))).expect("open");
        let mut b = WriteBatch::new();
        for e in &ins {
            b.put(&e.key, &e.value);
            model.insert(e.key.clone(), e.value.clone());
        }
        db.write(&b, true).expect("write");
        db.flush().expect("flush");
        db.close().expect("close");
    }
    let t = verify_util::sim_tables(&fs).remove(0);
    let rr = read_table(&t, Some(16));
    let k = rr
        .keys
        .iter()
        .find(|k| k.page == 18)
        .expect("test bug: a key page at 18");
    assert_eq!(
        (k.base, k.head > 0),
        (2, true),
        "test bug: key page 18 continues page 2"
    );
    let what = "a carried page 16 back";
    let r = run_repair(&fs, opts(ilv(16)), false, what);
    let tr = table(&r, t.meta.number, what);
    assert_eq!(
        (tr.entries_recovered, tr.values_lost, tr.lost_ranges.len()),
        (ins.len() as u64, 0, 0),
        "{what}: {tr:?}"
    );
    check_repaired(&fs, &model, &all_keys(&model), what);
}

/// 81 pages for an ILV table of 64 value pages or more.
#[test]
fn window_of_81_pages_is_over_budget_before_any_write() {
    named::window_over_budget();
}

/// An ILV table of 10 value pages (one key page, one 40,000-byte value):
/// its window is `16 + window_pages(10, 11)` = 27 pages. As many L0
/// tables as make that pass the background share return `OverBudget`
/// with nothing written; one fewer repairs; the same data as runs tables
/// (11-page windows) repairs.
#[test]
fn window_of_a_small_ilv_table_is_16_more() {
    let o = small_opts();
    let share = background_reserve(&o);
    let probe = l0_store(ilv(MAX_BACK), 1, 1, 40_000);
    let t = verify_util::sim_tables(&probe).remove(0);
    let runs_w = window_pages(
        t.footer.group_pages - t.footer.key_pages,
        t.footer.group_pages,
    );
    let w = windows(&probe)[0];
    assert!(
        w == 16 + runs_w && w < 81,
        "test bug: a small table: window {w}, runs window {runs_w}"
    );
    let page = 4096u64;
    let n_ok = share / (u64::from(w) * page);
    let n_over = n_ok + 1;
    assert!(
        n_over * u64::from(runs_w) * page <= share && n_ok >= 2,
        "test bug: share {share} B, {n_over} runs windows of {runs_w} pages"
    );
    run_repair(
        &l0_store(ValueLayout::Runs, n_over, 1, 40_000),
        o.clone(),
        false,
        "the same data as runs tables",
    );
    run_repair(
        &l0_store(ilv(MAX_BACK), n_ok, 1, 40_000),
        o.clone(),
        false,
        &format!("{n_ok} small ILV tables"),
    );
    let what = format!("{n_over} small ILV tables of {w}-page windows, share {share} B");
    over_budget(&l0_store(ilv(MAX_BACK), n_over, 1, 40_000), o, &what);
}

// ─────────────────── the twin store, and range tombstones ───────────────────

/// The twin store (an ILV table of inline values only beside a runs table): both
/// salvaged whole, through the manifest and with `rebuild_manifest`.
#[test]
fn ilv_twin_repairs_whole() {
    use ilv_map_util::store::{self, KEYS};
    for rebuild in [false, true] {
        let what = format!("the twin store, rebuild_manifest {rebuild}");
        let s = store::build();
        s.make_b_ilv();
        let mut ro = RepairOptions::new(store::options());
        ro.rebuild_manifest = rebuild;
        let r = repair(s.fs(), Path::new(ilv_map_util::DIR), &ro)
            .unwrap_or_else(|e| panic!("{what}: repair: {e}"));
        for f in [&s.a, &s.b] {
            let tr = table(&r, f.number, &what);
            assert_eq!(
                (tr.entries_recovered, tr.values_lost, tr.lost_ranges.len()),
                (u64::from(KEYS), 0, 0),
                "{what}: {} not salvaged whole: {tr:?}",
                f.name
            );
        }
        assert!(!r.lost(), "{what}: lost() {r:?}");
        let db = Db::open(s.fs(), Path::new(ilv_map_util::DIR), store::options())
            .expect("reopen after repair");
        store::check_all(&db, 'a', &what);
        store::check_all(&db, 'b', &what);
        db.close().expect("close");
    }
}

/// An ILV table with range tombstones at L1 over a runs table at L2: both
/// salvaged whole, the fragments kept (nothing lost, no resurrection
/// span), through the manifest and with `rebuild_manifest`.
#[test]
fn ilv_table_with_range_tombstones_repairs_whole() {
    let frags = vec![
        ilv_map_util::rd_frag(b"k0050", Some(b"k0060"), &[5000, 4000]),
        ilv_map_util::rd_frag(b"k0150", Some(b"k0170"), &[5100]),
    ];
    for rebuild in [false, true] {
        let what = format!("ILV with range tombstones, rebuild_manifest {rebuild}");
        let s = ilv_rd_util::build(frags.clone());
        let entries = s.t.spec.key_pages.iter().flatten().count() as u64;
        let mut ro = RepairOptions::new(ilv_rd_util::opts());
        ro.rebuild_manifest = rebuild;
        let r = repair(Arc::new(s.sim.clone()), ilv_rd_util::dir(), &ro)
            .unwrap_or_else(|e| panic!("{what}: repair: {e}"));
        let tr = table(&r, ilv_rd_util::ILV_N, &what);
        assert_eq!(
            (
                tr.entries_recovered,
                tr.values_lost,
                tr.lost_ranges.len(),
                tr.range_dels_lost
            ),
            (entries, 0, 0, false),
            "{what}: the ILV table: {tr:?}"
        );
        let d = table(&r, ilv_rd_util::DEEP_N, &what);
        assert_eq!(
            (
                d.entries_recovered,
                d.values_lost,
                d.lost_ranges.len(),
                d.range_dels_lost
            ),
            (ilv_rd_util::DEEP_KEYS, 0, 0, false),
            "{what}: the runs table: {d:?}"
        );
        assert!(!r.lost(), "{what}: lost() {r:?}");
        assert!(
            r.possible_resurrection.is_empty(),
            "{what}: {:?}",
            r.possible_resurrection
        );
        let db = ilv_rd_util::open_on(Arc::new(s.sim.clone()), ilv_rd_util::opts())
            .unwrap_or_else(|e| panic!("{what}: reopen: {e}"));
        ilv_rd_util::check_reads(&db, &s.frags, &what);
        db.close().expect("close");
    }
}

// ───────────────────────────── corrupt bytes ─────────────────────────────

/// Seeded flips in three pages of the fixture's table at once: repair
/// never panics and returns `Ok`, and what it salvages reads back as the
/// model has it.
#[test]
fn flipped_bytes_never_make_repair_panic() {
    for seed in il9_seeds(6) {
        let mut rng = SimRng::new(seed ^ 0x0110_F11F);
        let (fs, t, model) = shared();
        let n = t.pages();
        let mut flips = Vec::new();
        for _ in 0..3 {
            let (p, at, x) = (
                rng.below(u64::from(n)) as usize,
                rng.below(4096) as usize,
                1u8 << rng.below(8),
            );
            flips.push((p, at, x));
        }
        edit_table(&fs, |pages, _| {
            for &(p, at, x) in &flips {
                pages[p][at] ^= x;
            }
        });
        let what = format!("seed {seed} (GLUON_ILV9_SEED={seed}): flips {flips:?}");
        run_repair(&fs, opts(ilv(MAX_BACK)), false, &what);
        let db = open(&fs, opts(ilv(MAX_BACK))).unwrap_or_else(|e| panic!("{what}: reopen: {e}"));
        for (k, v) in &model {
            let got = db
                .get(k)
                .unwrap_or_else(|e| panic!("{what}: get after repair: {e}"));
            assert!(
                got.is_none() || got.as_ref() == Some(v),
                "{what}: key {} reads a value it never had",
                String::from_utf8_lossy(k)
            );
        }
        db.close().expect("close");
    }
}

// ───────────────────────────── crash cycles ─────────────────────────────

fn crash_seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_CRASH_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_CRASH_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

/// Mutating operations a repair of `fs` takes (on a fork).
fn repair_ops(fs: &SimFs) -> u64 {
    let f = fs.fork();
    let before = f.mutating_ops();
    run_repair(&f, opts(ilv(MAX_BACK)), false, "counting a repair's ops");
    (f.mutating_ops() - before).max(1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum After {
    Old,
    Repaired,
}

/// After a crash: the store opens and is the old one (the original table)
/// or a repaired one (no original number); every key whose value does not
/// touch the damaged page reads the model, and in a repaired store every
/// one that does reads nothing; the original table's bytes are in the
/// directory or in `lost/`.
fn check_crashed(
    fs: &SimFs,
    orig: &TableInfo,
    model: &Model,
    hit: &BTreeSet<Vec<u8>>,
    ctx: &str,
) -> After {
    let st = verify_util::state(&verify_util::arc(fs), verify_util::dir());
    let numbers: BTreeSet<u64> = st.levels.iter().flatten().map(|m| m.number).collect();
    let after = if numbers == BTreeSet::from([orig.meta.number]) {
        After::Old
    } else if numbers.iter().all(|&n| n > orig.meta.number) {
        After::Repaired
    } else {
        panic!("{ctx}: neither the old store nor a repaired one: tables {numbers:?}");
    };
    let db = open(fs, opts(ilv(MAX_BACK))).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    for (k, v) in model {
        if hit.contains(k) {
            if after == After::Repaired {
                let got = db.get(k).unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
                assert_eq!(got, None, "{ctx} ({after:?}): a lost value reads back");
            }
            continue;
        }
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx} ({after:?}): get: {e}"));
        assert_eq!(got.as_ref(), Some(v), "{ctx} ({after:?}): get");
    }
    db.close().expect("close");
    let dir = verify_util::dir();
    let mut names: Vec<std::path::PathBuf> = vec![dir.join(&orig.name)];
    if let Ok(lost) = fs.list(&dir.join("lost")) {
        names.extend(lost.into_iter().map(|n| dir.join("lost").join(n)));
    }
    assert!(
        names
            .iter()
            .any(|p| fs.read_all(p).is_ok_and(|b| b == orig.bytes)),
        "{ctx} ({after:?}): the original table is neither in the directory nor in lost/"
    );
    after
}

/// Crash cycles over a repair of the fixture with page 2 (shared by 5 key
/// pages) damaged: per seed up to 3 cycles of a repair cut after a seeded
/// number of operations, then a seeded `PowerLoss` or `Process` crash, and
/// [`check_crashed`]. A store still old after its cycles is repaired once
/// more without a crash: the same counts as a reference repair, and the
/// repaired store reads the model and verifies clean.
#[test]
fn repair_crash_cycles() {
    let (base, _, model) = shared();
    let hit = touching(&base, PAGE_5);
    edit_table(&base, |pages, _| pages[PAGE_5 as usize][100] ^= 0x10);
    let orig = verify_util::sim_tables(&base).remove(0);
    let reference = {
        let f = base.fork();
        run_repair(&f, opts(ilv(MAX_BACK)), false, "the reference repair")
    };
    let counts = |r: &RepairReport| -> Vec<(u64, u64, usize)> {
        r.tables
            .iter()
            .map(|t| (t.entries_recovered, t.values_lost, t.lost_ranges.len()))
            .collect()
    };
    let mut after_model = model.clone();
    for k in &hit {
        after_model.remove(k);
    }
    let mut failed = Vec::new();
    for seed in crash_seeds(6) {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut rng = SimRng::new(seed ^ 0x0110_C4A5);
            let mut fs = base.fork();
            let mut hist: Vec<String> = Vec::new();
            let mut done = false;
            for cycle in 0..3 {
                let cut = 1 + rng.below(repair_ops(&fs));
                let kind = if rng.chance(1, 2) {
                    CrashKind::PowerLoss
                } else {
                    CrashKind::Process
                };
                fs.cut_power_after(cut);
                let res = repair(
                    verify_util::arc(&fs),
                    verify_util::dir(),
                    &RepairOptions::new(opts(ilv(MAX_BACK))),
                );
                let _ = fs.take_cut();
                hist.push(format!(
                    "cut after {cut}, {kind:?}, repair Ok {}",
                    res.is_ok()
                ));
                fs = fs.crash(kind, &mut rng);
                let ctx = format!("seed {seed} (GLUON_CRASH_SEED={seed}), cycle {cycle}, {hist:?}");
                if check_crashed(&fs, &orig, &model, &hit, &ctx) == After::Repaired {
                    done = true;
                    break;
                }
            }
            let ctx = format!("seed {seed} (GLUON_CRASH_SEED={seed}), after {hist:?}");
            if !done {
                let again = run_repair(&fs, opts(ilv(MAX_BACK)), false, &ctx);
                assert_eq!(
                    counts(&again),
                    counts(&reference),
                    "{ctx}: a repair after crashes gives another result"
                );
                assert_eq!(
                    check_crashed(&fs, &orig, &model, &hit, &ctx),
                    After::Repaired,
                    "{ctx}"
                );
            }
            check_repaired(&fs, &after_model, &all_keys(&model), &ctx);
        }));
        if let Err(p) = r {
            eprintln!("seed {seed} FAILED: {}", g1_util::panic_text(p.as_ref()));
            failed.push(seed);
        }
    }
    assert!(
        failed.is_empty(),
        "failing seeds {failed:?} (replay one with GLUON_CRASH_SEED=n)"
    );
}
