//! Slices IL9+IL10, the verify half (design 06 revision 7, §I.5.1, §I.2.3
//! I1-I8, §I.2.4 M1-M7, §I.2.5 P1-P5, §I.8 IL9): `Db::verify` on ILV
//! tables. The fixture and the plants are `tests/ilv_verify_util`'s (read
//! its module docs first).
//!
//! - **Clean:** the shared fixture verifies clean, its table report has
//!   §I.5.1 item 7's counts, and every value page is hashed exactly once;
//!   seeded random ILV stores (flushed, then compacted, at random
//!   `max_back`) verify clean with the reference reader's counts; a mixed
//!   store (a runs table and an ILV table) verifies; the IL2 twin (an ILV
//!   table of inline values only) and an ILV table with range tombstones
//!   verify clean (they were refused until IL9).
//! - **One planted fault per rule**, every other checksum and hash kept
//!   valid: reported with its rule, its table and its page, and nothing
//!   else. I5 with I8 on a shared page is reported as I5 then I8
//!   (§I.5.1's report order). I4's plant is in `tests/cc_ilv_minors.rs`
//!   (slice CC, IL9+IL10 minor 1): `run_pages` 1 on the last key page, an
//!   inline-only page (resealed), puts its group past `group_pages`, and
//!   verify reports I4 alone. (This header said until CC that no table
//!   could break I4 first; that was wrong.)
//! - **Shared pages:** a page shared by `max_back` + 1 = 5 key pages and
//!   one shared by 3: damaged with agreeing entries, I5 once with the count
//!   of covering key pages; a wrong entry in the last sharer only, I5 and
//!   I8.
//! - **Shell:** a damaged map page on a shell table: gets and scans still
//!   answer (the fallback), and verify reports M1.
//! - **Deferred from IL3+IL4 (b):** an ILV table with range tombstones
//!   whose section, rewritten under the open store, extends its real
//!   bounds past its manifest record's: `Bounds`.
//! - **The ILV forms of slice 059's region tests** (the named bodies the
//!   canaries plant `SkipsRunPages` and the rest under).
//! - **Corrupt bytes:** a byte flipped anywhere in the table, sealed again
//!   or not, never makes verify panic or return `Err`; unsealed, it is
//!   always reported.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ilv_verify`.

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

use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::table_cache::TableForm;
use gluon_storage::{Db, WriteBatch};

use ilv_verify_util::named;
use ilv_verify_util::*;

// ───────────────────────────── clean ─────────────────────────────

#[test]
fn clean_ilv_table_verifies_clean_hashing_each_value_page_once() {
    named::clean_hashed_once();
}

/// A seeded store: `n` keys ascending, values inline (1-64 B), in the
/// stream (513-6,512 B and 6,000-46,000 B) and large (70,000 B), flushed
/// under `Interleaved { max_back }`; half the seeds rewrite a third of the
/// keys, flush again and `compact_all`.
fn random_store(seed: u64) -> (SimFs, Model, u8) {
    let mut rng = SimRng::new(seed ^ 0x0119_5EED);
    let mb = 1 + rng.below(16) as u8;
    let fs = SimFs::new();
    let db = open(&fs, opts(ilv(mb))).expect("open");
    let mut model = Model::new();
    let n = 150 + rng.below(150);
    let value = |rng: &mut SimRng| -> Vec<u8> {
        let len = match rng.below(20) {
            0..=7 => 1 + rng.below(64),
            8..=15 => 513 + rng.below(6000),
            16..=18 => 6000 + rng.below(40_000),
            _ => 70_000,
        };
        verify_util::fill(rng.next_u64(), len as usize)
    };
    let put_all = |db: &Db, rng: &mut SimRng, model: &mut Model, every: u64| {
        let mut b = WriteBatch::new();
        for i in (0..n).filter(|i| i % every == 0) {
            let k = format!("r{i:06}").into_bytes();
            let v = value(rng);
            b.put(&k, &v);
            model.insert(k, v);
            if b.len() >= 32 {
                db.write(&b, false).expect("write");
                b = WriteBatch::new();
            }
        }
        if !b.is_empty() {
            db.write(&b, false).expect("write");
        }
        db.flush().expect("flush");
    };
    put_all(&db, &mut rng, &mut model, 1);
    if rng.chance(1, 2) {
        put_all(&db, &mut rng, &mut model, 3);
        db.compact_all().expect("compact_all");
    }
    db.close().expect("close");
    (fs, model, mb)
}

/// Seeded ILV stores verify clean; each table's report is the reference
/// reader's; the verify hashes each value page once.
#[test]
fn random_ilv_stores_verify_clean() {
    for seed in il9_seeds(4) {
        let (fs, _, mb) = random_store(seed);
        let ctx = format!("seed {seed} (GLUON_ILV9_SEED={seed}), max_back {mb}");
        let ts = verify_util::sim_tables(&fs);
        assert!(ts.iter().all(is_ilv), "{ctx}: test bug: a runs table");
        let (r, hashes) = verify_counted(&fs);
        assert!(r.is_clean(), "{ctx}: {}", show(&r));
        let mut value_pages = 0;
        for t in &ts {
            let w = want_report(t);
            value_pages += w.value_pages;
            assert_eq!(table_report(&r, &t.name), &w, "{ctx}: {}'s report", t.name);
        }
        assert_eq!(
            hashes, value_pages,
            "{ctx}: each value page hashed once ({value_pages} value pages)"
        );
    }
}

/// A store holding a runs table and an ILV table verifies clean, and its
/// report tells them apart; after `compact_all` under `Interleaved` every
/// table is ILV and the store still verifies clean.
#[test]
fn mixed_store_verifies() {
    let fs = SimFs::new();
    let mut seq = 1000;
    let mut mix = Mix(0x119_0002);
    let mut model = Model::new();
    for (layout, gs) in [(ValueLayout::Runs, 0..4), (ilv(MAX_BACK), 10..14)] {
        let db = open(&fs, opts(layout)).expect("open");
        let mut b = WriteBatch::new();
        for g in gs {
            for e in group(g, &[(2, 3000), (9, 700)], &mut seq, &mut mix) {
                b.put(&e.key, &e.value);
                model.insert(e.key, e.value);
            }
        }
        db.write(&b, true).expect("write");
        db.flush().expect("flush");
        db.close().expect("close");
    }
    let ts = verify_util::sim_tables(&fs);
    assert_eq!(ts.len(), 2, "test bug: two tables");
    let (r, _) = verify_counted(&fs);
    assert!(r.is_clean(), "a mixed store: {}", show(&r));
    for t in &ts {
        let rep = table_report(&r, &t.name);
        assert_eq!(rep.ilv, is_ilv(t), "{}: ilv", t.name);
        assert_eq!(rep.key_pages, u64::from(t.footer.key_pages), "{}", t.name);
        if is_ilv(t) {
            assert_eq!(rep, &want_report(t), "{}: the ILV table's report", t.name);
        } else {
            assert_eq!(rep.map_pages, 0, "{}: a runs table has no map", t.name);
        }
    }
    let db = open(&fs, opts(ilv(MAX_BACK))).expect("open");
    db.compact_all().expect("compact_all");
    let probe: Vec<Vec<u8>> = model.keys().cloned().collect();
    check_reads(&db, &model, None, &probe, "mixed store after compact_all");
    db.close().expect("close");
    assert!(
        verify_util::sim_tables(&fs).iter().all(is_ilv),
        "compact_all under Interleaved writes ILV tables"
    );
    let (r, _) = verify_counted(&fs);
    assert!(r.is_clean(), "after compact_all: {}", show(&r));
}

// ───────────────────────────── I1-I8 ─────────────────────────────

/// I1: `FLAG_ILV` cleared on the key page with inline values only (no
/// head, no `rhash`), sealed again.
#[test]
fn i1_flag_cleared_on_a_key_page() {
    let (r, t) = verify_planted(|pages, seed| {
        let b = &mut pages[INLINE_KP as usize];
        let f = rd16(b, H_FLAGS) as u16;
        assert!(f & ilv_page_util::FLAG_ILV != 0, "test bug: FLAG_ILV");
        assert!(f & ilv_page_util::HAS_RUN == 0, "test bug: no range");
        wr16(b, H_FLAGS, f & !ilv_page_util::FLAG_ILV);
        reseal(b, seed);
    });
    only(
        &r,
        &t,
        &[want(Rule::I1).key_page(INLINE_KP).page(INLINE_KP)],
        "I1: a key page without FLAG_ILV in an ILV table",
    );
}

/// I2: the head's reserved `u16` non-zero on a key page whose range lies
/// in its carried page.
#[test]
fn i2_reserved_word_non_zero() {
    let (r, t) = verify_planted(|pages, seed| {
        let b = &mut pages[CARRIED_KP as usize];
        let ho = head_off(b);
        assert_eq!(rd16(b, ho + 6), 0, "test bug: reserved");
        wr16(b, ho + 6, 1);
        reseal(b, seed);
    });
    only(
        &r,
        &t,
        &[want(Rule::I2).key_page(CARRIED_KP).page(CARRIED_KP)],
        "I2: the head's reserved word non-zero",
    );
}

/// I3: the `rhash` section moved 8 bytes past the offset `n`, `seq_w`,
/// `HAS_RUN`, `FLAG_ILV` and `NO_VEND` derive (header updated, entries
/// unchanged, sealed again).
#[test]
fn i3_rhash_off_its_derived_offset() {
    let (r, t) = verify_planted(|pages, seed| {
        let b = &mut pages[CARRIED_KP as usize];
        let off = rd16(b, H_RHASH_OFF);
        let covered = 1;
        assert!(
            b[off + 8 * covered..off + 8 * covered + 8]
                .iter()
                .all(|&x| x == 0),
            "test bug: no room after rhash"
        );
        let entry: [u8; 8] = b[off..off + 8].try_into().unwrap();
        b[off..off + 8].fill(0);
        b[off + 8..off + 16].copy_from_slice(&entry);
        wr16(b, H_RHASH_OFF, (off + 8) as u16);
        reseal(b, seed);
    });
    only(
        &r,
        &t,
        &[want(Rule::I3).key_page(CARRIED_KP).page(CARRIED_KP)],
        "I3: rhash not at its derived offset",
    );
}

/// I5: one byte of K0's own page flipped: I5 once, K0, one covering key
/// page.
#[test]
fn i5_damaged_own_page() {
    let (r, t) = verify_planted(|pages, _| pages[OWN_PAGE as usize][100] ^= 0x10);
    only(
        &r,
        &t,
        &[want(Rule::I5).key_page(0).page(OWN_PAGE).count(1)],
        "I5: an own page damaged",
    );
    assert_eq!(r.problems[0].kind, ProblemKind::Checksum, "{}", show(&r));
}

/// I5: the page shared by `max_back` + 1 key pages damaged, its entries
/// agreeing: I5 once, the first covering key page, count 5.
#[test]
fn i5_damaged_page_shared_by_max_back_plus_one() {
    let (r, t) = verify_planted(|pages, _| pages[PAGE_5 as usize][100] ^= 0x10);
    only(
        &r,
        &t,
        &[want(Rule::I5).key_page(SHARERS_5[0]).page(PAGE_5).count(5)],
        "I5: a page shared by max_back + 1 key pages damaged",
    );
}

/// I5: the page shared by 3 key pages damaged: I5 once, count 3.
#[test]
fn i5_damaged_page_shared_by_three() {
    let (r, t) = verify_planted(|pages, _| pages[PAGE_3 as usize][100] ^= 0x10);
    only(
        &r,
        &t,
        &[want(Rule::I5).key_page(SHARERS_3[0]).page(PAGE_3).count(3)],
        "I5: a page shared by 3 key pages damaged",
    );
}

#[test]
fn i5_i8_wrong_entry_in_the_last_of_max_back_plus_one_sharers() {
    named::last_sharer_wrong(PAGE_5);
}

#[test]
fn i5_i8_wrong_entry_in_the_last_of_three_sharers() {
    named::last_sharer_wrong(PAGE_3);
}

#[test]
fn i6_gap_before_a_range() {
    named::plant_i6();
}

#[test]
fn i7_non_zero_pad() {
    named::plant_i7();
}

// ───────────────────────────── M1-M7 ─────────────────────────────

/// The map page's number in the fixture.
fn map_page() -> u32 {
    let (_, t, _) = shared();
    map_section(&pages_of(&t)).0
}

#[test]
fn m1_map_page_checksum() {
    let m = map_page();
    let (r, t) = verify_planted(|pages, _| pages[m as usize][M_DATA] ^= 0x01);
    only(
        &r,
        &t,
        &[want(Rule::M1).page(m)],
        "M1: a map page's checksum",
    );
}

#[test]
fn m2_map_page_zero_word() {
    let m = map_page();
    let (r, t) = verify_planted(|pages, seed| edit_map(pages, seed, |b| wr32(b, M_ZERO, 1)));
    only(
        &r,
        &t,
        &[want(Rule::M2).page(m)],
        "M2: the u32 at 4 non-zero",
    );
}

/// M3: the last record (K7's `0x00`) made `0x01`: a record of one tag
/// that the `used` bytes cut short.
#[test]
fn m3_record_cut_short() {
    let m = map_page();
    let (r, t) = verify_planted(|pages, seed| {
        let at = record_at(pages, KEY_PAGES.len() - 1);
        edit_map(pages, seed, |b| {
            assert_eq!(b[at], 0, "test bug: K7's record");
            b[at] = 1;
        });
    });
    only(&r, &t, &[want(Rule::M3).page(m)], "M3: a record cut short");
}

/// M4: `used` one more: a ninth record (`0x00`) for 8 key pages.
#[test]
fn m4_one_record_too_many() {
    let (r, t) = verify_planted(|pages, seed| {
        edit_map(pages, seed, |b| {
            let used = rd32(b, M_USED);
            assert_eq!(b[M_DATA + used as usize], 0, "test bug: the zero tail");
            wr32(b, M_USED, used + 1);
        });
    });
    only(&r, &t, &[want(Rule::M4)], "M4: key_pages + 1 records");
}

/// M5: bit 7 set on a pair of K0's record, whose `d` is 0.
#[test]
fn m5_carried_bit_with_d_0() {
    let m = map_page();
    let (r, t) = verify_planted(|pages, seed| {
        let at = record_at(pages, 0);
        edit_map(pages, seed, |b| {
            assert_eq!((b[at], b[at + 1]), (1, 0), "test bug: K0's record");
            b[at + 3] |= 0x80;
        });
    });
    only(
        &r,
        &t,
        &[want(Rule::M5).key_page(0).page(m)],
        "M5: bit 7 with d 0",
    );
}

/// M6: K2's `d` made 1 (it is 2): the level-0 entry before K2 (K1) has
/// `run` 0, not the page K2's range continues.
#[test]
fn m6_d_against_level_0() {
    let m = map_page();
    let (r, t) = verify_planted(|pages, seed| {
        let at = record_at(pages, 2);
        edit_map(pages, seed, |b| {
            assert_eq!((b[at], b[at + 1]), (1, 2), "test bug: K2's record");
            b[at + 1] = 1;
        });
    });
    only(
        &r,
        &t,
        &[want(Rule::M6).key_page(CARRIED_KP).page(m)],
        "M6: d disagrees with level 0",
    );
}

#[test]
fn m7_record_not_canonical() {
    named::plant_m7();
}

// ───────────────────────────── P1-P5 ─────────────────────────────

fn footer_plant(rule: Rule, f: impl FnOnce(&mut PageBuf), what: &str) {
    let (r, t) = verify_planted(|pages, seed| edit_footer(pages, seed, f));
    let fp = footer_page(&t);
    only(&r, &t, &[want(rule).page(fp)], what);
}

/// Slice FMT-A: an unknown footer flag is a newer build's table, one finding
/// that is not `Structure` (nor any other damage: `unsupported_version.rs`).
#[test]
fn p1_flag_bit_2() {
    let (r, t) = verify_planted(|pages, seed| {
        edit_footer(pages, seed, |b| {
            let f = rd32(b, FT_FLAGS);
            wr32(b, FT_FLAGS, f | 4);
        })
    });
    let what = "P1: footer flag bit 2";
    assert_eq!(r.problems.len(), 1, "{what}; {}", show(&r));
    let p = &r.problems[0];
    assert!(p.file.ends_with(&t.name), "{what}; {}", show(&r));
    assert_ne!(p.kind, ProblemKind::Structure, "{what}; {}", show(&r));
}

#[test]
fn p2_map_pages_without_ilv_table() {
    footer_plant(
        Rule::P2,
        |b| {
            let f = rd32(b, FT_FLAGS);
            assert!(f & 2 != 0, "test bug: ILV_TABLE");
            wr32(b, FT_FLAGS, f & !2);
        },
        "P2: ilv_map_pages without ILV_TABLE",
    );
}

#[test]
fn p3_map_pages_off_the_tiling() {
    footer_plant(
        Rule::P3,
        |b| {
            let n = rd32(b, FT_ILV_MAP_PAGES);
            assert!(n < rd32(b, FT_KEY_PAGES), "test bug: P2 would fail");
            wr32(b, FT_ILV_MAP_PAGES, n + 1);
        },
        "P3: index_first not filter + section + map",
    );
}

#[test]
fn p4_run_value_bytes_past_the_value_pages() {
    footer_plant(
        Rule::P4,
        |b| {
            let v = u64::from(rd32(b, FT_GROUP_PAGES) - rd32(b, FT_KEY_PAGES)) * 4096 + 1;
            wr64(b, FT_RUN_BYTES, v);
        },
        "P4: run_value_bytes above the value pages",
    );
}

/// P5: `0xF2`, still reserved after slice CB (`0xF2..0xF4`; CB made
/// `0xE8..0xF2` the codec fields, whose faults are F10-F13, so P4).
#[test]
fn p5_reserved_byte() {
    footer_plant(
        Rule::P5,
        |b| {
            assert_eq!(b[0xF2], 0, "test bug: reserved");
            b[0xF2] = 1;
        },
        "P5: a reserved footer byte",
    );
}

// ───────────────────────────── the shell ─────────────────────────────

/// §I.2.4, §I.5.4: the fixture compacted to L1, its map page damaged, the
/// store opened with every table below L0 a shell: every get and scan
/// answers (the fallback get), and verify reports M1 for the page and
/// nothing else.
#[test]
fn shell_with_a_damaged_map_answers_and_verify_reports_m1() {
    let (fs, _, model) = shared();
    let db = open(&fs, opts(ilv(MAX_BACK))).expect("open");
    db.compact_all().expect("compact_all");
    db.close().expect("close");
    let ts = verify_util::sim_tables(&fs);
    assert!(
        ts.len() == 1 && ts[0].level >= 1 && is_ilv(&ts[0]),
        "test bug: one ILV table below L0"
    );
    let t = ts[0].clone();
    let m = map_section(&pages_of(&t)).0;
    edit_table(&fs, |pages, _| pages[m as usize][M_DATA + 1] ^= 0x01);
    let mut o = opts(ilv(MAX_BACK));
    o.metadata_limit = Some(1);
    let db = open(&fs, o).expect("open with shells");
    let form = db
        .table_charges()
        .into_iter()
        .find(|c| c.number == t.meta.number)
        .map(|c| c.form);
    assert_eq!(form, Some(TableForm::Shell), "test bug: not a shell");
    let probe: Vec<Vec<u8>> = model.keys().cloned().chain([b"g9999".to_vec()]).collect();
    check_reads(&db, &model, None, &probe, "a shell with a damaged map page");
    let r = crate::ilv_map_util::no_panic(|| db.verify())
        .unwrap_or_else(|p| panic!("verify panicked: {p}"))
        .unwrap_or_else(|e| panic!("verify: {e}"));
    db.close().expect("close");
    only(
        &r,
        &t,
        &[want(Rule::M1).page(m)],
        "a shell's damaged map page",
    );
}

// ─────────────────── tables IL2 refused until IL9 ───────────────────

/// The IL2 twin (`ilv_map_util::store`: an ILV table of inline values only
/// beside a runs table) verifies clean: no problem says "unsupported".
#[test]
fn ilv_twin_verifies_clean() {
    use ilv_map_util::store;
    let s = store::build();
    s.make_b_ilv();
    let db = Db::open(s.fs(), Path::new(ilv_map_util::DIR), store::options()).expect("open");
    let r = verify_util::verify(&db);
    db.close().expect("close");
    assert!(r.is_clean(), "the IL2 twin: {}", show(&r));
    assert_eq!(r.tables, 2, "tables checked");
}

fn rd_frags(second_end: &[u8]) -> Vec<ilv_map_util::RdFrag> {
    vec![
        ilv_map_util::rd_frag(b"k0050", Some(b"k0060"), &[5000, 4000]),
        ilv_map_util::rd_frag(b"k0150", Some(second_end), &[5100]),
    ]
}

/// An ILV table with range tombstones (`ilv_rd_util`, at L1 over a runs
/// table) verifies clean.
#[test]
fn ilv_table_with_range_tombstones_verifies_clean() {
    let s = ilv_rd_util::build(rd_frags(b"k0170"));
    let db = ilv_rd_util::open_on(Arc::new(s.sim.clone()), ilv_rd_util::opts()).expect("open");
    let r = verify_util::verify(&db);
    db.close().expect("close");
    assert!(
        r.is_clean(),
        "an ILV table with range tombstones: {}",
        show(&r)
    );
    assert_eq!(r.tables, 2, "tables checked");
}

/// Deferred from IL3+IL4 (b): the same store, its ILV table rewritten
/// under the open store with its second fragment ending at `k0180`, not
/// `k0170` (same page count, counts and sequences): the table's real
/// extended bounds pass its manifest record's, so verify reports
/// `Bounds` for it (until IL9 the bounds of an ILV table with range
/// tombstones were never compared).
#[test]
fn ilv_table_with_range_tombstones_out_of_its_record_is_bounds() {
    let s = ilv_rd_util::build(rd_frags(b"k0170"));
    let fs: Arc<dyn Fs> = Arc::new(s.sim.clone());
    let db = ilv_rd_util::open_on(Arc::clone(&fs), ilv_rd_util::opts()).expect("open");
    let ts = verify_util::tables(&fs, ilv_rd_util::dir());
    let t = ts
        .iter()
        .find(|t| t.meta.number == ilv_rd_util::ILV_N)
        .expect("test bug: the ILV table")
        .clone();
    let wider = ilv_map_util::with_rd(ilv_map_util::golden_spec(), rd_frags(b"k0180"))
        .with_identity(&t.identity());
    assert_eq!(wider.len(), s.pages.len(), "test bug: the page count");
    verify_util::rewrite(&*fs, &t.path, wider.as_flattened());
    let r = verify_util::verify(&db);
    db.close().expect("close");
    let mine = verify_util::of(&r, &t.name);
    assert!(
        mine.iter().any(|p| p.kind == ProblemKind::Bounds),
        "no Bounds for the ILV table whose fragment ends past its record; {}",
        show(&r)
    );
    assert!(
        mine.iter().all(|p| p.kind == ProblemKind::Bounds),
        "only Bounds for it; {}",
        show(&r)
    );
    assert_eq!(
        mine.len(),
        r.problems.len(),
        "problems for another table; {}",
        show(&r)
    );
}

// ───────────────────────────── slice 059's region tests, ILV ─────────────────────────────

#[test]
fn ilv_run_page_flip() {
    named::ilv_run_page_flip();
}

#[test]
fn ilv_value_page_flip() {
    named::ilv_value_page_flip();
}

#[test]
fn ilv_filter_flip() {
    named::ilv_filter_flip();
}

#[test]
fn ilv_index_flip() {
    named::ilv_index_flip();
}

#[test]
fn ilv_range_del_flip() {
    named::ilv_range_del_flip();
}

#[test]
fn ilv_every_table_flip_reported() {
    named::ilv_every_table_flip_reported();
}

// ───────────────────────────── corrupt bytes ─────────────────────────────

/// Seeded flips in every page of the fixture's table, each one sealed
/// again (on a sealed page) and not: verify never panics and always
/// returns a report; an unsealed flip is always reported against the
/// flipped page (a problem whose offset lies in it, or whose rule names
/// it).
#[test]
fn flipped_bytes_are_reported_never_a_panic() {
    let (_, t, _) = shared();
    let n_pages = t.pages();
    for seed in il9_seeds(2) {
        let mut rng = SimRng::new(seed ^ 0x0119_F11F);
        for p in 0..n_pages {
            for _ in 0..4 {
                let at = rng.below(4096) as usize;
                let x = 1u8 << rng.below(8);
                // A value page has no trailer: nothing to seal again.
                let value_page = p < GROUP_PAGES && !KEY_PAGES.contains(&p);
                for again in [false, true] {
                    let ctx = format!(
                        "seed {seed} (GLUON_ILV9_SEED={seed}): page {p} byte {at:#x} ^ {x:#x}, \
                         sealed again {again}"
                    );
                    let (r, tt) = verify_planted(|pages, s| {
                        pages[p as usize][at] ^= x;
                        if again && !value_page && at < 0xFF8 {
                            reseal(&mut pages[p as usize], s);
                        }
                    });
                    if !again || value_page {
                        // Reported against the flipped page: a problem whose
                        // offset lies in it, or whose rule names it.
                        let page = u64::from(p) * 4096..u64::from(p + 1) * 4096;
                        assert!(
                            verify_util::of(&r, &tt.name).iter().any(|x| {
                                x.offset.is_some_and(|o| page.contains(&o))
                                    || x.rule.as_ref().is_some_and(|f| f.page == Some(p))
                            }),
                            "{ctx}: not reported against page {p}; {}",
                            show(&r)
                        );
                    }
                }
            }
        }
    }
}
