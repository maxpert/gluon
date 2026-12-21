//! Slice CC: the IL9+IL10 review minors folded into the slice (design 06
//! §I.2.3, §I.2.5, §I.5.1 item 7, §I.5.3), on the ILV fixtures of
//! `tests/ilv_verify_util` and `tests/ilv_read_util` (read their module
//! docs first).
//!
//! 1. **I4 has a plant:** `run_pages` 1 on the last key page (K7, page 10,
//!    inline only), resealed: its group passes `group_pages`, and verify
//!    reports I4 on that key page alone.
//! 2. **Repair at page boundaries** (the `repair.rs` `j1` mutation): a value
//!    that ends exactly on a page boundary with head 0, and one that ends
//!    exactly at 4,096 in a carried page, both salvaged by a clean repair.
//! 3. **`unreferenced_value_bytes`** counts exactly the value pages that no
//!    surviving key page covers (§I.5.3): not a page a later surviving key
//!    page covers (beyond the next one), never a damaged key page. Every
//!    single key page and every pair of key pages of the shared fixture,
//!    against the reference reader's covering map; the boundary fixture
//!    with K0 damaged (page 2 is covered by K2, two key pages later).
//! 4. **Typed rule tags:** a fault's rule comes from the check that failed,
//!    not from its message. A footer trailer codec byte is F1 (not P5:
//!    "reserved" was in the message), a window field P4, `dict_first` on a
//!    codec-0 ILV footer F10, a `HAS_RUN` key page whose `rend` offset
//!    disagrees with its sections I3 (not I2). Under the canary
//!    `RewordsParserFaults` (every parser message replaced by "reworded")
//!    the same rules come out.
//! 5. **I1 attribution:** `FLAG_ILV` on a runs table's key page, and on an
//!    ILV table's index page: I1, with the page.
//! 6. **Repair's `owned` buffer** (at most 64 KiB per ILV cursor) is
//!    charged to the background share: `named::window_over_budget` (97
//!    pages per ILV cursor).
//!
//! The canaries (`RUSTFLAGS='--cfg gluon_canary'`, a separate target dir):
//! `IlvRepairJ1PastEnd` fails 2, `IlvRepairUnrefNextOnly` fails 3,
//! `IlvRepairOwnedUncharged` fails 6, `RewordsParserFaults` leaves 4
//! passing with every detail reworded.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test cc_ilv_minors`.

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

use gluon_storage::db::ValueLayout;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, WriteBatch};

use ilv_verify_util::named::{self, check_repaired, run_repair};
use ilv_verify_util::*;

// ───────────────────────────── 1. I4 ─────────────────────────────

pub fn i4_plant() {
    let (r, t) = verify_planted(|pages, seed| {
        let b = &mut pages[INLINE_KP as usize];
        assert_eq!(rd16(b, H_RUN_PAGES), 0, "fixture: K7 has no run");
        wr16(b, H_RUN_PAGES, 1);
        reseal(b, seed);
    });
    only(
        &r,
        &t,
        &[want(Rule::I4).key_page(INLINE_KP)],
        "run_pages 1 on the last key page",
    );
}

#[test]
fn i4_group_past_group_pages_is_reported_alone() {
    i4_plant();
}

// ───────────────────────────── 2. page boundaries ─────────────────────────────

/// A store of `spec` (one flush under `Interleaved { max_back: 4 }`),
/// closed: its table and model.
fn ilv_store(spec: &[Vec<(usize, usize)>], seed: u64) -> (SimFs, verify_util::TableInfo, Model) {
    let fs = SimFs::new();
    let db = open(&fs, opts(ilv(MAX_BACK))).expect("fixture: open");
    let mut model = Model::new();
    let mut b = WriteBatch::new();
    for e in groups(spec, seed) {
        b.put(&e.key, &e.value);
        model.insert(e.key, e.value);
    }
    db.write(&b, true).expect("fixture: write");
    db.flush().expect("fixture: flush");
    db.close().expect("fixture: close");
    let t = verify_util::sim_tables(&fs).remove(0);
    assert!(is_ilv(&t), "fixture: an ILV table");
    (fs, t, model)
}

fn repair_whole(fs: &SimFs, t: &verify_util::TableInfo, model: &Model, what: &str) {
    let r = run_repair(fs, opts(ilv(MAX_BACK)), false, what);
    let tr = r
        .tables
        .iter()
        .find(|x| x.number == t.meta.number)
        .unwrap_or_else(|| panic!("{what}: the table is not in the report: {r:?}"));
    assert_eq!(
        (tr.entries_recovered, tr.values_lost, tr.lost_ranges.len()),
        (model.len() as u64, 0, 0),
        "{what}: (entries_recovered, values_lost, lost ranges): {tr:?}"
    );
    assert!(!r.lost(), "{what}: lost()");
    let probe: Vec<Vec<u8>> = model.keys().cloned().collect();
    check_repaired(fs, model, &probe, what);
}

/// Head 0: K0's 4,096-byte value fills its own page 1 exactly.
pub fn boundary_head_0() {
    let (fs, t, model) = ilv_store(&[vec![(0, 4096)], vec![(0, 600)]], 0xCC_B001);
    let pages = pages_of(&t);
    let rs = ranges(&pages, &read_table(&t, Some(u32::from(MAX_BACK))));
    let k0 = rs
        .iter()
        .find(|x| x.key_page == 0)
        .expect("fixture: K0's range");
    assert_eq!(
        (k0.head, k0.last_page, k0.end),
        (0, 1, PAGE),
        "fixture: K0's value ends exactly at the end of page 1: {rs:?}"
    );
    repair_whole(&fs, &t, &model, "a head-0 value ending on a page boundary");
}

/// A carried page: K1's 3,192 bytes start at 904 of K0's last page and end
/// exactly at 4,096 there (K1 covers that one page).
pub fn boundary_carried() {
    let (fs, t, model) = ilv_store(
        &[vec![(0, 5000)], vec![(0, 3192)], vec![(0, 600)]],
        0xCC_B002,
    );
    let pages = pages_of(&t);
    let r = read_table(&t, Some(u32::from(MAX_BACK)));
    let rs = ranges(&pages, &r);
    let k1 = &r.keys[1];
    let x = rs
        .iter()
        .find(|x| x.key_page == k1.page)
        .expect("fixture: K1's range");
    assert!(
        x.head == 904 && k1.covered == 1 && x.last_page == x.base && x.end == PAGE,
        "fixture: K1's value fills its carried page from 904 to 4,096: {k1:?} {x:?}"
    );
    repair_whole(&fs, &t, &model, "a value ending at 4,096 in a carried page");
}

#[test]
fn repair_salvages_a_head_0_value_ending_on_a_page_boundary() {
    boundary_head_0();
}

#[test]
fn repair_salvages_a_value_ending_at_4096_in_a_carried_page() {
    boundary_carried();
}

// ───────────────────────────── 3. unreferenced bytes ─────────────────────────────

/// `fs`'s only table with `damaged` key pages flipped, repaired: its
/// `unreferenced_value_bytes`, and what §I.5.3 says it is.
fn unreferenced(fs: &SimFs, damaged: &[u32], what: &str) -> (u64, u64) {
    let t = verify_util::sim_tables(fs).remove(0);
    let r = read_table(&t, Some(u32::from(MAX_BACK)));
    let dset: BTreeSet<u32> = damaged.iter().copied().collect();
    let want = r
        .covering
        .values()
        .filter(|c| !c.is_empty() && c.iter().all(|k| dset.contains(k)))
        .count() as u64
        * PAGE as u64;
    edit_table(fs, |pages, _| {
        for &kp in damaged {
            pages[kp as usize][0x300] ^= 0x04;
        }
    });
    let rep = run_repair(fs, opts(ilv(MAX_BACK)), false, what);
    let got = rep
        .tables
        .iter()
        .find(|x| x.number == t.meta.number)
        .unwrap_or_else(|| panic!("{what}: the table is not in the report: {rep:?}"))
        .unreferenced_value_bytes;
    (got, want)
}

/// The boundary fixture (`ilv_read_util::boundary_store`), K0 damaged:
/// page 1 is K0's alone (4,096 B); page 2 is covered by K2 (page 4), past
/// the inline-only K1 (page 3) that the walk parses next.
pub fn unref_later_sharer() {
    let (fs, _) = boundary_store();
    let t = verify_util::sim_tables(&fs).remove(0);
    let r = read_table(&t, Some(4));
    assert_eq!(r.covering[&1], vec![0], "fixture: page 1");
    assert!(
        r.covering[&2].contains(&0) && r.covering[&2].contains(&4),
        "fixture: page 2 covered by K0 and K2: {:?}",
        r.covering[&2]
    );
    assert_eq!(r.keys[1].covered, 0, "fixture: K1 is inline only");
    let (got, want) = unreferenced(&fs, &[0], "boundary fixture, K0 damaged");
    assert_eq!(want, 4096, "test bug: the expected count");
    assert_eq!(
        got, 4096,
        "boundary fixture, K0 damaged: page 1 only (page 2 is K2's)"
    );
}

/// The shared fixture: every single key page and every pair damaged.
pub fn unref_every_pair() {
    let mut bad = Vec::new();
    let mut sets: Vec<Vec<u32>> = KEY_PAGES.iter().map(|&k| vec![k]).collect();
    for (i, &a) in KEY_PAGES.iter().enumerate() {
        for &b in &KEY_PAGES[i + 1..] {
            sets.push(vec![a, b]);
        }
    }
    for d in sets {
        let (fs, _, _) = shared();
        let what = format!("shared fixture, key pages {d:?} damaged");
        let (got, want) = unreferenced(&fs, &d, &what);
        if got != want {
            bad.push(format!("{d:?}: got {got}, want {want}"));
        }
    }
    assert!(
        bad.is_empty(),
        "unreferenced_value_bytes != 4,096 × the value pages no surviving key page covers:\n{}",
        bad.join("\n")
    );
}

#[test]
fn unreferenced_bytes_skip_a_page_a_later_key_page_covers() {
    unref_later_sharer();
}

#[test]
fn unreferenced_bytes_match_the_covering_map_for_every_pair() {
    unref_every_pair();
}

/// The two named cases of the minor: K0 and K1 (pages 0 and 3) damaged
/// gives 4,096 (page 1); the damaged K1 is not a value page and page 2 is
/// covered by K2..K4.
#[test]
fn unreferenced_bytes_never_count_a_damaged_key_page() {
    let (fs, _, _) = shared();
    let (got, want) = unreferenced(&fs, &[0, 3], "K0 and K1 damaged");
    assert_eq!(want, 4096, "test bug");
    assert_eq!(got, 4096, "K0 and K1 damaged: page 1 only");
}

// ───────────────────────────── 4. typed rule tags ─────────────────────────────

/// One fault, its expected rule, and where.
struct Tagged {
    what: &'static str,
    want: Want,
    plant: fn(&mut Vec<PageBuf>, u64),
}

const T_CODEC: usize = 0xFF5;
const F_WINDOW_FIRST: usize = 0x44;
const F_DICT_FIRST: usize = 0xE8;
const H_SEQ_ETC_KP: u32 = 3; // K1: HAS_RUN (it covers page 2 and its own pages).

fn tagged() -> Vec<Tagged> {
    let footer = {
        let (_, t, _) = shared();
        footer_page(&t)
    };
    vec![
        Tagged {
            what: "the footer page's trailer codec byte 1",
            want: want(Rule::F1).page(footer),
            plant: |pages, seed| edit_footer(pages, seed, |b| b[T_CODEC] = 1),
        },
        Tagged {
            what: "a window field of the footer non-zero",
            want: want(Rule::P4),
            plant: |pages, seed| edit_footer(pages, seed, |b| wr32(b, F_WINDOW_FIRST, 1)),
        },
        Tagged {
            what: "dict_first non-zero on a codec-0 ILV footer",
            want: want(Rule::F10),
            plant: |pages, seed| edit_footer(pages, seed, |b| wr32(b, F_DICT_FIRST, 1)),
        },
        Tagged {
            what: "K1's rend offset 0 on its HAS_RUN page",
            want: want(Rule::I3).key_page(H_SEQ_ETC_KP),
            plant: |pages, seed| {
                let b = &mut pages[H_SEQ_ETC_KP as usize];
                assert_ne!(rd16(b, H_REND_OFF), 0, "fixture: K1 has a rend section");
                wr16(b, H_REND_OFF, 0);
                reseal(b, seed);
            },
        },
    ]
}

/// Every tagged fault gives its rule. With `reworded`, every problem's
/// detail must say "reworded" (the canary replaced the parser's text).
pub fn typed_tags(reworded: bool) {
    let (_, t, _) = shared();
    assert!(H_SEQ_ETC_KP == KEY_PAGES[1], "test bug");
    let r = read_table(&t, Some(u32::from(MAX_BACK)));
    assert!(r.keys[1].covered > 0, "fixture: K1 has HAS_RUN");
    let mut bad = Vec::new();
    for c in tagged() {
        let (rep, t) = verify_planted(c.plant);
        let res = ilv_map_util::no_panic(|| only(&rep, &t, &[c.want], c.what));
        if let Err(e) = res {
            bad.push(e);
            continue;
        }
        if reworded && !rep.problems.iter().all(|p| p.detail.contains("reworded")) {
            bad.push(format!(
                "{}: the detail is not reworded; {}",
                c.what,
                show(&rep)
            ));
        }
    }
    assert!(bad.is_empty(), "typed rule tags:\n{}", bad.join("\n"));
}

#[test]
fn rules_come_from_the_check_not_the_message() {
    typed_tags(false);
}

// ───────────────────────────── 5. I1 attribution ─────────────────────────────

/// `FLAG_ILV` set on a runs table's first key page: I1 on that key page.
pub fn i1_runs_key_page() {
    let fs = SimFs::new();
    {
        let db = open(&fs, opts(ValueLayout::Runs)).expect("open");
        let mut b = WriteBatch::new();
        for e in shared_ins() {
            b.put(&e.key, &e.value);
        }
        db.write(&b, true).expect("write");
        db.flush().expect("flush");
        db.close().expect("close");
    }
    let t = verify_util::sim_tables(&fs).remove(0);
    assert!(!is_ilv(&t), "fixture: a runs table");
    let db = open(&fs, opts(ValueLayout::Runs)).expect("open");
    edit_table(&fs, |pages, seed| {
        let b = &mut pages[0];
        assert_eq!(b[H_FLAGS] & 0x80, 0, "fixture");
        b[H_FLAGS] |= 0x80;
        reseal(b, seed);
    });
    let r = ilv_map_util::no_panic(|| db.verify())
        .unwrap_or_else(|p| panic!("verify panicked: {p}"))
        .unwrap_or_else(|e| panic!("verify: {e}"));
    db.close().expect("close");
    only(
        &r,
        &t,
        &[want(Rule::I1).key_page(0)],
        "FLAG_ILV on a runs table's key page",
    );
}

/// `FLAG_ILV` set on an ILV table's index page: I1 on that page.
pub fn i1_index_page() {
    let (_, t, _) = shared();
    let ix = t.footer.index_first;
    let (r, t) = verify_planted(|pages, seed| {
        let b = &mut pages[ix as usize];
        b[H_FLAGS] |= 0x80;
        reseal(b, seed);
    });
    only(
        &r,
        &t,
        &[want(Rule::I1).page(ix)],
        "FLAG_ILV on an ILV table's index page",
    );
}

#[test]
fn flag_ilv_on_a_runs_key_page_is_i1() {
    i1_runs_key_page();
}

#[test]
fn flag_ilv_on_an_index_page_is_i1() {
    i1_index_page();
}

// ───────────────────────────── 6. the owned buffer ─────────────────────────────

/// The `owned` buffer is charged: `named::window_over_budget` (also run by
/// `tests/ilv_repair.rs`).
#[test]
fn repair_charges_the_owned_buffer() {
    named::window_over_budget();
}

// ───────────────────────────── canaries ─────────────────────────────

#[cfg(gluon_canary)]
mod canaries {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use gluon_storage::page::canary as pc;
    use gluon_storage::verify::canary as vc;

    fn passes(f: &dyn Fn()) -> Result<(), String> {
        catch_unwind(AssertUnwindSafe(f)).map_err(|e| crate::g1_util::panic_text(e.as_ref()))
    }

    #[track_caller]
    fn page_canary(c: pc::Canary, name: &str, f: &dyn Fn()) {
        pc::plant(None);
        if let Err(e) = passes(f) {
            panic!("{name}: must pass with nothing planted, failed: {e}");
        }
        pc::plant(Some(c));
        let got = passes(f);
        pc::plant(None);
        assert!(
            got.is_err(),
            "canary {c:?}: must fail {name}, but it passed"
        );
    }

    #[test]
    fn j1_past_end() {
        page_canary(
            pc::Canary::IlvRepairJ1PastEnd,
            "boundary_head_0",
            &super::boundary_head_0,
        );
        page_canary(
            pc::Canary::IlvRepairJ1PastEnd,
            "boundary_carried",
            &super::boundary_carried,
        );
    }

    #[test]
    fn unref_next_only() {
        page_canary(
            pc::Canary::IlvRepairUnrefNextOnly,
            "unref_later_sharer",
            &super::unref_later_sharer,
        );
    }

    #[test]
    fn owned_uncharged() {
        page_canary(
            pc::Canary::IlvRepairOwnedUncharged,
            "window_over_budget",
            &super::named::window_over_budget,
        );
    }

    /// Fault injection, not a bug: the rules must not move.
    #[test]
    fn reworded_parser_faults_keep_their_rules() {
        vc::plant(Some(vc::Canary::RewordsParserFaults));
        let got = passes(&|| super::typed_tags(true));
        vc::plant(None);
        if let Err(e) = got {
            panic!("RewordsParserFaults: the typed tags moved: {e}");
        }
    }
}

#[allow(dead_code)]
fn unused(_: Db) {}
