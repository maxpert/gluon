//! Hostile get maps: the open checks M1-M6 (named as in `verify::Rule`), one
//! planted fault per clause, each `Corruption` at every SIMD level and never a
//! panic; and what a damaged map page does to a store.
//!
//! The tables are the golden ILV table (`ilv_map_util::golden`) with one
//! fault planted, rebuilt whole by the test's assembler (a fault that
//! changes the map's size re-tiles the index and the footer):
//!
//! ```text
//! K0 page 0  run 2   record n 1, d 0, x 0x02
//! K1 page 3  run 0   record 0x00
//! K2 page 4  run 0   record n 1, d 2, x 0x80        (carried page 2)
//! K3 page 5  run 1   record n 2, d 3, x 0x81, 0x01  (carried page 2)
//! ```
//!
//! - **M1:** a flipped bit (checksum), `object_id`, `page_no`, `page_type`
//!   9, 1 and 3, codec, each reserved byte, a page sealed under another
//!   object's seed.
//! - **M2:** `used` 0, 4,065 and `u32::MAX`; the word at 4 non-zero; a
//!   non-zero byte right after the records and at `0xFE7`.
//! - **M3:** the last record cut by a byte; a trailing `n` byte alone; a
//!   254-pair header with 100 bytes after it.
//! - **M4:** a fifth record; a third; a second map page holding a fifth.
//! - **M5:** `d` 17 (also on a table where M6 holds for `d` 17: 16 key
//!   pages of run 0 between a page of run 1 and the last); a repeated tag; `x & 0x7F` above `run`; the largest
//!   below `run`; bit 7 with `d` 0; the first pair without bit 7 when `d`
//!   ≥ 1; a pair with `x & 0x7F` = 0 without bit 7; `n` = 0 on a key page
//!   whose `run` is 2.
//! - **M6:** `d` reaching a key page with `run` 0 (K3 `d` 2, K2 `d` 1);
//!   `d` passing a key page with `run` ≥ 1 (K3 `d` 4); `d` past the first
//!   key page (K2 `d` 5, K0 `d` 1).
//! - **Accepted** (controls): the golden table; a map that is wrong but
//!   passes M1-M6 (K1 given `d` 1, `x` 0x80: M7, which only verify checks);
//!   `0xFF` for any key page (`ilv_map_format`).
//! - **Every byte** of the map page changed and resealed: `Ok` or
//!   `Corruption`, never a panic; seeded edits of the records likewise.
//! - **A store.** A one-table store below L0 whose table is made an ILV twin
//!   (`ilv_map_util::ilv_twin`):
//!   - a damaged map page on disk: the table opens as a **shell** (metadata
//!     share 1 B), reads no byte of the map page, and every key reads its
//!     value;
//!   - a Full table, demoted to a shell, whose map page goes bad: the
//!     **promotion fails** (`promote_failures` + 1), the table stays a
//!     shell and every key still reads its value; without the damage the
//!     same promotion succeeds;
//!   - a map page damaged **before open** (a two-table L0 store: L0
//!     tables load Full at open): `Db::open` is `Corruption` naming the
//!     get-map page, as a damaged filter page's open is (control); the
//!     undamaged twin opens;
//!   - a map page damaged **after open**, under the table of a store whose
//!     `metadata_limit` loads it Full and unpinned below L0, unloaded by
//!     `Db::empty_table_cache`: the next Full load, by a `get`, is
//!     `Corruption` and no panic; a key of the store's other table (L0)
//!     reads its value; without the damage the same reload is Full and
//!     reads;
//!   - the **charges**: a twin's Full charge is its runs table's plus 4 B
//!     per key page (the map page replaces a filter page), its shell charge
//!     the runs table's shell charge (a shell holds no map).
//!
//! Run: `cargo test -p gluon-storage --release --test ilv_map_hostile`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod meta_util;

use std::collections::BTreeMap;
use std::sync::Arc;

use gluon_storage::db::Db;
use gluon_storage::table_cache::{TableCharge, TableForm};

use ilv_map_util::store::{self, File, KEYS};
use ilv_map_util::*;

// ───────────────────────────── planting ─────────────────────────────

/// The golden table with its records replaced.
fn with_records(recs: &[Rec]) -> Built {
    let mut s = golden_spec();
    s.records = Some(recs.iter().map(Rec::bytes).collect());
    assemble(&s)
}

/// The golden table with record `k` replaced by `r`.
fn with_record(k: usize, r: Rec) -> Built {
    let mut recs = golden_records();
    recs[k] = r;
    with_records(&recs)
}

/// The golden table with its map section's payloads replaced.
fn with_payloads(p: Vec<PageBuf>) -> Built {
    let mut s = golden_spec();
    s.map_payloads = Some(p);
    assemble(&s)
}

/// The golden records' bytes, back to back.
fn golden_data() -> Vec<u8> {
    golden_records().iter().flat_map(Rec::bytes).collect()
}

/// The golden table with its map page edited by `f`, resealed or not.
fn edited(f: impl FnOnce(&mut PageBuf), reseal_it: bool) -> Vec<PageBuf> {
    let t = golden();
    let mut pages = t.pages.clone();
    let m = t.map_first as usize;
    f(&mut pages[m]);
    if reseal_it {
        reseal(&mut pages[m], &ID);
    }
    pages
}

fn tag(k: &str) -> u8 {
    tag_of(k.as_bytes())
}

// ───────────────────────────── controls ─────────────────────────────

#[test]
fn the_golden_table_opens_and_a_wrong_but_valid_map_opens() {
    open_ok(&golden().pages, "golden");
    // K1 has no out-of-line value, but a record with d 1 and a value
    // wholly in the carried page passes M5 (run 0, x 0x80) and M6 (K0 has
    // run 2 and ends at page 2 = 3 - 1): only M7 (verify's) catches it.
    let t = with_record(
        1,
        Rec::Listed {
            d: 1,
            pairs: vec![(tag("ilv2/b00"), 0x80)],
        },
    );
    let tb = open_ok(&t.pages, "a wrong map that passes M1-M6");
    assert_eq!(tb.ilv_map_offset(2), Some(t.offsets[2]));
}

/// `d` = 16, the format bound (`ILV_BACK_MAX`), opens: a range carried
/// from a page 16 back past 15 key pages with no range (M5's `d` ≤ 16,
/// M6's 15 entries of `run` 0 and the 16th back ending at `p − 16`).
#[test]
fn a_carried_page_16_back_opens() {
    let mut g = Mix(0x0112_0016);
    let mut kps = vec![vec![ent(b"ilv2/k00", 1, V::Run(g.bytes(600)))]];
    for i in 1..16u32 {
        kps.push(vec![ent(
            format!("ilv2/k{i:02}").as_bytes(),
            1 + u64::from(i),
            V::Inline(g.bytes(10)),
        )]);
    }
    kps.push(vec![ent(b"ilv2/k16", 20, V::Run(g.bytes(700)))]);
    let mut s = TableSpec::new(kps);
    s.max_back = 16;
    let t = assemble(&s);
    match &t.records[16] {
        Rec::Listed { d: 16, .. } => {}
        r => panic!("fixture: the last key page's record {r:?}"),
    }
    let tb = open_ok(&t.pages, "d 16");
    assert_eq!(tb.ilv_map_offset(16), Some(t.offsets[16]));
    // One more and M5 fails: d 17 is past the format bound.
    let mut recs: Vec<Vec<u8>> = t.records.iter().map(Rec::bytes).collect();
    recs[16][1] = 17;
    s.records = Some(recs);
    open_corrupt(
        &assemble(&s).pages,
        "M5: d 17 on a table whose carried page is 16 back",
    );
}

/// M5's `d` ≤ 16 on its own. Both `d` = 17 cases above also fail M6 (no key
/// page 17 back, or one with own pages), so they pass even without M5's bound.
/// Here M6 holds for `d` = 17:
///
/// ```text
/// page  0     K0   a 600 B run: own page 1 (level-0 run 1)
/// page  1     v    padded by the eager close
/// pages 2..17 K1..K16  inline only (run 0): 16 key pages
/// page 18     K17  a 700 B run starting fresh (head 0): own page 19 (run 1)
/// ```
///
/// K17's record says `d` 17 with the pair `(tag, 0x80 | 1)`: the first
/// pair has bit 7, the farthest own page is K17's run, the 16 entries
/// before K17 have run 0 and tile, and K0 (run 1) ends at page 1 = 18 −
/// 17 (M6). Only `d` > 16 is wrong, and the open is `Corruption`.
#[test]
fn m5_d_17_where_m6_holds() {
    let mut g = Mix(0x0112_0017);
    let mut kps = vec![vec![ent(b"ilv2/k00", 1, V::Run(g.bytes(600)))]];
    for i in 1..=16u32 {
        kps.push(vec![ent(
            format!("ilv2/k{i:02}").as_bytes(),
            1 + u64::from(i),
            V::Inline(g.bytes(10)),
        )]);
    }
    kps.push(vec![ent(b"ilv2/k17", 30, V::Run(g.bytes(700)))]);
    let mut s = TableSpec::new(kps);
    s.max_back = 16;
    let t = assemble(&s);
    let ks = &t.key_specs;
    assert_eq!(
        ks.iter().map(|k| k.page_no).collect::<Vec<_>>(),
        [0].into_iter().chain(2..=18).collect::<Vec<u32>>(),
        "fixture: key pages"
    );
    assert_eq!(
        (ks[0].rule_run_pages(), ks[17].rule_run_pages()),
        (1, 1),
        "fixture: K0 and K17 each own one page"
    );
    assert!(
        ks[1..17].iter().all(|k| k.rule_run_pages() == 0),
        "fixture: 16 key pages of run 0 between K0 and K17"
    );
    let x = tag("ilv2/k17");
    assert_eq!(
        t.records[17],
        Rec::Listed {
            d: 0,
            pairs: vec![(x, 0x01)]
        },
        "fixture: K17's canonical record (a fresh range)"
    );
    open_ok(&t.pages, "the canonical table");
    // Control: d 16 with the same pair passes M5 and fails M6 (K1, run 0,
    // is 16 back), so M6 is what this fixture's d is measured against.
    let mut recs: Vec<Vec<u8>> = t.records.iter().map(Rec::bytes).collect();
    recs[17] = Rec::Listed {
        d: 16,
        pairs: vec![(x, 0x81)],
    }
    .bytes();
    s.records = Some(recs.clone());
    open_corrupt(&assemble(&s).pages, "control: d 16 fails M6");
    // d 17: M6 holds, M5's bound does not.
    recs[17] = Rec::Listed {
        d: 17,
        pairs: vec![(x, 0x81)],
    }
    .bytes();
    s.records = Some(recs);
    open_corrupt(&assemble(&s).pages, "M5: d 17 with M6 satisfied");
}

// ───────────────────────────── M1 ─────────────────────────────

#[test]
fn m1_the_map_page_trailer() {
    let id = ID;
    open_corrupt(&edited(|b| b[MAP_DATA] ^= 0x01, false), "M1: a flipped bit");
    open_corrupt(
        &edited(|b| put64(b, T_OBJECT_ID, id.object_id + 1), true),
        "M1: object_id",
    );
    let t = golden();
    open_corrupt(
        &edited(|b| put32(b, T_PAGE_NO, t.map_first + 1), true),
        "M1: page_no",
    );
    for ty in [9u8, 1, 3, 2, 11] {
        open_corrupt(
            &edited(|b| b[T_PAGE_TYPE] = ty, true),
            &format!("M1: page_type {ty}"),
        );
    }
    // 1 is no codec; 4 is one key and run pages may have, a map page not.
    for codec in [1u8, 4] {
        open_corrupt(
            &edited(|b| b[T_CODEC] = codec, true),
            &format!("M1: codec {codec}"),
        );
    }
    for at in [T_RESERVED, T_RESERVED + 1] {
        open_corrupt(
            &edited(|b| b[at] = 1, true),
            &format!("M1: reserved byte {at:#x}"),
        );
    }
    // Sealed under another object's seed (same object_id, another nonce).
    let other = ObjectIdentity {
        nonce: id.nonce ^ 1,
        ..id
    };
    open_corrupt(
        &edited(|b| reseal(b, &other), false),
        "M1: sealed under another seed",
    );
}

// ───────────────────────────── M2 ─────────────────────────────

#[test]
fn m2_used_the_zero_word_and_the_zero_tail() {
    let used = golden_data().len() as u32;
    for u in [0u32, 4065, 0x0001_0000, u32::MAX] {
        open_corrupt(
            &edited(|b| put32(b, MAP_USED, u), true),
            &format!("M2: used {u}"),
        );
    }
    for w in [1u32, 0x8000_0000] {
        open_corrupt(
            &edited(|b| put32(b, MAP_ZERO, w), true),
            &format!("M2: the word at 4 = {w:#x}"),
        );
    }
    for at in [MAP_DATA + used as usize, 0x800, PAYLOAD_END - 1] {
        open_corrupt(
            &edited(|b| b[at] = 0x01, true),
            &format!("M2: a non-zero byte at {at:#x}"),
        );
    }
}

// ───────────────────────────── M3 ─────────────────────────────

#[test]
fn m3_whole_records_only() {
    let data = golden_data();
    let mut cut = data.clone();
    cut.pop();
    open_corrupt(
        &with_payloads(vec![map_payload(&cut)]).pages,
        "M3: the last record cut",
    );
    let mut lone = data.clone();
    lone.push(5);
    open_corrupt(
        &with_payloads(vec![map_payload(&lone)]).pages,
        "M3: a lone n byte",
    );
    let mut big = data.clone();
    big.extend_from_slice(&[254, 0]);
    big.extend((0..100u32).map(|i| (i as u8) | 1));
    open_corrupt(
        &with_payloads(vec![map_payload(&big)]).pages,
        "M3: 254 pairs announced, 50 present",
    );
}

// ───────────────────────────── M4 ─────────────────────────────

#[test]
fn m4_exactly_key_pages_records() {
    let mut recs = golden_records();
    recs.push(Rec::Zero);
    open_corrupt(&with_records(&recs).pages, "M4: five records");
    let recs = golden_records()[..3].to_vec();
    open_corrupt(&with_records(&recs).pages, "M4: three records");
    let two = vec![map_payload(&golden_data()), map_payload(&[0x00])];
    let t = with_payloads(two);
    assert_eq!(t.footer.ilv_map_pages, 2, "fixture: two map pages");
    open_corrupt(&t.pages, "M4: a second map page with a fifth record");
}

// ───────────────────────────── M5 ─────────────────────────────

#[test]
fn m5_records_against_level_0_runs() {
    let (a, c, d, e) = (
        tag("ilv2/a01"),
        tag("ilv2/c00"),
        tag("ilv2/d00"),
        tag("ilv2/d01"),
    );
    let l = |d: u8, pairs: Vec<(u8, u8)>| Rec::Listed { d, pairs };
    let cases: Vec<(&str, usize, Rec)> = vec![
        ("d 17", 2, l(17, vec![(c, 0x80)])),
        ("a repeated tag", 3, l(3, vec![(d, 0x81), (d, 0x01)])),
        ("x & 0x7F above run", 0, l(0, vec![(a, 0x03)])),
        ("the largest x & 0x7F below run", 0, l(0, vec![(a, 0x01)])),
        ("bit 7 with d 0", 0, l(0, vec![(a, 0x82)])),
        (
            "d >= 1, the first pair without bit 7",
            3,
            l(3, vec![(d, 0x01), (e, 0x81)]),
        ),
        (
            "x & 0x7F = 0 without bit 7",
            3,
            l(3, vec![(d, 0x81), (e, 0x00)]),
        ),
        (
            "x & 0x7F = 0 without bit 7, d 0",
            0,
            l(0, vec![(a, 0x02), (e, 0x00)]),
        ),
        ("n = 0 with run 2", 0, Rec::Zero),
        ("x past run on a run-0 page", 2, l(2, vec![(c, 0x81)])),
    ];
    for (what, k, r) in cases {
        open_corrupt(&with_record(k, r).pages, &format!("M5: K{k}: {what}"));
    }
}

// ───────────────────────────── M6 ─────────────────────────────

#[test]
fn m6_the_carried_page_against_level_0() {
    let (a, c, d, e) = (
        tag("ilv2/a01"),
        tag("ilv2/c00"),
        tag("ilv2/d00"),
        tag("ilv2/d01"),
    );
    let k3 = |dd: u8| Rec::Listed {
        d: dd,
        pairs: vec![(d, 0x81), (e, 0x01)],
    };
    let k2 = |dd: u8| Rec::Listed {
        d: dd,
        pairs: vec![(c, 0x80)],
    };
    let cases: Vec<(&str, usize, Rec)> = vec![
        ("K3 d 2: the entry before K2 is K1, run 0", 3, k3(2)),
        ("K2 d 1: the entry before is K1, run 0", 2, k2(1)),
        ("K3 d 4: K0 (run 2) among the d - 1 before", 3, k3(4)),
        ("K2 d 5: past the first key page", 2, k2(5)),
        ("K3 d 16: past the first key page", 3, k3(16)),
        (
            "K0 d 1: no key page before",
            0,
            Rec::Listed {
                d: 1,
                pairs: vec![(a, 0x82)],
            },
        ),
    ];
    for (what, k, r) in cases {
        open_corrupt(&with_record(k, r).pages, &format!("M6: {what}"));
    }
}

// ───────────────────────────── every byte ─────────────────────────────

fn ok_or_corrupt(pages: &[PageBuf], what: &str) -> bool {
    let mut first: Option<bool> = None;
    for k in levels() {
        let ok = match open_at(pages, k) {
            Ok(_) => true,
            Err(Error::Corruption(_)) => false,
            Err(e) => panic!("{what}: level {}: not Corruption: {e}", k.level()),
        };
        match first {
            None => first = Some(ok),
            Some(f) => assert_eq!(f, ok, "{what}: levels disagree at {}", k.level()),
        }
    }
    first.unwrap_or(false)
}

#[test]
fn every_map_page_byte_changed_is_never_a_panic() {
    let t = golden();
    let m = t.map_first as usize;
    let mut accepted = 0;
    for at in 0..T_CHECKSUM {
        let mut pages = t.pages.clone();
        pages[m][at] ^= 0xFF;
        let what = format!("map byte {at:#05x}");
        assert!(
            !ok_or_corrupt(&pages, &format!("{what}, not resealed")),
            "{what}: accepted without a reseal"
        );
        reseal(&mut pages[m], &ID);
        if ok_or_corrupt(&pages, &format!("{what}, resealed")) {
            accepted += 1;
        }
    }
    // A changed tag is still a valid map (M7 is verify's); anything in the
    // header, `d`, `x`, the tail or the trailer is not.
    assert!(accepted > 0, "no tag change was accepted");
}

#[test]
fn seeded_record_edits_are_never_a_panic() {
    let base = golden_data();
    for seed in seeds(200) {
        let mut rng = SimRng::new(0x0112_0EDD ^ seed);
        let mut data = base.clone();
        for _ in 0..1 + rng.below(3) {
            match rng.below(4) {
                0 if !data.is_empty() => {
                    let at = rng.below(data.len() as u64) as usize;
                    data[at] = rng.next_u64() as u8;
                }
                1 if !data.is_empty() => {
                    let at = rng.below(data.len() as u64) as usize;
                    data.remove(at);
                }
                2 => {
                    let at = rng.below(data.len() as u64 + 1) as usize;
                    data.insert(at, rng.next_u64() as u8);
                }
                _ => {
                    let at = rng.below(data.len() as u64 + 1) as usize;
                    data.truncate(at);
                }
            }
        }
        let used = data.len().clamp(0, MAP_MAX);
        let t = with_payloads(vec![map_payload(&data[..used])]);
        ok_or_corrupt(&t.pages, &format!("seed {seed} (GLUON_ILV2_SEED={seed})"));
    }
}

#[test]
fn a_truncated_table_is_corruption() {
    let t = golden();
    let (fs, path) = fs_with(&t.pages[..t.map_first as usize + 1]);
    let r = no_panic(|| Table2::open(&fs, &path, t.n_pages(), ID))
        .unwrap_or_else(|p| panic!("open panicked: {p}"));
    assert!(matches!(r, Err(Error::Corruption(_))), "{r:?}");
}

// ───────────────────────────── a store (m1) ─────────────────────────────

/// Keys of the one-table store: three filter pages at 11 bits per key.
const C_KEYS: u32 = 8000;

fn charges(db: &Db) -> BTreeMap<u64, TableCharge> {
    db.table_charges()
        .into_iter()
        .map(|c| (c.number, c))
        .collect()
}

fn opts(limit: Option<u64>, cache: u64) -> gluon_storage::Options {
    let mut o = store::options();
    o.metadata_limit = limit;
    o.block_cache_bytes = cache;
    o
}

/// The compacted store with its table replaced by the ILV twin.
fn ilv_store() -> (SimFs, File, Vec<PageBuf>) {
    let (sim, f) = store::build_compacted(C_KEYS);
    let twin = ilv_twin(&f.pages, &f.keys);
    store::rewrite(&sim, &f, &twin);
    (sim, f, twin)
}

/// The table's Full charge, opened with an unlimited share.
fn full_charge(sim: &SimFs, n: u64) -> u64 {
    let db = Db::open(
        Arc::new(sim.clone()),
        std::path::Path::new(DIR),
        opts(None, 0),
    )
    .expect("open");
    db.check_table_cache().expect("load");
    let c = charges(&db)[&n];
    assert_eq!(
        c.form,
        TableForm::Full,
        "fixture: Full at an unlimited share"
    );
    db.close().expect("close");
    c.charge
}

#[test]
fn a_shell_reads_no_map_and_answers_with_a_damaged_map_page() {
    let (sim, f, twin) = ilv_store();
    let m = twin_map_page(&twin);
    let mut bad = twin.clone();
    bad[m as usize] = flipped(&twin[m as usize], MAP_DATA);
    store::rewrite(&sim, &f, &bad);
    let fs = meta_util::LogFs::over(Arc::new(sim.clone()));
    let db = Db::open(fs.arc(), std::path::Path::new(DIR), opts(Some(1), 8 << 20))
        .unwrap_or_else(|e| panic!("open with a damaged map page: {e}"));
    store::check_n(&db, 'c', C_KEYS, "a shell with a damaged map page");
    assert_eq!(
        charges(&db)[&f.number].form,
        TableForm::Shell,
        "the table is not a shell"
    );
    let at = u64::from(m) * PAGE as u64;
    let touching: Vec<_> = fs
        .since(0)
        .into_iter()
        .filter(|r| r.table == f.number && r.offset <= at && at < r.offset + r.len)
        .collect();
    assert!(
        touching.is_empty(),
        "a shell read its map page: {touching:?}"
    );
    db.close().expect("close");
}

#[test]
fn a_promotion_that_finds_a_damaged_map_page_fails_and_the_shell_stays() {
    let (sim, f, twin) = ilv_store();
    let full = full_charge(&sim, f.number);
    let fs = meta_util::LogFs::over(Arc::new(sim.clone()));
    let db = Db::open(fs.arc(), std::path::Path::new(DIR), opts(Some(2 * full), 0)).expect("open");
    db.check_table_cache().expect("load");
    let c = charges(&db)[&f.number];
    assert!(
        c.form == TableForm::Full && !c.pinned,
        "fixture: the table is not Full and unpinned: {c:?}"
    );
    // Control: demoted, then promoted again with the map intact.
    assert!(db.demote_table(f.number).unwrap(), "fixture: demote");
    assert_eq!(charges(&db)[&f.number].form, TableForm::Shell);
    assert!(
        db.promote_table(f.number).expect("promote"),
        "the promotion of an intact ILV table failed"
    );
    assert_eq!(charges(&db)[&f.number].form, TableForm::Full);
    // The map page goes bad while the table is a shell.
    assert!(db.demote_table(f.number).unwrap(), "fixture: demote again");
    let m = twin_map_page(&twin);
    fs.patch(f.number, m, &flipped(&twin[m as usize], MAP_DATA));
    let before = db.table_cache_stats();
    let r = db.promote_table(f.number);
    assert!(
        !matches!(r, Ok(true)),
        "a promotion through a damaged map page succeeded"
    );
    let after = db.table_cache_stats();
    assert_eq!(
        after.promote_failures - before.promote_failures,
        1,
        "the failed promotion is not counted"
    );
    assert_eq!(
        after.promotions, before.promotions,
        "a promotion was counted"
    );
    assert_eq!(
        charges(&db)[&f.number].form,
        TableForm::Shell,
        "the table did not stay a shell"
    );
    store::check_n(&db, 'c', C_KEYS, "the shell after the failed promotion");
    assert_eq!(
        charges(&db)[&f.number].form,
        TableForm::Shell,
        "a later read promoted the table through the damaged map"
    );
    db.close().expect("close");
}

/// Opens the store over `fs` with an unlimited metadata share; a panic
/// inside the open is a failure naming `what`.
fn open_unlimited(fs: Arc<dyn Fs>, what: &str) -> gluon_storage::Result<Db> {
    no_panic(|| Db::open(fs, std::path::Path::new(DIR), opts(None, 8 << 20)))
        .unwrap_or_else(|p| panic!("{what}: Db::open panicked: {p}"))
}

/// The open of a store whose table holds a damaged page: `Corruption`
/// whose message names `page` (the page kind, as the table's loader names
/// it).
fn assert_open_corrupt(r: gluon_storage::Result<Db>, page: &str, what: &str) {
    match r {
        Err(Error::Corruption(m)) => assert!(
            m.contains(page),
            "{what}: the open's Corruption does not name the {page}: {m}"
        ),
        Err(e) => panic!("{what}: Db::open: want Corruption, got {e:?}"),
        Ok(db) => {
            db.close().ok();
            panic!("{what}: Db::open succeeded")
        }
    }
}

/// A map page that fails on a Full load makes open return
/// `Corruption` for the table, as a failed filter or index page does. Both
/// tables of `store::build` are in L0, so the open loads each Full.
#[test]
fn a_map_page_damaged_before_open_fails_the_open_as_a_filter_page_does() {
    // Control: the undamaged twin opens and reads.
    let s = store::build();
    let twin = s.make_b_ilv();
    let db = open_unlimited(s.fs(), "the undamaged twin")
        .unwrap_or_else(|e| panic!("open of the undamaged twin: {e}"));
    assert_eq!(
        db.get(&store::key('b', 7)).expect("get b/7"),
        Some(store::value('b', 7)),
        "the undamaged twin"
    );
    db.close().expect("close");

    // The map page with one bit flipped (M1's checksum).
    let m = twin_map_page(&twin);
    let mut bad = twin.clone();
    bad[m as usize] = flipped(&twin[m as usize], MAP_DATA);
    store::rewrite(&s.sim, &s.b, &bad);
    assert_open_corrupt(
        open_unlimited(s.fs(), "a damaged map page"),
        "get-map page",
        &format!(
            "table {} with its map page {m} damaged before open",
            s.b.name
        ),
    );

    // Control: a damaged filter page of the same twin fails the open the
    // same way.
    let ff = le32(&twin[twin.len() - 1], F_FILTER_FIRST);
    assert!(ff < m, "fixture: filter page {ff} before the map page {m}");
    let mut bad = twin.clone();
    bad[ff as usize] = flipped(&twin[ff as usize], MAP_DATA);
    store::rewrite(&s.sim, &s.b, &bad);
    assert_open_corrupt(
        open_unlimited(s.fs(), "a damaged filter page"),
        "filter page",
        &format!(
            "table {} with its filter page {ff} damaged before open",
            s.b.name
        ),
    );
}

/// Keys of the L0 table added to the one-table store below L0: few, so
/// its pinned charge leaves the share room for the ILV table's Full load.
const A_KEYS: u32 = 100;

/// After open: a table below L0, loaded Full and not pinned, unloaded
/// (`Db::empty_table_cache`); its map page goes bad; the next Full load (a
/// `get`) is `Corruption`, never a panic, and the store's other table still
/// reads.
#[test]
fn a_map_page_damaged_after_open_fails_the_next_full_load() {
    let (sim, f, twin) = ilv_store();
    let full = full_charge(&sim, f.number);
    let fs = meta_util::LogFs::over(Arc::new(sim.clone()));
    // A share of twice the ILV table's Full charge: the table loads Full
    // and is not pinned (above a quarter of the share), as the promotion
    // test's store. No block cache: every load reads the file.
    let db = Db::open(fs.arc(), std::path::Path::new(DIR), opts(Some(2 * full), 0)).expect("open");
    // The store's other table: an L0 table of `A_KEYS` keys `a/..`.
    for i in 0..A_KEYS {
        db.put(&store::key('a', i), &store::value('a', i))
            .expect("put");
    }
    db.flush().expect("flush");
    db.check_table_cache().expect("load");
    let c = charges(&db)[&f.number];
    assert!(
        c.form == TableForm::Full && !c.pinned,
        "fixture: the ILV table is not Full and unpinned: {c:?}"
    );
    let other: Vec<u64> = charges(&db)
        .into_keys()
        .filter(|n| *n != f.number)
        .collect();
    assert_eq!(other.len(), 1, "fixture: one other table: {other:?}");
    assert!(
        charges(&db)[&other[0]].pinned,
        "fixture: the L0 table is pinned"
    );

    // Control: unloaded and loaded again by a get, with the map intact,
    // the table is Full and reads.
    assert!(db.empty_table_cache() >= 1, "fixture: nothing unloaded");
    assert!(
        !charges(&db).contains_key(&f.number),
        "fixture: the ILV table is still loaded"
    );
    assert_eq!(
        db.get(&store::key('c', 7)).expect("get c/7, map intact"),
        Some(store::value('c', 7)),
        "the reloaded ILV table, map intact"
    );
    assert_eq!(
        charges(&db).get(&f.number).map(|c| c.form),
        Some(TableForm::Full),
        "fixture: the reload with the map intact is not Full"
    );

    // The map page goes bad under the open store; the table is unloaded.
    assert!(
        db.empty_table_cache() >= 1,
        "fixture: nothing unloaded again"
    );
    assert!(
        !charges(&db).contains_key(&f.number),
        "fixture: the ILV table is still loaded again"
    );
    let m = twin_map_page(&twin);
    fs.patch(f.number, m, &flipped(&twin[m as usize], MAP_DATA));
    let what = format!("table {} below L0, map page {m} damaged after open", f.name);
    for round in 0..2 {
        let r = no_panic(|| db.get(&store::key('c', 7)))
            .unwrap_or_else(|p| panic!("{what}: get {round} panicked: {p}"));
        assert!(
            matches!(r, Err(Error::Corruption(_))),
            "{what}: get {round} through a Full load with a damaged map page: {r:?}"
        );
    }
    for i in [0, A_KEYS / 2, A_KEYS - 1] {
        assert_eq!(
            db.get(&store::key('a', i))
                .unwrap_or_else(|e| panic!("{what}: get a/{i}: {e}")),
            Some(store::value('a', i)),
            "{what}: the store's other table"
        );
    }
    db.close().ok();
}

#[test]
fn a_shell_charges_no_map_and_a_full_table_4_bytes_per_key_page() {
    let (sim, f) = store::build_compacted(C_KEYS);
    let kp = u64::from(le32(&f.pages[f.pages.len() - 1], F_KEY_PAGES));
    let measure = |sim: &SimFs, limit: u64| -> (u64, u64) {
        let db = Db::open(
            Arc::new(sim.clone()),
            std::path::Path::new(DIR),
            opts(Some(limit), 0),
        )
        .expect("open");
        db.check_table_cache().expect("load");
        let c = charges(&db)[&f.number];
        assert!(c.form == TableForm::Full && !c.pinned, "fixture: {c:?}");
        assert!(db.demote_table(f.number).unwrap(), "fixture: demote");
        let s = charges(&db)[&f.number];
        assert_eq!(s.form, TableForm::Shell, "fixture: demoted");
        db.close().expect("close");
        (c.charge, s.charge)
    };
    // A share of twice the runs table's Full charge: the table loads Full
    // and is not pinned (its charge is above a quarter of the share).
    let runs_full = full_charge(&sim, f.number);
    let (rf, rs) = measure(&sim, 2 * runs_full);
    let twin = ilv_twin(&f.pages, &f.keys);
    store::rewrite(&sim, &f, &twin);
    let (tf, ts) = measure(&sim, 2 * runs_full);
    assert_eq!(ts, rs, "a shell's charge: an ILV shell holds no map");
    assert_eq!(
        tf,
        rf + 4 * kp,
        "Full: the ILV twin's charge is the runs table's plus 4 B for each of {kp} key pages"
    );
}

/// `KEYS` is the two-table store's size; kept in view for the reader.
const _: u32 = KEYS;
