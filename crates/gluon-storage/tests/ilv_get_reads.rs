//! Slice IL5 (design 06 revision 7, §I.3.1, §I.6, §I.8 IL5): the cold get
//! through the get map, and `Options::interleave_get_pages`.
//!
//! Every get here is cold (the table's cached pages erased first) on the
//! fixtures of `tests/ilv_path_util` (read there for their layouts), and
//! its reads in the table's group region are logged (`LogFs`). The
//! expected read is §I.3.1 step 3's, computed from the key page's map
//! record (decoded from the table's bytes) by `Fx::plan`, and each test
//! also states it as a literal:
//!
//! | Record | The read |
//! |---|---|
//! | `0x00`, or no pair with the key's tag | key page `p` alone |
//! | pairs with the tag (`carried`: any bit 7; `last`: the largest `x & 0x7F`) | `[p − d if carried else p, p + 1 + min(last, run))` when 2..=`min(interleave_get_pages, 64)` pages, else `p` alone, then the value's pages |
//! | `0xFF`, or no map (a shell) | `[walk's carried page else p, p + 1 + run)` when 2..=`interleave_get_pages` pages, else `p` alone |
//!
//! "Then the value's pages" (step 2): the missing pages in clusters at the
//! read gap (1, `adaptive_io` off); a value on contiguous pages is one
//! read of exactly those pages.
//!
//! - `inline_hit_reads_the_key_page_alone`: a key page with no out-of-line
//!   value (record `0x00`), and an inline key whose tag no pair has.
//! - `miss_reads_at_most_the_key_page_or_its_record_range`: misses that
//!   pass the filter, against `Fx::plan`.
//! - `value_in_own_pages_is_one_read`: K0's 5,000 B value, `[0, 3)`.
//! - `value_wholly_in_the_carried_page_is_one_read`: K2's value in page 2
//!   (`d` 2, K1 read-through between), `[2, 5)`; K4's e00, which ends
//!   exactly at page 6's end (`x` names the page it fills), `[6, 8)`.
//! - `value_crossing_carried_and_own_pages_is_one_read`: K3's, `[2, 7)`.
//! - `tag_collision_reads_the_colliding_range`: an inline key sharing its
//!   tag with an out-of-line value: `[17, 20)`, and the right (inline)
//!   value.
//! - `range_longer_than_interleave_get_pages`: K4's e09 needs `[7, 18)`
//!   (11 pages): at the default 8, key page 7 alone, then `[8, 18)`; at
//!   16, one read `[7, 18)`.
//! - `unlisted_record_falls_back`: a key page whose record is `0xFF` (255
//!   distinct tags): at 8 the group (39 pages) is too long, so key page 0
//!   alone then the value's two pages; at 64, one read of the group.
//! - `shell_table_falls_back`: the IL5 fixture held as a shell: every
//!   key's cold get reads by the fallback rule.
//! - `wrong_but_valid_map_gives_the_same_answers`: `named::wrong_map`.
//! - `read_through_pages_are_neither_admitted_nor_verified`:
//!   `named::read_through`.
//! - `get_pages_one_reads_the_key_page_first`: at 1, every key's first
//!   read is its key page alone.
//! - `interleave_get_pages_is_validated`: 1..=64 open; 0 and 65 are
//!   `InvalidArgument`.
//!
//! Not tested here (no observable hook): the record prefetch (a
//! microbenchmark's, §I.8 IL5's proof).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ilv_get_reads`.

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_path_util;
mod ilv_read_util;
mod ilv_util;
mod verify_util;

use gluon_storage::fs::SimFs;
use ilv_path_util::*;

/// A cold get of `key` reads as `want` (the literal), which is also what
/// `Fx::plan` derives from the record.
#[track_caller]
fn get_reads_as(fx: &Fx, db: &gluon_storage::Db, log: &LogFs, key: &[u8], pages: u8, want: Plan) {
    let what = format!("{} ({}), interleave_get_pages {pages}", fx.name, show(key));
    let plan = fx.plan(key, pages, false);
    assert_eq!(
        plan.1, want,
        "{what}: test bug: the spec's read for this record"
    );
    let reads = fx.cold_get(db, log, key, &what);
    fx.assert_reads(key, plan, &reads, &what);
}

#[test]
fn inline_hit_reads_the_key_page_alone() {
    let fx = fx_get();
    let (db, log) = fx.open(|_| {});
    // K1 (record 0x00), and an inline key of K0 whose tag is not e00's.
    get_reads_as(&fx, &db, &log, &gkey(1, 5), 8, Plan::KeyAlone);
    let t0 = tag_of(&gkey(0, 0));
    let i = (1..16)
        .find(|&i| tag_of(&gkey(0, i)) != t0)
        .expect("fixture: an inline key of K0 with another tag");
    get_reads_as(&fx, &db, &log, &gkey(0, i), 8, Plan::KeyAlone);
}

#[test]
fn miss_reads_at_most_the_key_page_or_its_record_range() {
    let fx = fx_get();
    let (db, log) = fx.open(|_| {});
    let keys: Vec<Vec<u8>> = fx.model.keys().cloned().collect();
    let mut passed = 0;
    for k in &keys {
        for s in 0..10u8 {
            let mut m = k.clone();
            m.extend_from_slice(&[b'#', b'0' + s]);
            if fx.ordinal_of(&m).is_none() {
                continue;
            }
            let what = format!("miss {}", show(&m));
            let reads = fx.cold_get(&db, &log, &m, &what);
            if reads.is_empty() {
                // The filter said no: nothing read.
                continue;
            }
            passed += 1;
            fx.assert_reads(&m, fx.plan(&m, 8, false), &reads, &what);
        }
    }
    assert!(passed > 0, "fixture: some miss passes the filter");
}

#[test]
fn value_in_own_pages_is_one_read() {
    let fx = fx_get();
    let (db, log) = fx.open(|_| {});
    get_reads_as(&fx, &db, &log, &gkey(0, 0), 8, Plan::Range(0, 3));
}

#[test]
fn value_wholly_in_the_carried_page_is_one_read() {
    let fx = fx_get();
    let (db, log) = fx.open(|_| {});
    get_reads_as(&fx, &db, &log, &gkey(2, 3), 8, Plan::Range(2, 5));
    assert_eq!(
        fx.value_pages_of(&gkey(4, 0)),
        vec![6],
        "fixture: K4's e00 ends exactly at page 6's end"
    );
    get_reads_as(&fx, &db, &log, &gkey(4, 0), 8, Plan::Range(6, 8));
}

#[test]
fn value_crossing_carried_and_own_pages_is_one_read() {
    let fx = fx_get();
    let (db, log) = fx.open(|_| {});
    assert_eq!(
        fx.value_pages_of(&gkey(3, 0)),
        vec![2, 6],
        "fixture: K3's value crosses carried page 2 and own page 6"
    );
    get_reads_as(&fx, &db, &log, &gkey(3, 0), 8, Plan::Range(2, 7));
}

#[test]
fn tag_collision_reads_the_colliding_range() {
    let fx = fx_get();
    let (db, log) = fx.open(|_| {});
    let (_, a, b) = collision_group();
    assert_eq!(
        fx.value_pages_of(&get_key(5, a)),
        vec![17, 19],
        "fixture: the colliding out-of-line value crosses pages 17 and 19"
    );
    get_reads_as(&fx, &db, &log, &get_key(5, b), 8, Plan::Range(17, 20));
    get_reads_as(&fx, &db, &log, &get_key(5, a), 8, Plan::Range(17, 20));
}

#[test]
fn range_longer_than_interleave_get_pages() {
    let fx = fx_get();
    let e09 = gkey(4, 9);
    assert_eq!(
        fx.value_pages_of(&e09),
        (8..18).collect::<Vec<u32>>(),
        "fixture: K4's e09 lies in own pages 8-17"
    );
    let (db, log) = fx.open(|_| {});
    get_reads_as(&fx, &db, &log, &e09, 8, Plan::KeyAlone);
    let reads = fx.cold_get(&db, &log, &e09, "e09 at 8");
    assert_eq!(
        reads,
        vec![(7, 1), (8, 10)],
        "at 8: key page 7 alone, then the value's 10 pages in one read"
    );
    drop(db);
    let (db, log) = fx.open(|o| o.interleave_get_pages = 16);
    get_reads_as(&fx, &db, &log, &e09, 16, Plan::Range(7, 18));
}

#[test]
fn unlisted_record_falls_back() {
    let fx = fx_unlisted();
    let run = fx.run_of(0);
    let keys = distinct_tag_keys();
    // Key 6's value, [3,600, 4,200), crosses own pages 1 and 2.
    assert_eq!(
        fx.value_pages_of(&keys[6]),
        vec![1, 2],
        "fixture: key 6's value crosses pages 1 and 2"
    );
    let (db, log) = fx.open(|_| {});
    get_reads_as(&fx, &db, &log, &keys[6], 8, Plan::KeyAlone);
    drop(db);
    let (db, log) = fx.open(|o| o.interleave_get_pages = 64);
    assert!(run < 64, "fixture: the group fits one read of 64 pages");
    get_reads_as(&fx, &db, &log, &keys[6], 64, Plan::Range(0, run + 1));
}

#[test]
fn shell_table_falls_back() {
    let fx = fx_get();
    let (db, log) = fx.open_shell(|_| {});
    for k in fx.model.keys() {
        let what = format!("shell, {}", show(k));
        let plan = fx.plan(k, 8, true);
        let reads = fx.cold_get(&db, &log, k, &what);
        fx.assert_reads(k, plan, &reads, &what);
    }
    // The literal for two of them: K2 (walk: page 2) reads [2, 5); K4's
    // group, from page 6, is 12 pages: key page 7 alone.
    assert_eq!(fx.plan(&gkey(2, 3), 8, true).1, Plan::Range(2, 5));
    assert_eq!(fx.plan(&gkey(4, 1), 8, true).1, Plan::KeyAlone);
}

#[test]
fn wrong_but_valid_map_gives_the_same_answers() {
    ilv_path_util::named::wrong_map();
}

#[test]
fn read_through_pages_are_neither_admitted_nor_verified() {
    ilv_path_util::named::read_through();
}

#[test]
fn get_pages_one_reads_the_key_page_first() {
    let fx = fx_get();
    let (db, log) = fx.open(|o| o.interleave_get_pages = 1);
    for k in fx.model.keys() {
        let what = format!("interleave_get_pages 1, {}", show(k));
        let plan = fx.plan(k, 1, false);
        assert_eq!(plan.1, Plan::KeyAlone, "{what}: test bug");
        let reads = fx.cold_get(&db, &log, k, &what);
        fx.assert_reads(k, plan, &reads, &what);
    }
}

#[test]
fn interleave_get_pages_is_validated() {
    let fs = SimFs::new();
    for v in [0u8, 65, 255] {
        let mut o = base_opts(ilv(4));
        o.interleave_get_pages = v;
        let r = open(&fs, o);
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "interleave_get_pages {v}: must be InvalidArgument, got {:?}",
            r.map(|_| ())
        );
    }
    for v in 1..=64u8 {
        let mut o = base_opts(ilv(4));
        o.interleave_get_pages = v;
        let db = open(&fs, o).unwrap_or_else(|e| panic!("interleave_get_pages {v}: open: {e}"));
        db.close()
            .unwrap_or_else(|e| panic!("interleave_get_pages {v}: close: {e}"));
    }
}
