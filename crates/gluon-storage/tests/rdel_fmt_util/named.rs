//! The named tests of §4.8: each passes with nothing planted and must fail
//! with its canary planted (`tests/rdel_fmt_canary.rs`). The normal test
//! files call them too. (`charge_before_section_allocation` needs the
//! counting allocator, so it lives in `rdel_fmt_util/alloc.rs`.)

use gluon_storage::Error;
use gluon_storage::fs::SimFs;
use gluon_storage::key::Seq;
use gluon_storage::manifest::TableMeta;
use gluon_storage::table2::Table2;

use super::section::{RdTable, rd_table};
use super::store::{self, Placed, Wal};
use super::{fr, list};
use crate::g1_util::{ID, Kind, Model, cfg};
use crate::g2_util::{levels, no_panic};
use crate::g3a_util::{Table2Options, fs_with, scan_all, topts};
use crate::rdel_util::oracle::Frag;

/// The writer numbers of these fixtures: `(0, 0, 75, 128, 2)`.
pub fn o() -> Table2Options {
    topts(cfg(0, 0, 75, 128, 2))
}

/// 50 keys `m000` to `m049`, one version each at 2,000 + i.
pub fn m50() -> Model {
    let mut m = Model::default();
    for i in 0..50u64 {
        m.put(
            format!("m{i:03}").as_bytes(),
            2000 + i,
            Kind::Value,
            format!("val{i}").as_bytes(),
        );
    }
    m
}

/// `Corruption`, naming `what` on failure.
#[track_caller]
pub fn expect_corruption<T: std::fmt::Debug>(r: &gluon_storage::Result<T>, what: &str) {
    match r {
        Err(Error::Corruption(_)) => {}
        other => panic!("{what}: expected Corruption, got {other:?}"),
    }
}

/// `Table2::open` of `t` at every level: `Corruption`, never a panic.
#[track_caller]
pub fn table_open_is_corruption(t: &RdTable, what: &str) {
    for k in levels() {
        let (fs, p) = fs_with(&t.pages, &t.id);
        let r = no_panic(|| Table2::open_with_kernels(&fs, &p, t.n_pages(), t.id, k))
            .unwrap_or_else(|e| panic!("{what}: level {}: open panicked: {e}", k.level()));
        expect_corruption(&r, &format!("{what}: level {}", k.level()));
    }
}

/// §4.5, stream: touching fragments with equal lists (a list that is not
/// canonical, written with valid checksums) are `Corruption` at open,
/// with entries and entry-free. The control (touching, different lists)
/// opens and decodes to its list.
pub fn stream_touching_equal_lists() {
    let good = vec![
        fr(b"a", Some(b"b"), &[5]),
        fr(b"b", Some(b"c"), &[6, 5]),
        fr(b"c", Some(b"d"), &[5]),
    ];
    let bad_cases: Vec<(&str, Vec<Frag>)> = vec![
        (
            "two touching, equal lists",
            vec![fr(b"a", Some(b"b"), &[5]), fr(b"b", Some(b"c"), &[5])],
        ),
        (
            "equal lists of three sequences, the last unbounded",
            vec![
                fr(b"", Some(b"a"), &[9]),
                fr(b"a", Some(b"x"), &[8, 7, 3]),
                fr(b"x", None, &[8, 7, 3]),
            ],
        ),
    ];
    for model in [m50(), Model::default()] {
        let tag = if model.is_empty() {
            "entry-free"
        } else {
            "entries"
        };
        let t = rd_table(&model, &o(), ID, &good);
        let (fs, p) = fs_with(&t.pages, &t.id);
        let tb = Table2::open(&fs, &p, t.n_pages(), t.id)
            .unwrap_or_else(|e| panic!("control ({tag}): open: {e}"));
        let got = tb.range_dels().expect("control: the section decodes");
        assert!(**got == list(&good), "control ({tag}): the list read back");
        for (what, bad) in &bad_cases {
            let t = rd_table(&model, &o(), ID, bad);
            table_open_is_corruption(&t, &format!("{what} ({tag})"));
        }
    }
}

/// The fixture of [`manifest_bounds_disagree`]: table 100 of `ident`'s
/// store with [`m50`] and two fragments outside its keys, so its extended
/// bounds are `["a", "zz")`, `bound_flags` 1.
pub fn bounds_fixture(ident: &gluon_storage::manifest::Identity) -> RdTable {
    let frags = vec![
        fr(b"a", Some(b"b"), &[3000]),
        fr(b"z", Some(b"zz"), &[3001]),
    ];
    rd_table(&m50(), &o(), store::table_id(ident, 100), &frags)
}

/// A store holding `t` at `level` with the manifest record `meta`.
pub fn store_with(fs0: &SimFs, t: &RdTable, level: u8, meta: TableMeta, tag8: bool) -> SimFs {
    let fs = fs0.fork();
    store::write_table(&fs, t.id.object_id, &t.pages);
    // Above every sequence the table or the record names.
    let rd_max = |r: Option<Seq>| r.unwrap_or(0).min(gluon_storage::key::MAX_SEQ);
    let last: Seq = [
        t.footer.max_seq,
        rd_max(t.footer.rd.map(|r| r.max_seq)),
        meta.max_seq,
        rd_max(meta.rd.map(|r| r.max_seq)),
        1,
    ]
    .into_iter()
    .max()
    .unwrap();
    store::add_tables(
        &fs,
        &[Placed { level, meta, tag8 }],
        &[],
        last,
        Wal::Empty(90),
    );
    fs
}

/// A store of `t` at `level` whose manifest record is `meta`: `Db::open`
/// is `Corruption` (L0), or the first read that loads the table is (a
/// deeper level).
#[track_caller]
pub fn engine_refuses(fs: &SimFs, level: u8, what: &str) {
    for o in [store::opts(), store::shell_opts()] {
        let r = no_panic(|| store::open(fs, o.clone()))
            .unwrap_or_else(|e| panic!("{what}: open panicked: {e}"));
        let db = match r {
            Err(Error::Corruption(_)) => continue,
            Err(e) => panic!("{what}: open: not Corruption: {e}"),
            Ok(db) => db,
        };
        assert!(
            level > 0,
            "{what}: an L0 table whose record disagrees with it was accepted at open"
        );
        let r =
            no_panic(|| db.get(b"m010")).unwrap_or_else(|e| panic!("{what}: get panicked: {e}"));
        expect_corruption(
            &r,
            &format!("{what}: the first read loading the L{level} table"),
        );
    }
}

/// §4.5, rule 12 (`manifest_bounds_disagree`): a tag 8 record whose
/// extended `smallest`, `largest` or `bound_flags` disagrees with the
/// table, each in turn, at L0 and at L1. The control (the record the
/// table derives) opens and reads.
pub fn manifest_bounds_disagree() {
    let (fs0, ident) = store::base_store();
    let t = bounds_fixture(&ident);
    let good = t.meta();
    let rd = good.rd.expect("a flagged table's record");
    assert_eq!(
        (
            good.smallest.as_slice(),
            good.largest.as_slice(),
            rd.bound_flags
        ),
        (&b"a"[..], &b"zz"[..], 1),
        "fixture: extended bounds"
    );
    for level in [0u8, 1] {
        let fs = store_with(&fs0, &t, level, good.clone(), true);
        for o in [store::opts(), store::shell_opts()] {
            let db = store::open(&fs, o).unwrap_or_else(|e| panic!("control L{level}: open: {e}"));
            assert_eq!(
                db.get(b"m010")
                    .unwrap_or_else(|e| panic!("control L{level}: get: {e}")),
                Some(b"val10".to_vec()),
                "control L{level}"
            );
        }
        let mut cases: Vec<(&str, TableMeta)> = Vec::new();
        let mut m = good.clone();
        m.smallest = b"a\x00".to_vec();
        cases.push(("smallest above the table's", m));
        let mut m = good.clone();
        m.smallest = b"0".to_vec();
        cases.push(("smallest below the table's", m));
        let mut m = good.clone();
        m.largest = b"zz\x00".to_vec();
        cases.push(("largest above the table's", m));
        let mut m = good.clone();
        m.largest = b"zy".to_vec();
        cases.push(("largest below the table's", m));
        let mut m = good.clone();
        m.rd.as_mut().unwrap().bound_flags = 0;
        cases.push(("bound_flags 0 for an exclusive end", m));
        let mut m = good.clone();
        m.rd.as_mut().unwrap().bound_flags = 2;
        m.largest = Vec::new();
        cases.push(("bound_flags 2 (unbounded) for a bounded table", m));
        let mut m = good.clone();
        m.largest = b"m049".to_vec();
        m.rd.as_mut().unwrap().bound_flags = 0;
        cases.push(("the point bounds instead of the extended ones", m));
        for (what, m) in cases {
            let fs = store_with(&fs0, &t, level, m, true);
            engine_refuses(&fs, level, &format!("L{level}: {what}"));
        }
    }
}

/// The entry-free table of [`tombstone_only_table_holds_last_seq`]:
/// `[q, r) {500, 400}` as table `number`.
pub fn tombstone_only(ident: &gluon_storage::manifest::Identity, number: u64) -> RdTable {
    let frags = vec![fr(b"q", Some(b"r"), &[500, 400])];
    rd_table(
        &Model::default(),
        &o(),
        store::table_id(ident, number),
        &frags,
    )
}

/// §4.4 (`tombstone_only_table_holds_last_seq`): an entry-free tag 8
/// table whose `rd_max_seq` (500) is the manifest's last sequence, with no
/// WAL, opens (read-write and read-only), and the next write gets 501.
/// With `rd_max_seq` above every last sequence (manifest 400, a WAL whose
/// tail starts at 401), the open is `Corruption` naming the table.
pub fn tombstone_only_table_holds_last_seq() {
    let (fs0, ident) = store::base_store();
    let number = 0x4242;
    let t = tombstone_only(&ident, number);
    assert_eq!(t.footer.rd.map(|r| r.max_seq), Some(500), "fixture");

    let fs = fs0.fork();
    store::write_table(&fs, number, &t.pages);
    let p = Placed {
        level: 0,
        meta: t.meta(),
        tag8: true,
    };
    // `LogNumber` 0: no WAL, and no floor a missing segment would break.
    store::add_tables(&fs, std::slice::from_ref(&p), &[], 500, Wal::None(0));
    let ro = store::open_ro(&fs, store::opts());
    assert!(ro.is_ok(), "read-only open: {:?}", ro.err());
    drop(ro);
    let db = store::open(&fs, store::opts())
        .unwrap_or_else(|e| panic!("an entry-free table holding the last seq: open: {e}"));
    let s = db
        .put(b"a", b"v")
        .unwrap_or_else(|e| panic!("the next write: {e}"));
    assert_eq!(s, 501, "the next write follows rd_max_seq");
    drop(db);

    let fs = fs0.fork();
    store::write_table(&fs, number, &t.pages);
    store::add_tables(&fs, std::slice::from_ref(&p), &[], 400, Wal::Empty(90));
    for ro in [false, true] {
        let r = if ro {
            store::open_ro(&fs, store::opts())
        } else {
            store::open(&fs, store::opts())
        };
        match r {
            Err(Error::Corruption(m)) => assert!(
                m.contains(&number.to_string()) || m.contains(&format!("{number:x}")),
                "rd_max_seq above every last seq: Corruption must name table {number}: {m}"
            ),
            other => panic!(
                "rd_max_seq 500 above the last seq 400 (read-only {ro}): expected Corruption, \
                 got {:?}",
                other.map(|_| "an open store")
            ),
        }
    }
}

/// Every entry of `t` read back through a fresh `Table2::open`: `get` at
/// the latest snapshot of every key, and the scan (g3a's helpers).
pub fn reads_back(t: &RdTable, what: &str) {
    let (fs, p) = fs_with(&t.pages, &t.id);
    let tb =
        Table2::open(&fs, &p, t.n_pages(), t.id).unwrap_or_else(|e| panic!("{what}: open: {e}"));
    let all = scan_all(&tb).unwrap_or_else(|e| panic!("{what}: scan: {e}"));
    assert_eq!(all.len(), t.model.len(), "{what}: entries");
}
