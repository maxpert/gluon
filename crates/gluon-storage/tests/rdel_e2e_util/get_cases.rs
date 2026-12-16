//! Slice 049d §4.4 (point get, design 05 §5.2 and §5.3): the named tests
//! of `tests/rdel_e2e_get.rs`, shared with `tests/rdel_e2e_canary.rs`
//! (`CoverAfterFilter`, `NoEarlyStopCompare`, `BoundsIgnoreFragments`).
//!
//! Included by path beside `built.rs` and 049a's utilities:
//!
//! ```ignore
//! #[path = "rdel_e2e_util/get_cases.rs"]
//! mod get_cases;
//! ```
//!
//! The hand-built stores (`built`) open with 049a's `store::opts()` or
//! `shell_opts()`: no background work, so the tables stay where they were
//! placed. Every case reads by `get` and `multi_get` (and the full check:
//! `scan` and `DbIter` both ways) against the model.

#![allow(dead_code)]

use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Options};

use crate::built::{self, Spec, spec};
use crate::rdel_e2e_util::check::{self, At};
use crate::rdel_e2e_util::disk;
use crate::rdel_e2e_util::model::{Model, show};
use crate::rdel_e2e_util::{open_ok, small, write};
use crate::rdel_fmt_util::store;

/// `get` and `multi_get` of each key in `want` (`None`: absent) at the
/// latest sequence, then the full check against `m`.
#[track_caller]
pub fn expect(db: &Db, m: &Model, want: &[(&[u8], Option<&[u8]>)], ctx: &str) {
    for (k, w) in want {
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx}: get({}): {e}", show(k)));
        assert!(
            got.as_deref() == *w,
            "{ctx}: get({}) = {:?}, want {:?}",
            show(k),
            got.as_deref().map(show),
            w.map(show)
        );
    }
    let keys: Vec<&[u8]> = want.iter().map(|(k, _)| *k).collect();
    let got = db
        .multi_get(&keys)
        .unwrap_or_else(|e| panic!("{ctx}: multi_get: {e}"));
    for (i, (k, w)) in want.iter().enumerate() {
        assert!(
            got[i].as_deref() == *w,
            "{ctx}: multi_get({}) [{i}] = {:?}, want {:?}",
            show(k),
            got[i].as_deref().map(show),
            w.map(show)
        );
    }
    check::full(db, m, At::latest(db), ctx);
}

fn open_built(specs: &[Spec], last: u64, o: Options, ctx: &str) -> (SimFs, Db, Model) {
    let (fs, _) = built::store(specs, last);
    let db = store::open(&fs, o).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    (fs, db, built::model(specs))
}

fn c(i: u64) -> Vec<u8> {
    format!("c{i:02}").into_bytes()
}

/// §4.4 cover before the filter: the newer table's filter rejects the
/// keys `c00..c19` (it holds only `b` and `z`) while its fragment
/// `[c, d) @ 50` covers them above the older table's versions. Each is
/// absent by `get` and `multi_get`. Twenty keys, so that the filter's
/// false positives cannot let every key through. At (L0 over L1) and (L1
/// over L2), and with the deeper table a shell.
pub fn cover_before_the_filter() {
    for (newer, older) in [(0u8, 1u8), (1, 2)] {
        for shells in [false, true] {
            let ctx = format!("fragment at L{newer}, versions at L{older}, shells {shells}");
            let mut old = spec(older, 20).put(b"a", 1, b"a-old");
            for i in 0..20 {
                old = old.put(&c(i), 5 + i, b"old");
            }
            let new = spec(newer, 21)
                .put(b"b", 40, b"b-new")
                .put(b"z", 41, b"z-new")
                .frag(b"c", Some(b"d"), &[50]);
            let o = if shells {
                store::shell_opts()
            } else {
                store::opts()
            };
            let (_fs, db, m) = open_built(&[old, new], 60, o, &ctx);
            let keys: Vec<Vec<u8>> = (0..20).map(c).collect();
            let mut want: Vec<(&[u8], Option<&[u8]>)> =
                keys.iter().map(|k| (k.as_slice(), None)).collect();
            want.push((b"a", Some(b"a-old")));
            want.push((b"b", Some(b"b-new")));
            want.push((b"z", Some(b"z-new")));
            expect(&db, &m, &want, &ctx);
        }
    }
}

/// §4.4 early stop: a get under a tombstone loads no table older than the
/// tombstone's holder (`Db::table_load_counts`, after
/// `Db::empty_table_cache`). The holder (L0 or L1) holds `[k, l) @ 100`;
/// L2 and L3 hold versions of `k5` at 10 and 5 and are shells
/// (`shell_opts`), so the cache really unloads them. A control get of a
/// key only L3 holds then loads L3, so the counts are not vacuous.
pub fn early_stop() {
    for holder in [0u8, 1] {
        let ctx = format!("holder at L{holder}");
        let specs = [
            spec(holder, 30)
                .put(b"a", 101, b"a")
                .frag(b"k", Some(b"l"), &[100]),
            spec(2, 31).put(b"k5", 10, b"v10").put(b"k6", 11, b"v11"),
            spec(3, 32)
                .put(b"k5", 5, b"v5")
                .put(b"k7", 6, b"v6")
                .put(b"x", 7, b"x"),
        ];
        let (_fs, db, m) = open_built(&specs, 120, store::shell_opts(), &ctx);
        db.empty_table_cache();
        let before = db.table_load_counts();
        for k in [&b"k5"[..], b"k6", b"k7"] {
            assert_eq!(db.get(k).unwrap(), None, "{ctx}: get({})", show(k));
        }
        let got = db.multi_get(&[b"k5", b"k6", b"k7"]).unwrap();
        assert_eq!(got, vec![None, None, None], "{ctx}: multi_get");
        let after = db.table_load_counts();
        for n in [31u64, 32] {
            let (b, a) = (
                before.get(&n).copied().unwrap_or(0),
                after.get(&n).copied().unwrap_or(0),
            );
            assert_eq!(
                a,
                b,
                "{ctx}: table {n} (older than the holder 30) was loaded {} times by gets under \
                 the holder's tombstone [k, l) @ 100",
                a - b
            );
        }
        // The control: the counts see a load.
        db.empty_table_cache();
        let before = db.table_load_counts();
        assert_eq!(
            db.get(b"x").unwrap().as_deref(),
            Some(&b"x"[..]),
            "{ctx}: get(x)"
        );
        let after = db.table_load_counts();
        assert!(
            after.get(&32).copied().unwrap_or(0) > before.get(&32).copied().unwrap_or(0),
            "{ctx}: control: a get of x (only in table 32) loaded it no time after the cache \
             was emptied: {before:?} -> {after:?}"
        );
        check::full(&db, &m, At::latest(&db), &ctx);
    }
}

/// §4.4 extended bounds, hand-built: a level table whose last entry is `c`
/// and whose fragment `[c, m) @ 50` runs past it; `level_find` must
/// choose it for `h` (only its fragment covers `h`), which an older table
/// holds below. And entry-free tables (fragments only) at L0 and at L1
/// answer through their fragments.
pub fn extended_bounds_built() {
    for shells in [false, true] {
        let o = if shells {
            store::shell_opts()
        } else {
            store::opts()
        };
        // A level table past its last entry.
        let ctx = format!("level table past its last entry, shells {shells}");
        let specs = [
            spec(1, 40)
                .put(b"b", 41, b"b")
                .put(b"c", 42, b"c")
                .frag(b"c", Some(b"m"), &[50]),
            spec(2, 41).put(b"h", 5, b"h-old").put(b"p", 6, b"p-old"),
        ];
        let (_fs, db, m) = open_built(&specs, 60, o.clone(), &ctx);
        expect(
            &db,
            &m,
            &[
                (b"b", Some(b"b")),
                (b"c", None),
                (b"h", None),
                (b"p", Some(b"p-old")),
            ],
            &ctx,
        );
        drop(db);
        // Entry-free tables.
        for level in [0u8, 1] {
            let ctx = format!("entry-free table at L{level}, shells {shells}");
            let specs = [
                spec(level, 50)
                    .frag(b"d", Some(b"f"), &[70])
                    .frag(b"t", None, &[71]),
                spec(2, 51)
                    .put(b"a", 1, b"a")
                    .put(b"d", 2, b"d")
                    .put(b"e", 3, b"e")
                    .put(b"g", 4, b"g")
                    .put(b"t", 5, b"t")
                    .put(b"zz", 6, b"zz"),
            ];
            let (_fs, db, m) = open_built(&specs, 80, o.clone(), &ctx);
            expect(
                &db,
                &m,
                &[
                    (b"a", Some(b"a")),
                    (b"d", None),
                    (b"e", None),
                    (b"g", Some(b"g")),
                    (b"t", None),
                    (b"zz", None),
                ],
                &ctx,
            );
        }
    }
}

/// §4.4 extended bounds, engine-made (the `BoundsIgnoreFragments` canary
/// plants point bounds in the engine's tag 8 records): a flush of a
/// memtable holding `b`, `c` and `[c, m)` writes a tag 8 table whose
/// record has the extended bounds `[b, m)` (exclusive), and an
/// entry-free flush writes `[s, t)`. A get of `h` (deeper, older) through
/// either table is absent.
pub fn extended_bounds_engine() {
    let mut o = small(Background::Inline);
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.memtable_bytes = 1 << 20;
    let fs = SimFs::new();
    let db = open_ok(&fs, &o, "open");
    let mut m = Model::default();
    let ctx = "engine-made";
    write(
        &db,
        &mut m,
        &[crate::rdel_e2e_util::Op::Put(
            b"h".to_vec(),
            b"h-old".to_vec(),
        )],
        false,
        ctx,
    );
    write(
        &db,
        &mut m,
        &[crate::rdel_e2e_util::Op::Put(
            b"s5".to_vec(),
            b"s-old".to_vec(),
        )],
        false,
        ctx,
    );
    db.flush().unwrap();
    db.compact_all().unwrap();
    write(
        &db,
        &mut m,
        &[
            crate::rdel_e2e_util::Op::Put(b"b".to_vec(), b"b".to_vec()),
            crate::rdel_e2e_util::Op::Put(b"c".to_vec(), b"c".to_vec()),
            crate::rdel_e2e_util::Op::Range(b"c".to_vec(), Some(b"m".to_vec())),
        ],
        false,
        ctx,
    );
    db.flush().unwrap();
    write(
        &db,
        &mut m,
        &[crate::rdel_e2e_util::Op::Range(
            b"s".to_vec(),
            Some(b"t".to_vec()),
        )],
        false,
        ctx,
    );
    db.flush().unwrap();
    let l0: Vec<_> = disk::tables(&fs)
        .into_iter()
        .filter(|(l, _)| *l == 0)
        .collect();
    assert_eq!(l0.len(), 2, "{ctx}: two L0 tables: {l0:?}");
    let bounds: Vec<(Vec<u8>, Vec<u8>, u8, u64)> = l0
        .iter()
        .map(|(_, t)| {
            let rd =
                t.rd.unwrap_or_else(|| panic!("{ctx}: table {} has no tag 8 record", t.number));
            (
                t.smallest.clone(),
                t.largest.clone(),
                rd.bound_flags,
                t.entries,
            )
        })
        .collect();
    assert!(
        bounds.contains(&(b"b".to_vec(), b"m".to_vec(), 1, 2)),
        "{ctx}: the record of the flush of b, c, [c, m) has bounds [b, m) exclusive (flags 1) \
         and 2 entries: {bounds:?}"
    );
    assert!(
        bounds.contains(&(b"s".to_vec(), b"t".to_vec(), 1, 0)),
        "{ctx}: the record of the entry-free flush of [s, t) has bounds [s, t) exclusive and \
         no entries: {bounds:?}"
    );
    expect(
        &db,
        &m,
        &[
            (b"b", Some(b"b")),
            (b"c", None),
            (b"h", None),
            (b"s5", None),
        ],
        ctx,
    );
    drop(db);
    let db = open_ok(&fs, &o, "reopen");
    expect(
        &db,
        &m,
        &[
            (b"b", Some(b"b")),
            (b"c", None),
            (b"h", None),
            (b"s5", None),
        ],
        "engine-made, reopened",
    );
}

/// §4.4 same source: in one memtable, and in one table (after a flush,
/// and after a compaction), a put after the range delete is visible and
/// a put before it is not (§1.2: the source's own cover is compared with
/// its point version).
pub fn same_source() {
    let mut o = small(Background::Inline);
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.memtable_bytes = 1 << 20;
    let fs = SimFs::new();
    let db = open_ok(&fs, &o, "open");
    let mut m = Model::default();
    let ctx = "same source";
    use crate::rdel_e2e_util::Op::{Put, Range};
    let p = |k: &[u8], v: &[u8]| Put(k.to_vec(), v.to_vec());
    // Before, in one batch and in separate batches; after, likewise.
    write(&db, &mut m, &[p(b"k1", b"before")], false, ctx);
    write(
        &db,
        &mut m,
        &[
            p(b"k2", b"before"),
            Range(b"k".to_vec(), Some(b"l".to_vec())),
        ],
        false,
        ctx,
    );
    write(&db, &mut m, &[p(b"k3", b"after")], false, ctx);
    // A range over `k4` (not over `k3`, whose put follows the first range
    // and stays visible), then `k4`'s put in the same batch (§1.2).
    write(
        &db,
        &mut m,
        &[
            Range(b"k35".to_vec(), Some(b"k45".to_vec())),
            p(b"k4", b"after"),
        ],
        false,
        ctx,
    );
    write(&db, &mut m, &[p(b"k5", b"before")], false, ctx);
    write(&db, &mut m, &[Range(b"k5".to_vec(), None)], false, ctx);
    write(&db, &mut m, &[p(b"k6", b"after")], false, ctx);
    let want: [(&[u8], Option<&[u8]>); 6] = [
        (b"k1", None),
        (b"k2", None),
        (b"k3", Some(b"after")),
        (b"k4", Some(b"after")),
        (b"k5", None),
        (b"k6", Some(b"after")),
    ];
    expect(&db, &m, &want, "same memtable");
    db.flush().unwrap();
    assert_eq!(
        crate::rdel_e2e_util::tables(&db).first().copied(),
        Some(1),
        "one L0 table"
    );
    expect(&db, &m, &want, "same L0 table");
    db.compact_all().unwrap();
    expect(&db, &m, &want, "same table after compact_all");
    drop(db);
    let db = open_ok(&fs, &o, "reopen");
    expect(&db, &m, &want, "reopened");
}
