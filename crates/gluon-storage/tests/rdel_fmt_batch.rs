//! Slice 049a §4.1 (`the design notes`):
//! batch op 3 at the engine. The byte-level rules (round trip,
//! `validate_body`'s `InvalidArgument` and `Corruption` cases, `MAX_OPS`)
//! are unit tests in `src/batch/rdel_tests.rs` (`--lib batch::`); the WAL
//! level is new functions in `wal_v2.rs` and `wal_crash.rs`.
//!
//! Here, until slice 049d:
//! - `Db::write` of a batch holding op 3 (alone, beside puts, bounded,
//!   unbounded, `delete_range("", None)`, and the refused `end =
//!   Some(b"")`) is `InvalidArgument`; nothing is written (the WAL's bytes
//!   and the visible sequence are unchanged), the store is not poisoned,
//!   and the next put gets the next sequence.
//! - A WAL record holding a well-formed op 3, written by `WalWriter` into a
//!   closed store, makes `Db::open` and a read-only open `Corruption`
//!   naming op 3.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_fmt_util;
mod rdel_util;

use std::collections::BTreeMap;

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::wal::{WalWriter, segment_path};
use gluon_storage::{Error, WriteBatch};

use rdel_fmt_util::op3::{self, Op};
use rdel_fmt_util::store::{self, Wal};

/// Every WAL segment's bytes, by name.
fn wal_bytes(fs: &SimFs) -> BTreeMap<String, Vec<u8>> {
    let d = segment_path(store::dir(), 1)
        .parent()
        .unwrap()
        .to_path_buf();
    fs.list(&d)
        .unwrap_or_default()
        .into_iter()
        .map(|n| {
            let b = fs.read_all(&d.join(&n)).unwrap();
            (n, b)
        })
        .collect()
}

/// The batches `Db::write` must refuse until 049d.
fn refused_batches() -> Vec<(&'static str, WriteBatch)> {
    let k1024 = vec![0xFF; 1024];
    let mut v = Vec::new();
    let mut b = WriteBatch::new();
    b.delete_range(b"a", Some(b"c"));
    v.push(("a bounded delete_range alone", b));
    let mut b = WriteBatch::new();
    b.delete_range(b"m", None);
    v.push(("an unbounded delete_range alone", b));
    let mut b = WriteBatch::new();
    b.delete_range(b"", None);
    v.push(("delete_range(\"\", None)", b));
    let mut b = WriteBatch::new();
    b.put(b"p1", b"v1")
        .delete_range(b"a", Some(b"b"))
        .put(b"p2", b"v2");
    v.push(("delete_range beside puts", b));
    let mut b = WriteBatch::new();
    b.delete(b"p1").delete_range(&k1024, None);
    v.push(("a 1,024-byte start beside a delete", b));
    v
}

/// §4.1: `Db::write` refuses a batch holding op 3 with `InvalidArgument`
/// until 049d (with and without `sync`); nothing is written, the store is
/// not poisoned, and the next put gets the next sequence.
#[test]
fn db_write_refuses_op3_until_049d() {
    let fs = g3b_util::new_fs();
    let db = store::open(&fs, store::opts()).unwrap();
    let s1 = db.put(b"before", b"x").unwrap();
    for (what, b) in refused_batches() {
        for sync in [false, true] {
            let wal = wal_bytes(&fs);
            let seen = db.snapshot().seq();
            match db.write(&b, sync) {
                Err(Error::InvalidArgument(_)) => {}
                other => panic!("{what} (sync {sync}): expected InvalidArgument, got {other:?}"),
            }
            assert_eq!(
                db.snapshot().seq(),
                seen,
                "{what}: the visible sequence moved"
            );
            assert!(
                wal_bytes(&fs) == wal,
                "{what} (sync {sync}): the WAL changed"
            );
        }
    }
    let s2 = db
        .put(b"after", b"y")
        .unwrap_or_else(|e| panic!("the store is poisoned after a refused op 3: {e}"));
    assert_eq!(s2, s1 + 1, "the refused batches took no sequence");
    assert_eq!(db.get(b"after").unwrap(), Some(b"y".to_vec()));
    assert_eq!(
        db.get(b"p1").unwrap(),
        None,
        "nothing of a refused batch is visible"
    );
}

/// §4.1: `end = Some(b"")` is a limit (`InvalidArgument`): nothing can
/// sort below the empty key (op 3 cannot encode it; `end_len = 0` is no
/// upper bound).
#[test]
fn db_write_refuses_an_empty_end() {
    let fs = g3b_util::new_fs();
    let db = store::open(&fs, store::opts()).unwrap();
    let mut b = WriteBatch::new();
    b.delete_range(b"a", Some(b""));
    match db.write(&b, true) {
        Err(Error::InvalidArgument(_)) => {}
        other => panic!("delete_range(a, Some(\"\")): expected InvalidArgument, got {other:?}"),
    }
    db.put(b"k", b"v").unwrap();
}

/// A closed store whose WAL holds, after its last sequence `last`, one
/// record whose body is `ops`, written by `WalWriter` (which validates it).
fn store_with_wal_record(ops: &[Op]) -> SimFs {
    let (fs, _) = store::base_store();
    let fs = fs.fork();
    let last = 0;
    store::add_tables(&fs, &[], &[], last, Wal::None(90));
    let dynfs = g3b_util::dynfs(&fs);
    let mut w = WalWriter::create(&dynfs, store::dir(), 90, 0, 0, last + 1)
        .unwrap_or_else(|e| panic!("fixture: WAL segment: {e}"));
    w.append(last + 1, &op3::body(ops))
        .unwrap_or_else(|e| panic!("fixture: WalWriter refused a well-formed op 3: {e}"));
    w.sync().unwrap();
    fs
}

/// §4.1: a WAL record holding a well-formed op 3 makes `Db::open` and a
/// read-only open `Corruption` naming op 3 (until 049d replays it). The
/// control, the same record without op 3, replays.
#[test]
fn wal_record_holding_op3_is_corruption_at_open() {
    let control = store_with_wal_record(&[op3::put(b"k", b"v")]);
    let db = store::open(&control, store::opts())
        .unwrap_or_else(|e| panic!("control: a WAL record of a put: {e}"));
    assert_eq!(db.get(b"k").unwrap(), Some(b"v".to_vec()), "control");
    drop(db);
    let cases: Vec<(&str, Vec<Op>)> = vec![
        ("a bounded op 3", vec![op3::range(b"a", Some(b"c"))]),
        ("an unbounded op 3", vec![op3::range(b"", None)]),
        (
            "op 3 beside puts",
            vec![
                op3::put(b"k", b"v"),
                op3::range(b"x", Some(b"y")),
                op3::del(b"k"),
            ],
        ),
    ];
    for (what, ops) in cases {
        let fs = store_with_wal_record(&ops);
        for ro in [false, true] {
            let r = if ro {
                store::open_ro(&fs, store::opts())
            } else {
                store::open(&fs, store::opts())
            };
            match r {
                Err(Error::Corruption(m)) => assert!(
                    m.contains("op 3") || m.to_lowercase().contains("range"),
                    "{what} (read-only {ro}): Corruption must name op 3: {m}"
                ),
                Err(e) => panic!("{what} (read-only {ro}): not Corruption: {e}"),
                Ok(_) => panic!("{what} (read-only {ro}): the store opened"),
            }
        }
    }
}
