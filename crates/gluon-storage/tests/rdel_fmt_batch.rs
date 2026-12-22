//! Slice 049a §4.1 (`the design notes`):
//! batch op 3 at the engine. The byte-level rules (round trip,
//! `validate_body`'s `InvalidArgument` and `Corruption` cases, `MAX_OPS`)
//! are unit tests in `src/batch/rdel_tests.rs` (`--lib batch::`); the WAL
//! level is new functions in `wal_v2.rs` and `wal_crash.rs`.
//!
//! Here:
//! - Since slice 049d (its §3 and decision 8 retire 049a's two refusal
//!   tests, `db_write_refuses_op3_until_049d` and
//!   `wal_record_holding_op3_is_corruption_at_open`, and replace them with
//!   049d §4.1's acceptance): `Db::write` of a batch holding op 3 (alone,
//!   beside puts, bounded, unbounded, `delete_range("", None)`) commits it,
//!   with and without `sync`: it returns the batch's last sequence, writes
//!   the WAL, and every read answers as the batch's ops in order say.
//! - The refused `end = Some(b"")` is `InvalidArgument`.
//! - Since 049d: a WAL record holding a well-formed op 3, written by
//!   `WalWriter` into a closed store, replays: `Db::open` and a read-only
//!   open answer as its ops in order say.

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

/// The batches of 049a's retired refusal test, each with its ops as
/// plain data; `Db::write` accepts them since 049d.
fn op3_batches() -> Vec<(&'static str, WriteBatch, Vec<Op>)> {
    let k1024 = vec![0xFF; 1024];
    let mut v = Vec::new();
    let mut b = WriteBatch::new();
    b.delete_range(b"a", Some(b"c"));
    v.push((
        "a bounded delete_range alone",
        b,
        vec![op3::range(b"a", Some(b"c"))],
    ));
    let mut b = WriteBatch::new();
    b.delete_range(b"m", None);
    v.push((
        "an unbounded delete_range alone",
        b,
        vec![op3::range(b"m", None)],
    ));
    let mut b = WriteBatch::new();
    b.put(b"p1", b"v1")
        .delete_range(b"a", Some(b"b"))
        .put(b"p2", b"v2");
    v.push((
        "delete_range beside puts",
        b,
        vec![
            op3::put(b"p1", b"v1"),
            op3::range(b"a", Some(b"b")),
            op3::put(b"p2", b"v2"),
        ],
    ));
    let mut b = WriteBatch::new();
    b.put(b"b5", b"x").delete_range(b"b", Some(b"c"));
    v.push((
        "a put, then a range delete covering it",
        b,
        vec![op3::put(b"b5", b"x"), op3::range(b"b", Some(b"c"))],
    ));
    let mut b = WriteBatch::new();
    b.delete_range(b"d", Some(b"e")).put(b"d5", b"y");
    v.push((
        "a range delete, then a put it would cover",
        b,
        vec![op3::range(b"d", Some(b"e")), op3::put(b"d5", b"y")],
    ));
    let mut b = WriteBatch::new();
    b.delete(b"p1").delete_range(&k1024, None);
    v.push((
        "a 1,024-byte start beside a delete",
        b,
        vec![op3::del(b"p1"), op3::range(&k1024, None)],
    ));
    let mut b = WriteBatch::new();
    b.delete_range(b"", None);
    v.push(("delete_range(\"\", None)", b, vec![op3::range(b"", None)]));
    v
}

/// The live pairs after `ops`, in order, over `m`.
fn apply(m: &mut BTreeMap<Vec<u8>, Vec<u8>>, ops: &[Op]) {
    for op in ops {
        match op {
            Op::Put(k, v) => {
                m.insert(k.clone(), v.clone());
            }
            Op::Del(k) => {
                m.remove(k);
            }
            Op::Range(s, e) => m.retain(|k, _| !(k >= s && e.as_ref().is_none_or(|e| k < e))),
        }
    }
}

/// Every answer of `db` equals `want`: a scan, and a get of every key
/// `probes` and `want` name.
fn answers(
    db: &gluon_storage::Db,
    want: &BTreeMap<Vec<u8>, Vec<u8>>,
    probes: &[&[u8]],
    what: &str,
) {
    let got: BTreeMap<Vec<u8>, Vec<u8>> = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{what}: scan: {e}"))
        .into_iter()
        .collect();
    assert!(&got == want, "{what}: scan {got:?}, want {want:?}");
    for k in probes.iter().copied().chain(want.keys().map(Vec::as_slice)) {
        assert_eq!(
            db.get(k).unwrap_or_else(|e| panic!("{what}: get: {e}")),
            want.get(k).cloned(),
            "{what}: get({:?})",
            String::from_utf8_lossy(k)
        );
    }
}

const PROBES: [&[u8]; 9] = [
    b"a", b"b", b"b5", b"c", b"d5", b"m", b"p1", b"p2", b"before",
];

/// 049d §4.1 (replacing 049a's `db_write_refuses_op3_until_049d`):
/// `Db::write` commits a batch holding op 3, with and without `sync`: it
/// returns the batch's last sequence (one per op), the visible sequence
/// moves to it, the WAL grows, and every read answers as the ops in order
/// say (a put then a covering range delete: deleted; the reverse: kept).
#[test]
fn db_write_commits_op3_since_049d() {
    let fs = g3b_util::new_fs();
    let db = store::open(&fs, store::opts()).unwrap();
    let mut want = BTreeMap::new();
    let mut last = db.put(b"before", b"x").unwrap();
    want.insert(b"before".to_vec(), b"x".to_vec());
    for sync in [false, true] {
        for (what, b, ops) in op3_batches() {
            let wal = wal_bytes(&fs);
            let s = db
                .write(&b, sync)
                .unwrap_or_else(|e| panic!("{what} (sync {sync}): {e}"));
            assert_eq!(
                s,
                last + ops.len() as u64,
                "{what} (sync {sync}): one sequence per op"
            );
            assert_eq!(db.snapshot().seq(), s, "{what}: the visible sequence");
            assert!(
                wal_bytes(&fs) != wal,
                "{what} (sync {sync}): the WAL is unchanged"
            );
            last = s;
            apply(&mut want, &ops);
            answers(&db, &want, &PROBES, &format!("{what} (sync {sync})"));
            db.put(b"p1", b"again").unwrap();
            last += 1;
            want.insert(b"p1".to_vec(), b"again".to_vec());
        }
    }
    db.close().unwrap();
    let db = store::open(&fs, store::opts()).unwrap();
    answers(&db, &want, &PROBES, "reopened");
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
    let key = store::wal_key(&fs);
    store::add_tables(&fs, &[], &[], last, Wal::None(90));
    let dynfs = g3b_util::dynfs(&fs);
    let mut w = WalWriter::create(&dynfs, store::dir(), 90, 0, 0, last + 1)
        .unwrap_or_else(|e| panic!("fixture: WAL segment: {e}"));
    w.append(last + 1, &op3::body(ops))
        .unwrap_or_else(|e| panic!("fixture: WalWriter refused a well-formed op 3: {e}"));
    w.sync().unwrap();
    drop(w);
    store::rekey_segment(&fs, 90, key);
    fs
}

/// 049d §4.1 (replacing 049a's `wal_record_holding_op3_is_corruption_at_open`):
/// a WAL record holding a well-formed op 3 replays. `Db::open` and a
/// read-only open answer as the record's ops in order say; the control,
/// the same record without op 3, replays as before.
#[test]
fn wal_record_holding_op3_replays_since_049d() {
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
        (
            "a put, then op 3 covering it",
            vec![
                op3::put(b"b5", b"v"),
                op3::put(b"p1", b"w"),
                op3::range(b"b", Some(b"c")),
            ],
        ),
        (
            "op 3, then a put it would cover",
            vec![op3::range(b"d", Some(b"e")), op3::put(b"d5", b"v")],
        ),
        (
            "an unbounded op 3 after puts",
            vec![
                op3::put(b"a", b"1"),
                op3::put(b"m", b"2"),
                op3::put(b"p2", b"3"),
                op3::range(b"m", None),
            ],
        ),
    ];
    for (what, ops) in cases {
        let mut want = BTreeMap::new();
        apply(&mut want, &ops);
        let fs = store_with_wal_record(&ops);
        for ro in [true, false] {
            let fs = fs.fork();
            let db = if ro {
                store::open_ro(&fs, store::opts())
            } else {
                store::open(&fs, store::opts())
            }
            .unwrap_or_else(|e| panic!("{what} (read-only {ro}): open: {e}"));
            answers(&db, &want, &PROBES, &format!("{what} (read-only {ro})"));
            assert_eq!(
                db.snapshot().seq(),
                ops.len() as u64,
                "{what} (read-only {ro}): the record's last sequence is recovered"
            );
        }
    }
}
