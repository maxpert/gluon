//! The read paths search the heads of a table's frames. A search with `partition_point` would give
//! the same results, so only a count of the searches can tell.
//! `fence::debug_search_count` is a thread-local count, kept in debug builds only; in release
//! builds it is `None` and this test checks nothing more.
//!
//! On a table-backed read each table probed costs exactly one search:
//! `Db::get` and every key of `multi_get` whose filter probe passes (only
//! stored keys are used, so it always passes) resolve once, and all but the first
//! are looked up once ahead; a scan seeks
//! each table source once.
//! Memtable hits never reach a table and cost none.

use std::path::Path;
use std::sync::Arc;

use gluon_storage::fence::debug_search_count;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Options};

/// Fence searches on this thread so far; `None` in release builds.
fn count() -> Option<u64> {
    let c = debug_search_count();
    assert_eq!(c.is_some(), cfg!(debug_assertions));
    c
}

/// Fence searches `f` runs on this thread, or `None` in release builds.
fn searches<T>(f: impl FnOnce() -> T) -> (T, Option<u64>) {
    let before = count();
    let out = f();
    let after = count();
    (out, before.zip(after).map(|(b, a)| a - b))
}

fn key(i: u32) -> Vec<u8> {
    format!("k{i:04}").into_bytes()
}

/// A value of 400 bytes.
fn long(i: u32) -> Vec<u8> {
    let mut v = format!("v{i}").into_bytes();
    v.resize(400, b'.');
    v
}

fn opts() -> Options {
    Options::plain()
}

/// Every Db read path that reaches a table searches the heads of its frames once per
/// table; memtable hits search none. Checked with the table in L0 and,
/// after `compact`, in L1.
///
/// The keys of one `multi_get` lie in frames of their own: a key in the frame of the
/// one before it needs no search. A frame holds at most 10 of these values.
#[test]
fn db_reads_search_the_fence() {
    if count().is_none() {
        return;
    }
    let db = Db::open(Arc::new(SimFs::new()), Path::new("/db"), opts()).unwrap();
    for i in 0..200 {
        db.put(&key(i), &long(i)).unwrap();
    }
    // Before the flush every read is a memtable hit.
    let (v, n) = searches(|| db.get(&key(50)).unwrap());
    assert_eq!(v, Some(long(50)));
    assert_eq!(n, Some(0), "memtable hit before any flush");

    db.flush().unwrap();
    for level in ["L0", "L1"] {
        let (v, n) = searches(|| db.get(&key(50)).unwrap());
        assert_eq!(v, Some(long(50)));
        assert_eq!(n, Some(1), "{level}: Db::get of a stored key");

        let (v, n) = searches(|| db.get(b"z").unwrap());
        assert_eq!(v, None);
        assert_eq!(n, Some(0), "{level}: a key past the table's range");

        let ks: Vec<Vec<u8>> = [30, 77, 150, 199, 0].map(key).to_vec();
        let refs: Vec<&[u8]> = ks.iter().map(Vec::as_slice).collect();
        let (v, n) = searches(|| db.multi_get(&refs).unwrap());
        assert!(v.iter().all(Option::is_some));
        // One a key, and one more for each but the first, by the read of the key before
        // it: that looks where they lead, to read neighbours with it.
        assert_eq!(n, Some(5 + 4), "{level}: multi_get of 5 stored keys");

        let (v, n) = searches(|| db.scan(&key(10), None, 3).unwrap());
        assert_eq!(v.len(), 3);
        assert_eq!(v[0].0, key(10));
        assert_eq!(n, Some(1), "{level}: a scan seeks the table once");

        if level == "L0" {
            db.compact().unwrap();
        }
    }

    // Memtable hits over a table: no search, for get and multi_get.
    db.put(&key(50), b"new").unwrap();
    db.put(&key(51), b"new").unwrap();
    let (v, n) = searches(|| db.get(&key(50)).unwrap());
    assert_eq!(v, Some(b"new".to_vec()));
    assert_eq!(n, Some(0), "memtable hit over a table");
    let (v, n) = searches(|| db.multi_get(&[&key(50), &key(51)]).unwrap());
    assert_eq!(v, vec![Some(b"new".to_vec()), Some(b"new".to_vec())]);
    assert_eq!(n, Some(0), "multi_get of memtable hits over a table");
    // One memtable hit and one table read: one search.
    let (_, n) = searches(|| db.multi_get(&[&key(50), &key(52)]).unwrap());
    assert_eq!(n, Some(1), "multi_get: only the table-backed key searches");
}
