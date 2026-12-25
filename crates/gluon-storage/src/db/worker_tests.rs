//! The compaction worker's loop and the error `Db::close` returns, each run by
//! hand on the test's thread.

use super::seam::{Point, at_seam};
use super::*;
use crate::fs::SimFs;

fn open() -> Arc<Db> {
    let opts = Options {
        background: Background::Manual,
        l0_compaction_trigger: 2,
        ..Options::legacy_runs()
    };
    Arc::new(Db::open(Arc::new(SimFs::new()), Path::new("/db"), opts).unwrap())
}

/// A purge is asked for again during each purge, as by iterators that keep
/// dropping: a due compaction runs all the same.
#[test]
fn a_stream_of_purge_requests_does_not_hold_up_a_compaction() {
    let db = open();
    for v in [b"v1", b"v2"] {
        db.put(b"key", v).unwrap();
        // Not `Db::flush`, which would go on to compact here.
        db.core.seal(&mut db.core.writer(), false).unwrap();
        assert!(db.run_background_once().unwrap(), "flushed");
    }
    assert_eq!(db.shape().tables[0], 2, "a compaction is due");

    let ask = |db: &Db| db.core.purge_due.store(true, Ordering::Release);
    ask(&db);
    let d = Arc::clone(&db);
    at_seam(Point::WorkerPurged, move || {
        ask(&d);
        // The second purge ends the loop.
        let d2 = Arc::clone(&d);
        at_seam(Point::WorkerPurged, move || d2.core.state().shutdown = true);
    });
    compaction_loop(&db.core);

    assert!(db.core.state().shutdown, "the worker purged twice");
    assert_eq!(db.shape().tables[0], 0, "and compacted in between");
    assert_eq!(db.get(b"key").unwrap().as_deref(), Some(&b"v2"[..]));
}

/// One worker's step fails and poisons the store; the other worker meets the
/// poison and records first. `close` returns the error, not `Poisoned`.
#[test]
fn close_returns_the_failure_and_not_the_poison_it_caused() {
    let db = Arc::into_inner(open()).unwrap();
    let failed = Error::Io(io::Error::other("the flush failed"));
    db.core.poison(&failed);
    db.core.record(Error::Poisoned);
    db.core.record(failed);
    let e = db.close().unwrap_err();
    assert!(
        matches!(&e, Error::Io(io) if io.to_string() == "the flush failed"),
        "{e:?}"
    );
}

/// With nothing but the poison to report, `close` reports it.
#[test]
fn close_of_a_poisoned_store_is_poisoned() {
    let db = Arc::into_inner(open()).unwrap();
    db.core
        .poison(&Error::Io(io::Error::other("a write failed")));
    db.core.record(Error::Poisoned);
    assert!(matches!(db.close(), Err(Error::Poisoned)));
}
