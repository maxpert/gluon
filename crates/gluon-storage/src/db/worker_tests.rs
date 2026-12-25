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
