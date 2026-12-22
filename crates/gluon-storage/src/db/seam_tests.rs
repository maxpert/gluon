//! Slice TST-3: the interleavings of `Core::pin`, `Db::snapshot` and the
//! publish that would fail silently, each run by hand at its [`seam`].

use std::cell::Cell;
use std::rc::Rc;

use super::seam::{Point, at_seam};
use super::*;
use crate::fs::SimFs;

const K: &[u8] = b"key";
const V1: &[u8] = b"v1";
const V2: &[u8] = b"v2";

fn open(entry_cache_share: u8) -> Arc<Db> {
    let opts = Options {
        memtable_bytes: 2048,
        background: Background::Manual,
        entry_cache_share,
        ..Options::legacy_runs()
    };
    Arc::new(Db::open(Arc::new(SimFs::new()), Path::new("/db"), opts).unwrap())
}

/// Runs `op` with `step` at `point`, and returns what both returned.
fn with_step<T, S: 'static>(
    point: Point,
    step: impl FnOnce() -> S + 'static,
    op: impl FnOnce() -> T,
) -> (T, S) {
    let out = Rc::new(Cell::new(None));
    let set = Rc::clone(&out);
    at_seam(point, move || set.set(Some(step())));
    let r = op();
    let s = out.take();
    (
        r,
        s.unwrap_or_else(|| panic!("{point:?} was never reached")),
    )
}

/// `K = V2`, then a flush, which drops the versions no reader is known to
/// need. Not `compact_all`: it zeroes the seqs, which hides a lost version.
fn overwrite_and_flush(db: &Db) {
    db.put(K, V2).unwrap();
    db.flush().unwrap();
}

/// Reversed loads would read the flushed table at the old seq, at which it
/// holds no version of the key.
#[test]
fn a_get_finds_a_key_overwritten_and_flushed_between_its_loads() {
    let db = open(0);
    db.put(K, V1).unwrap();
    let d = Arc::clone(&db);
    let (got, ()) = with_step(
        Point::PinLoads,
        move || overwrite_and_flush(&d),
        || db.get(K).unwrap(),
    );
    assert_eq!(got.as_deref(), Some(V2));
}

#[test]
fn an_iterator_finds_a_key_overwritten_and_flushed_between_its_loads() {
    let db = open(0);
    db.put(K, V1).unwrap();
    let d = Arc::clone(&db);
    let (mut it, ()) = with_step(
        Point::PinLoads,
        move || overwrite_and_flush(&d),
        || db.iter(IterOptions::default()).unwrap(),
    );
    it.seek_to_first().unwrap();
    assert_eq!((it.key(), it.value()), (Some(K), Some(V2)));
}

/// The get pins the old memtable and the new write's seq: its answer must
/// not be cached as the answer at that seq.
#[test]
fn a_get_across_a_memtable_switch_caches_nothing_stale() {
    let db = open(50);
    db.put(K, V1).unwrap();
    let d = Arc::clone(&db);
    let (first, ()) = with_step(
        Point::PinLoads,
        move || {
            d.flush().unwrap();
            d.put(K, V2).unwrap();
        },
        || db.get(K).unwrap(),
    );
    // Both are answers at some moment of the get.
    assert!(matches!(first.as_deref(), Some(V1 | V2)), "{first:?}");
    assert_eq!(
        db.get(K).unwrap().as_deref(),
        Some(V2),
        "the get after the write was acknowledged"
    );
}

/// The seq is loaded and registered under one lock, which a flush takes to
/// decide what to keep: another thread's flush can come before both or
/// after both, never between.
#[test]
fn a_snapshot_keeps_its_versions_from_a_flush_during_its_registration() {
    let db = open(0);
    db.put(K, V1).unwrap();
    let d = Arc::clone(&db);
    let (snap, between) = with_step(
        Point::SnapshotLoaded,
        move || {
            let free = d.core.snapshots.live.try_lock().is_ok();
            if free {
                overwrite_and_flush(&d);
            }
            free
        },
        || db.snapshot(),
    );
    if !between {
        overwrite_and_flush(&db);
    }
    assert_eq!(db.get_at(&snap, K).unwrap().as_deref(), Some(V1));
    assert_eq!(db.get(K).unwrap().as_deref(), Some(V2));
}

/// A key, the answer a read at the batch's last seq must give, and the seq
/// of the op that gives it, counted from the batch's first.
type Want = (&'static [u8], Option<&'static [u8]>, u64);

/// Writes `batch`. Just before its publish, `visible` is the old seq, `get`
/// gives the old answers, and a read at the batch's last seq finds every
/// op in the current version, which has `sealed` sealed memtables.
fn check_publish(db: &Arc<Db>, batch: &WriteBatch, want: &'static [Want], sealed: usize) {
    let old = db.core.visible.load();
    let last = old + u64::from(batch.len());
    let before: Vec<_> = want.iter().map(|w| db.get(w.0).unwrap()).collect();
    let d = Arc::clone(db);
    let (seq, ()) = with_step(
        Point::BeforePublish,
        move || {
            assert_eq!(d.core.visible.load(), old, "visible before the publish");
            let sv = d.core.current();
            for (&(key, value, op), before) in want.iter().zip(before) {
                let (got, seq) = get_one(&sv, last, key, None, None).unwrap();
                assert_eq!(
                    (got.as_deref(), seq),
                    (value, old + 1 + op),
                    "{key:?} at the seq about to be published"
                );
                assert_eq!(d.get(key).unwrap(), before, "{key:?} before the publish");
            }
            assert_eq!(sv.imms.len(), sealed, "sealed memtables");
        },
        || db.write(batch, false).unwrap(),
    );
    assert_eq!((seq, db.core.visible.load()), (last, last));
    for &(key, value, _) in want {
        assert_eq!(
            db.get(key).unwrap().as_deref(),
            value,
            "{key:?} after the write"
        );
    }
}

const POINTS: &[Want] = &[(K, Some(V2), 0), (b"new", Some(V2), 1), (b"old", None, 2)];

fn points() -> WriteBatch {
    let mut b = WriteBatch::new();
    b.put(K, V2).put(b"new", V2).delete(b"old");
    b
}

#[test]
fn a_batch_is_in_the_memtable_before_it_is_published() {
    let db = open(0);
    db.put(K, V1).unwrap();
    db.put(b"old", V1).unwrap();
    check_publish(&db, &points(), POINTS, 0);
}

#[test]
fn a_batch_that_seals_the_memtable_is_reachable_before_it_is_published() {
    let db = open(0);
    db.put(K, V1).unwrap();
    db.put(b"old", V1).unwrap();
    while db.core.current().mem.approximate_bytes() < db.core.opts.memtable_bytes {
        db.put(b"filler", &[0; 256]).unwrap();
    }
    check_publish(&db, &points(), POINTS, 1);
}

#[test]
fn a_range_delete_is_in_the_memtable_before_it_is_published() {
    let db = open(0);
    db.put(K, V1).unwrap();
    db.put(b"old", V1).unwrap();
    let mut b = WriteBatch::new();
    b.delete_range(b"a", Some(b"z")).put(b"new", V2);
    let want: &[Want] = &[(K, None, 0), (b"old", None, 0), (b"new", Some(V2), 1)];
    check_publish(&db, &b, want, 0);
}
