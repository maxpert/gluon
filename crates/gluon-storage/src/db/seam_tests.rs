//! The interleavings of `Core::pin`, `Db::snapshot` and the publish that would
//! fail silently, each run by hand at its [`seam`].

use std::cell::Cell;
use std::rc::Rc;

use super::seam::{Point, at_seam};
use super::*;
use crate::budget::{Charge, Kind};
use crate::fs::SimFs;
use crate::table_cache::TableCacheStats;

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

/// A signal between a worker's look for work and its wait ends the wait.
#[test]
fn a_signal_before_the_wait_is_not_lost() {
    let work = WorkSignal::default();
    let seen = work.seen();
    work.signal();
    work.wait(seen);
    assert_ne!(work.seen(), seen);
}

/// The metadata share has room for the tables and little more, and a flush
/// retires a memtable larger than that room. What the flush did to the table
/// cache while `hold` held the memtable, and what is live after.
fn retire_past_the_share(
    hold: impl FnOnce(&Arc<Db>, Box<dyn FnOnce()>),
) -> (TableCacheStats, TableCacheStats) {
    const ROOM: u64 = 256 << 10;
    let opts = Options {
        memtable_bytes: 4 << 20,
        background: Background::Manual,
        ..Options::legacy_runs()
    };
    let db = Arc::new(Db::open(Arc::new(SimFs::new()), Path::new("/db"), opts).unwrap());
    // Another holder of the share, so that the tables are not pinned.
    let limit = db.core.ledger.limits.metadata;
    let live = db.core.ledger.live().2;
    let other = Charge::new(&db.core.ledger, Kind::Metadata, limit - ROOM - live);
    db.put(K, V1).unwrap();
    db.compact_all().unwrap();
    for i in 0..1_000u32 {
        db.put(&i.to_be_bytes(), &[7; 1_000]).unwrap();
    }
    let mem = db.core.ledger.live().0;
    assert!(mem > 2 * ROOM, "a memtable of {mem} B");
    let before = db.table_cache_stats();
    assert_eq!((before.full, before.pinned), (1, 0), "{before:?}");

    let out = Rc::new(Cell::new(None));
    let (d, set) = (Arc::clone(&db), Rc::clone(&out));
    hold(
        &db,
        Box::new(move || {
            d.flush().unwrap();
            assert!(d.memory_usage().over, "the memtable is still held");
            set.set(Some(d.table_cache_stats()));
        }),
    );
    let during = out.take().expect("the flush ran");
    let l = &db.core.ledger;
    assert!(!db.memory_usage().over, "released: {:?}", l.live());
    assert_eq!(l.reader_memtables(), 0);
    drop(other);
    (before, during)
}

/// A get in progress lets go of the memtable at once. Evicting for it would
/// make the reads that run meanwhile load every table again.
#[test]
fn a_flush_under_a_get_evicts_no_table() {
    let (before, during) = retire_past_the_share(|db, flush| {
        let (got, ()) = with_step(Point::PinLoads, flush, || db.get(K).unwrap());
        assert_eq!(got.as_deref(), Some(V1));
    });
    assert_eq!(
        (during.demotions, during.evicted),
        (before.demotions, before.evicted),
        "{during:?}"
    );
}

/// An iterator may hold it for long: the tables make room.
#[test]
fn a_flush_under_an_iterator_makes_room() {
    let (before, during) = retire_past_the_share(|db, flush| {
        let it = db.iter(IterOptions::default()).unwrap();
        flush();
        drop(it);
    });
    assert!(during.demotions > before.demotions, "{during:?}");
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

// `compact_all` working one table at a time.

/// A range delete's bounds, long enough that a compaction holds some hundred.
fn long_key(i: u64, c: u8) -> Vec<u8> {
    let mut k = format!("{i:08}").into_bytes();
    k.resize(1_000, c);
    k
}

fn delete_long(db: &Db, i: u64) {
    db.delete_range(&long_key(i, b'a'), Some(&long_key(i, b'b')))
        .unwrap();
}

/// A `Threads` store that keeps `n` disjoint range deletes in L1, far more
/// than one compaction holds, and one more in L0. A `compact_all` of it does
/// the steps of L0 and of L1 in parts.
fn store_of_parts(n: u64) -> (Arc<Db>, Snapshot) {
    let opts = Options {
        memtable_bytes: 2 << 20,
        memtable_range_del_bytes: 128 << 10,
        table_range_del_bytes: 64 << 10,
        wal_segment_bytes: 8 << 20,
        l0_compaction_trigger: 2,
        level_base_bytes: 1 << 40,
        metadata_limit: Some(1),
        reserve_bytes: Some(0),
        background: Background::Threads,
        ..Options::legacy_runs()
    };
    let db = Arc::new(Db::open(Arc::new(SimFs::new()), Path::new("/db"), opts).unwrap());
    let snap = db.snapshot();
    // In batches of 4 memtables, so that each `compact` merges all of L0 at
    // once, however far behind the compaction worker is: one compaction holds
    // the deletes of 8 of these memtables, not of 9.
    for i in 0..n {
        delete_long(&db, i);
        if i % 200 == 199 {
            db.flush().unwrap();
            db.compact().unwrap();
        }
    }
    assert_eq!(n % 200, 0, "a last batch is not compacted");
    delete_long(&db, 0);
    db.flush().unwrap();
    (db, snap)
}

/// Runs `f` before each step of this thread's `compact_all`, until it
/// returns `true`.
fn before_each_step(mut f: impl FnMut() -> bool + 'static) {
    at_seam(Point::CompactAllStep, move || {
        if !f() {
            before_each_step(f);
        }
    });
}

/// While L1 is emptied one table at a time, no other compaction may add to
/// it: what a writer flushes meanwhile stays in L0.
#[test]
fn a_writer_beside_a_compact_all_in_parts_adds_nothing_to_its_level() {
    const N: u64 = 2_000;
    let (db, snap) = store_of_parts(N);
    let done = Rc::new(Cell::new(false));
    let (d, set) = (Arc::downgrade(&db), Rc::clone(&done));
    let mut parts = 0;
    before_each_step(move || {
        let db = d.upgrade().unwrap();
        let core = &db.core;
        // The third step after L1's merge was refused: a part was done.
        parts += u32::from(core.state().refused.iter().any(|r| r.same(1, None)));
        if parts < 3 {
            return false;
        }
        assert_eq!(core.l0_tables(), 0, "L0's step is done");
        for i in [N, N + 1] {
            delete_long(&db, i);
            db.flush().unwrap();
        }
        let mut st = core.state();
        let worker = st.compacting;
        let picked = core
            .begin_compaction(&mut st, super::Want::Triggered)
            .is_some();
        if picked {
            st.compacting = false;
        }
        drop(st);
        assert!(
            !worker && !picked && core.l0_tables() == 2,
            "L0 may be merged into L1 now"
        );
        set.set(true);
        true
    });
    db.compact_all().unwrap();
    assert!(done.get(), "fixture: L1's step was not done in parts");
    drop(snap);
    db.compact_all().unwrap();
    db.put(&long_key(N + 1, b'b'), V1).unwrap();
    assert_eq!(db.get(&long_key(N + 1, b'b')).unwrap().as_deref(), Some(V1));
}

/// A writer that waits for L0 meets the refusal `compact_all` works by. It
/// must leave it there, or the call tries the whole merge again.
#[test]
fn a_waiting_writer_leaves_a_compact_alls_refusal() {
    let (db, _snap) = store_of_parts(2_000);
    let done = Rc::new(Cell::new(false));
    let (d, set) = (Arc::downgrade(&db), Rc::clone(&done));
    before_each_step(move || {
        let db = d.upgrade().unwrap();
        let mut st = db.core.state();
        let whole = |st: &BgState| st.refused.iter().any(|r| r.same(0, None));
        if !whole(&st) {
            return false;
        }
        let e = db.core.l0_stuck(&mut st);
        let kept = whole(&st);
        drop(st);
        assert!(e.is_none(), "the write waits: {e:?}");
        assert!(kept, "the refusal is gone");
        set.set(true);
        true
    });
    db.compact_all().unwrap();
    assert!(done.get(), "fixture: L0's step was not refused");
}

/// Whether the text calls the shortage transient is up to L0's own refusal,
/// not to that of a table below it.
#[test]
fn a_waiting_writer_is_told_about_l0s_own_refusal() {
    let db = open(0);
    db.delete_range(b"a", Some(b"b")).unwrap();
    db.flush().unwrap();
    let mut st = db.core.state();
    let job = db.core.begin_compaction(&mut st, super::Want::L0);
    let job = job.unwrap().unwrap();
    st.compacting = false;
    st.compacting_l0 = false;
    let oldest = db.core.compaction_oldest();
    for (level, table, need, transient) in [(0, None, u64::MAX, false), (1, Some(999), 1, true)] {
        st.refused.push(Refusal {
            level,
            table,
            oldest,
            need,
            transient,
            ..Refusal::of(&job)
        });
    }
    let e = db.core.l0_stuck(&mut st).expect("nothing can free L0");
    drop(st);
    assert!(!e.to_string().contains("transient"), "{e}");
}
