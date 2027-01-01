//! An iterator open across flushes: the flush hands it the table it wrote in
//! place of the memtable (`MemCell`), and keeps in that table what the
//! iterator reads (`FlushKeep`).
//!
//! The planted bugs need a build of their own:
//! `RUSTFLAGS='--cfg gluon_canary' cargo test -p gluon-storage --lib
//! db::iter_flush`.

use std::cell::Cell;
use std::ops::Bound::{Excluded, Unbounded};
use std::rc::Rc;
use std::time::{Duration, Instant};

use super::seam::{Point, at_seam};
use super::*;
use crate::fs::{SimFs, SimOp, SimRng};

const MODES: [Background; 3] = [Background::Inline, Background::Threads, Background::Manual];

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

fn opts(background: Background) -> Options {
    Options {
        memtable_bytes: 1 << 20,
        l0_compaction_trigger: 3,
        reserve_bytes: Some(0),
        adaptive_io: false,
        background,
        ..Options::plain()
    }
}

fn open_on(fs: &SimFs, o: Options) -> Arc<Db> {
    Arc::new(Db::open(Arc::new(fs.clone()), Path::new("/db"), o).unwrap())
}

fn open(o: Options) -> Arc<Db> {
    open_on(&SimFs::new(), o)
}

fn latest(db: &Db) -> DbIter<'_> {
    db.iter(IterOptions::default()).unwrap()
}

fn on(it: &DbIter<'_>) -> Option<(Vec<u8>, Vec<u8>)> {
    let k = it.key()?.to_vec();
    Some((k, it.value().expect("a value").to_vec()))
}

/// The rest of `it` in one direction, the current entry first.
fn rest(it: &mut DbIter<'_>, back: bool) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut out = Vec::new();
    while let Some(e) = on(it) {
        out.push(e);
        if back { it.prev() } else { it.next() }.unwrap();
    }
    out
}

/// All of `it`, both ways, is `want`.
#[track_caller]
fn check_all(it: &mut DbIter<'_>, want: &Model, ctx: &str) {
    let mut want: Vec<_> = want.clone().into_iter().collect();
    it.seek_to_first().unwrap();
    assert_eq!(rest(it, false), want, "{ctx}: forward");
    want.reverse();
    it.seek_to_last().unwrap();
    assert_eq!(rest(it, true), want, "{ctx}: in reverse");
}

fn eventually(what: &str, f: impl Fn() -> bool) {
    let start = Instant::now();
    while !f() {
        assert!(start.elapsed() < Duration::from_secs(10), "{what}");
        std::thread::yield_now();
    }
}

/// Runs `step` at `point`, once, during `op`.
fn with_step<T>(point: Point, step: impl FnOnce() + 'static, op: impl FnOnce() -> T) -> T {
    let ran = Rc::new(Cell::new(false));
    let set = Rc::clone(&ran);
    at_seam(point, move || {
        set.set(true);
        step();
    });
    let r = op();
    assert!(ran.get(), "{point:?} was never reached");
    r
}

/// Writes other keys until the memtable is sealed, not flushed (`Manual`).
fn seal(db: &Db) {
    while db.shape().imms == 0 {
        db.put(b"~filler", &[0; 60_000]).unwrap();
    }
}

/// Iterators and a snapshot model, at random.
struct Walker<'a> {
    it: DbIter<'a>,
    model: Model,
    at: Option<Vec<u8>>,
}

impl Walker<'_> {
    fn step(&mut self, r: &mut SimRng, key: &[u8], ctx: &str) {
        let m = &self.model;
        let first = |mut i: std::collections::btree_map::Range<'_, Vec<u8>, Vec<u8>>| {
            i.next().map(|e| e.0.clone())
        };
        // Mostly steps, both ways.
        self.at = match r.below(20) {
            0 => {
                self.it.seek_to_first().unwrap();
                first(m.range::<Vec<u8>, _>(..))
            }
            1 => {
                self.it.seek_to_last().unwrap();
                m.keys().next_back().cloned()
            }
            2 => {
                self.it.seek(key).unwrap();
                first(m.range(key.to_vec()..))
            }
            3 => {
                self.it.seek_for_prev(key).unwrap();
                m.range(..=key.to_vec()).next_back().map(|e| e.0.clone())
            }
            n => {
                let back = n >= 13;
                if back { self.it.prev() } else { self.it.next() }.unwrap();
                self.at.take().and_then(|k| {
                    if back {
                        m.range(..k).next_back().map(|e| e.0.clone())
                    } else {
                        first(m.range((Excluded(k), Unbounded)))
                    }
                })
            }
        };
        let want = self.at.as_ref().map(|k| (k.clone(), self.model[k].clone()));
        assert_eq!(on(&self.it), want, "{ctx}");
    }
}

fn random_run(mode: Background, seed: u64) {
    let db = open(opts(mode));
    let mut r = SimRng::new(seed);
    let mut m = Model::new();
    let mut walkers: Vec<Walker<'_>> = Vec::new();
    let key = |r: &mut SimRng| format!("k{:03}", r.below(150)).into_bytes();
    for op in 0..1500 {
        let ctx = format!("{mode:?}, seed {seed}, op {op}");
        let k = key(&mut r);
        match r.below(40) {
            0..=15 => {
                let len = if r.chance(1, 100) {
                    70_000
                } else {
                    r.below(300)
                };
                let mut v = format!("{op}-").into_bytes();
                v.resize(v.len() + len as usize, b'.');
                db.put(&k, &v).unwrap();
                m.insert(k, v);
            }
            16..=19 => {
                db.delete(&k).unwrap();
                m.remove(&k);
            }
            20 => {
                let mut end = k.clone();
                end.push(b'0' + r.below(10) as u8);
                end.truncate(3 + r.below(2) as usize);
                if k < end {
                    db.delete_range(&k, Some(&end)).unwrap();
                    m.retain(|x, _| *x < k || *x >= end);
                }
            }
            21 => db.flush().unwrap(),
            22 if r.chance(1, 4) => db.compact_all().unwrap(),
            23 | 24 if walkers.len() < 12 => {
                // At a snapshot, dropped at once, or at the latest seq.
                let model = m.clone();
                let snap = r.chance(1, 2).then(|| db.snapshot());
                if snap.is_some() {
                    db.delete(&k).unwrap();
                    m.remove(&k);
                    if r.chance(1, 3) {
                        db.flush().unwrap();
                    }
                }
                let mut o = IterOptions::default();
                if let Some(s) = &snap {
                    o = o.snapshot(s);
                }
                let it = db.iter(o).unwrap();
                walkers.push(Walker {
                    it,
                    model,
                    at: None,
                });
            }
            25 if !walkers.is_empty() => {
                let i = r.below(walkers.len() as u64) as usize;
                let mut w = walkers.swap_remove(i);
                check_all(&mut w.it, &w.model, &ctx);
            }
            _ => {}
        }
        for w in &mut walkers {
            if r.chance(1, 3) {
                w.step(&mut r, &key(&mut SimRng::new(op)), &ctx);
            }
        }
    }
    for w in &mut walkers {
        check_all(&mut w.it, &w.model, &format!("{mode:?}, seed {seed}, end"));
    }
    assert_eq!(
        db.core.ledger.reader_memtables(),
        0,
        "nothing pins a memtable"
    );
}

#[test]
fn iterators_equal_a_model_across_flushes() {
    for mode in MODES {
        for seed in 0..6 {
            random_run(mode, seed);
        }
    }
}

/// An iterator stopped at each side of each edge of a refill (the first four
/// end after 8, 24, 56 and 120 entries), while every key is overwritten,
/// deleted or range-deleted, then flushed and compacted; then it goes on, or
/// turns.
#[test]
fn turns_around_the_refill_edges() {
    const STOPS: [usize; 14] = [0, 1, 7, 8, 9, 23, 24, 25, 55, 56, 57, 119, 120, 121];
    let key = |i: u32| format!("k{i:04}").into_bytes();
    for mode in MODES {
        let db = open(opts(mode));
        let mut m = Model::new();
        for i in 0..200 {
            db.put(&key(i), format!("old{i}").as_bytes()).unwrap();
            m.insert(key(i), format!("old{i}").into_bytes());
        }
        let all: Vec<_> = m.into_iter().collect();
        let mut its = Vec::new();
        for n in STOPS {
            for back in [false, true] {
                for turn in [false, true] {
                    let mut it = latest(&db);
                    if back {
                        it.seek_to_last()
                    } else {
                        it.seek_to_first()
                    }
                    .unwrap();
                    for _ in 0..n {
                        if back { it.prev() } else { it.next() }.unwrap();
                    }
                    its.push((it, n, back, turn));
                }
            }
        }
        for i in 0..200 {
            match i % 3 {
                0 => db.put(&key(i), b"new").unwrap(),
                1 => db.delete(&key(i)).unwrap(),
                _ => db.delete_range(&key(i), Some(&key(i + 1))).unwrap(),
            };
        }
        db.delete_range(&key(50), Some(&key(90))).unwrap();
        db.flush().unwrap();
        db.compact_all().unwrap();
        assert_eq!(db.core.ledger.reader_memtables(), 0);
        for (mut it, n, back, turn) in its {
            let at = if back { 199 - n } else { n };
            let mut want = if back != turn {
                all[..=at].iter().rev().cloned().collect::<Vec<_>>()
            } else {
                all[at..].to_vec()
            };
            let ctx = format!("{mode:?}, {n} steps, back {back}, turn {turn}");
            assert_eq!(on(&it).as_ref(), want.first(), "{ctx}: where it was");
            want.remove(0);
            if back != turn { it.prev() } else { it.next() }.unwrap();
            assert_eq!(rest(&mut it, back != turn), want, "{ctx}");
        }
    }
}

/// Runs `f` at the `n`th refill of an iterator's memtable cursor on this
/// thread from now.
fn at_refill(n: u32, f: impl FnOnce() + 'static) {
    at_seam(Point::CellRefill, move || {
        if n == 1 { f() } else { at_refill(n - 1, f) }
    });
}

/// The flush runs inside a refill, which has loaded the memtable: it must not
/// wait for the refill, and the walk goes on in the table from the next one.
/// With 150 versions of one key, that is in the middle of the key, above and
/// below the iterator's seq.
fn swap_inside_a_refill() {
    let mut swaps = 0;
    for n in 1..=8 {
        for back in [false, true] {
            let db = open(opts(Background::Manual));
            let mut m = Model::new();
            let put = |k: &[u8], v: u32| db.put(k, v.to_string().as_bytes()).unwrap();
            for v in 0..75 {
                put(b"k", v);
            }
            for k in [&b"a"[..], b"b", b"y", b"z"] {
                put(k, 1);
                m.insert(k.to_vec(), b"1".to_vec());
            }
            m.insert(b"k".to_vec(), b"74".to_vec());
            let mut it = latest(&db);
            for v in 75..150 {
                put(b"k", v);
            }
            put(b"z", 2);
            db.delete(b"a").unwrap();
            let done = Rc::new(Cell::new(false));
            let (d, set) = (Arc::clone(&db), Rc::clone(&done));
            at_refill(n, move || {
                d.flush().unwrap();
                set.set(true);
            });
            if back {
                it.seek_to_last()
            } else {
                it.seek_to_first()
            }
            .unwrap();
            let got = rest(&mut it, back);
            at_seam(Point::PinLoads, || ()); // disarmed
            let mut want: Vec<_> = m.clone().into_iter().collect();
            if back {
                want.reverse();
            }
            assert_eq!(got, want, "refill {n}, back {back}");
            swaps += u32::from(done.get());
            check_all(&mut it, &m, "after it");
        }
    }
    // In each direction at least the refills of 8, 16, 32 and 64 entries.
    assert!(swaps >= 8, "only {swaps} flushes ran inside a refill");
}

#[test]
fn a_flush_inside_a_refill() {
    swap_inside_a_refill();
}

/// Iterators opened between what a flush decides to keep and its install, and
/// between the install and the hand-over, and one opened before with an older
/// seq.
#[test]
fn iterators_opened_during_a_flush() {
    for point in [Point::FlushBuilt, Point::FlushInstalled] {
        let db: &'static Db = Box::leak(Box::new(
            Arc::into_inner(open(opts(Background::Manual))).unwrap(),
        ));
        db.put(b"k", b"1").unwrap();
        db.put(b"gone", b"1").unwrap();
        let mut old = latest(db);
        db.put(b"k", b"2").unwrap();
        db.delete_range(b"g", Some(b"h")).unwrap();
        seal(db);
        let out = Rc::new(Cell::new(None));
        let set = Rc::clone(&out);
        with_step(
            point,
            move || {
                let before = latest(db);
                db.put(b"k", b"3").unwrap();
                set.set(Some((before, latest(db))));
            },
            || assert!(db.run_background_once().unwrap()),
        );
        assert_eq!(db.core.ledger.reader_memtables(), 0);
        db.put(b"k", b"4").unwrap();
        db.compact_all().unwrap();
        let (mut before, mut after) = out.take().unwrap();
        for (it, k, gone) in [
            (&mut old, b"1", Some(&b"1"[..])),
            (&mut before, b"2", None),
            (&mut after, b"3", None),
        ] {
            it.seek(b"k").unwrap();
            assert_eq!(it.value(), Some(&k[..]), "{point:?}");
            it.seek_for_prev(b"gone").unwrap();
            assert_eq!(it.value(), gone, "{point:?}");
        }
    }
}

/// Should a seq the flush did not know of ever turn up, the iterators keep the
/// memtable.
#[test]
fn a_late_registration_keeps_the_memtable() {
    let db = open(opts(Background::Manual));
    let first = db.put(b"k", b"1").unwrap();
    let mut it = latest(&db);
    db.put(b"k", b"2").unwrap();
    seal(&db);
    let d = Arc::clone(&db);
    with_step(
        Point::FlushBuilt,
        move || {
            let s = &d.core.snapshots;
            s.register_iter(Some(first - 1), &d.core.visible);
        },
        || db.run_background_once().unwrap(),
    );
    assert!(db.core.ledger.reader_memtables() > 0);
    it.seek(b"k").unwrap();
    assert_eq!(it.value(), Some(&b"1"[..]));
    drop(it);
    assert_eq!(db.core.ledger.reader_memtables(), 0);
}

/// Another thread's overwrite and flush come before the seq is loaded and
/// registered, or after both.
fn seq_registered_as_loaded() {
    let db = open(opts(Background::Manual));
    db.put(b"k", b"1").unwrap();
    let overwrite = |db: &Db| {
        db.put(b"k", b"2").unwrap();
        db.flush().unwrap();
    };
    let ran = Rc::new(Cell::new(false));
    let (d, set) = (Arc::clone(&db), Rc::clone(&ran));
    let mut it = with_step(
        Point::IterLoaded,
        move || {
            let shards = &d.core.snapshots.iters;
            let free = shards.iter().all(|s| s.0.try_lock().is_ok());
            if free {
                overwrite(&d);
            }
            set.set(free);
        },
        || latest(&db),
    );
    if !ran.get() {
        overwrite(&db);
    }
    it.seek_to_first().unwrap();
    assert_eq!(on(&it), Some((b"k".to_vec(), b"1".to_vec())));
}

#[test]
fn a_flush_never_comes_between_the_load_and_the_registration() {
    seq_registered_as_loaded();
}

/// Point versions, and nothing more: with iterators at 0, 1 and 3 seqs, one of
/// them older than the memtable.
fn points_an_iterator_reads() {
    for (at, kept) in [(&[][..], 1), (&[4][..], 2), (&[0, 2, 4, 5][..], 4)] {
        let db = open(opts(Background::Manual));
        db.put(b"other", b"x").unwrap();
        let mut its = vec![];
        for v in 0..10u8 {
            if at.contains(&v) {
                its.push((latest(&db), v));
            }
            db.put(b"k", &[v]).unwrap();
        }
        db.flush().unwrap();
        let sv = db.core.current();
        let entries = sv.version.levels[0][0].meta.entries;
        for (it, v) in &mut its {
            it.seek(b"k").unwrap();
            let want = v.checked_sub(1).map(|v| [v]);
            let got = it.key().filter(|k| *k == b"k").and(it.value());
            assert_eq!(got, want.as_ref().map(|v| &v[..]), "{at:?}");
        }
        assert_eq!(entries, 1 + kept, "{at:?}");
    }
}

#[test]
fn a_flush_keeps_the_points_iterators_read() {
    points_an_iterator_reads();
}

/// `k` put, then covered twice, with an iterator in between: the newer range
/// delete alone would bring it back.
fn ranges_an_iterator_reads() {
    let db = open(opts(Background::Manual));
    db.put(b"k", b"1").unwrap();
    let mut before = latest(&db);
    db.delete_range(b"a", Some(b"z")).unwrap();
    let mut between = latest(&db);
    db.delete_range(b"a", Some(b"z")).unwrap();
    db.flush().unwrap();
    before.seek_to_first().unwrap();
    assert_eq!(before.value(), Some(&b"1"[..]));
    between.seek_to_first().unwrap();
    assert_eq!(between.key(), None);
    between.seek_to_last().unwrap();
    assert_eq!(between.key(), None);
}

#[test]
fn a_flush_keeps_the_range_deletes_iterators_read() {
    ranges_an_iterator_reads();
}

/// Neither an unpositioned iterator nor an idle positioned one keeps a byte of
/// the memtable, and no table makes room for it.
#[test]
fn an_idle_iterator_frees_the_memtable() {
    for mode in MODES {
        let db = open(opts(mode));
        let mut m = Model::new();
        for i in 0..400u32 {
            let k = format!("k{i:04}").into_bytes();
            db.put(&k, &[7; 1_000]).unwrap();
            m.insert(k, vec![7; 1_000]);
        }
        let mut idle = latest(&db);
        let mut at = latest(&db);
        at.seek(b"k0200").unwrap();
        for k in m.keys() {
            db.put(k, b"new").unwrap();
        }
        let mem = Arc::downgrade(&db.core.current().mem);
        let before = db.table_cache_stats();
        db.flush().unwrap();
        assert_eq!(db.core.ledger.reader_memtables(), 0, "{mode:?}");
        eventually("the memtable is still held", || mem.strong_count() == 0);
        let after = db.table_cache_stats();
        assert_eq!((after.demotions, after.evicted), (0, 0), "{mode:?}");
        assert_eq!(after.opened, before.opened + 1, "{mode:?}: the new table");
        check_all(&mut idle, &m, &format!("{mode:?}, unpositioned"));
        assert_eq!(rest(&mut at, false).len(), 200);
        check_all(&mut at, &m, &format!("{mode:?}, positioned"));
    }
}

/// Each of 16 iterators would have held a memtable of its own; four fill the
/// memtables share.
#[test]
fn staggered_iterators_stay_within_the_budget() {
    for mode in MODES {
        let db = open(opts(mode));
        let mut its = Vec::new();
        for round in 0..16u8 {
            for i in 0..200u8 {
                db.put(&[b'k', i], &[round; 4096]).unwrap();
            }
            its.push(latest(&db));
            if round % 2 == 0 {
                its[usize::from(round)].seek_to_first().unwrap();
            }
            db.flush().unwrap();
            let u = db.memory_usage();
            assert!(u.metadata.live <= u.metadata.limit, "{mode:?}: {u:?}");
            assert_eq!(db.core.ledger.reader_memtables(), 0, "{mode:?}");
        }
        assert_eq!(db.table_cache_stats().demotions, 0, "{mode:?}");
        for (it, round) in its.iter_mut().zip(0..) {
            let want = (0..200u8).map(|i| (vec![b'k', i], vec![round; 4096]));
            check_all(it, &want.collect(), &format!("{mode:?}, round {round}"));
        }
    }
}

/// The tables a compaction replaced and an iterator still holds do not count in
/// the cap of `Db::iter`, though their metadata is more than the memtables
/// share: with small memtables a few tables are enough.
#[test]
fn replaced_tables_do_not_count_in_the_cap() {
    let db = open(Options {
        memtable_bytes: 64 << 10,
        max_imms: 1,
        l0_compaction_trigger: 1000,
        l0_stop_trigger: 1000,
        // A merge of that many tables has a large reserve.
        memory_budget: 512 << 20,
        ..opts(Background::Manual)
    });
    let limit = db.memory_usage().memtables.limit;
    let metadata = || db.table_charges().iter().map(|c| c.charge).sum::<u64>();
    let mut old = Model::new();
    while metadata() <= limit {
        let i = old.len();
        assert!(i < 500, "fixture: {} B of {limit} B", metadata());
        let k = format!("k{i:03}").into_bytes();
        db.put(&k, b"old").unwrap();
        db.flush().unwrap();
        old.insert(k, b"old".to_vec());
    }
    let mut held = latest(&db);
    held.seek_to_first().unwrap();
    let mut new = old.clone();
    for (k, v) in &mut new {
        *v = b"new".to_vec();
        db.put(k, v).unwrap();
    }
    db.compact_all().unwrap();
    let replaced = db.core.deferred.handles();
    let replaced = replaced.iter().filter(|w| w.strong_count() > 0).count();
    assert!(replaced >= old.len(), "fixture: {replaced} tables held");
    assert_eq!(db.core.ledger.reader_memtables(), 0);

    let it = db.iter(IterOptions::default());
    check_all(&mut it.expect("an iterator"), &new, "a new iterator");
    check_all(&mut held, &old, "the held iterator");
}

/// A compaction writes the same bytes whether iterators live or not.
#[test]
fn compactions_ignore_iterators() {
    let run = |iters: bool| {
        let fs = SimFs::new();
        let db = open_on(&fs, opts(Background::Manual));
        let mut its = Vec::new();
        for round in 0..6u32 {
            for i in 0..100u32 {
                let k = format!("k{:03}", i * 7 % 101).into_bytes();
                match (i + round) % 5 {
                    0 => db.delete(&k).unwrap(),
                    1 => db.delete_range(&k, Some(&[&k[..], b"~"].concat())).unwrap(),
                    _ => db.put(&k, &round.to_le_bytes()).unwrap(),
                };
                if iters && i % 9 == 0 {
                    its.push(latest(&db));
                }
            }
            db.flush().unwrap();
        }
        db.compact_all().unwrap();
        let v = db.core.current();
        let tables = v.version.levels.iter().flatten();
        tables
            .map(|t| {
                let path = table_path(Path::new("/db"), t.meta.number);
                (t.meta.number, fs.read_all(&path).unwrap())
            })
            .collect::<Vec<_>>()
    };
    let without = run(false);
    assert!(!without.is_empty());
    assert!(run(true) == without, "a compaction output differs");
}

/// A write whose range deletes fill the list flushes and compacts under the
/// writer (`Inline`), which holds the memtable meanwhile. If that led to the
/// new table, the compaction would wait for itself.
#[test]
fn an_inline_range_batch_does_not_wait_for_itself() {
    let (tx, rx) = std::sync::mpsc::channel();
    let t = std::thread::spawn(move || {
        let db = open(Options {
            l0_compaction_trigger: 1,
            memtable_range_del_bytes: 4 << 10,
            ..opts(Background::Inline)
        });
        for iter in [false, true] {
            let _it = iter.then(|| latest(&db));
            for i in 0..200u32 {
                db.put(&[0xff, i as u8], b"").unwrap();
                db.delete_range(
                    &[&i.to_be_bytes()[..], &[1; 200]].concat(),
                    Some(&(i + 1).to_be_bytes()),
                )
                .unwrap();
            }
        }
        assert!(db.shape().tables.len() > 1, "no compaction ran");
        tx.send(()).unwrap();
    });
    let r = rx.recv_timeout(Duration::from_secs(10));
    assert!(r.is_ok() || t.is_finished(), "the writer hangs");
    t.join().unwrap();
}

/// The table cannot be read when the iterator goes on in it: the call returns
/// the error, and a later seek reads on.
#[test]
fn an_unreadable_table_at_the_switch() {
    for back in [false, true] {
        let fs = SimFs::new();
        let db = open_on(&fs, opts(Background::Manual));
        let mut m = Model::new();
        for i in 0..100u32 {
            let k = format!("k{i:03}").into_bytes();
            db.put(&k, b"v").unwrap();
            m.insert(k, b"v".to_vec());
        }
        let mut it = latest(&db);
        if back {
            it.seek_to_last()
        } else {
            it.seek_to_first()
        }
        .unwrap();
        db.put(b"k050", b"v").unwrap();
        db.flush().unwrap();
        let table = |p: &Path| p.extension().is_some_and(|e| e == "gtb");
        fs.fail_next(SimOp::Read, table, std::io::ErrorKind::Other, u64::MAX);
        let failed = (0..100).find_map(|_| if back { it.prev() } else { it.next() }.err());
        assert!(matches!(failed, Some(Error::Io(_))), "{failed:?}");
        assert_eq!(it.key(), None);
        fs.clear_faults();
        check_all(&mut it, &m, "after the error");
    }
}

/// Each planted bug fails the scenario named.
#[cfg(gluon_canary)]
#[test]
fn planted_bugs_are_caught() {
    use crate::planted::canary::plant;
    use std::panic::catch_unwind;
    let cases: [(Canary, fn()); 4] = [
        (Canary::IterSeqOutsideLock, seq_registered_as_loaded),
        (Canary::FlushPointsIgnoreIters, points_an_iterator_reads),
        (Canary::FlushRangesIgnoreIters, ranges_an_iterator_reads),
        (Canary::IterResumeSkipsKey, swap_inside_a_refill),
    ];
    for (bug, scenario) in cases {
        plant(Some(bug));
        let r = catch_unwind(scenario);
        plant(None);
        assert!(r.is_err(), "{bug:?} was not caught");
        scenario();
    }
}
