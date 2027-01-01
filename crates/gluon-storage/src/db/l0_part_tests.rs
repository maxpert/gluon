//! `Db::compact` and `Db::compact_all` where the range deletes of all of L0 do
//! not fit one compaction: the oldest tables are merged first
//! (`Core::l0_part`).

use std::cell::Cell;
use std::collections::BTreeMap;
use std::rc::Rc;

use super::seam::{Point, at_seam};
use super::*;
use crate::fs::{CrashKind, SimFs, SimRng};

/// The tables of L0. A compaction holds the range deletes of some of them.
const TABLES: u64 = 12;
/// The disjoint range deletes of each.
const DELETES: u64 = 150;
/// The point keys that every table writes, deletes or range deletes.
const POINTS: u64 = 24;

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

fn opts(background: Background) -> Options {
    Options {
        memtable_bytes: 32 << 20,
        // One memtable holds what `one_table_too_large_is_refused` writes.
        memtable_range_del_bytes: 4 << 20,
        table_range_del_bytes: 192 << 10,
        wal_segment_bytes: 32 << 20,
        l0_compaction_trigger: 1_000,
        l0_stop_trigger: 1_000,
        // A merge of that many tables has a large reserve.
        memory_budget: 512 << 20,
        level_base_bytes: 1 << 40,
        metadata_limit: Some(1),
        reserve_bytes: Some(0),
        background,
        ..Options::plain()
    }
}

fn open(fs: &SimFs, o: Options) -> Arc<Db> {
    Arc::new(Db::open(Arc::new(fs.clone()), Path::new("/db"), o).unwrap())
}

/// Long bounds, so that a compaction holds some hundred.
fn long_key(i: u64, c: u8) -> Vec<u8> {
    let mut k = format!("{i:08}").into_bytes();
    k.resize(1_000, c);
    k
}

fn point(i: u64) -> Vec<u8> {
    format!("p{i:04}").into_bytes()
}

fn put(db: &Db, m: &mut Model, k: Vec<u8>, v: Vec<u8>) {
    db.put(&k, &v).unwrap();
    m.insert(k, v);
}

fn delete_range(db: &Db, m: &mut Model, a: &[u8], b: &[u8]) {
    db.delete_range(a, Some(b)).unwrap();
    m.retain(|k, _| k.as_slice() < a || k.as_slice() >= b);
}

/// A key under one long range delete in five, in L1.
fn base(db: &Db) -> Model {
    let mut m = Model::new();
    for i in (0..TABLES * DELETES).step_by(5) {
        put(db, &mut m, long_key(i, b'a'), b"under".to_vec());
    }
    for i in 0..POINTS {
        put(db, &mut m, point(i), b"base".to_vec());
    }
    db.compact_all().unwrap();
    m
}

/// L0's table `t`: its long deletes lie among those of the others, and it
/// changes what older tables wrote.
fn table(db: &Db, m: &mut Model, t: u64) {
    for j in 0..DELETES {
        let i = j * TABLES + t;
        delete_range(db, m, &long_key(i, b'a'), &long_key(i, b'b'));
        // A key that comes back above its delete.
        if j == t {
            put(db, m, long_key(i, b'a'), format!("back {t}").into_bytes());
        }
    }
    let from = t % POINTS;
    delete_range(db, m, &point(from), &point(from + 3));
    for i in 0..POINTS {
        match (i + t) % 5 {
            0 | 1 => put(db, m, point(i), format!("table {t}").into_bytes()),
            2 => {
                db.delete(&point(i)).unwrap();
                m.remove(&point(i));
            }
            _ => {}
        }
    }
    db.flush().unwrap();
}

fn pairs(m: &Model) -> Vec<(Vec<u8>, Vec<u8>)> {
    m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

fn check(db: &Db, m: &Model, old: &[(Snapshot, Model)], ctx: &str) {
    let all = usize::MAX;
    assert!(
        db.scan(b"", None, all).unwrap() == pairs(m),
        "{ctx}: a scan"
    );
    for i in 0..POINTS {
        assert_eq!(
            db.get(&point(i)).unwrap(),
            m.get(&point(i)).cloned(),
            "{ctx}: point {i}"
        );
    }
    for (n, (s, m)) in old.iter().enumerate() {
        let got = db.scan_at(s, b"", None, all).unwrap();
        assert!(got == pairs(m), "{ctx}: a scan at snapshot {n}");
    }
}

fn l0(db: &Db) -> u64 {
    db.core.l0_tables() as u64
}

/// Holds the worker of a `Threads` store off L0, or lets it go. (The other
/// modes have none, and their `flush` would wait for the gate.)
fn gate(db: &Db, closed: bool) {
    if db.core.opts.background == Background::Threads {
        db.core.state().manual_floor = closed.then_some(0);
    }
}

type Call = fn(&Db) -> Result<()>;

const CALLS: [(&str, Call); 2] = [
    ("compact", |db| db.compact()),
    ("compact_all", |db| db.compact_all()),
];

#[test]
fn l0_is_merged_in_parts_where_all_of_it_does_not_fit() {
    for background in [Background::Threads, Background::Manual, Background::Inline] {
        for held in [false, true] {
            for (name, call) in CALLS {
                let ctx = format!("{background:?}, snapshots {held}, {name}");
                let mut o = opts(background);
                if background == Background::Threads {
                    // The worker wants L0 too, once the gate opens.
                    o.l0_compaction_trigger = 2;
                }
                let db = open(&SimFs::new(), o);
                let mut m = base(&db);
                let mut old = Vec::new();
                gate(&db, true);
                for t in 0..TABLES {
                    if held && t % 3 == 0 {
                        old.push((db.snapshot(), m.clone()));
                    }
                    table(&db, &mut m, t);
                }
                assert_eq!(l0(&db), TABLES, "{ctx}: fixture");
                gate(&db, false);
                call(&db).unwrap_or_else(|e| panic!("{ctx}: {e}"));
                assert_eq!(l0(&db), 0, "{ctx}");
                assert!(
                    db.memory_usage().carry_refusals > 0,
                    "{ctx}: fixture: all of L0 fits"
                );
                check(&db, &m, &old, &ctx);
                drop(old);
                put(&db, &mut m, b"z".to_vec(), b"after".to_vec());
                db.compact_all().unwrap();
                check(&db, &m, &[], &ctx);
                assert!(db.verify().unwrap().is_clean(), "{ctx}");
            }
        }
    }
}

/// Runs `f` each time this thread reaches `point`.
fn at_each(point: Point, mut f: impl FnMut() + 'static) {
    at_seam(point, move || {
        f();
        at_each(point, f);
    });
}

/// Reads are right between the parts, at every snapshot, and the parts are as
/// large as fit.
#[test]
fn reads_between_the_parts_are_right() {
    let db = open(&SimFs::new(), opts(Background::Threads));
    let mut m = base(&db);
    let mut old = Vec::new();
    for t in 0..TABLES {
        old.push((db.snapshot(), m.clone()));
        table(&db, &mut m, t);
    }
    let seen = Rc::new(Cell::new((0, 0)));
    let (d, set) = (Arc::downgrade(&db), Rc::clone(&seen));
    let model = m.clone();
    at_each(Point::CompactAllStep, move || {
        let db = d.upgrade().unwrap();
        let left = l0(&db);
        check(&db, &model, &old, &format!("{left} tables left"));
        let (parts, last) = set.get();
        if left != last && left != TABLES {
            set.set((parts + 1, left));
        }
    });
    db.compact_all().unwrap();
    let (parts, _) = seen.get();
    assert!((2..=4).contains(&parts), "{parts} parts");
    check(&db, &m, &[], "after");
}

/// A table that does not fit alone: the older ones are merged, the call ends
/// with an error that says so, and the next call changes nothing.
#[test]
fn one_table_too_large_is_refused() {
    const LARGE: u64 = 1_000;
    for (name, call) in CALLS {
        for older in [0, TABLES] {
            let ctx = format!("{name}, {older} older tables");
            let db = open(&SimFs::new(), opts(Background::Manual));
            let mut m = base(&db);
            for t in 0..older {
                table(&db, &mut m, t);
            }
            for i in 0..LARGE {
                let i = 10_000 + i;
                delete_range(&db, &mut m, &long_key(i, b'a'), &long_key(i, b'b'));
            }
            db.flush().unwrap();
            table(&db, &mut m, 0);
            assert_eq!(l0(&db), older + 2, "{ctx}: fixture");
            for again in [false, true] {
                let Err(Error::OverBudget(why)) = call(&db) else {
                    panic!("{ctx}, again {again}: not refused")
                };
                assert!(
                    why.contains("not even the oldest one alone"),
                    "{ctx}: {why}"
                );
                assert!(why.contains("carry needs "), "{ctx}: {why}");
                assert_eq!(l0(&db), 2, "{ctx}, again {again}");
                check(&db, &m, &[], &ctx);
            }
            put(&db, &mut m, b"z".to_vec(), b"after".to_vec());
            check(&db, &m, &[], &ctx);
        }
    }
}

/// L0's only table fits with the tables of L1 that it overlaps, but not with
/// all of L1, which cannot make room: a table of L1 and one of L2 do not fit
/// together. `compact_all` merges the L0 table, and its error is about those
/// two.
#[test]
fn the_last_table_does_not_wait_for_l1_tables_it_does_not_overlap() {
    // Any two of the tables do not fit one compaction.
    const MANY: u64 = 330;
    let o = Options {
        // A table each.
        table_range_del_bytes: 4 << 20,
        ..opts(Background::Manual)
    };
    let db = open(&SimFs::new(), o);
    let mut m = Model::new();
    for i in 0..POINTS {
        put(&db, &mut m, point(i), b"base".to_vec());
    }
    let old = [(db.snapshot(), m.clone())];
    let deletes = |m: &mut Model, from: u64, step: u64| {
        for i in (from..).step_by(step as usize).take(MANY as usize) {
            delete_range(&db, m, &long_key(i, b'a'), &long_key(i, b'b'));
        }
        db.flush().unwrap();
    };
    let levels = || -> Vec<usize> {
        let v = Arc::clone(&db.core.current().version);
        v.levels.iter().map(Vec::len).collect()
    };
    // The second one moves the first out of its way, to L2, and stays in L1.
    deletes(&mut m, 10_000, 2);
    db.compact().unwrap();
    deletes(&mut m, 10_001, 2);
    db.compact().unwrap();
    assert_eq!(levels()[..3], [0, 1, 1], "fixture");
    deletes(&mut m, 20_000, 1);
    assert_eq!(levels()[..3], [1, 1, 1], "fixture");
    for again in [false, true] {
        let Err(Error::OverBudget(why)) = db.compact_all() else {
            panic!("again {again}: fixture: L1 and L2 fit")
        };
        assert_eq!(l0(&db), 0, "again {again}: {why}");
        assert!(!why.contains("oldest one alone"), "again {again}: {why}");
        check(&db, &m, &old, &format!("again {again}"));
    }
    drop(old);
    put(&db, &mut m, b"z".to_vec(), b"after".to_vec());
    check(&db, &m, &[], "after");
    assert!(db.verify().unwrap().is_clean());
}

/// A writer that flushes more between two steps than a part takes does not
/// keep the call from ending. (Its tables come so fast that L0 changes before
/// every step: each part must be taken without trying all of L0 again.)
#[test]
fn a_writer_does_not_keep_the_parts_going() {
    const MOST: u64 = 80;
    let points = [Point::CompactStep, Point::CompactAllStep];
    for ((name, call), point) in CALLS.into_iter().zip(points) {
        let db = open(&SimFs::new(), opts(Background::Threads));
        let mut m = base(&db);
        let snap = db.snapshot();
        let at = m.clone();
        for t in 0..TABLES {
            table(&db, &mut m, t);
        }
        let rounds = Rc::new(Cell::new(0));
        let (d, set) = (Arc::downgrade(&db), Rc::clone(&rounds));
        let mut next = 10_000;
        at_each(point, move || {
            let db = d.upgrade().unwrap();
            let l1 = |st: &BgState| {
                st.manual_floor.is_some_and(|f| f > 0) || st.refused.iter().any(|r| r.same(1, None))
            };
            if l1(&db.core.state()) || set.get() == MOST {
                return;
            }
            set.set(set.get() + 1);
            for _ in 0..10 {
                for _ in 0..DELETES {
                    db.delete_range(&long_key(next, b'a'), Some(&long_key(next, b'b')))
                        .unwrap();
                    next += 1;
                }
                db.flush().unwrap();
            }
        });
        call(&db).unwrap();
        assert!(rounds.get() < MOST, "{name}: L0's step went on");
        assert!(
            l0(&db) > 0,
            "{name}: fixture: the writer was slower than the parts"
        );
        check(&db, &m, &[(snap, at)], name);
    }
}

/// Power is lost during `compact` in parts, before each operation in turn (some
/// in debug builds). The store opens with every key, and the call then runs to
/// its end.
#[test]
fn power_loss_between_and_in_the_parts() {
    let step = if cfg!(debug_assertions) { 3 } else { 1 };
    let start = SimFs::new();
    let db = open(&start, opts(Background::Manual));
    let mut m = base(&db);
    for t in 0..TABLES {
        table(&db, &mut m, t);
    }
    db.sync_wal().unwrap();
    drop(db);
    let mut left = std::collections::BTreeSet::new();
    let mut cuts = 0;
    for n in (0..).step_by(step) {
        let ctx = format!("cut {n}");
        let fs = start.fork();
        let db = open(&fs, opts(Background::Manual));
        assert_eq!(l0(&db), TABLES, "{ctx}: fixture");
        fs.cut_power_after(n);
        let r = db.compact();
        let cut = fs.is_powered_off();
        assert_eq!(r.is_err(), cut, "{ctx}: {r:?}");
        drop(db);
        if !cut {
            break;
        }
        cuts += 1;
        let fs = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(n));
        let db = open(&fs, opts(Background::Manual));
        left.insert(l0(&db));
        check(&db, &m, &[], &ctx);
        db.compact().unwrap();
        assert_eq!(l0(&db), 0, "{ctx}");
        check(&db, &m, &[], &ctx);
        assert!(db.verify().unwrap().is_clean(), "{ctx}");
    }
    assert!(cuts > 10, "fixture: {cuts} cuts");
    assert!(
        left.iter().any(|n| (1..TABLES).contains(n)),
        "no cut between two parts: L0 held {left:?}"
    );
}
