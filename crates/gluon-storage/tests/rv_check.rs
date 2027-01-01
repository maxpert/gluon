//! Every way to read a range of tables, on small stores of many shapes,
//! against a sorted map with versions: the rows, and what the lent ones hold. Table
//! driven: the cases are listed, nothing is random.

mod frame_store_util;

use std::ops::{Bound, Range};

use frame_store_util::*;
use gluon_storage::db::{DbIter, RangeBuf, Snapshot};
use gluon_storage::{Db, IterOptions, PinnedRows};

/// Key numbers of the first table.
const N: u64 = 420;

#[derive(Debug, Clone, Copy)]
struct Case {
    name: &'static str,
    cache: u64,
    /// `entry_cache_share`.
    entries: u8,
    len: fn(u64) -> usize,
    long_keys: bool,
    /// `table_bytes`: a small one makes several tables in a level.
    table: u64,
    /// No table keeps its index in memory: each is read through its index pages.
    shell: bool,
}

fn small(i: u64) -> usize {
    60 + (i % 90) as usize
}

/// On both sides of a page, of 16 KiB and of 64 KiB, and without bytes.
fn edges(i: u64) -> usize {
    const L: [usize; 16] = [
        0, 1, 300, 4_095, 4_096, 4_097, 300, 16_383, 16_384, 16_385, 300, 65_535, 65_536, 65_537,
        20, 300,
    ];
    L[(mix(i) % 16) as usize]
}

const CASES: [Case; 18] = [
    Case {
        name: "small, no cache",
        cache: 0,
        entries: 0,
        len: small,
        long_keys: false,
        table: 64 << 20,
        shell: false,
    },
    Case {
        name: "small, large cache",
        cache: 8 << 20,
        entries: 0,
        len: small,
        long_keys: false,
        table: 64 << 20,
        shell: false,
    },
    Case {
        name: "small, large cache, entry cache",
        cache: 8 << 20,
        entries: 50,
        len: small,
        long_keys: false,
        table: 64 << 20,
        shell: false,
    },
    Case {
        name: "small, tiny cache",
        cache: 256 << 10,
        entries: 0,
        len: small,
        long_keys: false,
        table: 64 << 20,
        shell: false,
    },
    Case {
        name: "edges, no cache, small tables",
        cache: 0,
        entries: 0,
        len: edges,
        long_keys: false,
        table: 1 << 20,
        shell: false,
    },
    Case {
        name: "edges, small cache, small tables",
        cache: 1 << 20,
        entries: 0,
        len: edges,
        long_keys: false,
        table: 1 << 20,
        shell: false,
    },
    Case {
        name: "edges, large cache, entry cache",
        cache: 16 << 20,
        entries: 50,
        len: edges,
        long_keys: false,
        table: 64 << 20,
        shell: false,
    },
    Case {
        name: "mixed, large cache",
        cache: 16 << 20,
        entries: 0,
        len: mixed_len,
        long_keys: false,
        table: 64 << 20,
        shell: false,
    },
    Case {
        name: "mixed, no cache, small tables",
        cache: 0,
        entries: 0,
        len: mixed_len,
        long_keys: false,
        table: 1 << 20,
        shell: false,
    },
    Case {
        name: "long keys, large cache",
        cache: 8 << 20,
        entries: 0,
        len: small,
        long_keys: true,
        table: 64 << 20,
        shell: false,
    },
    Case {
        name: "long keys, no cache",
        cache: 0,
        entries: 0,
        len: small,
        long_keys: true,
        table: 64 << 20,
        shell: false,
    },
    Case {
        name: "long keys, edges, small cache",
        cache: 1 << 20,
        entries: 50,
        len: edges,
        long_keys: true,
        table: 1 << 20,
        shell: false,
    },
    Case {
        name: "shells, small, large cache",
        cache: 8 << 20,
        entries: 0,
        len: small,
        long_keys: false,
        table: 64 << 20,
        shell: true,
    },
    Case {
        name: "shells, edges, small cache, small tables",
        cache: 1 << 20,
        entries: 0,
        len: edges,
        long_keys: false,
        table: 1 << 20,
        shell: true,
    },
    Case {
        name: "shells, long keys, no cache",
        cache: 0,
        entries: 0,
        len: small,
        long_keys: true,
        table: 64 << 20,
        shell: true,
    },
    Case {
        name: "shells, long keys, large cache",
        cache: 8 << 20,
        entries: 50,
        len: small,
        long_keys: true,
        table: 64 << 20,
        shell: true,
    },
    // Such a cache refuses every block: a reader alone holds those that it reads.
    Case {
        name: "small, a cache that keeps nothing",
        cache: 1,
        entries: 0,
        len: small,
        long_keys: false,
        table: 64 << 20,
        shell: false,
    },
    Case {
        name: "edges, a cache that keeps nothing, small tables",
        cache: 1,
        entries: 0,
        len: edges,
        long_keys: false,
        table: 1 << 20,
        shell: false,
    },
];

/// The key of number `i`. Even numbers are rows, odd ones lie between them.
fn k(c: &Case, i: u64) -> Vec<u8> {
    if !c.long_keys {
        return key(i);
    }
    let mut out = vec![b'p'; 150];
    out.extend_from_slice(&key(i));
    out.resize(700, b's');
    out
}

type Rows<'a> = Vec<(&'a [u8], &'a [u8])>;

fn within<'a>(m: &'a Model, lo: &[u8], hi: Option<&[u8]>) -> Rows<'a> {
    if hi.is_some_and(|hi| hi <= lo) {
        return Vec::new();
    }
    let hi = hi.map_or(Bound::Unbounded, Bound::Excluded);
    let rows = m.range::<[u8], _>((Bound::Included(lo), hi));
    rows.map(|(k, v)| (&k[..], &v[..])).collect()
}

fn show(k: &[u8]) -> String {
    let k = k.strip_prefix(&[b'p'; 150][..]).unwrap_or(k);
    String::from_utf8_lossy(&k[..k.len().min(15)]).into_owned()
}

/// Not `assert_eq`: the values are long.
#[track_caller]
fn same(
    what: &dyn Fn() -> String,
    at: usize,
    got: Option<(&[u8], &[u8])>,
    want: Option<&(&[u8], &[u8])>,
) {
    match (got, want) {
        (None, None) => {}
        (Some(g), None) => panic!("{}: row {at} is one too many: {}", what(), show(g.0)),
        (None, Some(w)) => panic!("{}: row {at} is missing: {}", what(), show(w.0)),
        (Some(g), Some(w)) => {
            assert!(
                g.0 == w.0,
                "{}: key of row {at}: {} for {}",
                what(),
                show(g.0),
                show(w.0)
            );
            assert!(
                g.1 == w.1,
                "{}: value of row {at}, key {}: {} for {} bytes",
                what(),
                show(g.0),
                g.1.len(),
                w.1.len()
            );
        }
    }
}

struct World {
    s: Store,
    /// What each reader must see: at a snapshot, or now.
    views: Vec<(Option<Snapshot>, Model)>,
}

fn open(c: &Case) -> Option<Store> {
    let mut o = options(c.cache);
    o.entry_cache_share = c.entries;
    o.table_bytes = c.table;
    o.level_base_bytes = 1 << 30;
    if c.shell {
        o.metadata_limit = Some(1);
    }
    Some(Store::with(o))
}

struct Writer<'a> {
    c: &'a Case,
    db: &'a Db,
    m: Model,
}

impl Writer<'_> {
    fn put(&mut self, i: u64, seed: u64) {
        let (key, v) = (k(self.c, 2 * i), value(seed, (self.c.len)(seed)));
        self.db.put(&key, &v).unwrap();
        self.m.insert(key, v);
    }
    fn del(&mut self, i: u64) {
        let key = k(self.c, 2 * i);
        self.db.delete(&key).unwrap();
        self.m.remove(&key);
    }
    /// Deletes the keys of the numbers `[a, b)`, which need not be even.
    fn del_range(&mut self, a: u64, b: u64) {
        let (a, b) = (k(self.c, a), k(self.c, b));
        self.db.delete_range(&a, Some(&b)).unwrap();
        self.m.retain(|key, _| !(*key >= a && *key < b));
    }
}

/// What [`build`] makes beside the rows of the case.
#[derive(Debug, Clone, Copy)]
struct Shape {
    /// Range deletes in both tables of level 0 and in the memtable. A reader that may meet
    /// one takes its rows one at a time, and none are lent or taken ahead.
    dels: bool,
    /// The tables have the rows of [`MIDDLE`] alone. Those before and behind them are in
    /// the memtable only, where no other source ends a walk.
    thin: bool,
}

const SOLID: Shape = Shape {
    dels: true,
    thin: false,
};
const LOOSE: Shape = Shape {
    dels: false,
    thin: true,
};

/// The rows of the tables of a thin store.
const MIDDLE: Range<u64> = 120..300;

/// A level of one or several tables, two tables of level 0 over it and a memtable; in
/// each of them new versions, deletes and a range delete; a snapshot before each of the
/// two tables of level 0. In a thin store one more, amid the writes of the memtable.
fn build(c: &Case, shape: Shape) -> Option<World> {
    let rows = if shape.thin { MIDDLE } else { 0..N };
    let s = open(c)?;
    let mut views = Vec::new();
    let mut w = Writer {
        c,
        db: &s.db,
        m: Model::new(),
    };
    for i in rows.clone() {
        w.put(i, i);
    }
    s.db.flush().unwrap();
    s.db.compact_all().unwrap();
    views.push((Some(s.db.snapshot()), w.m.clone()));

    for i in rows.clone() {
        if i % 3 == 0 {
            w.put(i, i + 1_000);
        }
        if i % 7 == 3 {
            w.del(i);
        }
    }
    if shape.dels {
        w.del_range(2 * 150, 2 * 171 + 1);
    }
    w.put(160, 5_160);
    w.put(171, 5_171);
    s.db.flush().unwrap();
    views.push((Some(s.db.snapshot()), w.m.clone()));

    for i in rows.clone() {
        if i % 5 == 1 {
            w.put(i, i + 2_000);
        }
        if i % 13 == 5 {
            w.del(i);
        }
    }
    if shape.dels {
        w.del_range(2 * 300 + 1, 2 * 310);
    }
    if !shape.thin {
        for i in N + 3..N + 6 {
            w.put(i, i);
        }
    }
    s.db.flush().unwrap();

    for i in 0..N {
        if i % 11 == 2 || !rows.contains(&i) {
            w.put(i, i + 3_000);
        }
        if i % 17 == 9 {
            w.del(i);
        }
    }
    if shape.dels {
        w.del_range(2 * 40, 2 * 44);
    }
    w.put(41, 9_041);
    w.put(N + 9, 1);
    if shape.thin {
        views.push((Some(s.db.snapshot()), w.m.clone()));
        for i in 0..N {
            if i % 6 == 1 {
                w.put(i, i + 4_000);
            }
            if i % 19 == 4 {
                w.del(i);
            }
        }
    }
    views.push((None, w.m));
    Some(World { s, views })
}

/// The most that lent rows `want` may hold: a value of more than 16 KiB is an entry of its
/// own or a copy, one of them, and nothing beside it. A shorter one may lie in a block
/// with others, of at most 4 KiB if it is not alone there, beside at most 16 KiB of keys,
/// and be copied too.
fn most_held(want: &[(&[u8], &[u8])]) -> usize {
    let of = |(k, v): &(&[u8], &[u8])| {
        let short = v.len() <= 16 << 10;
        let block = if short { v.len() + (24 << 10) } else { 0 };
        k.len() + v.len() + 64 + block
    };
    want.iter().map(of).sum::<usize>() + 64
}

/// Lent rows hold what `want` needs, each value once: not those of rows that were passed
/// or taken back.
#[track_caller]
fn held_once(what: &dyn Fn() -> String, rows: &PinnedRows, want: &[(&[u8], &[u8])]) {
    // The buffers of a copy have no room to spare.
    let (held, most) = (rows.clone().memory_bytes(), most_held(want));
    assert!(
        held <= most,
        "{}: {} rows hold {held} bytes, more than {most}",
        what(),
        want.len()
    );
}

/// The scans of `[lo, hi)` with each of `limits`.
fn scans(
    db: &Db,
    snap: Option<&Snapshot>,
    m: &Model,
    lo: &[u8],
    hi: Option<&[u8]>,
    limits: &[usize],
    ctx: &str,
) {
    let want = within(m, lo, hi);
    let mut buf = RangeBuf::new();
    let mut rows = PinnedRows::new();
    for &limit in limits {
        if limit == 0 {
            continue;
        }
        let n = want.len().min(limit);
        let what = |call: &'static str| {
            move || {
                format!(
                    "{ctx}: {call} {}..{:?} limit {limit}",
                    show(lo),
                    hi.map(show)
                )
            }
        };
        let pairs = match snap {
            Some(s) => db.scan_at(s, lo, hi, limit).unwrap(),
            None => db.scan(lo, hi, limit).unwrap(),
        };
        for i in 0..pairs.len().max(n) {
            same(
                &what("scan"),
                i,
                pairs.get(i).map(|(k, v)| (&k[..], &v[..])),
                want[..n].get(i),
            );
        }
        match snap {
            Some(s) => db.scan_into_at(s, lo, hi, limit, &mut buf).unwrap(),
            None => db.scan_into(lo, hi, limit, &mut buf).unwrap(),
        }
        for i in 0..buf.len().max(n) {
            same(&what("scan_into"), i, buf.get(i), want[..n].get(i));
        }
        // The second time the cache has what it keeps.
        for _ in 0..2 {
            match snap {
                Some(s) => db.scan_pinned_at(s, lo, hi, limit, &mut rows).unwrap(),
                None => db.scan_pinned(lo, hi, limit, &mut rows).unwrap(),
            }
            for i in 0..rows.len().max(n) {
                same(&what("scan_pinned"), i, rows.get(i), want[..n].get(i));
            }
            held_once(&what("scan_pinned"), &rows, &want[..n]);
            match snap {
                Some(s) => db.scan_rev_pinned_at(s, lo, hi, limit, &mut rows).unwrap(),
                None => db.scan_rev_pinned(lo, hi, limit, &mut rows).unwrap(),
            }
            let back: Rows<'_> = want.iter().rev().take(limit).copied().collect();
            for i in 0..rows.len().max(n) {
                same(&what("scan_rev_pinned"), i, rows.get(i), back.get(i));
            }
            held_once(&what("scan_rev_pinned"), &rows, &back);
        }
    }
}

fn here<'a>(it: &'a DbIter<'_>, keys_only: bool) -> Option<(&'a [u8], &'a [u8])> {
    let k = it.key()?;
    let v = it.value().expect("a value");
    Some((k, if keys_only { &[][..] } else { v }))
}

fn options_of<'a>(
    snap: Option<&'a Snapshot>,
    lo: Option<&'a [u8]>,
    hi: Option<&'a [u8]>,
    kind: usize,
) -> IterOptions<'a> {
    let mut o = IterOptions::default();
    if let Some(lo) = lo {
        o = o.lower_bound(lo);
    }
    if let Some(hi) = hi {
        o = o.upper_bound(hi);
    }
    if let Some(s) = snap {
        o = o.snapshot(s);
    }
    o.whole_range = kind == 2;
    if kind == 1 { o.keys_only() } else { o }
}

/// The kinds of iterators: with values, keys only, whole range.
const KINDS: [&str; 3] = ["values", "keys only", "whole range"];

/// A step of a walk. Places are thousandths of the rows of the range.
#[derive(Debug, Clone, Copy)]
enum Op {
    First,
    Last,
    /// To the row at this place.
    Seek(usize),
    /// To a key that is not there, just behind the row at this place.
    SeekGap(usize),
    /// Back to the row at this place.
    Back(usize),
    /// Back from a key that is not there, just behind the row at this place.
    BackGap(usize),
    Next(usize),
    Prev(usize),
}
use Op::*;

/// Forward, a turn back, a seek, a turn again; short and long.
const WALKS: [&[Op]; 4] = [
    &[
        First,
        Next(3),
        Prev(1),
        Next(2),
        Prev(2),
        Next(30),
        Prev(1),
        Next(1),
        Prev(20),
        Seek(500),
        Prev(5),
        Next(9),
        BackGap(250),
        Next(2),
        Prev(40),
        Last,
        Prev(3),
        Next(2),
        Prev(70),
        Next(300),
        Prev(1),
        Next(1),
    ],
    &[
        Last,
        Prev(1),
        Next(1),
        Prev(50),
        Next(49),
        Prev(120),
        SeekGap(700),
        Next(1),
        Prev(2),
        Next(40),
        Back(100),
        Prev(200),
        First,
        Next(1_000),
    ],
    &[
        Seek(330),
        Prev(1),
        Prev(1),
        Next(1),
        Seek(331),
        Next(2),
        Back(332),
        Next(1),
        Prev(3),
        SeekGap(990),
        Next(30),
        Last,
        Prev(1_000),
    ],
    &[
        BackGap(999),
        Prev(13),
        Next(13),
        Next(13),
        Back(0),
        Next(1),
        Prev(1),
        Prev(1),
        Seek(999),
        Next(1),
        Seek(0),
        Prev(1),
        Seek(600),
        Prev(170),
        Next(171),
        Prev(1),
    ],
];

/// A key just behind `key`.
fn behind(key: &[u8]) -> Vec<u8> {
    let mut k = key.to_vec();
    k.push(0);
    k
}

/// Walks `ops` over `[lo, hi)` and compares each row. Of an iterator with values, the
/// value of every third row is not asked for.
fn walk(
    it: &mut DbIter<'_>,
    want: &Rows<'_>,
    keys_only: bool,
    ops: &[Op],
    ctx: &dyn Fn() -> String,
) {
    let mut at: Option<usize> = None;
    let mut count = 0usize;
    let place = |p: usize| (p * want.len() / 1_000).min(want.len().saturating_sub(1));
    for (n, op) in ops.iter().enumerate() {
        let steps = match *op {
            Next(s) | Prev(s) => s,
            _ => 1,
        };
        for step in 0..steps {
            let what = || format!("{}, op {n} {op:?}, step {step}", ctx());
            match *op {
                First => {
                    it.seek_to_first().unwrap();
                    at = (!want.is_empty()).then_some(0);
                }
                Last => {
                    it.seek_to_last().unwrap();
                    at = want.len().checked_sub(1);
                }
                Seek(p) | SeekGap(p) | Back(p) | BackGap(p) if want.is_empty() => {
                    let _ = p;
                    break;
                }
                Seek(p) => {
                    it.seek(want[place(p)].0).unwrap();
                    at = Some(place(p));
                }
                SeekGap(p) => {
                    it.seek(&behind(want[place(p)].0)).unwrap();
                    at = Some(place(p) + 1).filter(|&a| a < want.len());
                }
                Back(p) => {
                    it.seek_for_prev(want[place(p)].0).unwrap();
                    at = Some(place(p));
                }
                BackGap(p) => {
                    let gap = behind(want[place(p)].0);
                    it.seek_for_prev(&gap).unwrap();
                    // That key may be a row itself.
                    let is_row = want.get(place(p) + 1).is_some_and(|r| r.0 == &gap[..]);
                    at = Some(place(p) + usize::from(is_row));
                }
                Next(_) => {
                    let Some(a) = at else { break };
                    it.next().unwrap();
                    at = Some(a + 1).filter(|&a| a < want.len());
                }
                Prev(_) => {
                    let Some(a) = at else { break };
                    it.prev().unwrap();
                    at = a.checked_sub(1);
                }
            }
            count += 1;
            let w = at.map(|a| want[a]);
            let w = w.map(|(k, v)| (k, if keys_only { &[][..] } else { v }));
            if keys_only || count % 3 != 1 {
                same(
                    &what,
                    at.unwrap_or(want.len()),
                    here(it, keys_only),
                    w.as_ref(),
                );
            } else {
                assert!(
                    it.key() == w.map(|w| w.0),
                    "{}: key {:?}",
                    what(),
                    it.key().map(show)
                );
            }
            if at.is_none() {
                assert!(!it.valid(), "{}", what());
            }
        }
    }
}

/// Every iterator over `[lo, hi)`, each walk.
fn iters(
    db: &Db,
    snap: Option<&Snapshot>,
    m: &Model,
    lo: Option<&[u8]>,
    hi: Option<&[u8]>,
    fresh: bool,
    ctx: &str,
) {
    let want = within(m, lo.unwrap_or(b""), hi);
    for (kind, name) in KINDS.iter().enumerate() {
        let mut it = db.iter(options_of(snap, lo, hi, kind)).unwrap();
        for (w, ops) in WALKS.iter().enumerate() {
            let what = || {
                format!(
                    "{ctx}: {name} {:?}..{:?} walk {w}",
                    lo.map(show),
                    hi.map(show)
                )
            };
            walk(&mut it, &want, kind == 1, ops, &what);
        }
        // Seeks to keys outside the bounds.
        if let (Some(lo), Some(hi)) = (lo, hi) {
            let what = |call: &'static str| {
                move || format!("{ctx}: {name} {}..{} {call}", show(lo), show(hi))
            };
            let only = |r: Option<&(&[u8], &[u8])>| r.map(|r| r.0.to_vec());
            it.seek(b"").unwrap();
            assert!(
                it.key().map(<[u8]>::to_vec) == only(want.first()),
                "{}",
                what("seek below")()
            );
            it.prev().unwrap();
            assert!(!it.valid(), "{}", what("prev from the first")());
            it.seek(hi).unwrap();
            assert!(
                !it.valid(),
                "{}: {:?}",
                what("seek to the upper bound")(),
                it.key().map(show)
            );
            it.seek(&behind(hi)).unwrap();
            assert!(!it.valid(), "{}", what("seek above")());
            for key in [hi.to_vec(), behind(hi)] {
                it.seek_for_prev(&key).unwrap();
                assert!(
                    it.key().map(<[u8]>::to_vec) == only(want.last()),
                    "{}",
                    what("seek back from above")()
                );
                if kind != 1 && it.valid() {
                    assert!(
                        it.value() == want.last().map(|r| r.1),
                        "{}",
                        what("value, seek back from above")()
                    );
                }
            }
            it.next().unwrap();
            assert!(!it.valid(), "{}", what("next from the last")());
            if lo > &b""[..] {
                it.seek_for_prev(b"").unwrap();
                assert!(!it.valid(), "{}", what("seek back from below")());
            }
        }
        // A new one for each walk: nothing is left of the one before.
        for (w, ops) in WALKS.iter().enumerate().filter(|_| fresh) {
            let mut it = db.iter(options_of(snap, lo, hi, kind)).unwrap();
            let what = || {
                format!(
                    "{ctx}: new, {name} {:?}..{:?} walk {w}",
                    lo.map(show),
                    hi.map(show)
                )
            };
            walk(&mut it, &want, kind == 1, ops, &what);
        }
    }
}

/// Short reads from every row and from the gap behind it: so every first and last
/// row of a block, a frame and a table is a start, an end and a limit once.
fn from_every_row(db: &Db, snap: Option<&Snapshot>, m: &Model, ctx: &str) {
    let all = within(m, b"", None);
    let mut its: Vec<_> = (0..2)
        .map(|kind| db.iter(options_of(snap, None, None, kind)).unwrap())
        .collect();
    for j in 0..all.len() {
        for gap in [false, true] {
            let lo = if gap {
                behind(all[j].0)
            } else {
                all[j].0.to_vec()
            };
            let first = j + usize::from(gap);
            let hi = all.get(j + 5).map(|r| r.0);
            scans(db, snap, m, &lo, None, &[1, 3], ctx);
            scans(db, snap, m, &lo, hi, &[2, 5 - usize::from(gap), 9], ctx);
            scans(db, snap, m, b"", Some(&lo), &[1, 2], ctx);
            for (kind, it) in its.iter_mut().enumerate() {
                let what = || format!("{ctx}: {} at row {j} gap {gap}", KINDS[kind]);
                // Forward, back over the start, forward again.
                it.seek(&lo).unwrap();
                same(
                    &what,
                    first,
                    here(it, kind == 1),
                    all.get(first)
                        .map(|r| (r.0, if kind == 1 { &[][..] } else { r.1 }))
                        .as_ref(),
                );
                if first < all.len() && first > 0 {
                    it.prev().unwrap();
                    assert!(it.key() == Some(all[first - 1].0), "{}: prev", what());
                    it.next().unwrap();
                    it.next().unwrap();
                    same(
                        &what,
                        first + 1,
                        here(it, kind == 1),
                        all.get(first + 1)
                            .map(|r| (r.0, if kind == 1 { &[][..] } else { r.1 }))
                            .as_ref(),
                    );
                }
                it.seek_for_prev(&lo).unwrap();
                // The key in the gap may be a row itself.
                let j = j + usize::from(gap && all.get(j + 1).is_some_and(|r| r.0 == &lo[..]));
                same(
                    &what,
                    j,
                    here(it, kind == 1),
                    Some(&(all[j].0, if kind == 1 { &[][..] } else { all[j].1 })),
                );
                if j > 0 {
                    it.prev().unwrap();
                    same(
                        &what,
                        j - 1,
                        here(it, kind == 1),
                        Some(&(all[j - 1].0, if kind == 1 { &[][..] } else { all[j - 1].1 })),
                    );
                    it.next().unwrap();
                    assert!(it.key() == Some(all[j].0), "{}: next", what());
                }
            }
        }
        // Both bounds on rows, in the gaps, and one of each.
        if j % 7 == 0 {
            for (a, b) in [(false, false), (true, true), (false, true), (true, false)] {
                let lo = if a {
                    behind(all[j].0)
                } else {
                    all[j].0.to_vec()
                };
                let Some(hi) = all.get(j + 4) else { break };
                let hi = if b { behind(hi.0) } else { hi.0.to_vec() };
                let want = within(m, &lo, Some(&hi));
                for (kind, name) in KINDS.iter().enumerate().take(2) {
                    let mut it = db
                        .iter(options_of(snap, Some(&lo), Some(&hi), kind))
                        .unwrap();
                    let what = || format!("{ctx}: {name} bounds at row {j}, gaps {a} {b}");
                    walk(
                        &mut it,
                        &want,
                        kind == 1,
                        &[
                            Last,
                            Prev(9),
                            First,
                            Next(2),
                            Prev(1),
                            Next(9),
                            Last,
                            Prev(1),
                            Next(1),
                            Next(1),
                        ],
                        &what,
                    );
                }
            }
        }
    }
}

/// All reads of one view; `every`: also those from every row.
fn view(c: &Case, db: &Db, snap: Option<&Snapshot>, m: &Model, every: bool, ctx: &str) {
    let n = 2 * (N + 12);
    scans(
        db,
        snap,
        m,
        b"",
        None,
        &[1, 2, m.len() - 1, m.len(), m.len() + 1],
        ctx,
    );
    iters(db, snap, m, None, None, true, ctx);
    // Bounds on rows and between them, around the range deletes and the ends.
    for (lo, hi) in [
        (0, 1),
        (0, 2),
        (1, 2),
        (7, 87),
        (78, 90),
        (298, 345),
        (301, 343),
        (599, 640),
        (2 * N - 9, n),
        (n, n + 9),
        (200, 771),
        (3, n - 1),
    ] {
        let (lo, hi) = (k(c, lo), k(c, hi));
        let len = within(m, &lo, Some(&hi)).len();
        scans(
            db,
            snap,
            m,
            &lo,
            Some(&hi),
            &[1, 2, len.saturating_sub(1), len, len + 1],
            ctx,
        );
        iters(db, snap, m, Some(&lo), Some(&hi), false, ctx);
    }
    if every {
        from_every_row(db, snap, m, ctx);
    }
    if snap.is_none() {
        for i in 0..n {
            let key = k(c, i);
            assert!(
                db.get(&key).unwrap().as_ref() == m.get(&key),
                "{ctx}: get {}",
                show(&key)
            );
        }
    }
}

fn all_views(c: &Case, w: &World, when: &str) {
    for (i, (snap, m)) in w.views.iter().enumerate() {
        let ctx = format!("{}, {when}, view {i}", c.name);
        view(c, &w.s.db, snap.as_ref(), m, true, &ctx);
    }
}

/// The store as built, then merged with its snapshots, then without them, then opened
/// again: each time every read.
fn case(c: &Case) {
    let Some(mut w) = build(c, SOLID) else {
        return;
    };
    all_views(c, &w, "built");
    w.s.db.compact_all().unwrap();
    all_views(c, &w, "merged under snapshots");
    let (_, now) = w.views.pop().unwrap();
    w.views.clear();
    w.views.push((None, now));
    w.s.db.compact_all().unwrap();
    all_views(c, &w, "merged");
    let World { s, views } = w;
    let w = World {
        s: s.settle(),
        views,
    };
    all_views(c, &w, "opened again");
}

/// A thin store without range deletes, so rows are lent and taken ahead while several
/// sources take turns: as built, with the memtable flushed, and merged with its snapshots.
fn loose_case(c: &Case) {
    let Some(w) = build(c, LOOSE) else { return };
    let look = |when: &str, i: usize, every: bool| {
        let (snap, m) = &w.views[i];
        let ctx = format!("{}, no range deletes, {when}, view {i}", c.name);
        view(c, &w.s.db, snap.as_ref(), m, every, &ctx);
    };
    look("built", 1, false);
    look("built", 2, false);
    look("built", 3, true);
    w.s.db.flush().unwrap();
    look("flushed", 3, true);
    w.s.db.compact_all().unwrap();
    look("merged under snapshots", 2, true);
}

macro_rules! cases {
    ($($name:ident: $i:expr,)*) => {
        $(
            #[test]
            fn $name() {
                case(&CASES[$i]);
            }
        )*
        mod without_range_deletes {
            $(
                #[test]
                fn $name() {
                    super::loose_case(&super::CASES[$i]);
                }
            )*
        }
    };
}

cases! {
    small_no_cache: 0,
    small_large_cache: 1,
    small_entry_cache: 2,
    small_tiny_cache: 3,
    edges_no_cache: 4,
    edges_small_cache: 5,
    edges_entry_cache: 6,
    mixed_large_cache: 7,
    mixed_no_cache: 8,
    long_keys_large_cache: 9,
    long_keys_no_cache: 10,
    long_keys_edges: 11,
    shells_small: 12,
    shells_edges: 13,
    shells_long_keys_no_cache: 14,
    shells_long_keys_cached: 15,
    small_refusing_cache: 16,
    edges_refusing_cache: 17,
}

/// Bounds as key numbers.
type Bounds = [(Option<u64>, Option<u64>); 3];

/// Iterators whose memtable is flushed and whose tables are merged on the way, with turns
/// and seeks after each, or straight on to the end. Each sees the rows of its start, and
/// none past its bounds. The flush comes before the first seek, or some steps after it:
/// what a memtable's reader took ahead ends at each of them in another place.
fn a_flush_and_a_merge_under_walks(cases: &[usize], shape: Shape, bounds: &Bounds) {
    for (ci, c) in cases.iter().map(|&i| &CASES[i]).enumerate() {
        for (bi, (lo, hi)) in bounds.iter().enumerate() {
            for keys_only in [false, true] {
                for back in [1, 2] {
                    for first in 0..4 {
                        let Some(w) = build(c, shape) else { continue };
                        let turn = ci + bi + first;
                        let kind = if keys_only { 1 } else { 2 * (turn % 2) };
                        // Now, and the snapshot before that.
                        let view = w.views.len() - back;
                        let (snap, m) = &w.views[view];
                        let (lo, hi) = (lo.map(|i| k(c, i)), hi.map(|i| k(c, i)));
                        let want = within(m, lo.as_deref().unwrap_or(b""), hi.as_deref());
                        let o = options_of(snap.as_ref(), lo.as_deref(), hi.as_deref(), kind);
                        let mut it = w.s.db.iter(o).unwrap();
                        let steps = [45, 0, 7, 110, 8, 1][turn % 6];
                        let (los, his) = (lo.as_deref().map(show), hi.as_deref().map(show));
                        let (los, his) = (&los, &his);
                        let what = |part: &'static str| {
                            move || {
                                format!(
                                    "{}, {shape:?}: {} {los:?}..{his:?} view {view} first {first}, flush after {steps}, {part}",
                                    c.name, KINDS[kind]
                                )
                            }
                        };
                        let starts: [&[Op]; 4] = [
                            &[First, Next(steps)],
                            &[Last, Prev(steps)],
                            &[Seek(100), Next(steps), Prev(2)],
                            &[],
                        ];
                        walk(&mut it, &want, keys_only, starts[first], &what("before"));
                        w.s.db.flush().unwrap();
                        // Newer than the iterator.
                        for i in 0..N + 20 {
                            if i % 4 == 1 {
                                w.s.db.put(&k(c, 2 * i), b"new").unwrap();
                            }
                            if i % 9 == 1 {
                                w.s.db.put(&k(c, 2 * i + 1), b"new").unwrap();
                            }
                        }
                        let turns: [&[Op]; 4] = [
                            &[
                                Next(40),
                                Prev(60),
                                Next(30),
                                SeekGap(400),
                                Prev(30),
                                Next(35),
                            ],
                            &[
                                Prev(40),
                                Next(60),
                                Prev(30),
                                BackGap(600),
                                Next(30),
                                Prev(35),
                            ],
                            &[Next(5), Prev(5), Prev(5)],
                            &[
                                SeekGap(400),
                                Next(60),
                                Prev(80),
                                BackGap(600),
                                Prev(20),
                                Next(30),
                            ],
                        ];
                        let on: &[Op] = match first {
                            0 if (ci + bi) % 2 == 0 => &[Next(1_000)],
                            1 if (ci + bi) % 2 == 0 => &[Prev(1_000)],
                            _ => turns[first],
                        };
                        let after = what("after the flush");
                        walk_on(&mut it, &want, keys_only, starts[first], on, &after);
                        w.s.db.flush().unwrap();
                        w.s.db.compact_all().unwrap();
                        let all: Vec<Op> = starts[first].iter().chain(on).copied().collect();
                        let on = [Next(7), Prev(9), Next(1_000)];
                        let after = what("after the merge");
                        walk_on(&mut it, &want, keys_only, &all, &on, &after);
                        for (n, ops) in WALKS.iter().enumerate() {
                            walk(&mut it, &want, keys_only, ops, &|| {
                                format!("{} walk {n}", what("after both")())
                            });
                        }
                    }
                }
            }
        }
    }
}

/// The last rows below the upper bounds are in a table.
const IN_TABLES: Bounds = [
    (None, None),
    (Some(61), Some(2 * N + 13)),
    (Some(82), Some(601)),
];
/// Upper bounds among the rows that only the memtable of a thin store has; lower ones
/// there too, and among those of its tables. One is a row itself.
const IN_MEMTABLE: Bounds = [
    (Some(61), Some(761)),
    (Some(330), Some(700)),
    (Some(82), Some(601)),
];

#[test]
fn a_flush_and_a_merge_under_a_walk() {
    a_flush_and_a_merge_under_walks(&[0, 1, 2, 5, 6, 15], SOLID, &IN_TABLES);
}

#[test]
fn a_flush_and_a_merge_under_a_walk_without_range_deletes() {
    let shape = Shape {
        dels: false,
        ..SOLID
    };
    a_flush_and_a_merge_under_walks(&[0, 1, 5], shape, &IN_TABLES);
}

#[test]
fn a_flush_and_a_merge_under_a_walk_with_bounds_in_the_memtable() {
    let shape = Shape {
        dels: true,
        ..LOOSE
    };
    a_flush_and_a_merge_under_walks(&[0, 1, 5], shape, &IN_MEMTABLE);
}

#[test]
fn a_flush_and_a_merge_under_a_walk_that_takes_rows_ahead_to_its_bound() {
    a_flush_and_a_merge_under_walks(&[0, 1, 2, 5, 6, 15], LOOSE, &IN_MEMTABLE);
}

/// Where `done` leaves a walk over `want`.
fn place_after(want: &Rows<'_>, done: &[Op]) -> Option<usize> {
    let place = |p: usize| (p * want.len() / 1_000).min(want.len().saturating_sub(1));
    let mut at = None;
    for op in done {
        match *op {
            First => at = (!want.is_empty()).then_some(0),
            Last => at = want.len().checked_sub(1),
            _ if want.is_empty() => {}
            Seek(p) | Back(p) | BackGap(p) => at = Some(place(p)),
            SeekGap(p) => at = Some(place(p) + 1).filter(|&a| a < want.len()),
            Next(s) => {
                for _ in 0..s {
                    let Some(a) = at else { break };
                    at = Some(a + 1).filter(|&a| a < want.len());
                }
            }
            Prev(s) => {
                for _ in 0..s {
                    let Some(a) = at else { break };
                    at = a.checked_sub(1);
                }
            }
        }
    }
    at
}

/// Goes on with `ops` after `done`, without a seek between them.
fn walk_on(
    it: &mut DbIter<'_>,
    want: &Rows<'_>,
    keys_only: bool,
    done: &[Op],
    ops: &[Op],
    ctx: &dyn Fn() -> String,
) {
    let mut at = place_after(want, done);
    let place = |p: usize| (p * want.len() / 1_000).min(want.len().saturating_sub(1));
    for (n, op) in ops.iter().enumerate() {
        let steps = match *op {
            Next(s) | Prev(s) => s,
            _ => 1,
        };
        for step in 0..steps {
            let what = || format!("{}, op {n} {op:?}, step {step}", ctx());
            match *op {
                Next(_) => {
                    let Some(a) = at else { break };
                    it.next().unwrap();
                    at = Some(a + 1).filter(|&a| a < want.len());
                }
                Prev(_) => {
                    let Some(a) = at else { break };
                    it.prev().unwrap();
                    at = a.checked_sub(1);
                }
                _ if want.is_empty() => break,
                SeekGap(p) => {
                    it.seek(&behind(want[place(p)].0)).unwrap();
                    at = Some(place(p) + 1).filter(|&a| a < want.len());
                }
                BackGap(p) => {
                    it.seek_for_prev(&behind(want[place(p)].0)).unwrap();
                    at = Some(place(p));
                }
                _ => unreachable!("only steps and seeks to gaps go on"),
            }
            let w = at.map(|a| want[a]);
            let w = w.map(|(k, v)| (k, if keys_only { &[][..] } else { v }));
            same(
                &what,
                at.unwrap_or(want.len()),
                here(it, keys_only),
                w.as_ref(),
            );
        }
    }
}

/// Tables of one row each, of every length at a limit, beside and over each other.
#[test]
fn tables_of_one_row() {
    for cache in [0, 1 << 20, 16 << 20] {
        for len in [0, 1, 300, 4_096, 16_384, 16_385, 65_536, 70_000, 1_300_000] {
            let c = Case {
                name: "one row a table",
                cache,
                entries: 0,
                len: small,
                long_keys: false,
                table: 64 << 20,
                shell: false,
            };
            let Some(s) = open(&c) else { continue };
            let mut m = Model::new();
            // Three beside each other, one over the middle one, one deleted, one in the memtable.
            for (n, i) in [2, 4, 6, 4, 8, 10].into_iter().enumerate() {
                let v = value(i + n as u64, if n == 3 { 300 } else { len });
                s.db.put(&k(&c, i), &v).unwrap();
                m.insert(k(&c, i), v);
                if n == 4 {
                    s.db.flush().unwrap();
                    s.db.delete(&k(&c, 8)).unwrap();
                    m.remove(&k(&c, 8));
                }
                if n < 5 {
                    s.db.flush().unwrap();
                }
            }
            for round in 0..2 {
                let ctx = format!("one row a table, cache {cache}, {len} bytes, round {round}");
                scans(&s.db, None, &m, b"", None, &[1, 2, 3, 4, 5, 6], &ctx);
                iters(&s.db, None, &m, None, None, true, &ctx);
                for (lo, hi) in [(2, 4), (3, 7), (4, 5), (4, 11), (5, 6), (0, 3), (6, 12)] {
                    let (lo, hi) = (k(&c, lo), k(&c, hi));
                    scans(&s.db, None, &m, &lo, Some(&hi), &[1, 3], &ctx);
                    iters(&s.db, None, &m, Some(&lo), Some(&hi), round == 0, &ctx);
                }
            }
            s.db.compact_all().unwrap();
            let ctx = format!("one row a table, cache {cache}, {len} bytes, merged");
            scans(&s.db, None, &m, b"", None, &[1, 2, 3, 4, 5, 6], &ctx);
            iters(&s.db, None, &m, None, None, true, &ctx);
        }
    }
}

fn part_len(i: u64) -> usize {
    [100, 300, 2_000, 5_000, 100, 20_000, 100, 300][(i % 8) as usize]
}

/// Merges that are split into parts, one after the other and on threads, with outputs
/// of 1 MiB: three tables of level 0 with new versions and deletes, two snapshots. No
/// range delete: a merge with one is not split.
#[test]
fn merges_in_parts() {
    use gluon_storage::db::Background;
    const ROWS: u64 = 3_000;
    for (threads, cache) in [(false, 0), (true, 8 << 20), (false, 8 << 20), (true, 0)] {
        let c = Case {
            name: "parts",
            cache,
            entries: 0,
            len: part_len,
            long_keys: false,
            table: 1 << 20,
            shell: false,
        };
        let mut o = options(cache);
        o.table_bytes = 1 << 20;
        o.level_base_bytes = 1 << 30;
        o.compaction_split_bytes = 1;
        o.compaction_threads = 4;
        if threads {
            o.background = Background::Threads;
        }
        let s = Store::with(o);
        let mut views = Vec::new();
        let mut w = Writer {
            c: &c,
            db: &s.db,
            m: Model::new(),
        };
        for i in 0..ROWS {
            w.put(i, i);
        }
        s.db.flush().unwrap();
        views.push((Some(s.db.snapshot()), w.m.clone()));
        for i in 0..ROWS {
            if i % 3 == 0 {
                w.put(i, i + 7);
            }
            if i % 7 == 3 {
                w.del(i);
            }
        }
        s.db.flush().unwrap();
        views.push((Some(s.db.snapshot()), w.m.clone()));
        for i in 0..ROWS {
            if i % 5 == 1 {
                w.put(i, i + 13);
            }
            if i % 13 == 5 {
                w.del(i);
            }
        }
        s.db.flush().unwrap();
        views.push((None, w.m));
        let check = |views: &[(Option<Snapshot>, Model)], when: &str| {
            for (i, (snap, m)) in views.iter().enumerate() {
                let ctx = format!("parts, threads {threads}, cache {cache}, {when}, view {i}");
                let snap = snap.as_ref();
                scans(&s.db, snap, m, b"", None, &[m.len() + 1], &ctx);
                iters(&s.db, snap, m, None, None, false, &ctx);
                for j in 0..2 * ROWS {
                    let key = k(&c, j);
                    let got = match snap {
                        Some(sn) => s.db.get_at(sn, &key).unwrap(),
                        None => s.db.get(&key).unwrap(),
                    };
                    assert!(got.as_ref() == m.get(&key), "{ctx}: get {}", show(&key));
                }
            }
        };
        check(&views, "three tables");
        s.db.compact_all().unwrap();
        println!(
            "parts, threads {threads}, cache {cache}: tables {:?}",
            s.db.shape().tables
        );
        check(&views, "merged under snapshots");
        let now = views.pop().unwrap();
        views.clear();
        views.push(now);
        s.db.compact_all().unwrap();
        check(&views, "merged");
        // Once more over the merged level: new rows over every part.
        let (_, m) = views.pop().unwrap();
        let mut w = Writer {
            c: &c,
            db: &s.db,
            m,
        };
        for i in 0..ROWS {
            if i % 4 == 2 {
                w.put(i, i + 21);
            }
            if i % 9 == 4 {
                w.del(i);
            }
        }
        s.db.flush().unwrap();
        s.db.compact_all().unwrap();
        views.push((None, w.m));
        check(&views, "merged again");
        let Store { db, .. } = s;
        db.close().unwrap();
    }
}

/// Rows lent from a warm cache hold each value once, forward and backwards, from one
/// table and from three that take turns.
#[test]
fn lent_rows_hold_each_value_once() {
    for len in [300usize, 5_000, 20_000, 70_000] {
        for tables in [1u64, 3] {
            let s = Store::new(16 << 20);
            let mut m = Model::new();
            for t in 0..tables {
                for i in (t..60).step_by(tables as usize) {
                    // Even: it does not pack.
                    let v = value(2 * i, len);
                    s.db.put(&key(2 * i), &v).unwrap();
                    m.insert(key(2 * i), v);
                }
                s.db.flush().unwrap();
            }
            let sum: usize = m.iter().map(|(k, v)| k.len() + v.len()).sum();
            for round in 0..3 {
                for back in [false, true] {
                    let mut rows = PinnedRows::new();
                    if back {
                        s.db.scan_rev_pinned(b"", None, 1_000, &mut rows).unwrap();
                    } else {
                        s.db.scan_pinned(b"", None, 1_000, &mut rows).unwrap();
                    }
                    assert_eq!(rows.len(), m.len());
                    let held = rows.memory_bytes();
                    println!(
                        "{len} bytes, {tables} tables, round {round}, back {back}: holds {held} for rows of {sum}"
                    );
                    if round > 0 {
                        assert!(
                            held <= sum * 3 / 2 + (256 << 10),
                            "{len} bytes, {tables} tables, round {round}, back {back}: holds {held} for rows of {sum}"
                        );
                    }
                }
            }
        }
    }
}

/// How the rows of a store lie in its tables.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Layout {
    One,
    /// Three of level 0 whose rows take turns.
    Turns,
    /// Three of level 0, one behind the other.
    Beside,
    /// A level of small tables.
    Level,
}

/// Rows whose values are longer than a block, up to more than the whole cache, alone and
/// among short ones. The first read finds nothing cached, the ones after it the keys and
/// what the cache keeps of the values. Every read gives the right rows, holds each value
/// once ([`most_held`]), and reads no more pages than the first.
#[test]
fn long_values_are_read_and_held_once() {
    for (cache, len) in [
        (1 << 20, 1_300_000),
        (1 << 20, 70_000),
        (1 << 20, 20_000),
        (1, 1_300_000),
        (1, 70_000),
        (16 << 20, 70_000),
        (16 << 20, 1_300_000),
    ] {
        for layout in [Layout::One, Layout::Turns, Layout::Beside, Layout::Level] {
            for short in [false, true] {
                let (rows, every) = if short { (18, 3) } else { (6, 1) };
                let mut o = options(cache);
                o.table_bytes = 1 << 20;
                o.level_base_bytes = 1 << 30;
                let mut s = Store::with(o);
                let mut m = Model::new();
                for t in 0..3 {
                    for i in 0..rows {
                        let its = match layout {
                            Layout::Turns => i % 3,
                            _ => i * 3 / rows,
                        };
                        if its == t {
                            let len = if i % every == 0 { len } else { 100 };
                            m.extend(fill(&s, i..i + 1, |_| len));
                        }
                    }
                    if matches!(layout, Layout::Turns | Layout::Beside) {
                        s.db.flush().unwrap();
                    }
                }
                if layout == Layout::Level {
                    s.db.compact_all().unwrap();
                }
                let all = within(&m, b"", None);
                let (lo, hi) = (all[1].0, all[all.len() - 1].0);
                for (lo, hi, limit) in [
                    (&b""[..], None, 100),
                    (b"", None, 1),
                    (b"", None, all.len() - 1),
                    (lo, Some(hi), 100),
                    (lo, Some(hi), 2),
                ] {
                    for back in [false, true] {
                        s = s.settle();
                        let mut want = within(&m, lo, hi);
                        if back {
                            want.reverse();
                        }
                        want.truncate(limit);
                        let mut first = 0;
                        for time in 1..4 {
                            let what = || {
                                format!(
                                    "{len} bytes, short rows {short}, cache {cache}, {layout:?}: {}..{:?} limit {limit}, back {back}, time {time}",
                                    show(lo),
                                    hi.map(show)
                                )
                            };
                            s.reads();
                            let mut rows = PinnedRows::new();
                            if back {
                                s.db.scan_rev_pinned(lo, hi, limit, &mut rows).unwrap();
                            } else {
                                s.db.scan_pinned(lo, hi, limit, &mut rows).unwrap();
                            }
                            for i in 0..rows.len().max(want.len()) {
                                same(&what, i, rows.get(i), want.get(i));
                            }
                            let (read, held) = (pages(&s.reads()), rows.clone().memory_bytes());
                            if time == 1 {
                                first = read;
                            }
                            // Pieces of a value that are read alone may share a page.
                            let most = (first + first / 8 + 4, most_held(&want));
                            assert!(
                                read <= most.0 && held <= most.1,
                                "{}: {read} pages after {first}, {held} bytes held, at most {most:?}",
                                what()
                            );
                        }
                    }
                }
            }
        }
    }
}

/// A read of one row of which nothing is cached unpacks the block of that row, and none
/// in front of it: from every row, so from the first one of a block too, and every way.
/// Of tables whose rows take turns it is one block of each.
#[test]
fn a_row_alone_unpacks_one_block_of_each_table() {
    for tables in [1, 3] {
        let mut s = Store::new(16 << 20);
        let mut m = Model::new();
        for t in 0..tables {
            for i in (t..240 * tables).step_by(tables as usize) {
                let v = value(2 * i + 1, 300);
                s.db.put(&key(2 * i), &v).unwrap();
                m.insert(key(2 * i), v);
            }
            s.db.flush().unwrap();
        }
        for i in 60 * tables..60 * tables + 45 {
            for (way, call) in [
                "scan",
                "scan from the gap in front",
                "scan back",
                "seek",
                "seek to the last",
                "seek back",
            ]
            .into_iter()
            .enumerate()
            {
                s = s.settle();
                let (lo, hi) = (key(2 * i), key(2 * i + 1));
                let want = (&lo[..], &m[&lo][..]);
                let what = || format!("{tables} tables, row {i}, {call}");
                let before = s.decodes();
                let mut rows = PinnedRows::new();
                match way {
                    0 => s.db.scan_pinned(&lo, None, 1, &mut rows).unwrap(),
                    1 => {
                        let gap = key(2 * i - 1);
                        s.db.scan_pinned(&gap, None, 1, &mut rows).unwrap();
                    }
                    2 => s.db.scan_rev_pinned(&lo, Some(&hi), 9, &mut rows).unwrap(),
                    _ => {
                        let o = options_of(None, Some(&lo), Some(&hi), 0);
                        let mut it = s.db.iter(o).unwrap();
                        match way {
                            3 => it.seek(&lo).unwrap(),
                            4 => it.seek_to_last().unwrap(),
                            _ => it.seek_for_prev(&hi).unwrap(),
                        }
                        same(&what, 0, here(&it, false), Some(&want));
                        if way > 3 {
                            it.prev().unwrap();
                            assert!(!it.valid(), "{}: a row below the bound", what());
                        }
                    }
                }
                if way < 3 {
                    same(&what, 0, rows.get(0), Some(&want));
                    same(&what, 1, rows.get(1), None);
                }
                let unpacked = s.decodes() - before;
                assert!(unpacked <= tables, "{}: {unpacked} blocks", what());
            }
        }
    }
}

/// The frame behind the last row of a range with a limit is damaged. The range needs
/// nothing of it and does not fail, from one table and beside another one.
#[test]
fn a_damaged_frame_behind_the_limit_does_not_fail_a_range() {
    for beside in [false, true] {
        for cache in [0, 16 << 20] {
            let s = Store::new(cache);
            let mut m = fill(&s, 0..2_000, |_| 300);
            s.db.flush().unwrap();
            let frames = frames_of(&s);
            let next = &frames[5];
            if beside {
                // Its pages are fewer than those in front of the damaged one.
                m.extend(fill(&s, 1_999..2_001, |_| 10));
            }
            let s = s.settle();
            s.fault(Some((next.page, Fault::Damage)));
            let (from, all) = (key(2 * (next.first - 3)), within(&m, b"", None));
            let want = &all[next.first as usize - 3..next.first as usize];
            let what = || format!("beside another table {beside}, cache {cache}");
            // One more row lies in the damaged frame.
            assert!(s.db.scan(&from, None, 4).is_err(), "{}", what());
            let got = s.db.scan(&from, None, 3);
            let got = got.unwrap_or_else(|e| panic!("{}: {e}", what()));
            for (i, (k, v)) in got.iter().enumerate() {
                same(&what, i, Some((k, v)), want.get(i));
            }
            assert_eq!(got.len(), 3, "{}", what());
        }
    }
}

/// A range backwards ends with the first row of a block that the cache holds, and the
/// frame of the block is damaged. That row says itself that no newer version of its key
/// comes before it, so the range needs nothing of the frame: from one table, beside
/// another one, and with a range delete, where each row is found by a step.
#[test]
fn a_damaged_frame_behind_the_limit_does_not_fail_a_range_back() {
    for (beside, deletes) in [(false, false), (true, false), (true, true)] {
        let mut s = Store::new(16 << 20);
        let mut m = fill(&s, 0..2_000, |_| 300);
        s.db.flush().unwrap();
        let frame = frames_of(&s).swap_remove(5);
        assert!(frame.blocks.len() > 1, "a frame of one block");
        if beside {
            m.extend(fill(&s, 0..1, |_| 10));
        }
        if deletes {
            let (from, to) = (key(2), key(4));
            s.db.delete_range(&from, Some(&to)).unwrap();
            m.remove(&from);
        }
        for b in 1..frame.blocks.len() {
            let row = frame.rows_of(b).start;
            s.fault(None);
            s = s.settle();
            let mut rows = PinnedRows::new();
            // Of the frame only this block goes to the cache.
            let first = key(2 * row);
            s.db.scan_pinned(&first, None, 1, &mut rows).unwrap();
            s.fault(Some((frame.page, Fault::Damage)));
            for limit in [1, 2] {
                let hi = key(2 * (row + limit) - 1);
                let limit = limit as usize;
                let what =
                    || format!("beside {beside}, deletes {deletes}, block {b}, limit {limit}");
                let got = s.db.scan_rev_pinned(b"", Some(&hi), limit, &mut rows);
                got.unwrap_or_else(|e| panic!("{}: {e}", what()));
                let all = within(&m, b"", Some(&hi));
                for (i, want) in all.iter().rev().take(limit).enumerate() {
                    same(&what, i, rows.get(i), Some(want));
                }
                assert_eq!(rows.len(), limit, "{}", what());
                // One more row lies in the block in front.
                let more = s.db.scan_rev_pinned(b"", Some(&hi), limit + 1, &mut rows);
                assert!(more.is_err(), "{}", what());
            }
        }
    }
}

/// The last row of a range backwards is the first row of a block, and other sources have
/// something newer for its key: a version in a table or in the memtable, a delete, a
/// range delete, each before or after a snapshot. The range gives the version to see.
#[test]
fn the_last_row_of_a_range_back_is_the_right_version() {
    for (cache, range_deletes) in [(0, false), (16 << 20, false), (16 << 20, true)] {
        let s = Store::new(cache);
        let mut m = fill(&s, 0..2_000, |_| 300);
        s.db.flush().unwrap();
        let starts = |f: &FrameInfo| -> Vec<u64> {
            let blocks = 0..f.blocks.len();
            blocks.map(|b| f.rows_of(b).start).collect()
        };
        let rows: Vec<u64> = frames_of(&s).iter().flat_map(starts).collect();
        assert!(rows.len() > 60, "{} blocks", rows.len());
        // Every sixth block has the same kind of change; 0: none.
        let change = |m: &mut Model, kinds: Range<usize>, len: usize| {
            for (n, &row) in rows.iter().enumerate() {
                let (at, behind) = (key(2 * row), key(2 * row + 1));
                match (n % 6, kinds.contains(&(n % 6))) {
                    (1 | 3, true) => m.extend(fill(&s, row..row + 1, |_| len)),
                    (2 | 4, true) => {
                        s.db.delete(&at).unwrap();
                        m.remove(&at);
                    }
                    (5, true) if range_deletes => {
                        s.db.delete_range(&at, Some(&behind)).unwrap();
                        m.remove(&at);
                    }
                    _ => {}
                }
            }
        };
        // In a table: seen by the snapshot.
        change(&mut m, 1..3, 40);
        s.db.flush().unwrap();
        let (snap, seen) = (s.db.snapshot(), m.clone());
        // Newer than the snapshot: in a table, then in the memtable.
        change(&mut m, 3..6, 50);
        s.db.flush().unwrap();
        change(&mut m, 1..2, 60);
        for (n, &row) in rows.iter().enumerate() {
            for (snap, m) in [(Some(&snap), &seen), (None, &m)] {
                for limit in 1..4 {
                    let hi = key(2 * (row + limit) - 1);
                    let limit = limit as usize;
                    let what = || {
                        let at = if snap.is_some() {
                            "the snapshot"
                        } else {
                            "now"
                        };
                        format!(
                            "cache {cache}, range deletes {range_deletes}, kind {}, row {row}, {at}, limit {limit}",
                            n % 6
                        )
                    };
                    let mut got = PinnedRows::new();
                    match snap {
                        Some(s_) => s.db.scan_rev_pinned_at(s_, b"", Some(&hi), limit, &mut got),
                        None => s.db.scan_rev_pinned(b"", Some(&hi), limit, &mut got),
                    }
                    .unwrap();
                    let all = within(m, b"", Some(&hi));
                    let want: Vec<_> = all.iter().rev().take(limit).collect();
                    for (i, want) in want.iter().enumerate() {
                        same(&what, i, got.get(i), Some(want));
                    }
                    assert_eq!(got.len(), want.len(), "{}", what());
                }
            }
        }
    }
}

/// What a pass writes for a key: nothing, a delete, or a value of this length.
#[derive(Clone, Copy)]
enum W {
    No,
    Del,
    Put(usize),
}

/// The oldest, the middle and the newest version of a key. A value of 70,000 bytes ends
/// its frame, so the frame behind it starts with the version before it.
const VERSIONS: [(W, W, W); 10] = [
    (W::Put(100), W::No, W::Put(70_000)),
    (W::Put(70_000), W::No, W::Put(70_000)),
    (W::Put(100), W::Put(20_000), W::Put(70_000)),
    (W::Put(70_000), W::Put(70_000), W::Put(20_000)),
    (W::Put(70_000), W::No, W::Put(100)),
    (W::Put(100), W::Del, W::Put(70_000)),
    (W::Put(70_000), W::Del, W::No),
    (W::Put(100), W::No, W::Del),
    (W::Put(0), W::No, W::Put(70_000)),
    (W::Put(70_000), W::Put(0), W::Del),
];

/// Versions of one key on both sides of the edge of a frame, among rows of one version:
/// in one table, under a second one, and merged with and without the snapshots.
#[test]
fn versions_on_both_sides_of_a_frame_edge() {
    const ROWS: u64 = 300;
    for (n, cache) in [0, 8 << 20, 1 << 20].into_iter().enumerate() {
        let c = Case {
            name: "versions at an edge",
            cache,
            entries: 0,
            len: small,
            long_keys: false,
            table: 64 << 20,
            shell: n == 2,
        };
        let s = open(&c).unwrap();
        let mut views = Vec::new();
        let mut w = Writer {
            c: &c,
            db: &s.db,
            m: Model::new(),
        };
        for pass in 0..3 {
            for i in 0..ROWS {
                let shape = VERSIONS[(i / 12 % 10) as usize];
                let what = match (i % 12 == 6, pass) {
                    (true, 0) => shape.0,
                    (true, 1) => shape.1,
                    (true, _) => shape.2,
                    (false, 0) => W::Put(100),
                    (false, _) => W::No,
                };
                match what {
                    W::No => {}
                    W::Del => w.del(i),
                    W::Put(len) => {
                        let key = k(&c, 2 * i);
                        let v = value(3 * i + pass, len);
                        s.db.put(&key, &v).unwrap();
                        w.m.insert(key, v);
                    }
                }
            }
            if pass < 2 {
                views.push((Some(s.db.snapshot()), w.m.clone()));
            }
        }
        // All versions in one table.
        s.db.flush().unwrap();
        views.push((None, w.m.clone()));
        let check = |views: &[(Option<Snapshot>, Model)], when: &str| {
            for round in 0..2 {
                for (i, (snap, m)) in views.iter().enumerate() {
                    let ctx = format!(
                        "versions at an edge, cache {cache}, {when}, round {round}, view {i}"
                    );
                    view(&c, &s.db, snap.as_ref(), m, true, &ctx);
                    for limit in 1..40 {
                        scans(&s.db, snap.as_ref(), m, b"", None, &[limit], &ctx);
                    }
                }
            }
        };
        check(&views, "one table");
        // A second table whose keys lie between: rows of both take turns.
        views.pop();
        for i in (0..ROWS).filter(|i| i % 12 == 3 || i % 12 == 7) {
            w.put(i, i + 50_000);
        }
        s.db.flush().unwrap();
        views.push((None, w.m));
        check(&views, "two tables");
        s.db.compact_all().unwrap();
        check(&views, "merged under snapshots");
        let now = views.pop().unwrap();
        views.clear();
        views.push(now);
        s.db.compact_all().unwrap();
        check(&views, "merged");
    }
}

/// Keys that begin with each other, differ in their last byte only, are longer than 32
/// bytes, as long as a key may be, or empty: in two tables and a memtable, with a
/// snapshot under each.
#[test]
fn keys_that_begin_with_each_other() {
    for cache in [0, 8 << 20] {
        let s = Store::new(cache);
        let mut keys: Vec<Vec<u8>> =
            vec![vec![0], vec![0, 0], vec![0xff; 1_024], vec![0xff; 1_023]];
        for i in 0..120u64 {
            let base = format!("k{i:04}").into_bytes();
            let with = |tail: &[u8]| [&base[..], tail].concat();
            keys.extend([
                with(b""),
                with(&[0]),
                with(&[0, 0]),
                with(&[0, 1]),
                with(&[0xff]),
            ]);
            keys.extend([
                with(&[b'a'; 30]),
                with(&[b'a'; 31]),
                with(&[[b'a'; 30].as_slice(), &[0]].concat()),
            ]);
            if i % 10 == 0 {
                keys.extend([
                    with(&[b'z'; 1_000]),
                    with(&[b'z'; 1_019]),
                    with(&[b'z'; 1_018]),
                ]);
            }
        }
        keys.sort();
        let len = |n: usize| {
            [0, 50, 300, 50, 5_000, 120, 50, 300][n % 8] + if n % 97 == 5 { 70_000 } else { 0 }
        };
        let mut m = Model::new();
        let mut views = Vec::new();
        // The empty key, if the store takes it.
        if s.db.put(b"", b"empty").is_ok() {
            m.insert(Vec::new(), b"empty".to_vec());
        }
        for pass in 0..3usize {
            for (n, key) in keys.iter().enumerate() {
                if pass > 0 && n % (2 + pass) != 1 {
                    continue;
                }
                if pass > 0 && n % 7 == 3 {
                    s.db.delete(key).unwrap();
                    m.remove(key);
                    continue;
                }
                let v = value((3 * n + pass) as u64, len(n + pass));
                s.db.put(key, &v).unwrap();
                m.insert(key.clone(), v);
            }
            if pass < 2 {
                s.db.flush().unwrap();
                views.push((Some(s.db.snapshot()), m.clone()));
            }
        }
        views.push((None, m));
        let check = |views: &[(Option<Snapshot>, Model)], when: &str| {
            for (i, (snap, m)) in views.iter().enumerate() {
                let ctx =
                    format!("keys that begin with each other, cache {cache}, {when}, view {i}");
                let snap = snap.as_ref();
                scans(
                    &s.db,
                    snap,
                    m,
                    b"",
                    None,
                    &[1, 2, m.len(), m.len() + 1],
                    &ctx,
                );
                iters(&s.db, snap, m, None, None, true, &ctx);
                from_every_row(&s.db, snap, m, &ctx);
                let all: Vec<&Vec<u8>> = m.keys().collect();
                for (a, b) in [
                    (0, 1),
                    (0, 9),
                    (3, 40),
                    (100, 101),
                    (200, 460),
                    (all.len() - 9, all.len() - 1),
                ] {
                    for (lo, hi) in [
                        (all[a].clone(), all[b].clone()),
                        (behind(all[a]), behind(all[b])),
                    ] {
                        let n = within(m, &lo, Some(&hi)).len();
                        scans(&s.db, snap, m, &lo, Some(&hi), &[1, n.max(1), n + 1], &ctx);
                        iters(&s.db, snap, m, Some(&lo), Some(&hi), false, &ctx);
                    }
                }
                for key in m.keys() {
                    let got = match snap {
                        Some(sn) => s.db.get_at(sn, key).unwrap(),
                        None => s.db.get(key).unwrap(),
                    };
                    assert!(got.as_ref() == m.get(key), "{ctx}: get {}", show(key));
                }
            }
        };
        check(&views, "two tables and a memtable");
        s.db.flush().unwrap();
        s.db.compact_all().unwrap();
        check(&views, "merged under snapshots");
        let now = views.pop().unwrap();
        views.clear();
        views.push(now);
        s.db.compact_all().unwrap();
        check(&views, "merged");
    }
}
