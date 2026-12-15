//! Slice 049c, acceptance §4: table bounds with inclusive, exclusive and
//! unbounded ends (`the design notes`, design 05
//! §3.4). Written before the code; the implementer must not edit them.
//!
//! - §4.1 `fixed_*`: the helper on fixed cases, `smallest = b`,
//!   `largest = m` (empty for `Unbounded`), for each end kind.
//! - §4.2 `model_*`: the level helpers over synthetic levels, against a
//!   brute-force oracle over the key universe: every byte string of length
//!   0 to 3 over `{00, 61, 62, FF}` (85 keys). A synthetic table's key set
//!   is the universe keys `k` with `smallest <= k` and `k` before the end.
//!   Every bound and every query start is a universe key, so the universe
//!   decides overlap and order exactly: the least key of an intersection
//!   of two ranges is the greater of their starts, a universe key.
//! - §4.3 `inclusive_equals_today`: on tag 7 bounds (`Inclusive`), each
//!   helper against a literal copy of the expression it replaces.
//! - §4.4 `canary_*` (`--cfg gluon_canary`): each planted bug fails the
//!   named tests, which pass with nothing planted.
//!
//! Seeds: `GLUON_BOUNDS_SEEDS` (default 200); `GLUON_BOUNDS_SEED=n` replays
//! one. A seeded failure names its seed and the level.

use super::{
    Bounds, End, QueryEnd, TableBounds, level_check, level_find, level_overlapping, next_after,
};
use crate::fs::SimRng;
use crate::manifest::TableMeta;

// ---------------------------------------------------------------------------
// Shared helpers: the key universe, synthetic tables and queries, the oracle.
// ---------------------------------------------------------------------------

const ALPHABET: [u8; 4] = [0x00, 0x61, 0x62, 0xFF];

/// Every byte string of length 0 to 3 over [`ALPHABET`], sorted (85 keys).
fn universe() -> Vec<Vec<u8>> {
    let mut u = vec![Vec::new()];
    for &a in &ALPHABET {
        u.push(vec![a]);
        for &b in &ALPHABET {
            u.push(vec![a, b]);
            for &c in &ALPHABET {
                u.push(vec![a, b, c]);
            }
        }
    }
    u.sort();
    assert_eq!(u.len(), 85);
    u
}

fn seeds() -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_BOUNDS_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_BOUNDS_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(200u64);
    (0..n).collect()
}

/// A synthetic table: owned bounds of any end kind.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Syn {
    smallest: Vec<u8>,
    largest: Vec<u8>,
    end: End,
}

fn incl(s: &[u8], l: &[u8]) -> Syn {
    Syn {
        smallest: s.to_vec(),
        largest: l.to_vec(),
        end: End::Inclusive,
    }
}

fn excl(s: &[u8], l: &[u8]) -> Syn {
    Syn {
        smallest: s.to_vec(),
        largest: l.to_vec(),
        end: End::Exclusive,
    }
}

fn unb(s: &[u8]) -> Syn {
    Syn {
        smallest: s.to_vec(),
        largest: Vec::new(),
        end: End::Unbounded,
    }
}

/// The accessor the level helpers take.
fn sb(t: &Syn) -> TableBounds<'_> {
    TableBounds {
        smallest: &t.smallest,
        largest: &t.largest,
        end: t.end,
    }
}

fn of_bounds(b: &Bounds) -> Syn {
    Syn {
        smallest: b.smallest.clone(),
        largest: b.largest.clone(),
        end: b.end,
    }
}

fn to_bounds(t: &Syn) -> Bounds {
    Bounds {
        smallest: t.smallest.clone(),
        largest: t.largest.clone(),
        end: t.end,
    }
}

/// The oracle: whether `k` is in the table's key set.
fn holds(t: &Syn, k: &[u8]) -> bool {
    t.smallest.as_slice() <= k
        && match t.end {
            End::Inclusive => k <= t.largest.as_slice(),
            End::Exclusive => k < t.largest.as_slice(),
            End::Unbounded => true,
        }
}

/// The oracle's validity rule (slice §2, `is_valid`).
fn valid(t: &Syn) -> bool {
    match t.end {
        End::Inclusive => t.smallest <= t.largest,
        End::Exclusive => t.smallest < t.largest,
        End::Unbounded => t.largest.is_empty(),
    }
}

/// A query range `[lo, hi)` with an end of any kind (`hi` empty for
/// `Unbounded`).
#[derive(Clone, Debug)]
struct Q {
    lo: Vec<u8>,
    hi: Vec<u8>,
    kind: End,
}

fn qe(q: &Q) -> QueryEnd<'_> {
    match q.kind {
        End::Inclusive => QueryEnd::Inclusive(&q.hi),
        End::Exclusive => QueryEnd::Exclusive(&q.hi),
        End::Unbounded => QueryEnd::Unbounded,
    }
}

fn in_q(q: &Q, k: &[u8]) -> bool {
    q.lo.as_slice() <= k
        && match q.kind {
            End::Inclusive => k <= q.hi.as_slice(),
            End::Exclusive => k < q.hi.as_slice(),
            End::Unbounded => true,
        }
}

fn hex(k: &[u8]) -> String {
    if k.is_empty() {
        return "''".into();
    }
    k.iter().map(|b| format!("{b:02x}")).collect()
}

fn show_t(t: &Syn) -> String {
    match t.end {
        End::Inclusive => format!("[{}, {}]", hex(&t.smallest), hex(&t.largest)),
        End::Exclusive => format!("[{}, {})", hex(&t.smallest), hex(&t.largest)),
        End::Unbounded => format!("[{}, inf) largest={}", hex(&t.smallest), hex(&t.largest)),
    }
}

fn show(level: &[Syn]) -> String {
    let parts: Vec<String> = level.iter().map(show_t).collect();
    parts.join(" ")
}

fn show_q(q: &Q) -> String {
    match q.kind {
        End::Inclusive => format!("[{}, {}]", hex(&q.lo), hex(&q.hi)),
        End::Exclusive => format!("[{}, {})", hex(&q.lo), hex(&q.hi)),
        End::Unbounded => format!("[{}, inf)", hex(&q.lo)),
    }
}

/// A sorted level of 1 to 12 disjoint tables over the universe. Each end
/// kind is random; after an exclusive end the next table starts at that
/// end about half the time; only the last table may be unbounded.
fn gen_level(rng: &mut SimRng, u: &[Vec<u8>]) -> Vec<Syn> {
    let last = u.len() - 1;
    let n = 1 + rng.below(12) as usize;
    let mut out = Vec::with_capacity(n);
    let mut s = if rng.chance(1, 4) {
        0
    } else {
        rng.below(8) as usize
    };
    for t in 0..n {
        if t + 1 == n && rng.chance(1, 4) {
            out.push(unb(&u[s]));
            break;
        }
        let span = rng.below(6) as usize;
        if s < last && rng.chance(1, 2) {
            let e = (s + 1 + span).min(last);
            out.push(excl(&u[s], &u[e]));
            s = if rng.chance(1, 2) {
                e
            } else {
                e + 1 + rng.below(3) as usize
            };
        } else {
            let e = (s + span).min(last);
            out.push(incl(&u[s], &u[e]));
            s = e + 1 + rng.below(3) as usize;
        }
        if s > last {
            break;
        }
    }
    out
}

/// The generator's own invariants, so a bad level never blames the helper.
fn assert_level_shape(level: &[Syn], u: &[Vec<u8>], seed: u64) {
    assert!(!level.is_empty(), "seed {seed}: empty level");
    for (i, t) in level.iter().enumerate() {
        assert!(
            valid(t),
            "seed {seed}: generator made invalid table {i}: {}",
            show(level)
        );
        assert!(
            u.iter().any(|k| holds(t, k)),
            "seed {seed}: generator made an empty table {i}: {}",
            show(level)
        );
        if t.end == End::Unbounded {
            assert_eq!(i + 1, level.len(), "seed {seed}: unbounded table not last");
        }
    }
    for i in 1..level.len() {
        let prev_max = u.iter().rfind(|k| holds(&level[i - 1], k)).unwrap();
        let cur_min = u.iter().find(|k| holds(&level[i], k)).unwrap();
        assert!(
            prev_max < cur_min,
            "seed {seed}: generator made overlapping tables {} and {i}: {}",
            i - 1,
            show(level)
        );
    }
}

fn gen_query(rng: &mut SimRng, u: &[Vec<u8>], lo_empty: bool, kind: End) -> Q {
    let last = u.len() - 1;
    let lo_i = if lo_empty {
        0
    } else {
        rng.below(u.len() as u64) as usize
    };
    // Non-empty queries only (see the report): an inclusive `hi >= lo`, an
    // exclusive `hi > lo`.
    let kind = if kind == End::Exclusive && lo_i == last {
        End::Inclusive
    } else {
        kind
    };
    let hi = match kind {
        End::Inclusive => u[lo_i + rng.below((u.len() - lo_i) as u64) as usize].clone(),
        End::Exclusive => u[lo_i + 1 + rng.below((last - lo_i) as u64) as usize].clone(),
        End::Unbounded => Vec::new(),
    };
    Q {
        lo: u[lo_i].clone(),
        hi,
        kind,
    }
}

fn random_kind(rng: &mut SimRng) -> End {
    match rng.below(3) {
        0 => End::Inclusive,
        1 => End::Exclusive,
        _ => End::Unbounded,
    }
}

/// A random valid table over the universe, of any end kind; starts and
/// ends drawn from `u[..span]` to force ties.
fn gen_table(rng: &mut SimRng, u: &[Vec<u8>], span: usize) -> Syn {
    let span = span.min(u.len());
    let s = rng.below(span as u64 - 1) as usize;
    match random_kind(rng) {
        End::Inclusive => incl(&u[s], &u[s + rng.below((span - s) as u64) as usize]),
        End::Exclusive => excl(&u[s], &u[s + 1 + rng.below((span - s - 1) as u64) as usize]),
        End::Unbounded => unb(&u[s]),
    }
}

/// The order of ends: by key, then `Exclusive < Inclusive` at an equal key;
/// `Unbounded` above all.
fn end_rank(t: &Syn) -> (u8, Vec<u8>, u8) {
    match t.end {
        End::Exclusive => (0, t.largest.clone(), 0),
        End::Inclusive => (0, t.largest.clone(), 1),
        End::Unbounded => (1, Vec::new(), 0),
    }
}

// ---------------------------------------------------------------------------
// §4.1: the helper, fixed cases.
// ---------------------------------------------------------------------------

const FF3: &[u8] = &[0xFF, 0xFF, 0xFF];

/// `[b, m]`, `[b, m)`, `[b, inf)`.
fn fixed_tables() -> [Syn; 3] {
    [incl(b"b", b"m"), excl(b"b", b"m"), unb(b"b")]
}

#[test]
fn fixed_contains() {
    let [i, e, n] = fixed_tables();
    // (key, Inclusive, Exclusive, Unbounded)
    let cases: [(&[u8], bool, bool, bool); 8] = [
        (b"", false, false, false),
        (b"a", false, false, false),
        (b"b", true, true, true),
        (b"f", true, true, true),
        (b"l\xff\xff", true, true, true),
        (b"m", true, false, true),
        (b"m\x00", false, false, true),
        (FF3, false, false, true),
    ];
    for (k, wi, we, wn) in cases {
        for (t, want) in [(&i, wi), (&e, we), (&n, wn)] {
            assert_eq!(
                sb(t).contains(k),
                want,
                "{}.contains({})",
                show_t(t),
                hex(k)
            );
        }
    }
}

#[test]
fn fixed_ends_before() {
    let [i, e, n] = fixed_tables();
    // (key, Inclusive, Exclusive, Unbounded)
    let cases: [(&[u8], bool, bool, bool); 8] = [
        (b"", false, false, false),
        (b"a", false, false, false),
        (b"b", false, false, false),
        (b"f", false, false, false),
        (b"m", false, true, false),
        (b"m\x00", true, true, false),
        (b"z", true, true, false),
        (FF3, true, true, false),
    ];
    for (k, wi, we, wn) in cases {
        for (t, want) in [(&i, wi), (&e, we), (&n, wn)] {
            assert_eq!(
                sb(t).ends_before(k),
                want,
                "{}.ends_before({})",
                show_t(t),
                hex(k)
            );
        }
    }
}

#[test]
fn fixed_overlaps() {
    let [i, e, n] = fixed_tables();
    let q = |lo: &[u8], hi: &[u8], kind: End| Q {
        lo: lo.to_vec(),
        hi: if kind == End::Unbounded {
            Vec::new()
        } else {
            hi.to_vec()
        },
        kind,
    };
    // (query, Inclusive, Exclusive, Unbounded)
    let cases = [
        // Starts at m, each QueryEnd kind: only the exclusive table misses.
        (q(b"m", b"z", End::Inclusive), true, false, true),
        (q(b"m", b"z", End::Exclusive), true, false, true),
        (q(b"m", b"", End::Unbounded), true, false, true),
        (q(b"m", b"m", End::Inclusive), true, false, true),
        (q(b"m", b"m\x00", End::Exclusive), true, false, true),
        // Ends at b exclusive: no overlap.
        (q(b"a", b"b", End::Exclusive), false, false, false),
        (q(b"", b"b", End::Exclusive), false, false, false),
        // Ends at b inclusive: overlap.
        (q(b"a", b"b", End::Inclusive), true, true, true),
        (q(b"", b"b", End::Inclusive), true, true, true),
        // Ends just past b, exclusive.
        (q(b"a", b"b\x00", End::Exclusive), true, true, true),
        // The empty-start unbounded query.
        (q(b"", b"", End::Unbounded), true, true, true),
        // Inside.
        (q(b"c", b"d", End::Exclusive), true, true, true),
        (q(b"c", b"d", End::Inclusive), true, true, true),
        // Past m.
        (q(b"m\x00", b"", End::Unbounded), false, false, true),
        (q(b"m\x00", b"z", End::Inclusive), false, false, true),
        (q(FF3, FF3, End::Inclusive), false, false, true),
        // Covers the whole table.
        (q(b"a", b"z", End::Inclusive), true, true, true),
    ];
    for (qq, wi, we, wn) in cases {
        for (t, want) in [(&i, wi), (&e, we), (&n, wn)] {
            assert_eq!(
                sb(t).overlaps(&qq.lo, qe(&qq)),
                want,
                "{}.overlaps({})",
                show_t(t),
                show_q(&qq)
            );
        }
    }
}

/// `before`, slice §4.1 `touching_exclusive_neighbours`: `[b, m)` is before
/// `[m, z]`; `[b, m]` is not; `Unbounded` is before nothing.
#[test]
fn fixed_touching_exclusive_neighbours() {
    let [i, e, n] = fixed_tables();
    let nb = [incl(b"m", b"z"), excl(b"m", b"z"), unb(b"m")];
    for other in &nb {
        assert!(
            sb(&e).before(&sb(other)),
            "{} before {}",
            show_t(&e),
            show_t(other)
        );
        assert!(
            !sb(&i).before(&sb(other)),
            "{} not before {}",
            show_t(&i),
            show_t(other)
        );
        assert!(
            !sb(&n).before(&sb(other)),
            "{} not before {}",
            show_t(&n),
            show_t(other)
        );
    }
    // One past m: both bounded ends are before it.
    let past = incl(b"m\x00", b"z");
    assert!(sb(&i).before(&sb(&past)));
    assert!(sb(&e).before(&sb(&past)));
    assert!(!sb(&n).before(&sb(&past)));
    // A neighbour starting inside the table: neither is before it.
    let inside = incl(b"l", b"z");
    assert!(!sb(&i).before(&sb(&inside)));
    assert!(!sb(&e).before(&sb(&inside)));
    // Unbounded is before nothing, not even a table at the greatest keys.
    for other in [
        incl(FF3, FF3),
        incl(b"\xff\xff\xff\xff", b"\xff\xff\xff\xff\xff"),
    ] {
        assert!(
            !sb(&n).before(&sb(&other)),
            "unbounded before {}",
            show_t(&other)
        );
    }
    // The level helpers agree: touching at an exclusive end is a valid
    // level, and `m` is found in the neighbour.
    let level = [excl(b"b", b"m"), incl(b"m", b"z")];
    assert_eq!(level_check(&level, sb), Ok(()), "{}", show(&level));
    assert_eq!(level_find(&level, sb, b"m"), Some(1), "{}", show(&level));
    assert_eq!(level_find(&level, sb, b"l"), Some(0), "{}", show(&level));
    let touching_inclusive = [incl(b"b", b"m"), incl(b"m", b"z")];
    assert_eq!(
        level_check(&touching_inclusive, sb),
        Err(0),
        "{}",
        show(&touching_inclusive)
    );
}

#[test]
fn fixed_is_valid() {
    let cases = [
        // Exclusive: smallest < largest.
        (excl(b"m", b"m"), false),
        (excl(b"n", b"m"), false),
        (excl(b"", b""), false),
        (excl(b"m", b"m\x00"), true),
        (excl(b"", b"\x00"), true),
        (excl(b"b", b"m"), true),
        // Inclusive: smallest <= largest.
        (incl(b"n", b"m"), false),
        (incl(b"m\x00", b"m"), false),
        (incl(b"m", b"m"), true),
        (incl(b"", b""), true),
        (incl(FF3, FF3), true),
        (incl(b"b", b"m"), true),
        // Unbounded: largest empty.
        (
            Syn {
                smallest: b"b".to_vec(),
                largest: b"m".to_vec(),
                end: End::Unbounded,
            },
            false,
        ),
        (
            Syn {
                smallest: b"b".to_vec(),
                largest: b"\x00".to_vec(),
                end: End::Unbounded,
            },
            false,
        ),
        (unb(b"b"), true),
        (unb(b""), true),
        (unb(FF3), true),
    ];
    for (t, want) in cases {
        assert_eq!(sb(&t).is_valid(), want, "{}.is_valid()", show_t(&t));
    }
}

#[test]
fn fixed_union() {
    let check = |members: &[Syn], want: Syn| {
        let got = Bounds::union(members.iter().map(sb));
        let shown = show(members);
        let got = got.unwrap_or_else(|| panic!("union of {shown}: None"));
        assert_eq!(of_bounds(&got), want, "union of {shown}");
        let mut rev = members.to_vec();
        rev.reverse();
        let got_rev = Bounds::union(rev.iter().map(sb)).unwrap();
        assert_eq!(
            of_bounds(&got_rev),
            want,
            "union of {} (reversed)",
            show(&rev)
        );
    };
    // Same end key: inclusive wins.
    check(&[excl(b"a", b"m"), incl(b"b", b"m")], incl(b"a", b"m"));
    // A greater key wins, whatever its kind.
    check(&[excl(b"a", b"m"), incl(b"b", b"k")], excl(b"a", b"m"));
    check(
        &[incl(b"a", b"m"), excl(b"b", b"m\x00")],
        excl(b"a", b"m\x00"),
    );
    check(&[excl(b"a", b"m"), excl(b"b", b"m")], excl(b"a", b"m"));
    // Anything with an unbounded table: unbounded (largest empty).
    check(&[incl(b"a", b"m"), unb(b"b")], unb(b"a"));
    check(&[excl(b"c", b"m"), unb(b"b")], unb(b"b"));
    check(&[incl(b"c", FF3), unb(b"")], unb(b""));
    check(&[incl(b"a", b"z"), unb(b"d"), excl(b"b", b"zz")], unb(b"a"));
    // One member: itself.
    for t in fixed_tables() {
        check(std::slice::from_ref(&t), t.clone());
    }
    // Empty keys and FF keys.
    check(&[incl(b"", b""), excl(b"\x00", FF3)], excl(b"", FF3));
    check(&[incl(b"", b""), incl(FF3, FF3)], incl(b"", FF3));
    // None if empty.
    assert!(Bounds::union(std::iter::empty::<TableBounds<'_>>()).is_none());
}

/// `TableBounds::of` borrows a tag 7 record's bounds, inclusive (049c);
/// `Bounds::as_bounds` and `query_end` keep the end kind.
#[test]
fn fixed_of_and_owned() {
    let m = meta(9, b"b", b"m");
    let b = TableBounds::of(&m);
    assert_eq!(b.smallest, b"b");
    assert_eq!(b.largest, b"m");
    assert_eq!(b.end, End::Inclusive);
    assert!(
        std::ptr::eq(b.smallest, m.smallest.as_slice())
            && std::ptr::eq(b.largest, m.largest.as_slice()),
        "TableBounds::of copies the record's keys"
    );
    for t in fixed_tables() {
        let owned = to_bounds(&t);
        let tb = owned.as_bounds();
        assert_eq!(tb.smallest, t.smallest.as_slice(), "{}", show_t(&t));
        assert_eq!(tb.largest, t.largest.as_slice(), "{}", show_t(&t));
        assert_eq!(tb.end, t.end, "{}", show_t(&t));
        match (t.end, owned.query_end()) {
            (End::Inclusive, QueryEnd::Inclusive(k)) | (End::Exclusive, QueryEnd::Exclusive(k)) => {
                assert_eq!(k, t.largest.as_slice(), "{}", show_t(&t))
            }
            (End::Unbounded, QueryEnd::Unbounded) => {}
            (end, got) => panic!("{}: query_end {got:?} for end {end:?}", show_t(&t)),
        }
    }
}

/// The level helpers on an empty level, and on keys at the edges of the
/// key space: the empty key and `FF` keys.
#[test]
fn fixed_level_edges() {
    let empty: [Syn; 0] = [];
    assert_eq!(level_check(&empty, sb), Ok(()));
    assert_eq!(level_find(&empty, sb, b"m"), None);
    assert!(level_overlapping(&empty, sb, b"", QueryEnd::Unbounded).is_empty());
    assert_eq!(next_after(&empty, sb, &to_bounds(&incl(b"a", b"b"))), 0);

    // The empty key: `["", ""]` and `["", 00)` hold only it.
    for t in [incl(b"", b""), excl(b"", b"\x00")] {
        assert!(sb(&t).contains(b""), "{}", show_t(&t));
        assert!(!sb(&t).contains(b"\x00"), "{}", show_t(&t));
        assert!(sb(&t).ends_before(b"\x00"), "{}", show_t(&t));
        assert!(!sb(&t).ends_before(b""), "{}", show_t(&t));
        let level = [t.clone(), incl(b"\x00", b"a")];
        assert_eq!(level_check(&level, sb), Ok(()), "{}", show(&level));
        assert_eq!(level_find(&level, sb, b""), Some(0), "{}", show(&level));
        assert_eq!(level_find(&level, sb, b"\x00"), Some(1), "{}", show(&level));
    }
    // FF keys.
    let ff = incl(b"\xff", FF3);
    assert!(sb(&ff).contains(FF3));
    assert!(sb(&ff).contains(b"\xff\xff"));
    assert!(!sb(&ff).contains(b"\xff\xff\xff\x00"));
    assert!(!sb(&ff).ends_before(FF3));
    assert!(sb(&ff).ends_before(b"\xff\xff\xff\x00"));
    let ffx = excl(b"\xff", FF3);
    assert!(!sb(&ffx).contains(FF3));
    assert!(sb(&ffx).contains(b"\xff\xff\x00"));
    assert!(sb(&ffx).ends_before(FF3));
    let level = [excl(b"a", b"\xff"), excl(b"\xff", FF3), unb(FF3)];
    assert_eq!(level_check(&level, sb), Ok(()), "{}", show(&level));
    assert_eq!(level_find(&level, sb, b"\xfe"), Some(0), "{}", show(&level));
    assert_eq!(level_find(&level, sb, b"\xff"), Some(1), "{}", show(&level));
    assert_eq!(level_find(&level, sb, FF3), Some(2), "{}", show(&level));
    assert_eq!(
        level_find(&level, sb, b"\xff\xff\xff\xff"),
        Some(2),
        "{}",
        show(&level)
    );
    assert_eq!(level_find(&level, sb, b"\x00"), None, "{}", show(&level));
    assert_eq!(
        level_overlapping(&level, sb, FF3, QueryEnd::Inclusive(FF3)),
        2..3,
        "{}",
        show(&level)
    );
    assert_eq!(
        level_overlapping(&level, sb, b"\xff", QueryEnd::Exclusive(FF3)),
        1..2,
        "{}",
        show(&level)
    );
    assert_eq!(
        level_overlapping(&level, sb, b"", QueryEnd::Unbounded),
        0..3,
        "{}",
        show(&level)
    );
    assert_eq!(
        next_after(&level, sb, &to_bounds(&level[0])),
        1,
        "{}",
        show(&level)
    );
    assert_eq!(
        next_after(&level, sb, &to_bounds(&level[1])),
        2,
        "{}",
        show(&level)
    );
    assert_eq!(
        next_after(&level, sb, &to_bounds(&level[2])),
        0,
        "{}",
        show(&level)
    );
}

// ---------------------------------------------------------------------------
// §4.2: the model over synthetic levels.
// ---------------------------------------------------------------------------

const SALT_LEVEL: u64 = 0x049c_0000_0000_0001;

fn expect_err(level: &[Syn], i: usize, what: &str, seed: u64, base: &[Syn]) {
    assert_eq!(
        level_check(level, sb),
        Err(i),
        "seed {seed}: {what} at table {i}: level {} (from {})",
        show(level),
        show(base)
    );
}

#[test]
fn model_level_check() {
    let u = universe();
    for seed in seeds() {
        let mut rng = SimRng::new(seed ^ SALT_LEVEL);
        let level = gen_level(&mut rng, &u);
        assert_level_shape(&level, &u, seed);
        assert_eq!(
            level_check(&level, sb),
            Ok(()),
            "seed {seed}: valid level rejected: {}",
            show(&level)
        );
        let n = level.len();
        if n >= 2 {
            let i = rng.below(n as u64 - 1) as usize;
            // Touches its neighbour at an inclusive end.
            let mut m = level.clone();
            m[i].end = End::Inclusive;
            m[i].largest = m[i + 1].smallest.clone();
            expect_err(
                &m,
                i,
                "touches its neighbour at an inclusive end",
                seed,
                &level,
            );
            // One key of overlap: the neighbour starts at this table's
            // greatest key.
            let mut m = level.clone();
            let top = u.iter().rfind(|k| holds(&level[i], k)).unwrap();
            m[i + 1].smallest = top.clone();
            expect_err(&m, i, "one key of overlap", seed, &level);
            // Two tables swapped.
            let mut m = level.clone();
            m.swap(i, i + 1);
            expect_err(&m, i, "two tables swapped", seed, &level);
            // An unbounded table that is not last.
            let mut m = level.clone();
            m[i].end = End::Unbounded;
            m[i].largest = Vec::new();
            expect_err(&m, i, "unbounded table not last", seed, &level);
        }
        // Each invalid table of §4.1, at any position (smallest kept or
        // raised, so the pair before stays in order).
        let i = rng.below(n as u64) as usize;
        let s = level[i].smallest.clone();
        let mut m = level.clone();
        m[i] = excl(&s, &s);
        expect_err(&m, i, "exclusive with smallest = largest", seed, &level);
        let mut m = level.clone();
        let mut raised = s.clone();
        raised.push(0x00);
        m[i] = incl(&raised, &s);
        expect_err(&m, i, "inclusive with smallest > largest", seed, &level);
        let mut m = level.clone();
        m[i] = Syn {
            smallest: s.clone(),
            largest: if level[i].largest.is_empty() {
                vec![0x61]
            } else {
                level[i].largest.clone()
            },
            end: End::Unbounded,
        };
        expect_err(&m, i, "unbounded with a non-empty largest", seed, &level);
    }
}

#[test]
fn model_level_find() {
    let u = universe();
    for seed in seeds() {
        let mut rng = SimRng::new(seed ^ SALT_LEVEL);
        let level = gen_level(&mut rng, &u);
        assert_level_shape(&level, &u, seed);
        for k in &u {
            let owners: Vec<usize> = (0..level.len()).filter(|&i| holds(&level[i], k)).collect();
            assert!(
                owners.len() <= 1,
                "seed {seed}: model: key {} in two tables",
                hex(k)
            );
            assert_eq!(
                level_find(&level, sb, k),
                owners.first().copied(),
                "seed {seed}: level_find({}) on level {}",
                hex(k),
                show(&level)
            );
        }
    }
}

#[test]
fn model_level_overlapping() {
    let u = universe();
    for seed in seeds() {
        let mut rng = SimRng::new(seed ^ SALT_LEVEL);
        let level = gen_level(&mut rng, &u);
        assert_level_shape(&level, &u, seed);
        let mut qs: Vec<Q> = [End::Inclusive, End::Exclusive, End::Unbounded]
            .into_iter()
            .map(|kind| gen_query(&mut rng, &u, true, kind))
            .collect();
        for _ in 0..64 {
            let kind = random_kind(&mut rng);
            let lo_empty = rng.chance(1, 8);
            qs.push(gen_query(&mut rng, &u, lo_empty, kind));
        }
        for q in &qs {
            let want: Vec<usize> = (0..level.len())
                .filter(|&i| u.iter().any(|k| holds(&level[i], k) && in_q(q, k)))
                .collect();
            if let (Some(&a), Some(&b)) = (want.first(), want.last()) {
                assert_eq!(b - a + 1, want.len(), "seed {seed}: model: not contiguous");
            }
            let got = level_overlapping(&level, sb, &q.lo, qe(q));
            let ctx = || format!("seed {seed}: query {} on level {}", show_q(q), show(&level));
            match (want.first(), want.last()) {
                (Some(&a), Some(&b)) => assert_eq!(got, a..b + 1, "{}", ctx()),
                _ => assert!(got.is_empty(), "{}: got {got:?}, want none", ctx()),
            }
            // The per-table predicate agrees with the oracle too.
            for (i, t) in level.iter().enumerate() {
                assert_eq!(
                    sb(t).overlaps(&q.lo, qe(q)),
                    want.contains(&i),
                    "{}: overlaps of table {i}",
                    ctx()
                );
            }
        }
    }
}

/// An empty query holds no key, so nothing overlaps it. `level_overlapping`
/// returns `0..0` (its `!hi.admits(lo)` guard: without it a level holding
/// `[a, z]` queried with `lo = m`, `hi = Exclusive(m)` returns that table),
/// and no table's `overlaps` holds.
#[test]
fn fixed_empty_queries() {
    let levels: [Vec<Syn>; 4] = [
        vec![incl(b"a", b"z")],
        vec![excl(b"a", b"z")],
        vec![unb(b"a")],
        vec![
            incl(b"a", b"f"),
            excl(b"g", b"m"),
            excl(b"m", b"q"),
            unb(b"r"),
        ],
    ];
    // (lo, hi): each is empty because `lo` is not before `hi`'s end.
    let empties: [(&[u8], QueryEnd<'_>, &str); 8] = [
        (b"m", QueryEnd::Exclusive(b"m"), "lo = hi, exclusive"),
        (b"m", QueryEnd::Exclusive(b"l"), "lo > hi, exclusive"),
        (b"m", QueryEnd::Inclusive(b"l"), "lo > hi, inclusive"),
        (b"m", QueryEnd::Exclusive(b""), "hi = '', exclusive"),
        (b"m", QueryEnd::Inclusive(b""), "hi = '', inclusive"),
        (
            b"\xff",
            QueryEnd::Exclusive(b"\xff"),
            "lo = hi = FF, exclusive",
        ),
        (FF3, QueryEnd::Exclusive(b"\xff\xff"), "FF keys, exclusive"),
        (b"b", QueryEnd::Inclusive(b"a"), "lo > hi, inside a table"),
    ];
    for level in &levels {
        for (lo, hi, what) in &empties {
            assert_eq!(
                level_overlapping(level, sb, lo, *hi),
                0..0,
                "{what}: query lo={} hi={hi:?} on level {}",
                hex(lo),
                show(level)
            );
            for (i, t) in level.iter().enumerate() {
                assert!(
                    !sb(t).overlaps(lo, *hi),
                    "{what}: table {i} overlaps empty query lo={} hi={hi:?} on level {}",
                    hex(lo),
                    show(level)
                );
            }
        }
    }
    // The nearest non-empty neighbours still find the table: the guard is not
    // a blanket reject.
    let one = [incl(b"a", b"z")];
    assert_eq!(
        level_overlapping(&one, sb, b"m", QueryEnd::Inclusive(b"m")),
        0..1
    );
    assert_eq!(
        level_overlapping(&one, sb, b"m", QueryEnd::Exclusive(b"m\x00")),
        0..1
    );
    assert_eq!(level_overlapping(&one, sb, b"m", QueryEnd::Unbounded), 0..1);
}

/// Arbitrary `lo` and `hi` of every end kind, empty and inverted queries
/// included (`gen_query` makes only non-empty ones), against the oracle
/// "some key of the universe lies in both the table and the query".
#[test]
fn model_level_overlapping_any_query() {
    let u = universe();
    for seed in seeds() {
        let mut rng = SimRng::new(seed ^ SALT_LEVEL ^ 0x0e);
        let level = gen_level(&mut rng, &u);
        assert_level_shape(&level, &u, seed);
        let mut empties = 0u32;
        for _ in 0..96 {
            let lo = u[rng.below(u.len() as u64) as usize].clone();
            let kind = random_kind(&mut rng);
            let hi = match kind {
                End::Unbounded => Vec::new(),
                // Any key, so about half are inverted; sometimes `hi = lo`.
                _ if rng.chance(1, 6) => lo.clone(),
                _ => u[rng.below(u.len() as u64) as usize].clone(),
            };
            let q = Q { lo, hi, kind };
            let want: Vec<usize> = (0..level.len())
                .filter(|&i| u.iter().any(|k| holds(&level[i], k) && in_q(&q, k)))
                .collect();
            if !u.iter().any(|k| in_q(&q, k)) {
                empties += 1;
                assert!(want.is_empty(), "seed {seed}: model: empty query matched");
            }
            let ctx = || {
                format!(
                    "seed {seed}: query {} on level {}",
                    show_q(&q),
                    show(&level)
                )
            };
            let got = level_overlapping(&level, sb, &q.lo, qe(&q));
            match (want.first(), want.last()) {
                (Some(&a), Some(&b)) => {
                    assert_eq!(b - a + 1, want.len(), "seed {seed}: model: not contiguous");
                    assert_eq!(got, a..b + 1, "{}", ctx());
                }
                _ => assert!(got.is_empty(), "{}: got {got:?}, want none", ctx()),
            }
            for (i, t) in level.iter().enumerate() {
                assert_eq!(
                    sb(t).overlaps(&q.lo, qe(&q)),
                    want.contains(&i),
                    "{}: overlaps of table {i}",
                    ctx()
                );
            }
        }
        // 96 draws, about a third empty each: a seed with none means the
        // generator broke.
        assert!(empties > 0, "seed {seed}: generator made no empty query");
    }
}

fn check_union(members: &[Syn], u: &[Vec<u8>], seed: u64, what: &str) {
    let ctx = || format!("seed {seed}: union of {what} {}", show(members));
    let got = Bounds::union(members.iter().map(sb)).unwrap_or_else(|| panic!("{}: None", ctx()));
    let got = of_bounds(&got);
    let min = members.iter().map(|t| &t.smallest).min().unwrap();
    assert_eq!(&got.smallest, min, "{}: smallest", ctx());
    let top = members.iter().max_by_key(|t| end_rank(t)).unwrap();
    assert_eq!(
        got.end,
        top.end,
        "{}: end kind, got {}",
        ctx(),
        show_t(&got)
    );
    if top.end != End::Unbounded {
        assert_eq!(got.largest, top.largest, "{}: largest", ctx());
    }
    assert!(valid(&got), "{}: invalid union {}", ctx(), show_t(&got));
    for t in members {
        for k in u {
            if holds(t, k) {
                assert!(
                    holds(&got, k),
                    "{}: {} misses {}",
                    ctx(),
                    show_t(&got),
                    hex(k)
                );
            }
        }
    }
}

#[test]
fn model_union() {
    let u = universe();
    for seed in seeds() {
        let mut rng = SimRng::new(seed ^ SALT_LEVEL);
        let level = gen_level(&mut rng, &u);
        assert_level_shape(&level, &u, seed);
        // A random non-empty subset of the level.
        let mut subset: Vec<Syn> = level.iter().filter(|_| rng.chance(1, 2)).cloned().collect();
        if subset.is_empty() {
            subset.push(level[rng.below(level.len() as u64) as usize].clone());
        }
        check_union(&subset, &u, seed, "level subset");
        // Free tables (overlapping, as L0's) over a few keys, to force ties.
        for _ in 0..8 {
            let n = 1 + rng.below(6) as usize;
            let bag: Vec<Syn> = (0..n).map(|_| gen_table(&mut rng, &u, 12)).collect();
            check_union(&bag, &u, seed, "free tables");
        }
    }
}

/// The compaction pointer (slice §4.2): after compacting table `i`,
/// `next_after` is `i + 1`, and 0 after the last; design 05 §3.4's case
/// (table `i` ends at `m` exclusive, table `i + 1` starts at `m`) included.
#[test]
fn model_pointer_visits_touching_neighbour() {
    // §3.4's fixed case: today's `smallest > m` would skip table 2.
    let level = [
        incl(b"\x00", b"\x00a"),
        excl(b"a", b"m"),
        incl(b"m", b"z"),
        incl(b"zz", b"zzz"),
    ];
    let p = to_bounds(&level[1]);
    assert_eq!(
        next_after(&level, sb, &p),
        2,
        "pointer {} on {}",
        show_t(&level[1]),
        show(&level)
    );
    // The compacted table has left the level: its neighbour is next.
    let after = [level[0].clone(), level[2].clone(), level[3].clone()];
    assert_eq!(
        next_after(&after, sb, &p),
        1,
        "pointer {} on {}",
        show_t(&level[1]),
        show(&after)
    );
    // An inclusive end at m does skip the table that starts at m.
    let p = to_bounds(&incl(b"a", b"m"));
    assert_eq!(
        next_after(&after, sb, &p),
        2,
        "inclusive pointer at m on {}",
        show(&after)
    );
    // An unbounded pointer ends before nothing: wrap.
    let p = to_bounds(&unb(b"a"));
    assert_eq!(
        next_after(&after, sb, &p),
        0,
        "unbounded pointer on {}",
        show(&after)
    );

    let u = universe();
    for seed in seeds() {
        let mut rng = SimRng::new(seed ^ SALT_LEVEL);
        let level = gen_level(&mut rng, &u);
        assert_level_shape(&level, &u, seed);
        let n = level.len();
        for i in 0..n {
            let p = to_bounds(&level[i]);
            let want = if i + 1 < n { i + 1 } else { 0 };
            assert_eq!(
                next_after(&level, sb, &p),
                want,
                "seed {seed}: pointer = table {i} {} on level {}",
                show_t(&level[i]),
                show(&level)
            );
            // The same pick once table i has left the level.
            let mut rest = level.clone();
            rest.remove(i);
            let want = if i < rest.len() { i } else { 0 };
            assert_eq!(
                next_after(&rest, sb, &p),
                want,
                "seed {seed}: pointer = table {i} {} on level {} without it",
                show_t(&level[i]),
                show(&rest)
            );
        }
        // Random pointers: the first table that every key of the pointer
        // is below; 0 when none.
        for _ in 0..32 {
            let pt = gen_table(&mut rng, &u, u.len());
            let want = (0..n)
                .find(|&j| {
                    !u.iter()
                        .any(|k| holds(&pt, k) && k.as_slice() >= level[j].smallest.as_slice())
                })
                .unwrap_or(0);
            assert_eq!(
                next_after(&level, sb, &to_bounds(&pt)),
                want,
                "seed {seed}: pointer {} on level {}",
                show_t(&pt),
                show(&level)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// §4.3: equivalence on today's bounds (tag 7, `Inclusive`).
// ---------------------------------------------------------------------------

fn meta(number: u64, smallest: &[u8], largest: &[u8]) -> TableMeta {
    TableMeta {
        number,
        size: 4096,
        smallest: smallest.to_vec(),
        largest: largest.to_vec(),
        min_seq: 1,
        max_seq: 1,
        entries: 1,
        nonce: number,
        store_uuid: [0; 16],
        origin_shard: 0,
        rd: None,
    }
}

fn of(m: &TableMeta) -> TableBounds<'_> {
    TableBounds::of(m)
}

fn show_m(level: &[TableMeta]) -> String {
    let parts: Vec<String> = level
        .iter()
        .map(|m| format!("[{}, {}]", hex(&m.smallest), hex(&m.largest)))
        .collect();
    parts.join(" ")
}

/// A sorted, disjoint tag 7 level.
fn gen_tag7_level(rng: &mut SimRng, u: &[Vec<u8>]) -> Vec<TableMeta> {
    let last = u.len() - 1;
    let n = 1 + rng.below(12) as usize;
    let mut out = Vec::new();
    let mut s = rng.below(8) as usize;
    for t in 0..n {
        let e = (s + rng.below(6) as usize).min(last);
        out.push(meta(t as u64 + 1, &u[s], &u[e]));
        s = e + 1 + rng.below(3) as usize;
        if s > last {
            break;
        }
    }
    out
}

/// A random tag 7 table; `smallest > largest` (a corrupt record) when
/// `inverted`.
fn gen_tag7_table(rng: &mut SimRng, u: &[Vec<u8>], number: u64, inverted: bool) -> TableMeta {
    let a = rng.below(u.len() as u64) as usize;
    let b = rng.below(u.len() as u64) as usize;
    let (lo, hi) = (a.min(b), a.max(b));
    if inverted && lo < hi {
        meta(number, &u[hi], &u[lo])
    } else {
        meta(number, &u[lo], &u[hi])
    }
}

/// Literal copies of the expressions the helpers replace (base `366e08c`).
mod today {
    use crate::manifest::TableMeta;

    /// `db.rs:1926`: a table's smallest key above its largest.
    pub fn inverted(t: &TableMeta) -> bool {
        t.smallest > t.largest
    }

    /// `db.rs:1937`: adjacent tables of a level overlap.
    pub fn neighbours_overlap(a: &TableMeta, b: &TableMeta) -> bool {
        a.largest >= b.smallest
    }

    /// `check_version`'s loops, `db.rs:1924-1945`, for one L1+ level.
    pub fn check(tables: &[TableMeta]) -> Result<(), usize> {
        for (i, t) in tables.iter().enumerate() {
            if t.smallest > t.largest {
                return Err(i);
            }
        }
        for (i, w) in tables.windows(2).enumerate() {
            if w[0].largest >= w[1].smallest {
                return Err(i);
            }
        }
        Ok(())
    }

    /// `level_table`, `db.rs:5661-5664` (and `lookup`'s copy, `db.rs:5748-5752`).
    pub fn level_table(level: &[TableMeta], key: &[u8]) -> Option<usize> {
        let ti = level.partition_point(|t| t.largest.as_slice() < key);
        level
            .get(ti)
            .filter(|t| t.smallest.as_slice() <= key)
            .map(|_| ti)
    }

    /// `in_range`, `db.rs:5766-5768`.
    pub fn in_range(t: &TableMeta, key: &[u8]) -> bool {
        t.smallest.as_slice() <= key && key <= t.largest.as_slice()
    }

    /// `LevelIter::seek`, `iter.rs:655-659`.
    pub fn seek(level: &[TableMeta], key: &[u8]) -> usize {
        level.partition_point(|t| t.largest.as_slice() < key)
    }

    /// `overlapping`'s filter, `compaction.rs:117-127`.
    pub fn overlaps(t: &TableMeta, smallest: &[u8], largest: &[u8]) -> bool {
        t.largest.as_slice() >= smallest && t.smallest.as_slice() <= largest
    }

    /// `overlapping`, `compaction.rs:117-127`, as indices.
    pub fn overlapping(level: &[TableMeta], smallest: &[u8], largest: &[u8]) -> Vec<usize> {
        (0..level.len())
            .filter(|&i| overlaps(&level[i], smallest, largest))
            .collect()
    }

    /// `key_range`, `compaction.rs:130-134`.
    pub fn key_range(tables: &[TableMeta]) -> Option<(Vec<u8>, Vec<u8>)> {
        let smallest = tables.iter().map(|t| &t.smallest).min()?;
        let largest = tables.iter().map(|t| &t.largest).max()?;
        Some((smallest.clone(), largest.clone()))
    }

    /// The pointer pick, `compaction.rs:191-197`.
    pub fn pointer_pick(tables: &[TableMeta], p: &[u8]) -> usize {
        tables
            .iter()
            .position(|t| t.smallest.as_slice() > p)
            .unwrap_or(0)
    }
}

#[test]
fn inclusive_equals_today() {
    let u = universe();
    for seed in seeds() {
        let mut rng = SimRng::new(seed ^ 0x049c_0000_0000_0007);

        // Per table and per pair, over loose tables (some corrupt).
        let loose: Vec<TableMeta> = (0..8)
            .map(|n| gen_tag7_table(&mut rng, &u, n + 1, corrupt_record(n)))
            .collect();
        for a in &loose {
            let ta = of(a);
            assert_eq!(
                ta.end,
                End::Inclusive,
                "seed {seed}: TableBounds::of is not inclusive"
            );
            assert_eq!(
                ta.is_valid(),
                !today::inverted(a),
                "seed {seed}: is_valid of {}",
                show_m(std::slice::from_ref(a))
            );
            for b in &loose {
                assert_eq!(
                    ta.before(&of(b)),
                    !today::neighbours_overlap(a, b),
                    "seed {seed}: before, {} then {}",
                    show_m(std::slice::from_ref(a)),
                    show_m(std::slice::from_ref(b))
                );
            }
        }
        let valid_loose: Vec<TableMeta> = loose
            .iter()
            .filter(|t| !today::inverted(t))
            .cloned()
            .collect();
        for t in &valid_loose {
            for k in &u {
                assert_eq!(
                    of(t).contains(k),
                    today::in_range(t, k),
                    "seed {seed}: contains({}) of {}",
                    hex(k),
                    show_m(std::slice::from_ref(t))
                );
            }
        }

        // check_version over a sorted level that may overlap.
        let mut sorted: Vec<TableMeta> = (0..1 + rng.below(8))
            .map(|n| {
                let corrupt = rng.chance(1, 10);
                gen_tag7_table(&mut rng, &u, n + 1, corrupt)
            })
            .collect();
        sorted.sort_by(|a, b| a.smallest.cmp(&b.smallest));
        let got = level_check(&sorted, of);
        let want = today::check(&sorted);
        if sorted.iter().all(|t| !today::inverted(t)) {
            assert_eq!(got, want, "seed {seed}: level_check of {}", show_m(&sorted));
        } else {
            assert!(
                got.is_err() && want.is_err(),
                "seed {seed}: level_check of {}",
                show_m(&sorted)
            );
        }

        // A disjoint level: placement, seek, overlap, union and the pointer.
        let level = gen_tag7_level(&mut rng, &u);
        assert_eq!(
            level_check(&level, of),
            Ok(()),
            "seed {seed}: {}",
            show_m(&level)
        );
        assert_eq!(
            today::check(&level),
            Ok(()),
            "seed {seed}: model level {}",
            show_m(&level)
        );
        for k in &u {
            let ctx = || format!("seed {seed}: key {} on level {}", hex(k), show_m(&level));
            assert_eq!(
                level_find(&level, of, k),
                today::level_table(&level, k),
                "{}: level_find",
                ctx()
            );
            assert_eq!(
                level.partition_point(|t| of(t).ends_before(k)),
                today::seek(&level, k),
                "{}: seek",
                ctx()
            );
            let p = Bounds {
                smallest: u[rng.below(u.len() as u64) as usize].clone().min(k.clone()),
                largest: k.clone(),
                end: End::Inclusive,
            };
            assert_eq!(
                next_after(&level, of, &p),
                today::pointer_pick(&level, k),
                "{}: pointer",
                ctx()
            );
        }
        for _ in 0..64 {
            let a = rng.below(u.len() as u64) as usize;
            let b = rng.below(u.len() as u64) as usize;
            let (lo, hi) = (&u[a.min(b)], &u[a.max(b)]);
            let ctx = || {
                format!(
                    "seed {seed}: range [{}, {}] on level {}",
                    hex(lo),
                    hex(hi),
                    show_m(&level)
                )
            };
            let want = today::overlapping(&level, lo, hi);
            let got: Vec<usize> =
                level_overlapping(&level, of, lo, QueryEnd::Inclusive(hi)).collect();
            assert_eq!(got, want, "{}: level_overlapping", ctx());
            for t in level.iter().chain(&valid_loose) {
                assert_eq!(
                    of(t).overlaps(lo, QueryEnd::Inclusive(hi)),
                    today::overlaps(t, lo, hi),
                    "{}: overlaps of {}",
                    ctx(),
                    show_m(std::slice::from_ref(t))
                );
            }
            // key_range over a random subset of tables that may overlap (L0).
            let pool: Vec<&TableMeta> = level.iter().chain(&valid_loose).collect();
            let subset: Vec<TableMeta> = pool
                .iter()
                .filter(|_| rng.chance(1, 3))
                .map(|t| (*t).clone())
                .collect();
            let got = Bounds::union(subset.iter().map(of));
            match today::key_range(&subset) {
                None => assert!(got.is_none(), "seed {seed}: union of no tables"),
                Some((s, l)) => {
                    let got = got.unwrap_or_else(|| panic!("seed {seed}: union None"));
                    assert_eq!(
                        (got.smallest.clone(), got.largest.clone(), got.end),
                        (s, l, End::Inclusive),
                        "seed {seed}: union of {}",
                        show_m(&subset)
                    );
                }
            }
        }
    }
}

/// Every third loose table is a corrupt record (`smallest > largest`).
fn corrupt_record(n: u64) -> bool {
    n % 3 == 2
}

// ---------------------------------------------------------------------------
// §4.4: canaries (`--cfg gluon_canary`).
// ---------------------------------------------------------------------------

/// `test` passes with nothing planted and fails with `c` planted.
#[cfg(gluon_canary)]
fn must_fail(c: crate::page::canary::Canary, name: &str, test: fn()) {
    use crate::page::canary;
    use std::panic::catch_unwind;
    canary::plant(None);
    test();
    canary::plant(Some(c));
    let r = catch_unwind(test);
    canary::plant(None);
    assert!(r.is_err(), "{c:?}: {name} passed with the bug planted");
}

/// `ExclusiveAsInclusive` must fail `touching_exclusive_neighbours` and the
/// model tests that go through `TableBounds` (`model_union` is not one:
/// the bug sits in `TableBounds`, and the union is `Bounds`'s; see the
/// report).
#[cfg(gluon_canary)]
#[test]
fn canary_exclusive_as_inclusive() {
    use crate::page::canary::Canary;
    let tests: [(&str, fn()); 5] = [
        (
            "fixed_touching_exclusive_neighbours",
            fixed_touching_exclusive_neighbours,
        ),
        ("model_level_check", model_level_check),
        ("model_level_find", model_level_find),
        ("model_level_overlapping", model_level_overlapping),
        (
            "model_pointer_visits_touching_neighbour",
            model_pointer_visits_touching_neighbour,
        ),
    ];
    for (name, test) in tests {
        must_fail(Canary::ExclusiveAsInclusive, name, test);
    }
}

/// `PointerSkipsTouching` must fail `pointer_visits_touching_neighbour`.
#[cfg(gluon_canary)]
#[test]
fn canary_pointer_skips_touching() {
    use crate::page::canary::Canary;
    must_fail(
        Canary::PointerSkipsTouching,
        "model_pointer_visits_touching_neighbour",
        model_pointer_visits_touching_neighbour,
    );
}
