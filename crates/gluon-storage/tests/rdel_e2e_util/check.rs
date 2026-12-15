//! Every read path against the model (slice 049d §4.2): `get`, `get_at`,
//! `multi_get`, `scan`, `scan_at`, and `DbIter` forward, reverse, with
//! random direction switches, `seek`, `seek_for_prev`, `seek_to_first` and
//! `seek_to_last`. Reverse must also equal reversed forward (design 05
//! §5.6). Every failure message names the read path, the key, `S` and the
//! caller's context (its seed and op index).

use gluon_storage::fs::SimRng;
use gluon_storage::key::Seq;
use gluon_storage::{Db, DbIter, IterOptions, Snapshot};

use super::model::{Model, Pairs, show};

/// Where a read happens: the latest state (`snap = None`, `seq` the
/// visible sequence) or a live snapshot.
#[derive(Clone, Copy)]
pub struct At<'a> {
    pub snap: Option<&'a Snapshot>,
    pub seq: Seq,
}

impl<'a> At<'a> {
    pub fn latest(db: &Db) -> At<'a> {
        At {
            snap: None,
            seq: db.snapshot().seq(),
        }
    }

    pub fn snap(s: &'a Snapshot) -> At<'a> {
        At {
            snap: Some(s),
            seq: s.seq(),
        }
    }

    fn name(&self) -> String {
        match self.snap {
            None => format!("latest S={}", self.seq),
            Some(_) => format!("snapshot S={}", self.seq),
        }
    }
}

pub fn diff(got: &Pairs, want: &Pairs) -> String {
    let n = got.len().min(want.len());
    for i in 0..n {
        if got[i] != want[i] {
            return format!(
                "first difference at {i}: got {} ({} B), want {} ({} B); {} got, {} wanted",
                show(&got[i].0),
                got[i].1.len(),
                show(&want[i].0),
                want[i].1.len(),
                got.len(),
                want.len()
            );
        }
    }
    match (got.get(n), want.get(n)) {
        (Some((k, _)), None) => format!(
            "extra key {} at {n} ({} got, {} wanted)",
            show(k),
            got.len(),
            want.len()
        ),
        (None, Some((k, _))) => format!(
            "missing key {} at {n} ({} got, {} wanted)",
            show(k),
            got.len(),
            want.len()
        ),
        _ => "equal".into(),
    }
}

#[track_caller]
pub fn assert_pairs(got: &Pairs, want: &Pairs, ctx: &str) {
    if got != want {
        panic!("{ctx}: {}", diff(got, want));
    }
}

/// `get` (latest) or `get_at` (snapshot) of every key.
#[track_caller]
pub fn gets(db: &Db, m: &Model, at: At<'_>, keys: &[Vec<u8>], ctx: &str) {
    for k in keys {
        let (path, got) = match at.snap {
            None => ("get", db.get(k)),
            Some(s) => ("get_at", db.get_at(s, k)),
        };
        let got =
            got.unwrap_or_else(|e| panic!("{ctx}: {path}({}) at {}: {e}", show(k), at.name()));
        let want = m.get(k, at.seq);
        if got != want {
            panic!(
                "{ctx}: {path}({}) at {}: got {:?}, want {:?} (point {:?}, cover {})",
                show(k),
                at.name(),
                got.as_deref().map(show),
                want.as_deref().map(show),
                m.point(k, at.seq).map(|(p, v)| (p, v.is_some())),
                m.cover(k, at.seq)
            );
        }
    }
}

/// `multi_get` of `keys` at the latest state.
#[track_caller]
pub fn multi_get(db: &Db, m: &Model, keys: &[Vec<u8>], ctx: &str) {
    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let s = db.snapshot().seq();
    let got = db
        .multi_get(&refs)
        .unwrap_or_else(|e| panic!("{ctx}: multi_get of {} keys at S={s}: {e}", keys.len()));
    assert_eq!(got.len(), keys.len(), "{ctx}: multi_get answer count");
    for (i, k) in keys.iter().enumerate() {
        let want = m.get(k, s);
        if got[i] != want {
            panic!(
                "{ctx}: multi_get({}) [{i} of {}] at S={s}: got {:?}, want {:?} (point {:?}, \
                 cover {})",
                show(k),
                keys.len(),
                got[i].as_deref().map(show),
                want.as_deref().map(show),
                m.point(k, s).map(|(p, v)| (p, v.is_some())),
                m.cover(k, s)
            );
        }
    }
}

/// `scan` (latest) or `scan_at` (snapshot) over `[lo, hi)`, at most
/// `limit`.
#[track_caller]
pub fn scan(db: &Db, m: &Model, at: At<'_>, lo: &[u8], hi: Option<&[u8]>, limit: usize, ctx: &str) {
    let (path, got) = match at.snap {
        None => ("scan", db.scan(lo, hi, limit)),
        Some(s) => ("scan_at", db.scan_at(s, lo, hi, limit)),
    };
    let what = format!(
        "{path}({}, {}, {limit}) at {}",
        show(lo),
        hi.map_or_else(|| "None".into(), show),
        at.name()
    );
    let got = got.unwrap_or_else(|e| panic!("{ctx}: {what}: {e}"));
    assert_pairs(
        &got,
        &m.scan(at.seq, lo, hi, limit),
        &format!("{ctx}: {what}"),
    );
}

fn iter_opts<'a>(at: At<'a>, lo: Option<&'a [u8]>, hi: Option<&'a [u8]>) -> IterOptions<'a> {
    let mut o = IterOptions::default();
    if let Some(s) = at.snap {
        o = o.snapshot(s);
    }
    o.lower_bound = lo;
    o.upper_bound = hi;
    o
}

/// A `DbIter` at `at`, or the test fails.
pub fn iter<'a>(
    db: &'a Db,
    at: At<'a>,
    lo: Option<&'a [u8]>,
    hi: Option<&'a [u8]>,
    ctx: &str,
) -> DbIter<'a> {
    db.iter(iter_opts(at, lo, hi))
        .unwrap_or_else(|e| panic!("{ctx}: Db::iter at {}: {e}", at.name()))
}

/// The whole forward walk.
pub fn walk_fwd(it: &mut DbIter<'_>, ctx: &str) -> Pairs {
    let mut out = Vec::new();
    it.seek_to_first()
        .unwrap_or_else(|e| panic!("{ctx}: seek_to_first: {e}"));
    while it.valid() {
        out.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
        it.next().unwrap_or_else(|e| panic!("{ctx}: next: {e}"));
    }
    out
}

/// The whole reverse walk, in key order.
pub fn walk_rev(it: &mut DbIter<'_>, ctx: &str) -> Pairs {
    let mut out = Vec::new();
    it.seek_to_last()
        .unwrap_or_else(|e| panic!("{ctx}: seek_to_last: {e}"));
    while it.valid() {
        out.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
        it.prev().unwrap_or_else(|e| panic!("{ctx}: prev: {e}"));
    }
    out.reverse();
    out
}

/// Forward and reverse walks within `[lo, hi)` equal the model, and each
/// other (reverse equals reversed forward, §5.6).
#[track_caller]
pub fn walks(db: &Db, m: &Model, at: At<'_>, lo: Option<&[u8]>, hi: Option<&[u8]>, ctx: &str) {
    let what = format!(
        "DbIter [{}, {}) at {}",
        lo.map_or_else(|| "-inf".into(), show),
        hi.map_or_else(|| "inf".into(), show),
        at.name()
    );
    let want = m.bounded(at.seq, lo, hi);
    let mut it = iter(db, at, lo, hi, ctx);
    let fwd = walk_fwd(&mut it, &format!("{ctx}: {what} forward"));
    let rev = walk_rev(&mut it, &format!("{ctx}: {what} reverse"));
    assert_pairs(&fwd, &want, &format!("{ctx}: {what} forward"));
    assert_pairs(&rev, &want, &format!("{ctx}: {what} reverse"));
    assert_pairs(
        &rev,
        &fwd,
        &format!("{ctx}: {what}: reverse vs reversed forward"),
    );
}

// ---------------------------------------------------------------------------
// A model cursor (as 048b's `rev_util::ModelCursor`)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MPos {
    Unpositioned,
    At(usize),
    Invalid,
}

#[derive(Debug, Clone)]
pub struct Cursor {
    pub want: Pairs,
    pub lo: Option<Vec<u8>>,
    pub pos: MPos,
}

impl Cursor {
    pub fn new(want: Pairs, lo: Option<Vec<u8>>) -> Cursor {
        Cursor {
            want,
            lo,
            pos: MPos::Unpositioned,
        }
    }

    fn at(&self, i: Option<usize>) -> MPos {
        match i {
            Some(i) if i < self.want.len() => MPos::At(i),
            _ => MPos::Invalid,
        }
    }

    pub fn current(&self) -> Option<&(Vec<u8>, Vec<u8>)> {
        match self.pos {
            MPos::At(i) => self.want.get(i),
            _ => None,
        }
    }

    #[track_caller]
    pub fn check(&self, it: &DbIter<'_>, ctx: &str) {
        match self.current() {
            Some((k, v)) => {
                assert!(
                    it.key() == Some(k.as_slice()) && it.value() == Some(v.as_slice()),
                    "{ctx}: at {:?} ({} B), want {} ({} B) ({:?} of {})",
                    it.key().map(show),
                    it.value().map_or(0, <[u8]>::len),
                    show(k),
                    v.len(),
                    self.pos,
                    self.want.len()
                );
            }
            None => assert!(
                !it.valid(),
                "{ctx}: valid at {:?}, want invalid ({:?})",
                it.key().map(show),
                self.pos
            ),
        }
    }
}

/// One positioning or stepping call.
#[derive(Debug, Clone)]
pub enum Step {
    Seek(Vec<u8>),
    SeekForPrev(Vec<u8>),
    SeekToFirst,
    SeekToLast,
    Next,
    Prev,
}

impl Step {
    pub fn name(&self) -> String {
        match self {
            Step::Seek(k) => format!("seek {}", show(k)),
            Step::SeekForPrev(k) => format!("seek_for_prev {}", show(k)),
            Step::SeekToFirst => "seek_to_first".into(),
            Step::SeekToLast => "seek_to_last".into(),
            Step::Next => "next".into(),
            Step::Prev => "prev".into(),
        }
    }

    #[track_caller]
    pub fn apply(&self, it: &mut DbIter<'_>, c: &mut Cursor, ctx: &str) {
        let r = match self {
            Step::Seek(k) => {
                let t = match &c.lo {
                    Some(lo) if lo.as_slice() > k.as_slice() => lo.clone(),
                    _ => k.clone(),
                };
                let i = c.want.partition_point(|(w, _)| *w < t);
                c.pos = c.at(Some(i));
                it.seek(k)
            }
            Step::SeekForPrev(k) => {
                let i = c.want.partition_point(|(w, _)| w <= k);
                c.pos = c.at(i.checked_sub(1));
                it.seek_for_prev(k)
            }
            Step::SeekToFirst => {
                c.pos = c.at(Some(0));
                it.seek_to_first()
            }
            Step::SeekToLast => {
                c.pos = c.at(c.want.len().checked_sub(1));
                it.seek_to_last()
            }
            Step::Next => {
                if let MPos::At(i) = c.pos {
                    c.pos = c.at(Some(i + 1));
                }
                it.next()
            }
            Step::Prev => {
                if let MPos::At(i) = c.pos {
                    c.pos = c.at(i.checked_sub(1));
                }
                it.prev()
            }
        };
        let what = self.name();
        if let Err(e) = r {
            panic!("{ctx}: {what}: {e}");
        }
        c.check(it, &format!("{ctx}: after {what}"));
    }
}

/// A probe key from `pool`, or a random short key.
pub fn probe(rng: &mut SimRng, pool: &[Vec<u8>]) -> Vec<u8> {
    if pool.is_empty() || rng.chance(1, 4) {
        let n = rng.below(10) as usize;
        const A: [u8; 5] = [0x00, b'a', b'k', b'm', 0xFF];
        (0..n).map(|_| A[rng.below(5) as usize]).collect()
    } else {
        pool[rng.below(pool.len() as u64) as usize].clone()
    }
}

/// Random bounds from `pool`, `lo < hi` when both are set.
pub fn rand_bounds(rng: &mut SimRng, pool: &[Vec<u8>]) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    let mut lo = rng.chance(1, 3).then(|| probe(rng, pool));
    let mut hi = rng.chance(1, 3).then(|| probe(rng, pool));
    if let (Some(l), Some(h)) = (&lo, &hi)
        && l >= h
    {
        if rng.chance(1, 2) {
            lo = None;
        } else {
            hi = None;
        }
    }
    (lo, hi)
}

/// A random walk of `steps` positioning and stepping calls with direction
/// switches, checked after each against the model.
#[track_caller]
pub fn random_walk(
    db: &Db,
    m: &Model,
    at: At<'_>,
    pool: &[Vec<u8>],
    rng: &mut SimRng,
    steps: usize,
    ctx: &str,
) {
    let (lo, hi) = rand_bounds(rng, pool);
    let what = format!(
        "{ctx}: DbIter walk [{}, {}) at {}",
        lo.as_deref().map_or_else(|| "-inf".into(), show),
        hi.as_deref().map_or_else(|| "inf".into(), show),
        at.name()
    );
    let mut it = iter(db, at, lo.as_deref(), hi.as_deref(), &what);
    let mut c = Cursor::new(m.bounded(at.seq, lo.as_deref(), hi.as_deref()), lo.clone());
    let mut trail: Vec<String> = Vec::new();
    for i in 0..steps {
        let step = match rng.below(12) {
            0 => Step::Seek(probe(rng, pool)),
            1 => Step::SeekForPrev(probe(rng, pool)),
            2 => Step::SeekToFirst,
            3 => Step::SeekToLast,
            4..=7 => Step::Next,
            _ => Step::Prev,
        };
        trail.push(step.name());
        let tail = trail[trail.len().saturating_sub(6)..].join(", ");
        step.apply(&mut it, &mut c, &format!("{what}: step {i} (last: {tail})"));
    }
}

/// Every read path at `at` against the model: gets, scans with random
/// bounds and limits, whole walks both ways, and a random walk.
/// `multi_get` runs only at the latest state (it has no snapshot form).
#[track_caller]
pub fn all(db: &Db, m: &Model, at: At<'_>, pool: &[Vec<u8>], rng: &mut SimRng, ctx: &str) {
    let mut keys: Vec<Vec<u8>> = (0..24).map(|_| probe(rng, pool)).collect();
    keys.push(Vec::new());
    keys.push(vec![0xFF; 16]);
    gets(db, m, at, &keys, ctx);
    if at.snap.is_none() {
        multi_get(db, m, &keys, ctx);
    }
    for _ in 0..3 {
        let (lo, hi) = rand_bounds(rng, pool);
        let limit = match rng.below(4) {
            0 => 1,
            1 => 16,
            2 => 100,
            _ => usize::MAX,
        };
        scan(
            db,
            m,
            at,
            lo.as_deref().unwrap_or(b""),
            hi.as_deref(),
            limit,
            ctx,
        );
    }
    let (lo, hi) = rand_bounds(rng, pool);
    walks(db, m, at, lo.as_deref(), hi.as_deref(), ctx);
    random_walk(db, m, at, pool, rng, 24, ctx);
}

/// The fixed full check: every model key and range edge by `get` (or
/// `get_at`), `multi_get` at the latest state, the whole scan, and both
/// whole walks.
#[track_caller]
pub fn full(db: &Db, m: &Model, at: At<'_>, ctx: &str) {
    let mut keys: Vec<Vec<u8>> = m.keys().cloned().collect();
    for r in m.ranges() {
        keys.push(r.start.clone());
        if let Some(e) = &r.end {
            keys.push(e.clone());
        }
    }
    keys.sort();
    keys.dedup();
    gets(db, m, at, &keys, ctx);
    if at.snap.is_none() {
        multi_get(db, m, &keys, ctx);
    }
    scan(db, m, at, b"", None, usize::MAX, ctx);
    walks(db, m, at, None, None, ctx);
}
