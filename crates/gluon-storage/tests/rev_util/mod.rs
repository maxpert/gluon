//! Slice 048b (`the design notes`): shared
//! helpers for `tests/rev_*.rs`.
//!
//! Every file that includes this module declares `mod bg_util; mod
//! iter_util; mod rev_util;` (048a's helpers: the store options, the
//! versioned model `VModel`, `walk_all`, the hang guard).
//!
//! # The interface under test (this red commit)
//!
//! ```text
//! DbIter::{seek_to_last, seek_for_prev(key), prev}            (public, §2)
//! Table2Iter::{prev, seek_for_prev(key), seek_to_last}         (public, §2)
//! page::canary::Canary::{RevKeepsOldest, RevIgnoresContPrev, RevMergeIgnoresSeq,
//!     RevSwitchNoSkip, RevSpanStartsAtGroup, RevSkipsContCheck, MemRevInclusive}
//!                                                              (--cfg gluon_canary)
//! ```
//!
//! # The model cursor ([`ModelCursor`])
//!
//! The spec's semantics (§2), over the sorted live pairs at the
//! iterator's seq within its bounds `[lower, upper)`:
//!
//! - `seek(k)`: the first pair `>= max(k, lower)`; `seek_to_first`: the
//!   first pair.
//! - `seek_for_prev(k)`: the last pair `<= k` (so `k >= upper` lands on
//!   the last pair `< upper`, and a result below `lower` is none);
//!   `seek_to_last`: the last pair.
//! - `next` / `prev`: one pair on; past either end the iterator is
//!   invalid. On an unpositioned or invalid iterator both are `Ok` and it
//!   stays invalid (§2: "On an unpositioned or exhausted iterator: Ok,
//!   still invalid"; an iterator that ran off either end is exhausted).
//! - A direction switch (`next` after `prev`, `prev` after `next`, either
//!   right after a seek of either kind) moves exactly one pair, as on this
//!   cursor.
//!
//! # Readings of the spec these helpers fix
//!
//! - **Exhausted, then the other direction.** RocksDB leaves `Next` on an
//!   invalid iterator undefined. Here §2's "On an unpositioned or
//!   exhausted iterator: Ok, still invalid" is read for both `next` and
//!   `prev`, whichever end the iterator ran off: an invalid iterator stays
//!   invalid until a seek.

#![allow(dead_code)]

pub mod named;

use std::ops::Bound;

use gluon_storage::DbIter;
use gluon_storage::fs::SimRng;
use gluon_storage::key::Seq;

use crate::iter_util::{Pairs, VModel, show};

// ---------------------------------------------------------------------------
// Walking an iterator in reverse

/// Every pair from the iterator's position back to its start, by `prev`,
/// in the order visited (descending).
pub fn rest_rev(it: &mut DbIter<'_>) -> gluon_storage::Result<Pairs> {
    let mut out = Vec::new();
    while it.valid() {
        let k = it.key().expect("a valid iterator has a key").to_vec();
        let v = it.value().expect("a valid iterator has a value").to_vec();
        out.push((k, v));
        it.prev()?;
    }
    assert!(
        it.key().is_none() && it.value().is_none(),
        "key and value are None when invalid"
    );
    Ok(out)
}

/// `seek_to_last`, then every pair back to the start (descending).
pub fn walk_rev_all(it: &mut DbIter<'_>) -> gluon_storage::Result<Pairs> {
    it.seek_to_last()?;
    rest_rev(it)
}

/// `pairs` in reverse order.
pub fn reversed(pairs: &Pairs) -> Pairs {
    pairs.iter().rev().cloned().collect()
}

/// The model at `seq` with `lo <= key < hi`.
pub fn bounded(vm: &VModel, seq: Seq, lo: Option<&[u8]>, hi: Option<&[u8]>) -> Pairs {
    let lo_b = lo.map_or(Bound::Unbounded, Bound::Included);
    let hi_b = hi.map_or(Bound::Unbounded, Bound::Excluded);
    vm.at(seq)
        .range::<[u8], _>((lo_b, hi_b))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

// ---------------------------------------------------------------------------
// The model cursor

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MPos {
    Unpositioned,
    At(usize),
    /// Ran off either end (or a seek found nothing).
    Invalid,
}

/// A cursor over the live pairs an iterator must see (see the module
/// docs).
#[derive(Debug, Clone)]
pub struct ModelCursor {
    /// The live pairs at the iterator's seq within its bounds, sorted.
    pub want: Pairs,
    pub lo: Option<Vec<u8>>,
    pub pos: MPos,
}

impl ModelCursor {
    pub fn new(want: Pairs, lo: Option<Vec<u8>>) -> ModelCursor {
        ModelCursor {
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

    pub fn seek(&mut self, k: &[u8]) {
        let target = match &self.lo {
            Some(lo) if lo.as_slice() > k => lo.as_slice(),
            _ => k,
        };
        let i = self.want.partition_point(|(wk, _)| wk.as_slice() < target);
        self.pos = self.at(Some(i));
    }

    pub fn seek_for_prev(&mut self, k: &[u8]) {
        let i = self.want.partition_point(|(wk, _)| wk.as_slice() <= k);
        self.pos = self.at(i.checked_sub(1));
    }

    pub fn seek_to_first(&mut self) {
        self.pos = self.at(Some(0));
    }

    pub fn seek_to_last(&mut self) {
        self.pos = self.at(self.want.len().checked_sub(1));
    }

    pub fn next(&mut self) {
        if let MPos::At(i) = self.pos {
            self.pos = self.at(Some(i + 1));
        }
    }

    pub fn prev(&mut self) {
        if let MPos::At(i) = self.pos {
            self.pos = self.at(i.checked_sub(1));
        }
    }

    /// The pair the iterator must be on, if any.
    pub fn current(&self) -> Option<&(Vec<u8>, Vec<u8>)> {
        match self.pos {
            MPos::At(i) => self.want.get(i),
            _ => None,
        }
    }

    /// Asserts the iterator shows exactly what this cursor does.
    #[track_caller]
    pub fn check(&self, it: &DbIter<'_>, ctx: &str) {
        match self.current() {
            Some((k, v)) => {
                assert!(
                    it.valid(),
                    "{ctx}: invalid, want {} ({:?} of {})",
                    show(k),
                    self.pos,
                    self.want.len()
                );
                assert!(
                    it.key() == Some(k.as_slice()),
                    "{ctx}: key {:?}, want {} ({:?} of {})",
                    it.key().map(show),
                    show(k),
                    self.pos,
                    self.want.len()
                );
                assert!(
                    it.value() == Some(v.as_slice()),
                    "{ctx}: value of {} is {:?} B, want {} B",
                    show(k),
                    it.value().map(<[u8]>::len),
                    v.len()
                );
            }
            None => {
                assert!(
                    !it.valid(),
                    "{ctx}: valid at {:?}, want invalid ({:?})",
                    it.key().map(show),
                    self.pos
                );
                assert_eq!(it.key(), None, "{ctx}: key when invalid");
                assert_eq!(it.value(), None, "{ctx}: value when invalid");
            }
        }
    }
}

/// One positioning or stepping call, on the iterator and the cursor
/// alike.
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
    /// Applies the step to both, then checks the iterator against the
    /// cursor. Any error fails the caller (`ctx`).
    #[track_caller]
    pub fn apply(&self, it: &mut DbIter<'_>, m: &mut ModelCursor, ctx: &str) {
        let r = match self {
            Step::Seek(k) => {
                m.seek(k);
                it.seek(k)
            }
            Step::SeekForPrev(k) => {
                m.seek_for_prev(k);
                it.seek_for_prev(k)
            }
            Step::SeekToFirst => {
                m.seek_to_first();
                it.seek_to_first()
            }
            Step::SeekToLast => {
                m.seek_to_last();
                it.seek_to_last()
            }
            Step::Next => {
                m.next();
                it.next()
            }
            Step::Prev => {
                m.prev();
                it.prev()
            }
        };
        let what = self.name();
        if let Err(e) = r {
            panic!("{ctx}: {what}: {e}");
        }
        m.check(it, &format!("{ctx}: after {what}"));
    }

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
}

// ---------------------------------------------------------------------------
// Keys and values (048a's `iter_diff` universe)

pub fn rand_bytes(rng: &mut SimRng, n: usize, alphabet: &[u8]) -> Vec<u8> {
    (0..n)
        .map(|_| alphabet[rng.below(alphabet.len() as u64) as usize])
        .collect()
}

/// The keys a seed draws from: the empty key; short keys over a small
/// alphabet with `00` and `FF`; families that tie on 8 and 16 bytes; `FF`
/// runs; 1,024-byte keys; the hot key.
pub fn universe(rng: &mut SimRng) -> Vec<Vec<u8>> {
    const ALPHA: &[u8] = &[0x00, 0x01, b'a', b'b', b'm', 0xFE, 0xFF];
    let mut u = vec![
        Vec::new(),
        vec![0x00],
        vec![0xFF],
        vec![0xFF; 8],
        vec![0xFF; 24],
    ];
    for _ in 0..60 {
        let n = 1 + rng.below(24) as usize;
        u.push(rand_bytes(rng, n, ALPHA));
    }
    for tie in [8usize, 16] {
        let head = rand_bytes(rng, tie, ALPHA);
        for _ in 0..12 {
            let mut k = head.clone();
            let n = rng.below(9) as usize;
            k.extend(rand_bytes(rng, n, ALPHA));
            u.push(k);
        }
    }
    for last in [0x00u8, 0x7F, 0xFE, 0xFF] {
        let mut k = vec![0xFF; 1024];
        k[1023] = last;
        u.push(k);
        let mut k = vec![b'L'; 1024];
        k[1023] = last;
        u.push(k);
    }
    u.push(hot_key());
    u.sort();
    u.dedup();
    u
}

pub fn hot_key() -> Vec<u8> {
    b"hot/key/with/many/versions".to_vec()
}

/// A value: empty, inline (1..=100 B), inline or run at the default
/// `C` = 512 (300..1,800 B), or large (65,537 B).
pub fn rand_value(rng: &mut SimRng) -> Vec<u8> {
    let n = match rng.below(40) {
        0 => 0,
        1 => 65_537,
        2..=6 => 300 + rng.below(1500) as usize,
        _ => 1 + rng.below(100) as usize,
    };
    let b = rng.next_u64() as u8;
    (0..n).map(|i| b.wrapping_add(i as u8)).collect()
}

/// A probe key: from the universe, or a random short key that is likely
/// absent (between, before or past the universe's keys).
pub fn probe(rng: &mut SimRng, u: &[Vec<u8>]) -> Vec<u8> {
    if rng.chance(1, 4) {
        let n = rng.below(26) as usize;
        rand_bytes(rng, n, &[0x00, b'a', b'h', 0xFF])
    } else {
        u[rng.below(u.len() as u64) as usize].clone()
    }
}

/// Random bounds `[lo, hi)` from probes, `lo < hi` when both are set.
pub fn rand_bounds(rng: &mut SimRng, u: &[Vec<u8>]) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    let mut lo = rng.chance(1, 3).then(|| probe(rng, u));
    let mut hi = rng.chance(1, 3).then(|| probe(rng, u));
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
