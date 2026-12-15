//! Slice 049a (`the design notes`): shared
//! helpers for `tests/rdel_fmt_*.rs`.
//!
//! - [`section`]: the reference encoder of the range-tombstone section, the
//!   footer's `rd_*` fields and entry-free tables, over g3a's reference
//!   table writer (decision 1: `[filter][section][index][footer]`).
//! - [`tag8`]: the reference encoder of manifest tag 8 (self-contained).
//! - [`op3`]: the reference encoder of batch op 3 (self-contained).
//! - [`store`]: engine stores holding hand-built tables, added by a
//!   hand-written manifest edit.
//! - [`named`]: the named tests the canaries of §4.8 must fail.
//!
//! Every binary that includes this module also includes `g1_util`,
//! `g2_util`, `g3a_util`, `g3b_util` and `rdel_util` (049b's generators,
//! read-only).
//!
//! # The interface under test (this red commit)
//!
//! ```text
//! batch:    WriteBatch::delete_range(start, Option<end>) -> &mut Self
//! table2:   Footer { .., rd: Option<FooterRd> }, FooterRd { pages, fragments, seqs,
//!           min_seq, max_seq, key_bytes }, PAGE_TYPE_RANGE_DEL = 9,
//!           Table2Builder::range_dels(Arc<FragList>) -> Result<()>,
//!           Table2Meta { .., range_dels: Option<Arc<FragList>> },
//!           Table2::range_dels() -> Option<&Arc<FragList>>,
//!           extended_bounds(&Footer, Option<&FragList>) -> (Vec<u8>, Vec<u8>, u8)
//! manifest: TableMeta { .., rd: Option<TableRd> }, TableRd { bound_flags, fragments,
//!           min_seq, max_seq, covered }
//! page:     canary::Canary::{RdSkipsManifestMatch, RdAcceptsEqualTouching,
//!           RdLastSeqPointOnly, RdChargeAfterDecode}
//! ```
//!
//! **Seeds:** `GLUON_RDEL_SEEDS` sets the count, `GLUON_RDEL_SEED=n` replays
//! one (049b's `rdel_util::seeds_or`). Every failure names its seed.
//!
//! **Reads of covered keys.** No engine-level read here asserts on a key a
//! fragment covers: engine fixtures place fragments in the gaps between
//! point keys ([`uncovering`]). Table-level reads (`Table2::get`,
//! `Table2Iter`) are raw entry reads (design 05 §5.2 consults a table's
//! fragments above its point lookup), so they assert on every entry.

#![allow(dead_code, unused_imports)]

pub mod named;
pub mod op3;
pub mod section;
pub mod store;
pub mod tag8;

use gluon_storage::fs::SimRng;
use gluon_storage::key::{MAX_SEQ, Seq};
use gluon_storage::range_del::FragList;

pub use crate::rdel_util::oracle::{Frag, canon};
pub use crate::rdel_util::{for_each_seed, frags_of, seeds_or};

use crate::g1_util::{Kind, Model, SHAPES, random_model};

/// The seeds of the seeded tests: default 50 (10 in debug builds).
pub fn seeds() -> Vec<u64> {
    seeds_or(50)
}

/// A fragment `[s, e)` with `seqs` (newest first).
pub fn fr(s: &[u8], e: Option<&[u8]>, seqs: &[Seq]) -> Frag {
    Frag {
        start: s.to_vec(),
        end: e.map(<[u8]>::to_vec),
        seqs: seqs.to_vec(),
    }
}

/// The list of `frags` as a `FragList` (049b's builder, exact totals).
pub fn list(frags: &[Frag]) -> FragList {
    crate::rdel_util::build(frags)
}

/// Whether `frags` is canonical (design 05 §2.2) on plain data: sorted,
/// non-overlapping, only the last unbounded, starts below ends, lists
/// strictly descending and non-empty, touching fragments with different
/// lists.
pub fn is_canonical(frags: &[Frag]) -> bool {
    let n = frags.len();
    frags.iter().enumerate().all(|(i, f)| {
        let ok_end = match &f.end {
            None => i + 1 == n,
            Some(e) => f.start < *e,
        };
        let ok_seqs = !f.seqs.is_empty()
            && f.seqs.windows(2).all(|w| w[0] > w[1])
            && f.seqs.iter().all(|&s| (1..=MAX_SEQ).contains(&s));
        let ok_next = frags.get(i + 1).is_none_or(|g| {
            f.end.as_ref().is_some_and(|e| *e <= g.start)
                && !(f.end.as_ref() == Some(&g.start) && f.seqs == g.seqs)
        });
        ok_end && ok_seqs && ok_next
    })
}

const ALPHA: [u8; 6] = [0x00, 0x61, 0x62, 0x7F, 0x80, 0xFF];

/// A random key: lengths 0 to 1,024 (mostly short, some at 1,000 or more),
/// bytes over a small alphabet so keys share prefixes.
pub fn rand_key(rng: &mut SimRng) -> Vec<u8> {
    let len = match rng.below(100) {
        0..=89 => rng.below(25) as usize,
        90..=97 => 25 + rng.below(176) as usize,
        _ => 1000 + rng.below(25) as usize,
    };
    let mut k: Vec<u8> = (0..len)
        .map(|_| ALPHA[rng.below(ALPHA.len() as u64) as usize])
        .collect();
    if rng.chance(1, 20) {
        k = vec![0xFF; len];
    }
    k
}

/// A strictly descending list of `n` sequences in `[lo, hi]`.
fn rand_seqs(rng: &mut SimRng, n: usize, lo: Seq, hi: Seq) -> Vec<Seq> {
    let mut v: Vec<Seq> = Vec::with_capacity(n);
    while v.len() < n {
        let s = lo + rng.below(hi - lo + 1);
        if !v.contains(&s) {
            v.push(s);
        }
    }
    v.sort_unstable_by(|a, b| b.cmp(a));
    v
}

/// A canonical list of 1 to `max_frags` fragments (key lengths 0 to 1,024;
/// lists of 1 to 16 sequences; one seed in four with sequences up to
/// `MAX_SEQ`; one list in four ending unbounded), built from sorted
/// distinct boundaries over 049b's key pool and random keys.
pub fn rand_list(rng: &mut SimRng, max_frags: usize) -> Vec<Frag> {
    let target = match rng.below(4) {
        0 => 1 + rng.below(16.min(max_frags as u64)) as usize,
        1 => 1 + rng.below(200.min(max_frags as u64)) as usize,
        _ => 1 + rng.below(max_frags as u64) as usize,
    };
    let mut keys = crate::rdel_util::gens::pool(rng);
    while keys.len() < 2 * target + 2 {
        keys.push(rand_key(rng));
        if keys.len() >= 2 * target + 2 {
            keys.sort();
            keys.dedup();
        }
    }
    keys.sort();
    keys.dedup();
    let (lo, hi) = if rng.chance(1, 4) {
        (MAX_SEQ - 200_000, MAX_SEQ)
    } else {
        let lo = 1 + rng.below(1 << 30);
        (lo, lo + 100_000)
    };
    let unbounded_last = rng.chance(1, 4);
    let mut out: Vec<Frag> = Vec::new();
    let mut i = rng.below(3) as usize;
    while out.len() < target && i + 1 < keys.len() {
        let n = match rng.below(100) {
            0..=59 => 1,
            60..=84 => 2 + rng.below(3) as usize,
            _ => 5 + rng.below(12) as usize,
        };
        let seqs = rand_seqs(rng, n, lo, hi);
        out.push(Frag {
            start: keys[i].clone(),
            end: Some(keys[i + 1].clone()),
            seqs,
        });
        // Touching (the next starts at this end) or after a gap.
        i += if rng.chance(1, 2) {
            1
        } else {
            2 + rng.below(3) as usize
        };
    }
    if unbounded_last && let Some(l) = out.last_mut() {
        l.end = None;
    }
    let out = canon(out);
    assert!(is_canonical(&out), "test bug: rand_list is not canonical");
    out
}

/// `frags` without every fragment that holds a key of `model`; when none
/// is left, one fragment after the model's last key. (Engine fixtures:
/// no read asserts on a covered key.)
pub fn uncovering(frags: &[Frag], model: &Model) -> Vec<Frag> {
    let covers = |f: &Frag| {
        model
            .0
            .keys()
            .any(|k| crate::rdel_util::oracle::contains(&f.start, f.end.as_deref(), k))
    };
    let mut v: Vec<Frag> = frags.iter().filter(|f| !covers(f)).cloned().collect();
    if v.is_empty() {
        let mut s = model.0.keys().last().cloned().unwrap_or_default();
        s.push(0x00);
        let mut e = s.clone();
        e.push(0x01);
        v.push(fr(&s, Some(&e), &[7]));
    }
    v
}

/// A random point model of `keys` keys (0: empty), G1's shapes.
pub fn rand_model(seed: u64, keys: u64) -> Model {
    if keys == 0 {
        return Model::default();
    }
    let shape = SHAPES[(seed % SHAPES.len() as u64) as usize];
    random_model(seed, shape, keys, 0, 0, false)
}

/// The golden entries `E200`: keys `k0000` to `k0199`, 16-byte values,
/// sequences 1,000 to 1,199.
pub fn e200() -> Model {
    let mut m = Model::default();
    for i in 0..200u64 {
        let k = format!("k{i:04}");
        let v = format!("value-{i:010}");
        assert_eq!(v.len(), 16);
        m.put(k.as_bytes(), 1000 + i, Kind::Value, v.as_bytes());
    }
    m
}

/// Short printable form of a key.
pub fn show(k: &[u8]) -> String {
    crate::rdel_util::oracle::show(k)
}
