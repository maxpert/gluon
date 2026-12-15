//! The model of slice 049d §4 (`the design notes`):
//! every write is kept as `(op, seq)`. The answer for `k` at `S` is the
//! newest point version or covering range op at or below `S`; it is absent
//! when that is a tombstone of either kind (design 05 §1.1). It shares no
//! code with `range_del`: a range op is a plain `(start, end, seq)` and
//! `cover` is a scan.
//!
//! The latest state is also kept materialised (`latest`), updated by every
//! op, so reads at the newest sequence cost a map lookup even after tens of
//! thousands of range deletes (§4.1's queue).

use std::collections::BTreeMap;
use std::ops::Bound;

use gluon_storage::key::Seq;

/// Key-value pairs in key order.
pub type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

/// One op of a batch.
#[derive(Clone, PartialEq, Eq)]
pub enum Op {
    Put(Vec<u8>, Vec<u8>),
    Del(Vec<u8>),
    /// `[start, end)`; `None` is no upper bound.
    Range(Vec<u8>, Option<Vec<u8>>),
}

impl std::fmt::Debug for Op {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Op::Put(k, v) => write!(f, "put({}, {} B)", show(k), v.len()),
            Op::Del(k) => write!(f, "del({})", show(k)),
            Op::Range(s, e) => write!(
                f,
                "delete_range({}, {})",
                show(s),
                e.as_deref().map_or_else(|| "None".to_owned(), show)
            ),
        }
    }
}

/// Whether `[start, end)` holds `k`.
pub fn holds(start: &[u8], end: Option<&[u8]>, k: &[u8]) -> bool {
    start <= k && end.is_none_or(|e| k < e)
}

/// A short printable form of a key.
pub fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("\"{}\"..({} B)", k[..24].escape_ascii(), k.len())
    } else {
        format!("\"{}\"", k.escape_ascii())
    }
}

/// One range op as the model keeps it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeOp {
    pub start: Vec<u8>,
    pub end: Option<Vec<u8>>,
    pub seq: Seq,
}

/// The multi-version model.
#[derive(Debug, Clone, Default)]
pub struct Model {
    /// Point versions per user key: seq -> value (`None`: a point delete).
    points: BTreeMap<Vec<u8>, BTreeMap<Seq, Option<Vec<u8>>>>,
    /// Range ops in sequence order.
    ranges: Vec<RangeOp>,
    /// The live pairs at `last`.
    latest: BTreeMap<Vec<u8>, Vec<u8>>,
    /// The largest sequence applied.
    pub last: Seq,
}

impl Model {
    /// Applies `op` at `seq` (above every sequence applied so far).
    pub fn apply(&mut self, op: &Op, seq: Seq) {
        assert!(seq > self.last, "model: seq {seq} not above {}", self.last);
        self.last = seq;
        match op {
            Op::Put(k, v) => {
                self.points
                    .entry(k.clone())
                    .or_default()
                    .insert(seq, Some(v.clone()));
                self.latest.insert(k.clone(), v.clone());
            }
            Op::Del(k) => {
                self.points.entry(k.clone()).or_default().insert(seq, None);
                self.latest.remove(k);
            }
            Op::Range(s, e) => {
                self.ranges.push(RangeOp {
                    start: s.clone(),
                    end: e.clone(),
                    seq,
                });
                let hi = match e {
                    Some(e) => Bound::Excluded(e.clone()),
                    None => Bound::Unbounded,
                };
                if e.as_ref().is_none_or(|e| s < e) {
                    let dead: Vec<Vec<u8>> = self
                        .latest
                        .range((Bound::Included(s.clone()), hi))
                        .map(|(k, _)| k.clone())
                        .collect();
                    for k in dead {
                        self.latest.remove(&k);
                    }
                }
            }
        }
    }

    /// Applies the facts of hand-built tables (`(op, seq)`, any order):
    /// sorted by sequence; one range op may appear as several pieces (the
    /// fragments of one tombstone) at the same sequence.
    pub fn apply_facts(&mut self, mut facts: Vec<(Op, Seq)>) {
        facts.sort_by_key(|(_, s)| *s);
        for (op, seq) in facts {
            if seq == self.last && matches!(op, Op::Range(..)) {
                self.last = seq - 1;
            }
            self.apply(&op, seq);
        }
    }

    /// Applies a batch whose last op got `last`: op `i` of `n` gets
    /// `last - n + 1 + i` (design 05 §1.2).
    pub fn apply_batch(&mut self, ops: &[Op], last: Seq) {
        let first = last + 1 - ops.len() as u64;
        for (i, op) in ops.iter().enumerate() {
            self.apply(op, first + i as u64);
        }
    }

    /// The range ops, in sequence order.
    pub fn ranges(&self) -> &[RangeOp] {
        &self.ranges
    }

    /// Every user key with a point version.
    pub fn keys(&self) -> impl Iterator<Item = &Vec<u8>> {
        self.points.keys()
    }

    /// The newest covering range op at or below `s`, or 0.
    pub fn cover(&self, k: &[u8], s: Seq) -> Seq {
        self.ranges
            .iter()
            .rev()
            .filter(|r| r.seq <= s)
            .find(|r| holds(&r.start, r.end.as_deref(), k))
            .map_or(0, |r| r.seq)
    }

    /// The newest point version of `k` at or below `s`.
    pub fn point(&self, k: &[u8], s: Seq) -> Option<(Seq, Option<&Vec<u8>>)> {
        self.points
            .get(k)?
            .range(..=s)
            .next_back()
            .map(|(&q, v)| (q, v.as_ref()))
    }

    /// The answer of a read of `k` at `s`.
    pub fn get(&self, k: &[u8], s: Seq) -> Option<Vec<u8>> {
        if s >= self.last {
            return self.latest.get(k).cloned();
        }
        let (p, v) = self.point(k, s)?;
        if self.cover(k, s) > p {
            return None;
        }
        v.cloned()
    }

    /// Design 05 §4.2's reported sequence: `p` when a point version
    /// decides, the covering `c` when it is above `p` or there is no point
    /// version, 0 when neither exists.
    pub fn vseq(&self, k: &[u8], s: Seq) -> Seq {
        let c = self.cover(k, s);
        match self.point(k, s) {
            Some((p, _)) if p > c => p,
            _ => c,
        }
    }

    /// Every live pair at `s`, in key order.
    pub fn live(&self, s: Seq) -> Pairs {
        if s >= self.last {
            return self
                .latest
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
        }
        self.points
            .keys()
            .filter_map(|k| self.get(k, s).map(|v| (k.clone(), v)))
            .collect()
    }

    /// The live pairs at `s` with `lo <= k < hi`, at most `limit`.
    pub fn scan(&self, s: Seq, lo: &[u8], hi: Option<&[u8]>, limit: usize) -> Pairs {
        if hi.is_some_and(|h| lo >= h) {
            return Vec::new();
        }
        let upper = match hi {
            Some(h) => Bound::Excluded(h.to_vec()),
            None => Bound::Unbounded,
        };
        let range = (Bound::Included(lo.to_vec()), upper);
        if s >= self.last {
            return self
                .latest
                .range(range)
                .take(limit)
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
        }
        self.points
            .range(range)
            .filter_map(|(k, _)| self.get(k, s).map(|v| (k.clone(), v)))
            .take(limit)
            .collect()
    }

    /// The live pairs at `s` within iterator bounds `[lo, hi)`.
    pub fn bounded(&self, s: Seq, lo: Option<&[u8]>, hi: Option<&[u8]>) -> Pairs {
        self.scan(s, lo.unwrap_or(b""), hi, usize::MAX)
    }

    /// Point versions a compaction into one bottom level keeps under
    /// `DropRule` alone at `oldest` (no version dropped for being covered:
    /// 049e): per key, every version above `oldest`, and the newest at or
    /// below it unless it is a point tombstone (`bottom`).
    pub fn kept_by_drop_rule(&self, oldest: Seq, bottom: bool) -> u64 {
        let mut n = 0;
        for vs in self.points.values() {
            let mut seen_old = false;
            for (&q, v) in vs.iter().rev() {
                if q > oldest {
                    n += 1;
                } else if !seen_old {
                    seen_old = true;
                    if !(v.is_none() && bottom) {
                        n += 1;
                    }
                }
            }
        }
        n
    }

    /// Covered point versions: a point version `(k, p)` whose key some
    /// range op `r > p` holds. (What 049e would drop with no snapshot.)
    pub fn covered_versions(&self) -> u64 {
        let mut n = 0;
        for (k, vs) in &self.points {
            for &q in vs.keys() {
                if self
                    .ranges
                    .iter()
                    .any(|r| r.seq > q && holds(&r.start, r.end.as_deref(), k))
                {
                    n += 1;
                }
            }
        }
        n
    }
}
