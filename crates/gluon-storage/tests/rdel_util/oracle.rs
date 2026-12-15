//! The oracle (slice 049b §4): `Raw`, a plain list of range tombstones,
//! answering every question by a linear scan.
//!
//! - [`Raw::cover`]: the largest `seq <= S` among the tombstones with
//!   `start <= k < end`, or 0.
//! - [`Raw::fragments`]: the canonical fragment list of the raw set (design
//!   05 §2.2): split at every tombstone edge, each piece's list the
//!   descending sequences of the tombstones covering it, empty pieces
//!   dropped, touching pieces with equal lists joined. It is the unique
//!   list whose `cover` equals [`Raw::cover`] and that is canonical, so a
//!   structural compare against it checks `cover` at every key and every
//!   snapshot at once.

use gluon_storage::range_del::Seq;

/// One raw tombstone `[start, end) @ seq`; `end = None` is unbounded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tomb {
    pub start: Vec<u8>,
    pub end: Option<Vec<u8>>,
    pub seq: Seq,
}

/// One fragment as plain data: `[start, end)` with its list, newest first.
#[derive(Clone, PartialEq, Eq)]
pub struct Frag {
    pub start: Vec<u8>,
    pub end: Option<Vec<u8>>,
    pub seqs: Vec<Seq>,
}

impl std::fmt::Debug for Frag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "[{}, {}) {:?}",
            show(&self.start),
            self.end.as_deref().map_or_else(|| "inf".to_owned(), show),
            self.seqs
        )
    }
}

/// A short printable form of a key.
pub fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("\"{}\"..({} B)", k[..24].escape_ascii(), k.len())
    } else {
        format!("\"{}\"", k.escape_ascii())
    }
}

/// Whether `[start, end)` holds `k`.
pub fn contains(start: &[u8], end: Option<&[u8]>, k: &[u8]) -> bool {
    start <= k && end.is_none_or(|e| k < e)
}

/// The raw tombstones.
#[derive(Debug, Clone, Default)]
pub struct Raw {
    pub t: Vec<Tomb>,
}

impl Raw {
    pub fn new(t: Vec<Tomb>) -> Raw {
        Raw { t }
    }

    /// The largest `seq <= snapshot` among the tombstones holding `k`, or 0.
    pub fn cover(&self, k: &[u8], snapshot: Seq) -> Seq {
        self.t
            .iter()
            .filter(|t| t.seq <= snapshot && contains(&t.start, t.end.as_deref(), k))
            .map(|t| t.seq)
            .max()
            .unwrap_or(0)
    }

    /// The sequences of the tombstones holding `k`, descending.
    pub fn covering(&self, k: &[u8]) -> Vec<Seq> {
        let mut v: Vec<Seq> = self
            .t
            .iter()
            .filter(|t| contains(&t.start, t.end.as_deref(), k))
            .map(|t| t.seq)
            .collect();
        v.sort_unstable_by(|a, b| b.cmp(a));
        v
    }

    /// The canonical fragment list of the raw set (see the module docs).
    pub fn fragments(&self) -> Vec<Frag> {
        let mut bounds: Vec<&[u8]> = Vec::with_capacity(self.t.len() * 2);
        for t in &self.t {
            bounds.push(&t.start);
            if let Some(e) = &t.end {
                bounds.push(e);
            }
        }
        bounds.sort_unstable();
        bounds.dedup();
        let mut out: Vec<Frag> = Vec::new();
        for (i, b) in bounds.iter().enumerate() {
            let next = bounds.get(i + 1).map(|n| n.to_vec());
            // Every tombstone covers the whole elementary piece `[b, next)`
            // or none of it: its edges are among the bounds.
            let seqs = self.covering(b);
            if seqs.is_empty() {
                continue;
            }
            out.push(Frag {
                start: b.to_vec(),
                end: next,
                seqs,
            });
        }
        canon(out)
    }
}

/// Joins touching fragments with equal lists (design 05 §2.2's canonical
/// form, computed on plain data).
pub fn canon(frags: Vec<Frag>) -> Vec<Frag> {
    let mut out: Vec<Frag> = Vec::with_capacity(frags.len());
    for f in frags {
        if let Some(last) = out.last_mut()
            && last.end.as_deref() == Some(f.start.as_slice())
            && last.seqs == f.seqs
        {
            last.end = f.end;
            continue;
        }
        out.push(f);
    }
    out
}

/// The answer of a plain fragment list at `k` and `snapshot`: the first
/// sequence `<= snapshot` of the fragment holding `k`, or 0.
pub fn frags_cover(frags: &[Frag], k: &[u8], snapshot: Seq) -> Seq {
    frags
        .iter()
        .find(|f| contains(&f.start, f.end.as_deref(), k))
        .and_then(|f| f.seqs.iter().copied().find(|&s| s <= snapshot))
        .unwrap_or(0)
}
