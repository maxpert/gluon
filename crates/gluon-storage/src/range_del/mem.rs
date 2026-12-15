//! `MemFrags` (design 05 §3.2): the memtable's list as leaves of 1 to 32
//! fragments, each an `Arc<FragList>`, with a fence over the leaves' first
//! starts.
//!
//! An insert rewrites only the leaves `[s, e)` meets (a leaf meets it when
//! its span, first start to last end, overlaps it), or one neighbour when
//! it meets none, and shares every other leaf by `Arc`. The rewritten
//! fragments are split evenly into `ceil(F / 32)` new leaves. Sizing each
//! new leaf replays a copy of the insert generator, so an insert allocates
//! only the new leaves' columns, fences and `Arc`s, the new slice of
//! leaves and the new top fence.
//!
//! Nothing here prunes (§1.3): a reader that loaded an older `visible`
//! may read a newer value, so every list keeps every sequence.

use std::alloc::Layout;
use std::sync::Arc;

use gluon_simd::Kernels;

use super::fragment::{InsertGen, Region, Splitter, Totals};
use super::{Canary, FragError, FragList, LEAF_FRAGMENTS, Seq, check_insert, planted};
use crate::error::{Error, Result};
use crate::fence::{FenceIndex, FenceKeys};

/// Heap bytes of one `Arc<FragList>` block: the two counters, then the
/// list (`ArcInner` is `repr(C)`).
fn arc_block() -> u64 {
    Layout::new::<[usize; 2]>()
        .extend(Layout::new::<FragList>())
        .map_or(0, |(l, _)| l.pad_to_align().size() as u64)
}

/// The heap a leaf costs its `MemFrags`: its `Arc` block and its list.
fn leaf_bytes(l: &FragList) -> u64 {
    arc_block() + l.memory_bytes()
}

/// Each leaf's first start, as fence keys.
struct LeafStarts<'a>(&'a [Arc<FragList>]);

impl FenceKeys for LeafStarts<'_> {
    fn count(&self) -> usize {
        self.0.len()
    }
    fn key(&self, i: usize) -> &[u8] {
        self.0[i].start(0)
    }
    fn seq(&self, _: usize) -> Seq {
        0
    }
}

/// §3.2. Immutable: `insert` returns a new value.
#[derive(Debug)]
pub struct MemFrags {
    /// In key order, disjoint, each of 1 to 32 fragments.
    leaves: Box<[Arc<FragList>]>,
    /// Over each leaf's first start.
    fence: FenceIndex,
    fragments: u64,
    /// Σ over the leaves of the `Arc` block and `memory_bytes`.
    leaf_bytes: u64,
    min_seq: Seq,
    max_seq: Seq,
}

impl MemFrags {
    /// The empty list. Allocates nothing.
    pub fn new() -> MemFrags {
        MemFrags {
            leaves: Box::default(),
            fence: FenceIndex::default(),
            fragments: 0,
            leaf_bytes: 0,
            min_seq: 0,
            max_seq: 0,
        }
    }

    /// A new value with `[start, end) @ r` added; `self` is unchanged.
    ///
    /// Needs `1 <= r <= MAX_SEQ`, `r > max_seq()`, bounds of at most
    /// 1,024 bytes and `start < end` when bounded; otherwise
    /// `InvalidArgument`.
    pub fn insert(&self, start: &[u8], end: Option<&[u8]>, r: Seq) -> Result<MemFrags> {
        check_insert(self.max_seq, start, end, r)?;
        let k = gluon_simd::kernels();
        let (a, b) = self.region(k, start, end);
        let region = &self.leaves[a..b];
        let mut sp = Splitter::new(
            InsertGen::new(Region::Many(region), start, end, r),
            planted(Canary::PruneInMemtable),
        );
        let total = sp.totals(usize::MAX);
        if !total.fits() {
            return Err(Error::InvalidArgument(
                "range tombstone leaf above u32 offsets".to_owned(),
            ));
        }
        // At least one piece: the tombstone itself covers something.
        let parts = total.frags.div_ceil(LEAF_FRAGMENTS).max(1);
        let mut leaves: Vec<Arc<FragList>> =
            Vec::with_capacity(self.leaves.len() - region.len() + parts);
        leaves.extend_from_slice(&self.leaves[..a]);
        let mut added = 0u64;
        for t in 0..parts {
            let size = total.frags / parts + usize::from(t < total.frags % parts);
            let totals: Totals = if parts == 1 { total } else { sp.totals(size) };
            let mut builder = totals.builder();
            sp.drain(size, &mut builder);
            let leaf = builder.finish();
            added += leaf_bytes(&leaf);
            leaves.push(Arc::new(leaf));
        }
        leaves.extend_from_slice(&self.leaves[b..]);
        let leaves = leaves.into_boxed_slice();
        let fence = FenceIndex::build(&LeafStarts(&leaves));
        let removed: u64 = region.iter().map(|l| leaf_bytes(l)).sum();
        let removed_frags: u64 = region.iter().map(|l| l.len() as u64).sum();
        Ok(MemFrags {
            leaves,
            fence,
            fragments: self.fragments - removed_frags + total.frags as u64,
            leaf_bytes: self.leaf_bytes - removed + added,
            // `r` is above every sequence present, and nothing is dropped.
            min_seq: if self.is_empty() { r } else { self.min_seq },
            max_seq: r,
        })
    }

    /// The leaves `[s, e)` rewrites: those it meets, else one neighbour
    /// (the left one when it has room, else the right one when it has),
    /// else none (an empty value).
    fn region(&self, k: &Kernels, s: &[u8], e: Option<&[u8]>) -> (usize, usize) {
        let n = self.leaves.len();
        if n == 0 {
            return (0, 0);
        }
        let keys = LeafStarts(&self.leaves);
        // `q`: leaves whose first start is <= s. Those before `q - 1` end at
        // or below leaf `q - 1`'s first start, so they do not meet.
        let p = self.fence.search_seek(&keys, s, k);
        let q = if p < n && self.leaves[p].start(0) == s {
            p + 1
        } else {
            p
        };
        let lo = match q.checked_sub(1) {
            Some(j) if self.leaves[j].last_end().is_none_or(|le| le > s) => j,
            Some(_) => q,
            None => 0,
        };
        // Leaves whose first start is below `e` (all from `q` on that meet).
        let hi = match e {
            Some(e) => self.fence.search_seek(&keys, e, k),
            None => n,
        };
        if lo < hi {
            return (lo, hi);
        }
        // Meets none: `[s, e)` lies in the gap before leaf `q`.
        let room = |j: usize| self.leaves[j].len() < LEAF_FRAGMENTS;
        let nb = match (q.checked_sub(1), (q < n).then_some(q)) {
            (Some(l), _) if room(l) => l,
            (_, Some(r)) if room(r) => r,
            (Some(l), _) => l,
            (None, Some(r)) => r,
            (None, None) => return (0, 0),
        };
        (nb, nb + 1)
    }

    /// The newest covering sequence <= `snapshot`, or 0. Uses the
    /// process-wide kernels.
    #[inline]
    pub fn cover(&self, key: &[u8], snapshot: Seq) -> Seq {
        self.cover_with(gluon_simd::kernels(), key, snapshot)
    }

    /// [`MemFrags::cover`] with the kernels of `k`: the fence over the
    /// leaves, then §3.1's `cover` in one leaf. Allocates nothing.
    pub fn cover_with(&self, k: &Kernels, key: &[u8], snapshot: Seq) -> Seq {
        let n = self.leaves.len();
        if n == 0 || snapshot < self.min_seq {
            return 0;
        }
        let p = self.fence.search_seek(&LeafStarts(&self.leaves), key, k);
        let j = if p < n && self.leaves[p].start(0) == key {
            p
        } else {
            match p.checked_sub(1) {
                Some(j) => j,
                None => return 0,
            }
        };
        self.leaves[j].cover_with(k, key, snapshot)
    }

    /// The leaves, in key order.
    pub fn leaves(&self) -> &[Arc<FragList>] {
        &self.leaves
    }

    /// The whole list, flat (049d's flush input), copied leaf by leaf.
    /// [`FragError::TooLarge`] when it would pass `u32` offsets
    /// (`Totals::fits`, review 1, L2).
    pub fn to_list(&self) -> std::result::Result<FragList, FragError> {
        let mut t = Totals::default();
        for l in self.leaves.iter() {
            let lt = Totals::of(l);
            t.add(lt.frags, lt.seqs, lt.key_bytes);
        }
        // Every leaf fits, but their sum may not: refuse rather than wrap
        // the offsets `copy_run` writes.
        if !t.fits() {
            return Err(FragError::TooLarge);
        }
        let mut b = t.builder();
        for l in self.leaves.iter() {
            b.copy_run(l, 0, l.len());
        }
        Ok(b.finish())
    }

    /// Whether the list has no fragment.
    pub fn is_empty(&self) -> bool {
        self.leaves.is_empty()
    }

    /// Number of fragments.
    pub fn fragments(&self) -> u64 {
        self.fragments
    }

    /// Exact heap bytes: the slice of leaves, the top fence, and per leaf
    /// its `Arc` block and `memory_bytes`.
    pub fn bytes(&self) -> u64 {
        (self.leaves.len() * size_of::<Arc<FragList>>() + self.fence.memory_bytes()) as u64
            + self.leaf_bytes
    }

    /// Smallest sequence; 0 when empty.
    pub fn min_seq(&self) -> Seq {
        self.min_seq
    }

    /// Largest sequence; 0 when empty.
    pub fn max_seq(&self) -> Seq {
        self.max_seq
    }
}

impl Default for MemFrags {
    fn default() -> Self {
        MemFrags::new()
    }
}
