//! `MemFrags` (design 05 §3.2): the memtable's list as leaves of 1 to 32
//! fragments, each an `Arc<FragList>`, with a search index over the
//! leaves' first starts.
//!
//! An insert rewrites only the leaves `[s, e)` meets (a leaf meets it when
//! its span, first start to last end, overlaps it), or one neighbour when
//! it meets none, and shares every other leaf by `Arc`. The rewritten
//! fragments are split evenly into `ceil(F / 32)` new leaves. Sizing each
//! new leaf replays a copy of the insert generator, so an insert allocates
//! only the new leaves' blocks and `Arc`s, the new slice of leaves and the
//! new top heads column.
//!
//! **Leaves carry no fence (§5 bench round 3, ruling D1).** A leaf's at
//! most 32 starts are ranked by its heads tree's two nodes exactly, so a
//! head tie across them is settled by a binary search over the tied
//! starts' full keys; a fence would never be read, and building it was
//! about a quarter of a disjoint insert at 4,000 fragments. A leaf is
//! built from its exact totals, so its `memory_bytes()` is its
//! `column_bytes`. Flat lists made from leaves (`to_list`, `merge`) are
//! built by the builder's `finish` and keep the fence above 16.
//!
//! **Allocations of an insert (§5 bench rulings C3 and D1).** With `p`
//! new leaves: `2 + 4 p`: the slice of leaves and the top heads column
//! (one each), then per new leaf its three blocks (`u64`, `u32`, keys;
//! none is empty, as a leaf has a fragment) and its `Arc`. A narrow insert
//! into a leaf with room makes one leaf: 6.
//!
//! # The top level (§5 bench rulings B1 and B3)
//!
//! The index over the leaves is the `FragList` one: `cp`, the common
//! prefix length of the first and last leaf's first start, and a heads
//! tree ([`build_levels`]) over each leaf's first start past `cp`, searched
//! by one compare with the prefix and one `rank16_u64` per level. A head
//! tie is settled by full compares on the tied leaves' first starts (a
//! binary search when the tie spans tree nodes). Unlike a `FenceIndex`,
//! the heads do not have to be rebuilt from every leaf on each insert:
//! while `cp` stays, the new top's heads are the old ones with the
//! rewritten leaves' heads spliced in, and only the upper levels are
//! recomputed (`n / 16` lanes). When `cp` changes (an insert that changes
//! the first or last leaf's first start), every head is recomputed.
//!
//! Nothing here prunes (§1.3): a reader that loaded an older `visible`
//! may read a newer value, so every list keeps every sequence.

use std::alloc::Layout;
use std::sync::Arc;

use gluon_simd::Kernels;

use super::fragment::{InsertGen, Region, Splitter, Totals};
use super::{
    Canary, FragError, FragList, LEAF_FRAGMENTS, Seq, StartAt, build_levels, check_insert,
    common_prefix, count_le_heads, count_le_in, head_lanes, head_of, planted,
};
use crate::error::{Error, Result};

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

/// Each leaf's first start, as the starts of the top level's search.
struct LeafStarts<'a>(&'a [Arc<FragList>]);

impl StartAt for LeafStarts<'_> {
    #[inline]
    fn start_at(&self, i: usize) -> &[u8] {
        self.0[i].start(0)
    }
}

/// The common prefix length of the leaves' first starts: that of the
/// first and last leaf's, as they are sorted. 0 when there is no leaf.
fn top_cp(k: &Kernels, leaves: &[Arc<FragList>]) -> usize {
    match (leaves.first(), leaves.last()) {
        (Some(a), Some(b)) => common_prefix(k, a.start(0), b.start(0)),
        _ => 0,
    }
}

/// The head of leaf `l`'s first start past `cp`.
#[inline]
fn leaf_head(l: &FragList, cp: usize) -> u64 {
    head_of(l.start(0).get(cp..).unwrap_or_default())
}

/// §3.2. Immutable: `insert` returns a new value.
#[derive(Debug)]
pub struct MemFrags {
    /// In key order, disjoint, each of 1 to 32 fragments, without a fence
    /// (D1).
    leaves: Box<[Arc<FragList>]>,
    /// The heads tree over each leaf's first start past `cp`
    /// (`head_lanes(leaves.len())` lanes; see the module docs).
    heads: Box<[u64]>,
    /// The common prefix length of the leaves' first starts.
    cp: usize,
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
            heads: Box::default(),
            cp: 0,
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
            let leaf = builder.finish_leaf();
            added += leaf_bytes(&leaf);
            leaves.push(Arc::new(leaf));
        }
        leaves.extend_from_slice(&self.leaves[b..]);
        let leaves = leaves.into_boxed_slice();
        let (heads, cp) = self.top_heads(k, &leaves, a, b, parts);
        let removed: u64 = region.iter().map(|l| leaf_bytes(l)).sum();
        let removed_frags: u64 = region.iter().map(|l| l.len() as u64).sum();
        Ok(MemFrags {
            leaves,
            heads,
            cp,
            fragments: self.fragments - removed_frags + total.frags as u64,
            leaf_bytes: self.leaf_bytes - removed + added,
            // `r` is above every sequence present, and nothing is dropped.
            min_seq: if self.is_empty() { r } else { self.min_seq },
            max_seq: r,
        })
    }

    /// The new top's heads column and `cp`, for `leaves`: this value's
    /// leaves with `self.leaves[a..b]` replaced by the `parts` leaves at
    /// `leaves[a..a + parts]`. While `cp` stays, the old heads are kept and
    /// the new leaves' spliced in (B3); else every head is recomputed.
    fn top_heads(
        &self,
        k: &Kernels,
        leaves: &[Arc<FragList>],
        a: usize,
        b: usize,
        parts: usize,
    ) -> (Box<[u64]>, usize) {
        let n = leaves.len();
        let cp = top_cp(k, leaves);
        let mut heads = Vec::with_capacity(head_lanes(n));
        let old = self.leaves.len();
        match self.heads.get(..old) {
            Some(kept) if cp == self.cp && old > 0 => {
                heads.extend_from_slice(&kept[..a]);
                heads.extend(leaves[a..a + parts].iter().map(|l| leaf_head(l, cp)));
                heads.extend_from_slice(&kept[b..]);
            }
            _ => heads.extend(leaves.iter().map(|l| leaf_head(l, cp))),
        }
        build_levels(&mut heads, n);
        (heads.into_boxed_slice(), cp)
    }

    /// The prefix every leaf's first start shares: `cp` bytes.
    #[inline]
    fn prefix(&self) -> &[u8] {
        match self.leaves.first() {
            Some(l) => l.start(0).get(..self.cp).unwrap_or_default(),
            None => &[],
        }
    }

    /// How many leaves start (by their first start) at or below `key`.
    #[inline]
    fn count_first_le(&self, k: &Kernels, key: &[u8]) -> usize {
        let n = self.leaves.len();
        let starts = LeafStarts(&self.leaves);
        let found = count_le_heads(k, &starts, &self.heads, n, self.prefix(), key);
        match (found.count, found.rest) {
            (Ok(c), _) => c,
            // A head tie across tree nodes: leaves whose first starts share
            // 8 bytes past the prefix. A binary search settles it.
            (Err(lo), Some(r)) => count_le_in(k, &starts, self.cp, r, lo, n),
            (Err(lo), None) => {
                let rest = key.get(self.cp..).unwrap_or_default();
                count_le_in(k, &starts, self.cp, (rest, head_of(rest)), lo, n)
            }
        }
    }

    /// How many leaves start (by their first start) below `key`.
    #[inline]
    fn count_first_lt(&self, k: &Kernels, key: &[u8]) -> usize {
        let c = self.count_first_le(k, key);
        match c.checked_sub(1) {
            Some(j) if self.leaves[j].start(0) == key => j,
            _ => c,
        }
    }

    /// The leaves `[s, e)` rewrites: those it meets, else one neighbour
    /// (the left one when it has room, else the right one when it has),
    /// else none (an empty value).
    fn region(&self, k: &Kernels, s: &[u8], e: Option<&[u8]>) -> (usize, usize) {
        let n = self.leaves.len();
        if n == 0 {
            return (0, 0);
        }
        // `q`: leaves whose first start is <= s. Those before `q - 1` end at
        // or below leaf `q - 1`'s first start, so they do not meet.
        let q = self.count_first_le(k, s);
        let lo = match q.checked_sub(1) {
            Some(j) if self.leaves[j].last_end().is_none_or(|le| le > s) => j,
            Some(_) => q,
            None => 0,
        };
        // Leaves whose first start is below `e` (all from `q` on that meet).
        let hi = match e {
            Some(e) => self.count_first_lt(k, e),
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

    /// [`MemFrags::cover`] with the kernels of `k`: the search over the
    /// leaves' first starts (one prefix compare, one `rank16_u64` per
    /// level of the top heads tree), then §3.1's `cover` in one leaf.
    /// Allocates nothing.
    pub fn cover_with(&self, k: &Kernels, key: &[u8], snapshot: Seq) -> Seq {
        if self.leaves.is_empty() || snapshot < self.min_seq {
            return 0;
        }
        match self.count_first_le(k, key).checked_sub(1) {
            Some(j) => self.leaves[j].cover_with(k, key, snapshot),
            None => 0,
        }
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

    /// Exact heap bytes: the slice of leaves, the top heads column, and
    /// per leaf its `Arc` block and `memory_bytes`.
    pub fn bytes(&self) -> u64 {
        (size_of_val::<[Arc<FragList>]>(&self.leaves) + size_of_val::<[u64]>(&self.heads)) as u64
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

    /// Test hook: the top heads column and `cp`.
    #[cfg(test)]
    pub(crate) fn test_top(&self) -> (&[u64], usize) {
        (&self.heads, self.cp)
    }
}

impl Default for MemFrags {
    fn default() -> Self {
        MemFrags::new()
    }
}
