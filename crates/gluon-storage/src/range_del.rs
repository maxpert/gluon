//! Range tombstones: fragment lists, the memtable list and the fragmenter (slice 049b, design 05 §3).
//!
//! Red-commit stubs: the signatures of slice 049b §2 with `todo!()` bodies.
//! The implementer replaces every body and the placeholder fields; the
//! names, signatures and derived traits are what the red tests compile
//! against.
//!
//! - `FragList` is `Clone`, `Debug` and `PartialEq` (§4.2, "every input
//!   list compares equal to a clone taken before the call"): equality is
//!   logical, the same fragments with the same lists.
//! - `FragList` and `MemFrags` are `Send + Sync` (§4.3, readers share an
//!   `ArcSwap<MemFrags>`).
//! - The `#[cfg(test)]` hooks `test_heads`, `test_newest` and `test_fence`
//!   expose the §3.1 columns to the unit tests in `range_del/tests.rs`.

use std::sync::Arc;

use gluon_simd::Kernels;

use crate::error::Result;
#[cfg(test)]
use crate::fence::FenceIndex;

pub use crate::key::Seq;

/// Fragments per `MemFrags` leaf, at most (design 05 §8, in-memory constant).
pub const LEAF_FRAGMENTS: usize = 32;
/// A `FragList` has a fence when `len() > FENCE_ABOVE`; else `rank16_u64`.
pub const FENCE_ABOVE: usize = 16;
/// `cover` uses `first_le_u64` for lists longer than `FIRST_LE_ABOVE`.
pub const FIRST_LE_ABOVE: usize = 4;

/// Immutable; Send + Sync. A table's decoded section, or one memtable leaf
/// (design 05 §3.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FragList {
    _todo: (),
}

impl FragList {
    /// The list with no fragment.
    pub fn empty() -> FragList {
        todo!("slice 049b: FragList::empty")
    }

    /// Number of fragments.
    pub fn len(&self) -> usize {
        todo!("slice 049b: FragList::len")
    }

    /// Whether the list has no fragment.
    pub fn is_empty(&self) -> bool {
        todo!("slice 049b: FragList::is_empty")
    }

    /// Start of fragment `i`.
    pub fn start(&self, i: usize) -> &[u8] {
        let _ = i;
        todo!("slice 049b: FragList::start")
    }

    /// End of fragment `i`; `None`: unbounded, last fragment only.
    pub fn end(&self, i: usize) -> Option<&[u8]> {
        let _ = i;
        todo!("slice 049b: FragList::end")
    }

    /// Sequences of fragment `i`: strictly descending, non-empty.
    pub fn seqs(&self, i: usize) -> &[Seq] {
        let _ = i;
        todo!("slice 049b: FragList::seqs")
    }

    /// Smallest sequence in the list; 0 when empty.
    pub fn min_seq(&self) -> Seq {
        todo!("slice 049b: FragList::min_seq")
    }

    /// Largest sequence in the list.
    pub fn max_seq(&self) -> Seq {
        todo!("slice 049b: FragList::max_seq")
    }

    /// Σ n_seqs (the footer's `rd_seqs`).
    pub fn seq_count(&self) -> u64 {
        todo!("slice 049b: FragList::seq_count")
    }

    /// Σ start and end lengths (`rd_key_bytes`).
    pub fn key_bytes(&self) -> u64 {
        todo!("slice 049b: FragList::key_bytes")
    }

    /// The newest covering sequence <= `snapshot`, or 0 (§3.1). Allocates nothing.
    pub fn cover(&self, key: &[u8], snapshot: Seq) -> Seq {
        let _ = (key, snapshot);
        todo!("slice 049b: FragList::cover")
    }

    /// [`FragList::cover`] with the kernels of `k`.
    pub fn cover_with(&self, k: &Kernels, key: &[u8], snapshot: Seq) -> Seq {
        let _ = (k, key, snapshot);
        todo!("slice 049b: FragList::cover_with")
    }

    /// Ok(i): `key` is inside fragment i. Err(i): `key` is in the gap before fragment i.
    pub fn locate(&self, key: &[u8]) -> std::result::Result<usize, usize> {
        let _ = key;
        todo!("slice 049b: FragList::locate")
    }

    /// No two touching fragments with equal lists (§2.2, "canonical form").
    pub fn is_canonical(&self) -> bool {
        todo!("slice 049b: FragList::is_canonical")
    }

    /// Exact heap bytes, the fence included.
    pub fn memory_bytes(&self) -> u64 {
        todo!("slice 049b: FragList::memory_bytes")
    }

    /// Exact heap bytes of the columns of a list of these totals, without the
    /// fence: the charge 049a takes before it decodes a section.
    pub fn column_bytes(fragments: u64, seqs: u64, key_bytes: u64) -> u64 {
        let _ = (fragments, seqs, key_bytes);
        todo!("slice 049b: FragList::column_bytes")
    }

    /// Test hook: the `heads` column (§3.1).
    #[cfg(test)]
    pub(crate) fn test_heads(&self) -> &[u64] {
        todo!("slice 049b: FragList::test_heads")
    }

    /// Test hook: the `newest` column (§3.1).
    #[cfg(test)]
    pub(crate) fn test_newest(&self) -> &[Seq] {
        todo!("slice 049b: FragList::test_newest")
    }

    /// Test hook: the fence over the starts, present exactly when
    /// `len() > FENCE_ABOVE`.
    #[cfg(test)]
    pub(crate) fn test_fence(&self) -> Option<&FenceIndex> {
        todo!("slice 049b: FragList::test_fence")
    }
}

/// Builds a [`FragList`] from records in key order, one allocation per
/// column sized up front.
#[derive(Debug)]
pub struct FragListBuilder {
    _todo: (),
}

impl FragListBuilder {
    /// A builder with room for exactly these totals.
    pub fn with_capacity(fragments: usize, seqs: usize, key_bytes: usize) -> Self {
        let _ = (fragments, seqs, key_bytes);
        todo!("slice 049b: FragListBuilder::with_capacity")
    }

    /// Appends one fragment after the last. Checks: keys <= 1,024 bytes;
    /// `start < end` when bounded; `start >= ` the previous end; only the
    /// last fragment unbounded; `seqs` non-empty, strictly descending, each
    /// in 1..=MAX_SEQ. Touching equal lists are allowed here (see is_canonical).
    pub fn push(
        &mut self,
        start: &[u8],
        end: Option<&[u8]>,
        seqs: &[Seq],
    ) -> std::result::Result<(), FragError> {
        let _ = (start, end, seqs);
        todo!("slice 049b: FragListBuilder::push")
    }

    /// The list.
    pub fn finish(self) -> FragList {
        todo!("slice 049b: FragListBuilder::finish")
    }
}

/// Why [`FragListBuilder::push`] refused a fragment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FragError {
    KeyTooLong,
    EmptyRange,
    Unsorted,
    UnboundedNotLast,
    NoSeqs,
    SeqsNotDescending,
    SeqOutOfRange,
}

/// §3.3: adds `[start, end) @ r`. Returns a new list and leaves `frags` as it was.
pub fn insert(frags: &FragList, start: &[u8], end: Option<&[u8]>, r: Seq) -> Result<FragList> {
    let _ = (frags, start, end, r);
    todo!("slice 049b: insert")
}

/// §3.3: splits at every boundary of every input; each piece's list is the
/// descending union of the lists that cover it.
pub fn merge(lists: &[&FragList]) -> FragList {
    let _ = lists;
    todo!("slice 049b: merge")
}

/// §3.3: keeps every sequence above `oldest` and the newest at or below it,
/// which is dropped too where `drop_floor(start, end)` holds; drops
/// fragments left empty.
pub fn prune(
    frags: &FragList,
    oldest: Seq,
    drop_floor: impl FnMut(&[u8], Option<&[u8]>) -> bool,
) -> FragList {
    let _ = (frags, oldest, drop_floor);
    todo!("slice 049b: prune")
}

/// §3.3: the parts inside `[lo, hi)`; `None` is unbounded on that side.
pub fn clip(frags: &FragList, lo: Option<&[u8]>, hi: Option<&[u8]>) -> FragList {
    let _ = (frags, lo, hi);
    todo!("slice 049b: clip")
}

/// §3.3: merges touching fragments with equal lists. Idempotent.
pub fn canonical(frags: &FragList) -> FragList {
    let _ = frags;
    todo!("slice 049b: canonical")
}

/// §3.2. Immutable: `insert` returns a new value.
#[derive(Debug)]
pub struct MemFrags {
    _todo: Box<[Arc<FragList>]>,
}

impl MemFrags {
    /// The empty list.
    pub fn new() -> MemFrags {
        todo!("slice 049b: MemFrags::new")
    }

    /// A new value with `[start, end) @ r` added; `self` is unchanged.
    pub fn insert(&self, start: &[u8], end: Option<&[u8]>, r: Seq) -> Result<MemFrags> {
        let _ = (start, end, r);
        todo!("slice 049b: MemFrags::insert")
    }

    /// The newest covering sequence <= `snapshot`, or 0.
    pub fn cover(&self, key: &[u8], snapshot: Seq) -> Seq {
        let _ = (key, snapshot);
        todo!("slice 049b: MemFrags::cover")
    }

    /// [`MemFrags::cover`] with the kernels of `k`.
    pub fn cover_with(&self, k: &Kernels, key: &[u8], snapshot: Seq) -> Seq {
        let _ = (k, key, snapshot);
        todo!("slice 049b: MemFrags::cover_with")
    }

    /// The leaves, in key order.
    pub fn leaves(&self) -> &[Arc<FragList>] {
        todo!("slice 049b: MemFrags::leaves")
    }

    /// The whole list, flat (049d's flush input).
    pub fn to_list(&self) -> FragList {
        todo!("slice 049b: MemFrags::to_list")
    }

    /// Whether the list has no fragment.
    pub fn is_empty(&self) -> bool {
        todo!("slice 049b: MemFrags::is_empty")
    }

    /// Number of fragments.
    pub fn fragments(&self) -> u64 {
        todo!("slice 049b: MemFrags::fragments")
    }

    /// Top + every leaf's memory_bytes.
    pub fn bytes(&self) -> u64 {
        todo!("slice 049b: MemFrags::bytes")
    }

    /// Smallest sequence; 0 when empty.
    pub fn min_seq(&self) -> Seq {
        todo!("slice 049b: MemFrags::min_seq")
    }

    /// Largest sequence; 0 when empty.
    pub fn max_seq(&self) -> Seq {
        todo!("slice 049b: MemFrags::max_seq")
    }
}

impl Default for MemFrags {
    fn default() -> Self {
        MemFrags::new()
    }
}

#[cfg(test)]
mod tests;
