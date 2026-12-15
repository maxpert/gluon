//! Range tombstones: fragment lists, the memtable list and the fragmenter
//! (slice 049b, design 05 §3).
//!
//! Nothing here is persisted: this is the in-memory library that 049a
//! decodes a table's section into and that 049d's memtable holds.
//!
//! - [`FragList`] (§3.1): one immutable, sorted, non-overlapping list of
//!   fragments in flat columns, with `cover(k, S)`, the newest covering
//!   sequence at or below a snapshot.
//! - [`FragListBuilder`]: builds a `FragList` from fragments in key order,
//!   one allocation per column sized up front; it checks the structural
//!   rules and returns a [`FragError`], never panics.
//! - The fragmenter (§3.3, [`insert`], [`merge`], [`prune`], [`clip`],
//!   [`canonical`]): pure functions from lists to a new list. A merge can
//!   be far larger than its inputs (review 1, M1): [`merged_totals`]
//!   counts it without allocating, and `merge` takes a byte limit.
//! - [`MemFrags`] (§3.2): the memtable's list as leaves of 1 to 32
//!   fragments behind `Arc`s, with a fence over the leaves; an insert
//!   shares every leaf it does not meet.
//!
//! # Layout (§3.1)
//!
//! Fragment `i`'s start is `keys[start_off[i]..end_off[i]]` and its end is
//! `keys[end_off[i]..start_off[i + 1]]`, empty for the unbounded last
//! fragment (a bounded end is never empty: it is above the start). So
//! `start_off` holds `n + 1` offsets and `end_off` `n` (the spec's `n + 1`th
//! end offset would repeat `start_off[n]`). Its list is
//! `seqs[seq_off[i]..seq_off[i + 1]]`, strictly descending, and
//! `newest[i]` is its first element. `heads[i]` is the first 8 bytes of
//! the start, big-endian, zero-padded. A list of 1 to 16 fragments pads
//! `heads` with zeros to 16 lanes, so `rank16_u64` reads it in place; the
//! padding is part of the column (and of [`FragList::column_bytes`]). An
//! empty list allocates nothing. Offsets are `u32`, so a list holds less
//! than 4 GiB of key bytes and fewer than 2^32 sequences. Every builder
//! of a list checks this ([`Totals::fits`]) before it writes an offset:
//! `push`, `insert` and `MemFrags::insert` refuse, `MemFrags::to_list`
//! and `merge` return [`FragError::TooLarge`]. `prune`, `clip` and
//! `canonical` are bounded by their input.
//!
//! # Memory (rule 8)
//!
//! [`FragList::memory_bytes`] is the exact heap a list holds: its column
//! capacities plus its fence. [`MemFrags::bytes`] is the exact heap of a
//! `MemFrags`: its slice of leaves, its fence, and for each leaf the `Arc`
//! block (counters plus the `FragList` struct) and the leaf's
//! `memory_bytes`. A leaf shared by two values is counted by each.
//!
//! # SIMD (rule 8)
//!
//! `cover`'s fragment search is the fence (`FenceIndex::search_seek`) above
//! 16 fragments and one `rank16_u64` over `heads` at 16 or fewer; its list
//! scan is `first_le_u64` for lists longer than 4. The scalar kernels are
//! the oracles (`tests.rs`, `rdel_diff_*`). The fragmenter runs once per
//! range delete, flush or compaction and is scalar by reason (§8), but it
//! copies runs of untouched fragments column by column.

use std::cmp::Ordering;

use gluon_simd::Kernels;

use crate::error::{Error, Result};
use crate::fence::{FenceIndex, FenceKeys};
use crate::key::{MAX_KEY_LEN, MAX_SEQ};
use crate::page::{Canary, planted};

mod fragment;
mod mem;

pub use fragment::{Totals, canonical, clip, insert, merge, merged_totals, prune};
pub use mem::MemFrags;

pub use crate::key::Seq;

/// Fragments per `MemFrags` leaf, at most (design 05 §8, in-memory constant).
pub const LEAF_FRAGMENTS: usize = 32;
/// A `FragList` has a fence when `len() > FENCE_ABOVE`; else `rank16_u64`.
pub const FENCE_ABOVE: usize = 16;
/// `cover` uses `first_le_u64` for lists longer than `FIRST_LE_ABOVE`.
pub const FIRST_LE_ABOVE: usize = 4;

/// Lanes of `rank16_u64`.
const RANK_LANES: usize = 16;

/// The most key bytes, and the most sequences, one list may hold: its
/// offsets are `u32`. Every `TooLarge` guard compares against this.
#[cfg(not(test))]
#[inline]
fn offset_max() -> usize {
    u32::MAX as usize
}

// Test hook (review 1): unit tests lower the bound on their own thread to
// reach the `TooLarge` guards without allocating gigabytes.
#[cfg(test)]
thread_local! {
    static OFFSET_MAX: std::cell::Cell<usize> = const { std::cell::Cell::new(u32::MAX as usize) };
}

#[cfg(test)]
fn offset_max() -> usize {
    OFFSET_MAX.with(std::cell::Cell::get)
}

/// The first 8 bytes of `k`, big-endian, zero-padded. Keys with a smaller
/// head are smaller keys; keys with equal heads need a full compare.
#[inline]
fn head_of(k: &[u8]) -> u64 {
    let mut b = [0u8; 8];
    let n = k.len().min(8);
    b[..n].copy_from_slice(&k[..n]);
    u64::from_be_bytes(b)
}

/// Lanes the `heads` column holds for `n` fragments: none when empty, 16
/// (padded) up to 16 fragments, else `n`.
#[inline]
fn head_lanes(n: usize) -> usize {
    match n {
        0 => 0,
        1..=RANK_LANES => RANK_LANES,
        _ => n,
    }
}

/// Immutable; Send + Sync. A table's decoded section, or one memtable leaf
/// (design 05 §3.1). See the module docs for the layout.
///
/// Equality is logical: the same fragments with the same lists.
#[derive(Debug)]
pub struct FragList {
    heads: Vec<u64>,
    start_off: Vec<u32>,
    end_off: Vec<u32>,
    keys: Vec<u8>,
    seq_off: Vec<u32>,
    seqs: Vec<Seq>,
    newest: Vec<Seq>,
    min_seq: Seq,
    max_seq: Seq,
    /// Over the starts, exactly when `len() > FENCE_ABOVE`.
    fence: Option<FenceIndex>,
}

/// The starts of a list, as fence keys (`search_seek` reads no seq).
struct Starts<'a>(&'a FragList);

impl FenceKeys for Starts<'_> {
    fn count(&self) -> usize {
        self.0.len()
    }
    fn key(&self, i: usize) -> &[u8] {
        self.0.start(i)
    }
    fn seq(&self, _: usize) -> Seq {
        0
    }
}

impl FragList {
    /// The list with no fragment. Allocates nothing.
    pub fn empty() -> FragList {
        FragList {
            heads: Vec::new(),
            start_off: Vec::new(),
            end_off: Vec::new(),
            keys: Vec::new(),
            seq_off: Vec::new(),
            seqs: Vec::new(),
            newest: Vec::new(),
            min_seq: 0,
            max_seq: 0,
            fence: None,
        }
    }

    /// Number of fragments.
    #[inline]
    pub fn len(&self) -> usize {
        self.newest.len()
    }

    /// Whether the list has no fragment.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.newest.is_empty()
    }

    /// Start of fragment `i`.
    ///
    /// # Panics
    ///
    /// When `i >= len()`.
    #[inline]
    pub fn start(&self, i: usize) -> &[u8] {
        &self.keys[self.start_off[i] as usize..self.end_off[i] as usize]
    }

    /// End of fragment `i`; `None`: unbounded, last fragment only.
    ///
    /// # Panics
    ///
    /// When `i >= len()`.
    #[inline]
    pub fn end(&self, i: usize) -> Option<&[u8]> {
        let (a, b) = (self.end_off[i] as usize, self.start_off[i + 1] as usize);
        if a == b { None } else { Some(&self.keys[a..b]) }
    }

    /// Sequences of fragment `i`: strictly descending, non-empty.
    ///
    /// # Panics
    ///
    /// When `i >= len()`.
    #[inline]
    pub fn seqs(&self, i: usize) -> &[Seq] {
        &self.seqs[self.seq_off[i] as usize..self.seq_off[i + 1] as usize]
    }

    /// Smallest sequence in the list; 0 when empty.
    pub fn min_seq(&self) -> Seq {
        self.min_seq
    }

    /// Largest sequence in the list; 0 when empty.
    pub fn max_seq(&self) -> Seq {
        self.max_seq
    }

    /// Σ n_seqs (the footer's `rd_seqs`).
    pub fn seq_count(&self) -> u64 {
        self.seqs.len() as u64
    }

    /// Σ start and end lengths (`rd_key_bytes`).
    pub fn key_bytes(&self) -> u64 {
        self.keys.len() as u64
    }

    /// The newest covering sequence <= `snapshot`, or 0 (§3.1). Allocates
    /// nothing. Uses the process-wide kernels.
    #[inline]
    pub fn cover(&self, key: &[u8], snapshot: Seq) -> Seq {
        self.cover_with(gluon_simd::kernels(), key, snapshot)
    }

    /// [`FragList::cover`] with the kernels of `k`: §3.1's five steps.
    pub fn cover_with(&self, k: &Kernels, key: &[u8], snapshot: Seq) -> Seq {
        // Step 1 (the empty list, and a snapshot below every sequence).
        if self.is_empty() || snapshot < self.min_seq {
            return 0;
        }
        // Step 2: the last fragment whose start is <= key.
        let Some(i) = self.count_start_le(k, key).checked_sub(1) else {
            return 0;
        };
        // Step 3: a key at or past the end is in the gap after it.
        if let Some(e) = self.end(i) {
            let past = if planted(Canary::InclusiveEnd) {
                key > e
            } else {
                key >= e
            };
            if past {
                return 0;
            }
        }
        // Step 4: the latest reader's path, one load.
        let newest = self.newest[i];
        if newest <= snapshot {
            return newest;
        }
        // Step 5: the first sequence <= snapshot.
        let list = self.seqs(i);
        if list.len() > FIRST_LE_ABOVE {
            list.get(k.first_le_u64(list, snapshot))
                .copied()
                .unwrap_or(0)
        } else {
            list.iter().copied().find(|&q| q <= snapshot).unwrap_or(0)
        }
    }

    /// How many fragments start at or below `key`: the fence above 16
    /// fragments, else `rank16_u64` over `heads` and full compares on the
    /// fragments whose head ties the key's.
    #[inline]
    fn count_start_le(&self, k: &Kernels, key: &[u8]) -> usize {
        let n = self.len();
        if let Some(f) = &self.fence {
            let p = f.search_seek(&Starts(self), key, k);
            return if p < n && self.start(p) == key {
                p + 1
            } else {
                p
            };
        }
        let h = head_of(key);
        let (lt, le) = match <&[u64; RANK_LANES]>::try_from(self.heads.as_slice()) {
            Ok(heads) => k.rank16_u64(heads, n, h),
            // Unreachable: a list of 1 to 16 fragments has 16 head lanes.
            Err(_) => gluon_simd::scalar::rank16_u64(&[0; RANK_LANES], 0, h),
        };
        // Heads below the key's are smaller keys, heads above it larger
        // ones; the ties `lt..le` are settled in key order.
        let mut c = lt as usize;
        let le = (le as usize).min(n);
        while c < le && self.start(c) <= key {
            c += 1;
        }
        c
    }

    /// How many fragments start below `key`.
    #[inline]
    fn count_start_lt(&self, k: &Kernels, key: &[u8]) -> usize {
        let c = self.count_start_le(k, key);
        if c > 0 && self.start(c - 1) == key {
            c - 1
        } else {
            c
        }
    }

    /// How many fragments end at or below `key` (all of them lie before it).
    #[inline]
    fn count_end_le(&self, k: &Kernels, key: &[u8]) -> usize {
        match self.locate_with(k, key) {
            Ok(i) | Err(i) => i,
        }
    }

    /// Ok(i): `key` is inside fragment i. Err(i): `key` is in the gap before fragment i.
    pub fn locate(&self, key: &[u8]) -> std::result::Result<usize, usize> {
        self.locate_with(gluon_simd::kernels(), key)
    }

    fn locate_with(&self, k: &Kernels, key: &[u8]) -> std::result::Result<usize, usize> {
        if self.is_empty() {
            return Err(0);
        }
        let c = self.count_start_le(k, key);
        match c.checked_sub(1) {
            Some(i) if self.end(i).is_none_or(|e| key < e) => Ok(i),
            _ => Err(c),
        }
    }

    /// No two touching fragments with equal lists (§2.2, "canonical form").
    pub fn is_canonical(&self) -> bool {
        (1..self.len()).all(|i| !self.joins(i - 1))
    }

    /// Whether fragment `i` touches fragment `i + 1` with an equal list.
    fn joins(&self, i: usize) -> bool {
        self.end(i) == Some(self.start(i + 1)) && self.seqs(i) == self.seqs(i + 1)
    }

    /// The end of the last fragment: `None` when it is unbounded or the
    /// list is empty.
    fn last_end(&self) -> Option<&[u8]> {
        self.len().checked_sub(1).and_then(|i| self.end(i))
    }

    /// Exact heap bytes, the fence included.
    pub fn memory_bytes(&self) -> u64 {
        let cols = size_of::<u64>() * self.heads.capacity()
            + size_of::<u32>()
                * (self.start_off.capacity() + self.end_off.capacity() + self.seq_off.capacity())
            + self.keys.capacity()
            + size_of::<Seq>() * (self.seqs.capacity() + self.newest.capacity());
        (cols + self.fence.as_ref().map_or(0, FenceIndex::memory_bytes)) as u64
    }

    /// Exact heap bytes of the columns of a list of these totals, without the
    /// fence: the charge 049a takes before it decodes a section. Saturates
    /// rather than overflow on hostile totals.
    pub fn column_bytes(fragments: u64, seqs: u64, key_bytes: u64) -> u64 {
        if fragments == 0 {
            // Nothing is allocated for an empty list (only `seqs` and `keys`
            // could be, by a caller that asked for room it did not use).
            return seqs.saturating_mul(8).saturating_add(key_bytes);
        }
        let heads = fragments.max(RANK_LANES as u64);
        let offsets = fragments.saturating_mul(3).saturating_add(2);
        heads
            .saturating_mul(8)
            .saturating_add(offsets.saturating_mul(4))
            .saturating_add(key_bytes)
            .saturating_add(seqs.saturating_mul(8))
            .saturating_add(fragments.saturating_mul(8))
    }

    /// Test hook: the `heads` column (§3.1), without the padding lanes.
    #[cfg(test)]
    pub(crate) fn test_heads(&self) -> &[u64] {
        &self.heads[..self.len()]
    }

    /// Test hook: the `newest` column (§3.1).
    #[cfg(test)]
    pub(crate) fn test_newest(&self) -> &[Seq] {
        &self.newest
    }

    /// Test hook: the fence over the starts, present exactly when
    /// `len() > FENCE_ABOVE`.
    #[cfg(test)]
    pub(crate) fn test_fence(&self) -> Option<&FenceIndex> {
        self.fence.as_ref()
    }
}

impl Clone for FragList {
    /// Exact-size copies of the columns, and the fence rebuilt (it holds no
    /// key, only heads and prefixes derived from the starts).
    fn clone(&self) -> FragList {
        let mut l = FragList {
            heads: self.heads.clone(),
            start_off: self.start_off.clone(),
            end_off: self.end_off.clone(),
            keys: self.keys.clone(),
            seq_off: self.seq_off.clone(),
            seqs: self.seqs.clone(),
            newest: self.newest.clone(),
            min_seq: self.min_seq,
            max_seq: self.max_seq,
            fence: None,
        };
        if self.fence.is_some() {
            l.fence = Some(FenceIndex::build(&Starts(&l)));
        }
        l
    }
}

impl PartialEq for FragList {
    fn eq(&self, other: &FragList) -> bool {
        self.len() == other.len()
            && (0..self.len()).all(|i| {
                self.start(i) == other.start(i)
                    && self.end(i) == other.end(i)
                    && self.seqs(i) == other.seqs(i)
            })
    }
}

impl Eq for FragList {}

/// Builds a [`FragList`] from records in key order, one allocation per
/// column sized up front.
#[derive(Debug)]
pub struct FragListBuilder {
    heads: Vec<u64>,
    start_off: Vec<u32>,
    end_off: Vec<u32>,
    keys: Vec<u8>,
    seq_off: Vec<u32>,
    seqs: Vec<Seq>,
    newest: Vec<Seq>,
    min_seq: Seq,
    max_seq: Seq,
    /// The last fragment pushed is unbounded.
    unbounded: bool,
}

impl FragListBuilder {
    /// A builder with room for exactly these totals: at most seven
    /// allocations, of [`FragList::column_bytes`] bytes in all. Pushing
    /// within them allocates nothing; `finish` allocates only the fence.
    pub fn with_capacity(fragments: usize, seqs: usize, key_bytes: usize) -> Self {
        let offsets = if fragments == 0 {
            0
        } else {
            fragments.saturating_add(1)
        };
        FragListBuilder {
            heads: Vec::with_capacity(head_lanes(fragments)),
            start_off: Vec::with_capacity(offsets),
            end_off: Vec::with_capacity(fragments),
            keys: Vec::with_capacity(key_bytes),
            seq_off: Vec::with_capacity(offsets),
            seqs: Vec::with_capacity(seqs),
            newest: Vec::with_capacity(fragments),
            min_seq: 0,
            max_seq: 0,
            unbounded: false,
        }
    }

    /// Appends one fragment after the last. Checks: keys <= 1,024 bytes;
    /// `start < end` when bounded; `start >= ` the previous end; only the
    /// last fragment unbounded; `seqs` non-empty, strictly descending, each
    /// in 1..=MAX_SEQ. Touching equal lists are allowed here (see is_canonical).
    /// A list whose key bytes or sequences would pass `u32::MAX` is
    /// [`FragError::TooLarge`].
    pub fn push(
        &mut self,
        start: &[u8],
        end: Option<&[u8]>,
        seqs: &[Seq],
    ) -> std::result::Result<(), FragError> {
        let end_len = end.map_or(0, <[u8]>::len);
        if start.len() > MAX_KEY_LEN || end_len > MAX_KEY_LEN {
            return Err(FragError::KeyTooLong);
        }
        if end.is_some_and(|e| start >= e) {
            return Err(FragError::EmptyRange);
        }
        if !self.newest.is_empty() {
            if self.unbounded {
                return Err(FragError::UnboundedNotLast);
            }
            // The previous end is the tail of `keys`.
            let prev_end = self
                .end_off
                .last()
                .and_then(|&o| self.keys.get(o as usize..))
                .unwrap_or_default();
            if start < prev_end {
                return Err(FragError::Unsorted);
            }
        }
        if seqs.is_empty() {
            return Err(FragError::NoSeqs);
        }
        if seqs.iter().any(|&q| q == 0 || q > MAX_SEQ) {
            return Err(FragError::SeqOutOfRange);
        }
        if seqs.windows(2).any(|w| w[0] <= w[1]) {
            return Err(FragError::SeqsNotDescending);
        }
        let room =
            |used: usize, add: usize| used.checked_add(add).is_some_and(|t| t <= offset_max());
        if !room(self.keys.len(), start.len() + end_len) || !room(self.seqs.len(), seqs.len()) {
            return Err(FragError::TooLarge);
        }
        self.put(start, end, None, seqs);
        Ok(())
    }

    /// Opens the offset columns before the first fragment.
    #[inline]
    fn begin(&mut self) {
        if self.start_off.is_empty() {
            self.start_off.push(0);
            self.seq_off.push(0);
        }
    }

    /// Appends one fragment whose list is `head` (if any) then `tail`,
    /// unchecked: the fragmenter's outputs are valid by construction, and
    /// their totals were counted (and checked against `u32`) beforehand.
    fn put(&mut self, start: &[u8], end: Option<&[u8]>, head: Option<Seq>, tail: &[Seq]) {
        debug_assert!(head.is_some() || !tail.is_empty());
        self.open(start, end);
        if let Some(h) = head {
            self.seqs.push(h);
        }
        self.seqs.extend_from_slice(tail);
        self.close();
    }

    /// Starts one fragment, unchecked: its bounds and head. Its list is
    /// what is appended to `seqs` before [`FragListBuilder::close`].
    #[inline]
    fn open(&mut self, start: &[u8], end: Option<&[u8]>) {
        self.begin();
        self.keys.extend_from_slice(start);
        self.end_off.push(self.keys.len() as u32);
        if let Some(e) = end {
            self.keys.extend_from_slice(e);
        }
        self.start_off.push(self.keys.len() as u32);
        self.heads.push(head_of(start));
        self.unbounded = end.is_none();
    }

    /// Ends the fragment [`FragListBuilder::open`] started: its list is
    /// the sequences appended since (non-empty, strictly descending).
    #[inline]
    fn close(&mut self) {
        let from = self.seq_off.last().map_or(0, |&o| o as usize);
        let list = self.seqs.get(from..).unwrap_or_default();
        debug_assert!(!list.is_empty());
        let newest = list.first().copied().unwrap_or(0);
        let oldest = list.last().copied().unwrap_or(0);
        self.seq_off.push(self.seqs.len() as u32);
        self.note_seqs(newest, oldest);
        self.newest.push(newest);
    }

    /// Appends fragments `a..b` of `src` unchanged, column by column.
    fn copy_run(&mut self, src: &FragList, a: usize, b: usize) {
        if a >= b {
            return;
        }
        self.begin();
        // Offsets move by `here - there`; u32 wrapping arithmetic is exact
        // because every result fits (the totals were checked).
        let (k0, k1) = (src.start_off[a], src.start_off[b]);
        let kd = (self.keys.len() as u32).wrapping_sub(k0);
        self.keys
            .extend_from_slice(&src.keys[k0 as usize..k1 as usize]);
        for i in a..b {
            self.end_off.push(src.end_off[i].wrapping_add(kd));
            self.start_off.push(src.start_off[i + 1].wrapping_add(kd));
        }
        let (s0, s1) = (src.seq_off[a], src.seq_off[b]);
        let sd = (self.seqs.len() as u32).wrapping_sub(s0);
        let run = &src.seqs[s0 as usize..s1 as usize];
        self.seqs.extend_from_slice(run);
        self.seq_off
            .extend(src.seq_off[a + 1..=b].iter().map(|&o| o.wrapping_add(sd)));
        let newest = src.newest[a..b].iter().copied().max().unwrap_or(0);
        let oldest = run.iter().copied().min().unwrap_or(0);
        self.note_seqs(newest, oldest);
        self.heads.extend_from_slice(&src.heads[a..b]);
        self.newest.extend_from_slice(&src.newest[a..b]);
        self.unbounded = src.end(b - 1).is_none();
    }

    /// Folds a fragment's (or run's) newest and oldest sequence into the
    /// list's `max_seq` and `min_seq`; called before the fragments are
    /// appended to `newest`.
    #[inline]
    fn note_seqs(&mut self, newest: Seq, oldest: Seq) {
        if self.newest.is_empty() {
            self.min_seq = oldest;
            self.max_seq = newest;
        } else {
            self.min_seq = self.min_seq.min(oldest);
            self.max_seq = self.max_seq.max(newest);
        }
    }

    /// The list. Pads `heads` to 16 lanes for 1 to 16 fragments (within
    /// the capacity `with_capacity` reserved) and builds the fence above 16.
    pub fn finish(mut self) -> FragList {
        let n = self.newest.len();
        if (1..=RANK_LANES).contains(&n) {
            self.heads.resize(RANK_LANES, 0);
        }
        let mut l = FragList {
            heads: self.heads,
            start_off: self.start_off,
            end_off: self.end_off,
            keys: self.keys,
            seq_off: self.seq_off,
            seqs: self.seqs,
            newest: self.newest,
            min_seq: self.min_seq,
            max_seq: self.max_seq,
            fence: None,
        };
        if n > FENCE_ABOVE {
            l.fence = Some(FenceIndex::build(&Starts(&l)));
        }
        l
    }
}

/// Why [`FragListBuilder::push`] refused a fragment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FragError {
    /// A start or end longer than `MAX_KEY_LEN` (1,024 bytes).
    KeyTooLong,
    /// A bounded fragment whose start is not below its end.
    EmptyRange,
    /// A start below the previous fragment's end.
    Unsorted,
    /// A fragment after an unbounded one.
    UnboundedNotLast,
    /// An empty list.
    NoSeqs,
    /// A list that is not strictly descending.
    SeqsNotDescending,
    /// A sequence of 0 or above `MAX_SEQ`.
    SeqOutOfRange,
    /// The list would pass `u32::MAX` key bytes or sequences (its offsets
    /// are `u32`), or, for [`merge`], the caller's byte limit.
    TooLarge,
}

impl std::fmt::Display for FragError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let m = match self {
            FragError::KeyTooLong => "range bound longer than 1,024 bytes",
            FragError::EmptyRange => "fragment start not below its end",
            FragError::Unsorted => "fragment starts below the previous end",
            FragError::UnboundedNotLast => "unbounded fragment is not the last",
            FragError::NoSeqs => "fragment has no sequence",
            FragError::SeqsNotDescending => "fragment sequences not strictly descending",
            FragError::SeqOutOfRange => "fragment sequence outside 1..=MAX_SEQ",
            FragError::TooLarge => "fragment list above u32 offsets or the byte limit",
        };
        f.write_str(m)
    }
}

impl std::error::Error for FragError {}

/// Checks the arguments of `insert` (both forms): `1 <= r <= MAX_SEQ`,
/// `r > max_seq`, bounds of at most `MAX_KEY_LEN` bytes, `start < end`
/// when bounded.
fn check_insert(max_seq: Seq, start: &[u8], end: Option<&[u8]>, r: Seq) -> Result<()> {
    let bad = |m: String| Err(Error::InvalidArgument(m));
    if r == 0 || r > MAX_SEQ {
        return bad(format!(
            "range tombstone sequence {r} outside 1..={MAX_SEQ}"
        ));
    }
    if r <= max_seq {
        return bad(format!(
            "range tombstone sequence {r} not above the list's newest {max_seq}"
        ));
    }
    let end_len = end.map_or(0, <[u8]>::len);
    if start.len() > MAX_KEY_LEN || end_len > MAX_KEY_LEN {
        return bad(format!(
            "range bound of {} bytes, above {MAX_KEY_LEN}",
            start.len().max(end_len)
        ));
    }
    if let Some(e) = end
        && start.cmp(e) != Ordering::Less
    {
        return bad("range start not below its end".to_owned());
    }
    Ok(())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod impl_tests;

#[cfg(test)]
mod guard_tests;
