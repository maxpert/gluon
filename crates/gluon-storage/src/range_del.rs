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
//!   its three blocks sized up front; it checks the structural rules and
//!   returns a [`FragError`], never panics.
//! - The fragmenter (§3.3, [`insert`], [`merge`], [`prune`], [`clip`],
//!   [`canonical`]): pure functions from lists to a new list. A merge can
//!   be far larger than its inputs (review 1, M1): [`merged_totals`]
//!   counts it without allocating, and `merge` takes a byte limit.
//! - [`MemFrags`] (§3.2): the memtable's list as leaves of 1 to 32
//!   fragments behind `Arc`s, with a heads tree over the leaves' first
//!   starts; an insert shares every leaf it does not meet.
//!
//! # Layout (§3.1)
//!
//! The columns of §3.1 live in three blocks, one per element type (§5
//! bench ruling C3: three allocations per list, not seven; one block for
//! all three types would need a byte view of a `u64` block, which is
//! `unsafe`):
//!
//! - `heads: Vec<u64>`: the heads tree (`head_lanes(n)` lanes), then
//!   `newest` (`n`), then, above 32 fragments, the end heads (`n`: the
//!   first 8 bytes of each end past `cp`, so `cover`'s step 3 reads
//!   neither offsets nor key bytes unless the key's head ties the end's;
//!   [`ENDS_ABOVE`] says why not at 32 or fewer), then `seqs`.
//! - `offs: Vec<u32>`: per fragment `start_off[i]`, `seq_off[i]`,
//!   `end_off[i]`, then `start_off[n]`, `seq_off[n]`: `3n + 2`, as the
//!   three columns held. One fragment's offsets sit together, so `cover`'s
//!   steps 3 to 5 read one or two cache lines of them, not three columns.
//! - `keys: Vec<u8>`.
//!
//! Fragment `i`'s start is `keys[start_off[i]..end_off[i]]` and its end is
//! `keys[end_off[i]..start_off[i + 1]]`, empty for the unbounded last
//! fragment (a bounded end is never empty: it is above the start). So
//! there are `n + 1` start offsets and `n` end offsets (the spec's
//! `n + 1`th end offset would repeat `start_off[n]`). Its list is
//! `seqs[seq_off[i]..seq_off[i + 1]]`, strictly descending, and
//! `newest[i]` is its first element. Every block is appended to in key
//! order, except the front of `heads` (the tree, `newest` and the end
//! heads), which the
//! builder reserves and `finish` writes.
//!
//! **Heads past the common prefix (§5 bench ruling B1).** A list keeps
//! `cp`, the common prefix length of its starts (that of the first and
//! the last, as they are sorted); the prefix itself is the first `cp`
//! bytes of the first start, so it costs no column. `heads[i]` is the
//! first 8 bytes of `start(i)[cp..]`, big-endian, zero-padded: keys like
//! the bench's `k000…` share their first 8 bytes, and heads taken from
//! byte 0 would all tie. The `heads` column is a static 16-ary tree
//! ([`build_levels`]): the `n` heads, then for each level above, the last
//! head of every 16 below, up to a root of at most 16, padded to 16 lanes
//! (a list of 1 to 16 fragments is just its 16 padded lanes). The upper
//! levels add about `n / 15` lanes; all of it is part of the block (and
//! of [`FragList::column_bytes`]). An empty list allocates nothing.
//! Offsets are `u32`, so a list holds less
//! than 4 GiB of key bytes and fewer than 2^32 sequences. Every builder
//! of a list checks this ([`Totals::fits`]) before it writes an offset:
//! `push`, `insert` and `MemFrags::insert` refuse, `MemFrags::to_list`
//! and `merge` return [`FragError::TooLarge`]. `prune`, `clip` and
//! `canonical` are bounded by their input.
//!
//! # Memory (rule 8)
//!
//! [`FragList::memory_bytes`] is the exact heap a list holds: its block
//! capacities plus its fence (none in a `MemFrags` leaf, whose
//! `memory_bytes` is its [`FragList::column_bytes`]). [`MemFrags::bytes`] is the exact heap of a
//! `MemFrags`: its slice of leaves, its top heads column, and for each leaf the `Arc`
//! block (counters plus the `FragList` struct) and the leaf's
//! `memory_bytes`. A leaf shared by two values is counted by each.
//!
//! # SIMD (rule 8)
//!
//! `cover`'s fragment search (B1) is one compare of the key with the
//! starts' prefix (below it: before every start; above it: at or after
//! the last), then one `rank16_u64` per level of the heads tree (17 to 32
//! heads, every `MemFrags` leaf above 16: two independent ranks of the
//! two halves, not a root and a child), and full compares only among
//! starts whose head ties the key's. A tie that runs across tree nodes
//! (starts that share 8 bytes past `cp` over more than one node) goes to
//! the fence (`FenceIndex::search_seek`, over the starts past `cp`, built
//! above 16 fragments), whose second head column settles long runs. A
//! `MemFrags` leaf (at most 32 fragments) has no fence (§5 bench round 3,
//! ruling D1): its two nodes are ranked exactly, so a tie across them is a
//! binary search over the tied starts' full keys, and building a fence on
//! every insert cost more (about 245 ns of a 1 µs insert) than it saved.
//! Step 3 compares the key's head past `cp` (taken once, in step 2) with
//! the end's, and its bytes past 8 only on a head tie. Its list scan is
//! `first_le_u64` for lists longer than 4. Key compares are loop-free word
//! compares up to 32 bytes and the `mismatch` kernel above (C4: a byte
//! loop over 3 to 7 byte tails was most of `cover`'s own time).
//! `MemFrags` searches its leaves the same way (`mem.rs`). The scalar
//! kernels are the oracles (`tests.rs`, `rdel_diff_*`; the scalar `cover`
//! oracle there is a full-key binary search). The fragmenter runs once
//! per range delete, flush or compaction and is scalar by reason (§8), but
//! it copies runs of untouched fragments block by block.

use std::cmp::Ordering;

use gluon_simd::Kernels;

use crate::error::{Error, Result};
use crate::fence::{FenceIndex, FenceKeys};
use crate::key::{MAX_KEY_LEN, MAX_SEQ};
use crate::page::{Canary, planted};

mod fragment;
mod gc;
mod mem;
mod span;

pub use fragment::{Totals, canonical, clip, insert, merge, merged_totals, prune};
pub(crate) use gc::{Beneath, GcCursor, run_covers};
pub use mem::MemFrags;
pub(crate) use span::{MemHeld, SpanCursor};

pub use crate::key::Seq;

/// Fragments per `MemFrags` leaf, at most (design 05 §8, in-memory constant).
pub const LEAF_FRAGMENTS: usize = 32;
/// A flat `FragList` has a fence when `len() > FENCE_ABOVE` (it settles
/// head ties that span nodes of the heads tree; see the module docs). A
/// `MemFrags` leaf has none (§5 bench round 3, ruling D1).
pub const FENCE_ABOVE: usize = 16;
/// `cover` uses `first_le_u64` for lists longer than `FIRST_LE_ABOVE`.
pub const FIRST_LE_ABOVE: usize = 4;

/// Lanes of `rank16_u64`.
const RANK_LANES: usize = 16;

/// A list keeps end heads (see the module docs) when it has more
/// fragments than this: `cover` on a flat list gains about 4 ns at 4,096
/// fragments, but a `MemFrags` leaf (at most 32) would pay more to build
/// them on every insert (35 to 45 ns) than its `cover` gains (§5 bench
/// round 3, measured).
const ENDS_ABOVE: usize = LEAF_FRAGMENTS;

/// End-head lanes of a list of `n` fragments.
#[inline]
fn end_lanes(n: usize) -> usize {
    if n > ENDS_ABOVE { n } else { 0 }
}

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
///
/// No loop (§5 bench ruling C4): a byte loop here was most of `cover`'s
/// own time, as LLVM turned it into a vector loop with a scalar tail for
/// the 3 to 7 byte tails `cover` meets past the common prefix. Below 8
/// bytes it reads two overlapping 4-byte words, or three single bytes;
/// an overlapping byte lands on the same bits from both reads.
#[inline]
fn head_of(k: &[u8]) -> u64 {
    if let Some(c) = k.first_chunk::<8>() {
        return u64::from_be_bytes(*c);
    }
    let n = k.len();
    if let (Some(hi), Some(lo)) = (k.first_chunk::<4>(), k.last_chunk::<4>()) {
        // 4 to 7 bytes: `lo`'s last byte is byte `n - 1`, at bit 64 - 8n.
        let hi = u64::from(u32::from_be_bytes(*hi)) << 32;
        return hi | (u64::from(u32::from_be_bytes(*lo)) << (64 - 8 * n));
    }
    match (k.first(), k.get(n / 2), k.last()) {
        // 1 to 3 bytes: bytes 0, n / 2 and n - 1 cover them all.
        (Some(&a), Some(&b), Some(&c)) => {
            (u64::from(a) << 56)
                | (u64::from(b) << (56 - 8 * (n / 2)))
                | (u64::from(c) << (64 - 8 * n))
        }
        _ => 0,
    }
}

/// Byte order of `x` against `y`, of the same length, at most 32: big-
/// endian words, the last one overlapping the one before it (its shared
/// bytes are equal, so the word order is the byte order). No call, and
/// no byte loop.
#[inline]
fn cmp_same_len(x: &[u8], y: &[u8]) -> Ordering {
    let n = x.len().min(y.len());
    if n < 8 {
        // Equal lengths: the zero padding is the same on both sides.
        return head_of(x).cmp(&head_of(y));
    }
    let word = |s: &[u8], i: usize| {
        s.get(i..)
            .and_then(<[u8]>::first_chunk::<8>)
            .map_or(0, |c| u64::from_be_bytes(*c))
    };
    let mut i = 0;
    while i + 8 < n {
        let (a, b) = (word(x, i), word(y, i));
        if a != b {
            return a.cmp(&b);
        }
        i += 8;
    }
    word(x, n - 8).cmp(&word(y, n - 8))
}

/// Byte order of `a` against `b`. Up to 32 shared bytes are compared as
/// big-endian words inline (no call for the short keys `cover` sees past
/// the common prefix); longer ones by the SIMD `mismatch` kernel.
#[inline]
fn cmp_keys(k: &Kernels, a: &[u8], b: &[u8]) -> Ordering {
    let n = a.len().min(b.len());
    if n > 32 {
        let m = k.mismatch(a, b);
        return match (a.get(m), b.get(m)) {
            (Some(x), Some(y)) => x.cmp(y),
            _ => a.len().cmp(&b.len()),
        };
    }
    let (x, y) = (
        a.get(..n).unwrap_or_default(),
        b.get(..n).unwrap_or_default(),
    );
    cmp_same_len(x, y).then(a.len().cmp(&b.len()))
}

/// Byte order of `a`, whose head ([`head_of`]) is `ha`, against `b`: the
/// heads first, and the bytes past them only when both go on past 8 (a
/// key of at most 8 bytes whose padded head equals the other's is a
/// prefix of it, or equal, so the lengths decide).
#[inline]
fn cmp_headed(k: &Kernels, a: &[u8], ha: u64, b: &[u8]) -> Ordering {
    let hb = head_of(b);
    if ha != hb {
        return ha.cmp(&hb);
    }
    match (a.get(8..), b.get(8..)) {
        (Some(x), Some(y)) if !x.is_empty() && !y.is_empty() => cmp_keys(k, x, y),
        _ => a.len().cmp(&b.len()),
    }
}

/// Common prefix length of `a` and `b`.
#[inline]
fn common_prefix(k: &Kernels, a: &[u8], b: &[u8]) -> usize {
    k.mismatch(a, b).min(a.len()).min(b.len())
}

/// Where `key` falls against `prefix`, the bytes every start shares (§5
/// bench ruling B1): `Less`, below every key that starts with it (it
/// diverges below, or is a proper prefix of it); `Greater`, above every
/// such key; `Equal`, it starts with it.
#[inline]
fn prefix_side(k: &Kernels, key: &[u8], prefix: &[u8]) -> Ordering {
    let m = key.len().min(prefix.len());
    let head = key.get(..m).unwrap_or_default();
    match cmp_keys(k, head, prefix.get(..m).unwrap_or_default()) {
        Ordering::Equal if key.len() < prefix.len() && !planted(Canary::PrefixShortKey) => {
            Ordering::Less
        }
        Ordering::Greater if planted(Canary::PrefixAboveAsBelow) => Ordering::Less,
        o => o,
    }
}

/// Lanes the `heads` column holds for `n` entries: none when empty, 16
/// (padded) up to 16, else the `n` heads, then each upper level of the
/// heads tree, then the root's 16 lanes (see [`build_levels`]).
#[inline]
fn head_lanes(n: usize) -> usize {
    usize::try_from(head_lanes_u64(n as u64)).unwrap_or(usize::MAX)
}

/// [`head_lanes`] over `u64`, saturating (hostile totals).
fn head_lanes_u64(n: u64) -> u64 {
    let lanes = RANK_LANES as u64;
    match n {
        0 => 0,
        _ if n <= lanes => lanes,
        _ => {
            let (mut sum, mut m) = (0u64, n);
            while m > lanes {
                sum = sum.saturating_add(m);
                m = m.div_ceil(lanes);
            }
            sum.saturating_add(lanes)
        }
    }
}

/// Completes a heads column whose first `n` lanes are the heads (level 0)
/// into the static 16-ary tree [`rank_tree`] searches, `head_lanes(n)`
/// lanes in all. Level `l + 1` holds the last (largest) head of each run
/// of 16 of level `l`, the levels follow one another, and the root (the
/// first level of at most 16) is padded to 16 lanes; up to 16 heads,
/// level 0 is the root. So 16 lanes from any node's start are in bounds;
/// lanes past a node's real entries are never counted (`rank16_u64` takes
/// the count).
fn build_levels(heads: &mut Vec<u64>, n: usize) {
    heads.resize(head_lanes(n), 0);
    fill_levels(heads, n);
}

/// [`build_levels`] in place: `t` is `head_lanes(n)` lanes whose first
/// `n` are the heads; the rest are written.
fn fill_levels(t: &mut [u64], n: usize) {
    if n == 0 {
        return;
    }
    let (mut start, mut m) = (0usize, n);
    while m > RANK_LANES {
        let up = m.div_ceil(RANK_LANES);
        for b in 0..up {
            let last = (RANK_LANES * b + RANK_LANES - 1).min(m - 1);
            let h = t.get(start + last).copied().unwrap_or(0);
            if let Some(x) = t.get_mut(start + m + b) {
                *x = h;
            }
        }
        start += m;
        m = up;
    }
    for x in t.iter_mut().skip(start + m) {
        *x = 0;
    }
}

/// Entries of level `l` of a heads tree over `n >= 1` heads: `ceil(n /
/// 16^l)`.
#[inline]
fn level_count(n: usize, l: usize) -> usize {
    ((n - 1) >> (4 * l)) + 1
}

/// Where `h` falls among the `n` sorted heads of the tree in `heads`
/// ([`build_levels`]): `(lt, le, open)`, the heads below `h` and at or
/// below it, and whether the run of heads equal to `h` may go on past
/// `le` (into the next node, which this search did not rank). One
/// `rank16_u64` per level. `None` when the column does not have the
/// tree's shape (never, for a column `build_levels` made).
///
/// The level offsets are worked out in registers (C4: the arrays they
/// were kept in were zeroed on every call): the root's offset is the sum
/// of the levels below it, and each step down subtracts the next level's
/// count, `ceil(n / 16^l)`.
#[inline]
fn rank_tree(k: &Kernels, heads: &[u64], n: usize, h: u64) -> Option<(usize, usize, bool)> {
    if n == 0 {
        return Some((0, 0, false));
    }
    if n <= RANK_LANES {
        let (lt, le) = k.rank16_u64(heads.first_chunk::<RANK_LANES>()?, n, h);
        return Some(((lt as usize).min(n), (le as usize).min(n), false));
    }
    let (mut top, mut off, mut m) = (0usize, 0usize, n);
    while m > RANK_LANES {
        off += m;
        m = m.div_ceil(RANK_LANES);
        top += 1;
    }
    // `x`: the node's index within level `l`, which starts at `off`.
    let (mut l, mut x) = (top, 0usize);
    loop {
        let base = RANK_LANES * x;
        let real = level_count(n, l).checked_sub(base)?.min(RANK_LANES);
        let node = heads.get(off + base..)?.first_chunk::<RANK_LANES>()?;
        let (lt, le) = k.rank16_u64(node, real, h);
        let (lt, le) = ((lt as usize).min(real), (le as usize).min(real));
        if l == 0 {
            return Some((base + lt, base + le, le == real && base + real < n));
        }
        if lt >= real {
            // Every node's largest head is below `h` (the root only).
            return Some((n, n, false));
        }
        // The first child whose largest head is `>= h`.
        x = base + lt;
        l -= 1;
        off = off.checked_sub(level_count(n, l))?;
    }
}

/// [`rank_tree`], but a list of 17 to 32 heads (every `MemFrags` leaf
/// above 16) is ranked as two independent nodes, its level 0 in two
/// halves, rather than through its root: one step of latency, not two,
/// and exact (never `open`).
#[inline]
fn rank_heads(k: &Kernels, heads: &[u64], n: usize, h: u64) -> Option<(usize, usize, bool)> {
    if n <= RANK_LANES || n > 2 * RANK_LANES {
        return rank_tree(k, heads, n, h);
    }
    let a = heads.first_chunk::<RANK_LANES>()?;
    let b = heads.get(RANK_LANES..)?.first_chunk::<RANK_LANES>()?;
    let (lt0, le0) = k.rank16_u64(a, RANK_LANES, h);
    let (lt1, le1) = k.rank16_u64(b, n - RANK_LANES, h);
    let lt = (lt0 as usize).min(RANK_LANES) + (lt1 as usize).min(n - RANK_LANES);
    let le = (le0 as usize).min(RANK_LANES) + (le1 as usize).min(n - RANK_LANES);
    Some((lt, le, false))
}

/// Sorted starts searched through a heads tree: a list's fragments, or
/// `MemFrags`'s leaves by their first start.
trait StartAt {
    /// Start `i`, for `i` below the count.
    fn start_at(&self, i: usize) -> &[u8];
}

/// How many of the starts `lo..hi` are `<= prefix ‖ rest`, where every
/// start begins with the `cp`-byte prefix and `h` is `rest`'s head: a
/// binary search comparing the starts past `cp` with `rest`, given that
/// the starts are sorted.
#[inline]
fn count_le_in<S: StartAt + ?Sized>(
    k: &Kernels,
    starts: &S,
    cp: usize,
    (rest, h): (&[u8], u64),
    mut lo: usize,
    mut hi: usize,
) -> usize {
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let s = starts.start_at(mid).get(cp..).unwrap_or_default();
        if cmp_headed(k, rest, h, s) == Ordering::Less {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// What [`count_le_heads`] found.
struct CountLe<'k> {
    /// How many starts are `<= key`; `Err(lo)`: a head tie runs on past
    /// one node of the tree, every start before `lo` is below the key,
    /// and the caller settles the rest.
    count: std::result::Result<usize, usize>,
    /// The key past the prefix and its head, when the key starts with
    /// the prefix (`None`: it is below or above every start).
    rest: Option<(&'k [u8], u64)>,
}

/// How many of the `n` sorted starts, all sharing `prefix`, are `<= key`,
/// through the heads tree over their bytes past it (§5 bench ruling B1):
/// one compare with the prefix, one `rank16_u64` per tree level, and full
/// compares only among starts whose head ties the key's.
#[inline]
fn count_le_heads<'k, S: StartAt + ?Sized>(
    k: &Kernels,
    starts: &S,
    heads: &[u64],
    n: usize,
    prefix: &[u8],
    key: &'k [u8],
) -> CountLe<'k> {
    let done = |c: usize| CountLe {
        count: Ok(c),
        rest: None,
    };
    if n == 0 {
        return done(0);
    }
    let cp = prefix.len();
    match prefix_side(k, key, prefix) {
        Ordering::Less => return done(0),
        Ordering::Greater => return done(n),
        Ordering::Equal => {}
    }
    // One start is its own prefix (`cp` is its length): the key starts
    // with it, so is at or past it, with no head to take or rank.
    if n == 1 && starts.start_at(0).len() == cp {
        return done(1);
    }
    // The key starts with the prefix: search on the rest.
    let rest = key.get(cp..).unwrap_or_default();
    let r = (rest, head_of(rest));
    let count = match rank_heads(k, heads, n, r.1) {
        None => Ok(count_le_in(k, starts, cp, r, 0, n)),
        // No start's head ties the key's: the ranks decided it.
        Some((lt, le, _)) if lt == le => Ok(lt),
        Some((lt, _, true)) => Err(lt),
        Some((lt, le, false)) => Ok(count_le_in(k, starts, cp, r, lt, le)),
    };
    CountLe {
        count,
        rest: Some(r),
    }
}

/// Immutable; Send + Sync. A table's decoded section, or one memtable leaf
/// (design 05 §3.1). See the module docs for the layout.
///
/// Equality is logical: the same fragments with the same lists.
#[derive(Debug)]
pub struct FragList {
    /// The `u64` block (§5 bench ruling C3): the heads tree
    /// (`head_lanes(n)` lanes, from 0), then `newest` (`n`, from `nw`),
    /// then the end heads (`end_lanes(n)`, from `nw + n`), then `seqs`.
    heads: Vec<u64>,
    /// The `u32` block: per fragment `i`, `start_off[i]`, `seq_off[i]`,
    /// `end_off[i]`; then `start_off[n]`, `seq_off[n]`. Empty when empty.
    offs: Vec<u32>,
    keys: Vec<u8>,
    /// Fragments.
    n: usize,
    /// Where `newest` starts in `heads`: `head_lanes(n)`.
    nw: usize,
    min_seq: Seq,
    max_seq: Seq,
    /// `cp`, the common prefix length of the starts (of the first and the
    /// last, as they are sorted); 0 when empty. `heads` and the fence are
    /// over the starts past it (§5 bench ruling B1).
    cp: usize,
    /// Over the starts past `cp`, exactly when `len() > FENCE_ABOVE`, except
    /// in a `MemFrags` leaf, which has none (§5 bench round 3, ruling D1).
    fence: Option<FenceIndex>,
}

/// The starts of a list past their common prefix, as fence keys
/// (`search_seek` reads no seq).
struct Suffixes<'a>(&'a FragList);

impl FenceKeys for Suffixes<'_> {
    fn count(&self) -> usize {
        self.0.len()
    }
    fn key(&self, i: usize) -> &[u8] {
        self.0.start(i).get(self.0.cp..).unwrap_or_default()
    }
    fn seq(&self, _: usize) -> Seq {
        0
    }
}

impl StartAt for FragList {
    #[inline]
    fn start_at(&self, i: usize) -> &[u8] {
        self.start(i)
    }
}

impl FragList {
    /// The list with no fragment. Allocates nothing.
    pub fn empty() -> FragList {
        FragList {
            heads: Vec::new(),
            offs: Vec::new(),
            keys: Vec::new(),
            n: 0,
            nw: 0,
            min_seq: 0,
            max_seq: 0,
            cp: 0,
            fence: None,
        }
    }

    /// Number of fragments.
    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether the list has no fragment.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// `start_off[i]`, for `i <= len()`.
    #[inline]
    fn so(&self, i: usize) -> usize {
        self.offs[3 * i] as usize
    }

    /// `seq_off[i]`, for `i <= len()`.
    #[inline]
    fn qo(&self, i: usize) -> usize {
        self.offs[3 * i + 1] as usize
    }

    /// `end_off[i]`, for `i < len()`.
    #[inline]
    fn eo(&self, i: usize) -> usize {
        self.offs[3 * i + 2] as usize
    }

    /// Every sequence, fragment by fragment.
    #[inline]
    fn all_seqs(&self) -> &[Seq] {
        self.heads
            .get(self.nw + self.n + end_lanes(self.n)..)
            .unwrap_or_default()
    }

    /// The end heads: `head_of(end(i)[cp..])` for every fragment but the
    /// last (whose end need not share the prefix; its lane is unused).
    /// Empty at [`ENDS_ABOVE`] fragments or fewer.
    #[inline]
    fn end_heads(&self) -> &[u64] {
        let at = self.nw + self.n;
        self.heads
            .get(at..at + end_lanes(self.n))
            .unwrap_or_default()
    }

    /// The `newest` column.
    #[inline]
    fn newest_col(&self) -> &[Seq] {
        self.heads
            .get(self.nw..self.nw + self.n)
            .unwrap_or_default()
    }

    /// Start of fragment `i`.
    ///
    /// # Panics
    ///
    /// When `i >= len()`.
    #[inline]
    pub fn start(&self, i: usize) -> &[u8] {
        &self.keys[self.so(i)..self.eo(i)]
    }

    /// End of fragment `i`; `None`: unbounded, last fragment only.
    ///
    /// # Panics
    ///
    /// When `i >= len()`.
    #[inline]
    pub fn end(&self, i: usize) -> Option<&[u8]> {
        let (a, b) = (self.eo(i), self.so(i + 1));
        if a == b { None } else { Some(&self.keys[a..b]) }
    }

    /// Sequences of fragment `i`: strictly descending, non-empty.
    ///
    /// # Panics
    ///
    /// When `i >= len()`.
    #[inline]
    pub fn seqs(&self, i: usize) -> &[Seq] {
        &self.all_seqs()[self.qo(i)..self.qo(i + 1)]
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
        self.all_seqs().len() as u64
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
        let found = self.count_start_le_at(k, key);
        let Some(i) = found.0.checked_sub(1) else {
            return 0;
        };
        // Step 3: a key at or past the end is in the gap after it. Below
        // the last fragment the key lies between two starts, so it shares
        // their prefix, as does the end between them (which is bounded):
        // compare the head step 2 took of the key past the prefix with the
        // end's, kept in the `u64` block (C4: no offsets and no key bytes
        // unless the heads tie).
        let o = match found.1 {
            Some((rest, h)) if i + 1 < self.len() => match self.end_heads().get(i) {
                Some(&eh) if eh != h => Some(h.cmp(&eh)),
                // A tie, or a list without end heads: the end's bytes.
                _ => {
                    let e = self.end(i).unwrap_or_default();
                    Some(cmp_headed(k, rest, h, e.get(self.cp..).unwrap_or_default()))
                }
            },
            _ => self.end(i).map(|e| cmp_keys(k, key, e)),
        };
        if let Some(o) = o {
            let past = if planted(Canary::InclusiveEnd) {
                o == Ordering::Greater
            } else {
                o != Ordering::Less
            };
            if past {
                return 0;
            }
        }
        // Step 4: the latest reader's path, one load.
        let newest = self.newest_col().get(i).copied().unwrap_or(0);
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

    /// The prefix every start shares: `cp` bytes (§5 bench ruling B1).
    #[inline]
    fn prefix(&self) -> &[u8] {
        match self.len() {
            0 => &[],
            _ => self.keys.get(..self.cp).unwrap_or_default(),
        }
    }

    /// How many fragments start at or below `key` (§3.1 step 2, §5 bench
    /// ruling B1): one compare with the starts' common prefix, then the
    /// heads tree over the bytes past it (`rank16_u64` per level), and
    /// full compares only on a head tie. A tie that runs past one node of
    /// the tree (starts sharing 8 bytes past the prefix, across more than
    /// a node) goes to the fence, whose second head column settles it.
    #[inline]
    fn count_start_le(&self, k: &Kernels, key: &[u8]) -> usize {
        self.count_start_le_at(k, key).0
    }

    /// [`FragList::count_start_le`], with the key past the prefix and its
    /// head when the key starts with the prefix.
    #[inline]
    fn count_start_le_at<'k>(
        &self,
        k: &Kernels,
        key: &'k [u8],
    ) -> (usize, Option<(&'k [u8], u64)>) {
        let found = count_le_heads(k, self, &self.heads, self.n, self.prefix(), key);
        match found.count {
            Ok(c) => (c, found.rest),
            Err(lo) => (self.count_le_tied(k, key, lo), found.rest),
        }
    }

    /// [`FragList::count_start_le`] for a key whose head ties those of a
    /// run of starts from `lo` on that spans tree nodes; the key starts
    /// with the prefix, and every start before `lo` is below it.
    #[cold]
    fn count_le_tied(&self, k: &Kernels, key: &[u8], lo: usize) -> usize {
        let n = self.len();
        let cp = self.cp;
        let rest = key.get(cp..).unwrap_or_default();
        let Some(f) = &self.fence else {
            return count_le_in(k, self, cp, (rest, head_of(rest)), lo, n);
        };
        let p = f.search_seek(&Suffixes(self), rest, k);
        if p < n && self.start(p).get(cp..) == Some(rest) {
            p + 1
        } else {
            p
        }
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
            Some(i)
                if self
                    .end(i)
                    .is_none_or(|e| cmp_keys(k, key, e) == Ordering::Less) =>
            {
                Ok(i)
            }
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
            + size_of::<u32>() * self.offs.capacity()
            + self.keys.capacity();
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
        let heads = head_lanes_u64(fragments);
        let offsets = fragments.saturating_mul(3).saturating_add(2);
        heads
            .saturating_mul(8)
            .saturating_add(offsets.saturating_mul(4))
            .saturating_add(key_bytes)
            .saturating_add(seqs.saturating_mul(8))
            .saturating_add(fragments.saturating_mul(8))
            .saturating_add(if fragments > ENDS_ABOVE as u64 {
                fragments.saturating_mul(8)
            } else {
                0
            })
    }

    /// This list as a flat list: with its fence above 16 fragments, built
    /// here when it has none (a copy of a `MemFrags` leaf, §5 bench round
    /// 3, ruling D1).
    pub(super) fn into_flat(mut self) -> FragList {
        if self.n > FENCE_ABOVE && self.fence.is_none() {
            self.fence = Some(FenceIndex::build(&Suffixes(&self)));
        }
        self
    }

    /// Test hook: the `heads` column (§3.1), level 0 of the heads tree
    /// (without its padding and upper levels).
    #[cfg(test)]
    pub(crate) fn test_heads(&self) -> &[u64] {
        &self.heads[..self.len()]
    }

    /// Test hook: the `newest` column (§3.1).
    #[cfg(test)]
    pub(crate) fn test_newest(&self) -> &[Seq] {
        self.newest_col()
    }

    /// Test hook: the fence over the starts, present exactly when
    /// `len() > FENCE_ABOVE`.
    #[cfg(test)]
    pub(crate) fn test_fence(&self) -> Option<&FenceIndex> {
        self.fence.as_ref()
    }
}

impl Clone for FragList {
    /// Exact-size copies of the blocks, and the fence rebuilt (it holds no
    /// key, only heads and prefixes derived from the starts) when there is
    /// one: a `MemFrags` leaf's clone stays without (D1).
    fn clone(&self) -> FragList {
        let mut l = FragList {
            heads: self.heads.clone(),
            offs: self.offs.clone(),
            keys: self.keys.clone(),
            n: self.n,
            nw: self.nw,
            min_seq: self.min_seq,
            max_seq: self.max_seq,
            cp: self.cp,
            fence: None,
        };
        if self.fence.is_some() {
            l.fence = Some(FenceIndex::build(&Suffixes(&l)));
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

/// Builds a [`FragList`] from records in key order, its blocks sized up
/// front.
#[derive(Debug)]
pub struct FragListBuilder {
    /// The `u64` block: `front` reserved lanes (the heads tree, `newest`
    /// and the end heads, which `finish` writes), then the sequences.
    words: Vec<u64>,
    front: usize,
    /// The `u32` block, as the list's (`finish` appends the last pair).
    offs: Vec<u32>,
    keys: Vec<u8>,
    /// Fragments pushed.
    n: usize,
    min_seq: Seq,
    max_seq: Seq,
    /// The last fragment pushed is unbounded.
    unbounded: bool,
}

impl FragListBuilder {
    /// A builder with room for exactly these totals: at most three
    /// allocations (§5 bench ruling C3: one block per element type, `u64`,
    /// `u32` and bytes), of [`FragList::column_bytes`] bytes in all.
    /// Pushing within them allocates nothing; `finish` allocates only the
    /// fence.
    pub fn with_capacity(fragments: usize, seqs: usize, key_bytes: usize) -> Self {
        let (front, offsets) = if fragments == 0 {
            (0, 0)
        } else {
            (
                head_lanes(fragments)
                    .saturating_add(fragments)
                    .saturating_add(end_lanes(fragments)),
                fragments.saturating_mul(3).saturating_add(2),
            )
        };
        let mut words = Vec::with_capacity(front.saturating_add(seqs));
        words.resize(front, 0);
        FragListBuilder {
            words,
            front,
            offs: Vec::with_capacity(offsets),
            keys: Vec::with_capacity(key_bytes),
            n: 0,
            min_seq: 0,
            max_seq: 0,
            unbounded: false,
        }
    }

    /// Sequences pushed.
    #[inline]
    fn seq_len(&self) -> usize {
        self.words.len() - self.front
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
        if self.n > 0 {
            if self.unbounded {
                return Err(FragError::UnboundedNotLast);
            }
            // The previous end is the tail of `keys`.
            let prev_end = self
                .offs
                .get(3 * (self.n - 1) + 2)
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
        if !room(self.keys.len(), start.len() + end_len) || !room(self.seq_len(), seqs.len()) {
            return Err(FragError::TooLarge);
        }
        self.put(start, end, None, seqs);
        Ok(())
    }

    /// Appends one fragment whose list is `head` (if any) then `tail`,
    /// unchecked: the fragmenter's outputs are valid by construction, and
    /// their totals were counted (and checked against `u32`) beforehand.
    fn put(&mut self, start: &[u8], end: Option<&[u8]>, head: Option<Seq>, tail: &[Seq]) {
        debug_assert!(head.is_some() || !tail.is_empty());
        self.open(start, end);
        if let Some(h) = head {
            self.words.push(h);
        }
        self.words.extend_from_slice(tail);
        self.close();
    }

    /// Starts one fragment, unchecked: its bounds. Its list is what is
    /// appended ([`FragListBuilder::push_seqs`]) before
    /// [`FragListBuilder::close`].
    #[inline]
    fn open(&mut self, start: &[u8], end: Option<&[u8]>) {
        let q = self.seq_len() as u32;
        self.offs.push(self.keys.len() as u32);
        self.offs.push(q);
        self.keys.extend_from_slice(start);
        self.offs.push(self.keys.len() as u32);
        if let Some(e) = end {
            self.keys.extend_from_slice(e);
        }
        self.unbounded = end.is_none();
    }

    /// Appends a run of the open fragment's list.
    #[inline]
    fn push_seqs(&mut self, seqs: &[Seq]) {
        self.words.extend_from_slice(seqs);
    }

    /// Ends the fragment [`FragListBuilder::open`] started: its list is
    /// the sequences appended since (non-empty, strictly descending).
    #[inline]
    fn close(&mut self) {
        let from = self.offs.get(3 * self.n + 1).map_or(0, |&o| o as usize);
        let list = self.words.get(self.front + from..).unwrap_or_default();
        debug_assert!(!list.is_empty());
        let newest = list.first().copied().unwrap_or(0);
        let oldest = list.last().copied().unwrap_or(0);
        self.note_seqs(newest, oldest);
        self.n += 1;
    }

    /// Appends fragments `a..b` of `src` unchanged, block by block.
    fn copy_run(&mut self, src: &FragList, a: usize, b: usize) {
        if a >= b {
            return;
        }
        // Offsets move by `here - there`; u32 wrapping arithmetic is exact
        // because every result fits (the totals were checked).
        let (k0, k1) = (src.so(a), src.so(b));
        let kd = (self.keys.len() as u32).wrapping_sub(k0 as u32);
        self.keys.extend_from_slice(&src.keys[k0..k1]);
        let (s0, s1) = (src.qo(a), src.qo(b));
        let sd = (self.seq_len() as u32).wrapping_sub(s0 as u32);
        if let Some(run) = src.offs.get(3 * a..3 * b) {
            for &[so, qo, eo] in run.as_chunks::<3>().0 {
                self.offs.push(so.wrapping_add(kd));
                self.offs.push(qo.wrapping_add(sd));
                self.offs.push(eo.wrapping_add(kd));
            }
        }
        let run = &src.all_seqs()[s0..s1];
        self.words.extend_from_slice(run);
        let newest = src.newest_col()[a..b].iter().copied().max().unwrap_or(0);
        let oldest = run.iter().copied().min().unwrap_or(0);
        self.note_seqs(newest, oldest);
        self.n += b - a;
        self.unbounded = src.end(b - 1).is_none();
    }

    /// Folds a fragment's (or run's) newest and oldest sequence into the
    /// list's `max_seq` and `min_seq`; called before the fragments are
    /// counted.
    #[inline]
    fn note_seqs(&mut self, newest: Seq, oldest: Seq) {
        if self.n == 0 {
            self.min_seq = oldest;
            self.max_seq = newest;
        } else {
            self.min_seq = self.min_seq.min(oldest);
            self.max_seq = self.max_seq.max(newest);
        }
    }

    /// The list. Takes `cp`, the starts' common prefix length, and writes
    /// the reserved front of the `u64` block (within the capacity
    /// `with_capacity` reserved): the heads past `cp` and the levels of
    /// the heads tree (B1), then `newest`. Builds the fence over the
    /// starts past `cp` above 16 fragments.
    pub fn finish(self) -> FragList {
        let mut l = self.finish_columns();
        if l.n > FENCE_ABOVE {
            l.fence = Some(FenceIndex::build(&Suffixes(&l)));
        }
        l
    }

    /// [`FragListBuilder::finish`] for a `MemFrags` leaf (§5 bench round
    /// 3, ruling D1): no fence at any size. A leaf holds at most
    /// [`LEAF_FRAGMENTS`] fragments, which [`rank_heads`] ranks as two
    /// nodes of 16 exactly (never `open`), so a head tie across them is a
    /// binary search over the tied starts, and the fence would never be
    /// read. Its `memory_bytes()` is its `column_bytes`.
    pub(super) fn finish_leaf(self) -> FragList {
        debug_assert!(self.n <= LEAF_FRAGMENTS);
        self.finish_columns()
    }

    /// [`FragListBuilder::finish`] without the fence.
    fn finish_columns(mut self) -> FragList {
        let n = self.n;
        let (lanes, need) = match n {
            0 => (0, 0),
            _ => {
                self.offs.push(self.keys.len() as u32);
                self.offs.push(self.seq_len() as u32);
                (head_lanes(n), head_lanes(n) + n + end_lanes(n))
            }
        };
        if self.front != need {
            // Reserved for another count (or none): move the sequences.
            self.words
                .splice(0..self.front, std::iter::repeat_n(0, need));
            self.front = need;
        }
        let (offs, keys) = (&self.offs, &self.keys);
        let start = |i: usize| -> &[u8] {
            let (a, b) = (offs[3 * i] as usize, offs[3 * i + 2] as usize);
            keys.get(a..b).unwrap_or_default()
        };
        let cp = match n {
            0 => 0,
            _ => common_prefix(gluon_simd::kernels(), start(0), start(n - 1)),
        };
        let (tree, rest) = self.words.split_at_mut(lanes);
        for (i, h) in tree.iter_mut().take(n).enumerate() {
            *h = head_of(start(i).get(cp..).unwrap_or_default());
        }
        fill_levels(tree, n);
        let (newest, rest) = rest.split_at_mut(n);
        let (ends, seqs) = rest.split_at_mut(end_lanes(n));
        for (i, q) in newest.iter_mut().enumerate() {
            *q = seqs.get(offs[3 * i + 1] as usize).copied().unwrap_or(0);
        }
        for (i, h) in ends.iter_mut().enumerate() {
            let (a, b) = (offs[3 * i + 2] as usize, offs[3 * i + 3] as usize);
            let end = keys.get(a..b).unwrap_or_default();
            *h = head_of(end.get(cp..).unwrap_or_default());
        }
        FragList {
            heads: self.words,
            offs: self.offs,
            keys: self.keys,
            n,
            nw: lanes,
            min_seq: self.min_seq,
            max_seq: self.max_seq,
            cp,
            fence: None,
        }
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

#[cfg(test)]
mod tree_tests;

#[cfg(test)]
mod prim_tests;

// Slice 049d §4.6, decision 4 (the red tests).
#[cfg(test)]
mod e2e_tests;
