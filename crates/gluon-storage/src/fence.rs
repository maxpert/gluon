//! In-memory SIMD fence index over a table's index block (slice 017).
//!
//! Built at `Table::open` from the verified index entries (each data
//! block's last internal key); no format change. It answers the two index
//! searches with exactly the results of `partition_point`:
//!
//! - [`FenceIndex::search_get`]: the number of entries `(k, s)` with
//!   `cmp_internal(k, s, key, snapshot) == Less`;
//! - [`FenceIndex::search_seek`]: the number of entries whose user key is
//!   `< key`.
//!
//! # Design
//!
//! Slice 017, requirement 1, after P1's `FenceIndex`
//! (`gluon-lab/src/page/fence.rs`), with two heads (maintainer ruling 1):
//!
//! - **Common prefix.** `cp` is the common prefix length of every index key
//!   (that of the first and the last, as keys are sorted). A needle that
//!   leaves the prefix is below or above every entry, decided by one
//!   `mismatch`. Held as a `usize`, so a prefix of `MAX_KEY_LEN` bytes
//!   works.
//! - **Head A.** One `i32` per entry: bytes `cp..cp + 4` of its key, zero
//!   padded, big-endian, top bit flipped (`key::head`), so signed order is
//!   byte order. Keys in order have non-decreasing heads, and a smaller
//!   head means a smaller key.
//! - **Tree.** A static 16-ary tree: level 0 holds the heads in 64-byte
//!   nodes of 16 little-endian lanes, padded with `HEAD_PAD`; each node of
//!   level `l + 1` holds the last (largest) head of 16 nodes of level `l`;
//!   the top level is one node. A search ranks the needle's head in one
//!   node per level with `rank16_i32` and descends into the first child
//!   whose largest head is `>=` the needle's. At level 0 the rank gives the
//!   first entry whose head is `>=` the needle's head (`lo`) and the end of
//!   the equal heads within the node.
//! - **Head B.** A run of more than 16 entries with equal head A (one tie
//!   run longer than a node) gets a second tree of the same shape over its
//!   own head column: bytes `rcp..rcp + 4`, where `rcp` is the run's own
//!   common prefix (`>= cp + 4` unless keys end inside head A). This is
//!   the "second head column" of the slice; taking it after the run's
//!   prefix rather than at `cp + 4` is what separates shape-3 keys
//!   (`tenantTTT:entityEEEEE:IIIIIIII`), whose bytes `cp + 4..cp + 8` are
//!   the constant `ntit` for every key.
//! - **Ties.** Entries whose heads equal the needle's are settled by a
//!   binary search with full-key compares, by `mismatch` from the shared
//!   prefix; a get then skips the needle's own versions with seqs above
//!   the snapshot by a galloping search on seqs.
//!
//! When the needle's head A differs from every entry's (the common case for
//! random and sequential keys), a search is one `rank16_i32` per level and
//! no key compare.

use std::cmp::Ordering;

use gluon_simd::Kernels;

use crate::key::{HEAD_PAD, Seq, head};

/// The index entries a fence index is built over and settles ties against.
///
/// Entry `i` is data block `i`'s last internal key `(key(i), seq(i))`.
/// Entries are strictly increasing in internal order (`cmp_internal`), as
/// `Table::open` verifies.
pub trait FenceKeys {
    /// Number of entries.
    fn count(&self) -> usize;
    /// User key of entry `i`, for `i < count()`.
    fn key(&self, i: usize) -> &[u8];
    /// Seq of entry `i`, for `i < count()`.
    fn seq(&self, i: usize) -> Seq;
}

/// Lanes per node.
const FANOUT: usize = 16;

#[cfg(debug_assertions)]
thread_local! {
    /// Fence searches run on this thread (debug builds only): lets tests
    /// check that `Table`'s point and seek paths go through the fence.
    static SEARCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Counts one fence search on this thread; nothing in release builds.
#[inline(always)]
fn count_search() {
    #[cfg(debug_assertions)]
    SEARCHES.with(|c| c.set(c.get() + 1));
}

/// The number of fence searches ([`FenceIndex::search_get`] and
/// [`FenceIndex::search_seek`]) run on the calling thread so far, in debug
/// builds; `None` in release builds, which keep no counter. For tests.
#[doc(hidden)]
pub fn debug_search_count() -> Option<u64> {
    #[cfg(debug_assertions)]
    {
        Some(SEARCHES.with(std::cell::Cell::get))
    }
    #[cfg(not(debug_assertions))]
    {
        None
    }
}

/// One node: 16 little-endian `i32` heads, one cache line.
#[derive(Debug, Clone, Copy)]
#[repr(C, align(64))]
struct Node([u8; 64]);

/// One level of a tree: its nodes are `nodes[start..]`, one per 16 of its
/// `entries` real (unpadded) heads.
#[derive(Debug, Clone, Copy)]
struct Level {
    start: usize,
    entries: usize,
}

/// A run of more than 16 entries with equal head A, and its head-B tree.
#[derive(Debug, Clone, Copy)]
struct Run {
    /// First entry of the run.
    start: usize,
    /// Number of entries.
    len: usize,
    /// Common prefix length of the run's keys; head B is taken after it.
    rcp: usize,
    /// The run's prefix bytes past the common prefix, `cp..rcp`, are
    /// `prefixes[p_off..p_off + rcp - cp]`.
    p_off: usize,
    /// The tree's levels: `levels[lv_start..lv_start + lv_len]`, leaves
    /// first.
    lv_start: usize,
    lv_len: usize,
}

/// No long run starts in a leaf node.
const NO_RUN: usize = usize::MAX;

/// Where the needle's head lands in a tree's level 0.
#[derive(Debug, Clone, Copy)]
struct Landing {
    /// First entry whose head is `>=` the needle's.
    lt: usize,
    /// First entry after `lt` in the same node whose head is `>` the
    /// needle's, or the node's end.
    le: usize,
    /// The equal heads may continue past `le` into the next node.
    open: bool,
}

/// A static 16-ary tree of key heads over a table's index entries.
///
/// Holds no copy of the keys: every search takes the [`FenceKeys`] it was
/// built from, to settle head ties. It copies only key prefixes: the
/// common prefix, and each long run's prefix past it (at most a seventeenth
/// of the run's key bytes), so the prefix checks read no index entry.
#[derive(Debug, Default)]
pub struct FenceIndex {
    /// Number of entries.
    n: usize,
    /// Common prefix length of every key.
    cp: usize,
    /// The common prefix (`..cp`), then each long run's prefix past it.
    prefixes: Vec<u8>,
    /// The head-A tree's nodes, then every run's head-B tree's nodes.
    nodes: Vec<Node>,
    /// The head-A tree's levels (`levels[..a_levels]`, leaves first), then
    /// the runs' levels.
    levels: Vec<Level>,
    a_levels: usize,
    /// Per head-A leaf node: the index in `runs` of the long run that
    /// starts in it, or `NO_RUN`. At most one can: a long run outlasts its
    /// first node.
    leaf_run: Vec<usize>,
    /// Runs of more than 16 equal heads A, in order.
    runs: Vec<Run>,
}

/// Common prefix length of `a` and `b` (build time only).
fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Head of `key` after `off` bytes; empty past its end.
#[inline]
fn head_at(key: &[u8], off: usize) -> i32 {
    head(key.get(off..).unwrap_or_default())
}

/// Order of `a` against `b`, both known to share their first `off` bytes
/// (falls back to the whole keys if either is shorter).
#[inline]
fn cmp_from(k: &Kernels, a: &[u8], b: &[u8], off: usize) -> Ordering {
    let (a, b) = match (a.get(off..), b.get(off..)) {
        (Some(x), Some(y)) => (x, y),
        _ => (a, b),
    };
    let m = k.mismatch(a, b);
    match (a.get(m), b.get(m)) {
        (Some(x), Some(y)) => x.cmp(y),
        _ => a.len().cmp(&b.len()),
    }
}

/// Where `key` leaves `prefix`: `Less` if it sorts below every key that
/// starts with `prefix`, `Greater` if above, `Equal` if it starts with it.
#[inline]
fn against_prefix(k: &Kernels, key: &[u8], prefix: &[u8]) -> Ordering {
    let m = k.mismatch(key, prefix);
    match (key.get(m), prefix.get(m)) {
        (_, None) => Ordering::Equal,
        (Some(x), Some(y)) if x > y => Ordering::Greater,
        _ => Ordering::Less,
    }
}

/// The shape of a tree over `m` heads (`m >= 1`): `(levels, nodes)`.
fn tree_shape(m: usize) -> (usize, usize) {
    let (mut levels, mut nodes, mut entries) = (0, 0, m);
    loop {
        let here = entries.div_ceil(FANOUT);
        levels += 1;
        nodes += here;
        if here <= 1 {
            return (levels, nodes);
        }
        entries = here;
    }
}

/// The largest real head of node `j` of `level` (lane `real - 1`), whose
/// nodes are in `nodes`.
#[inline]
fn node_last(nodes: &[Node], level: Level, j: usize) -> i32 {
    let real = level.entries.saturating_sub(FANOUT * j).min(FANOUT);
    nodes
        .get(level.start + j)
        .and_then(|n| n.0.as_chunks::<4>().0.get(real.wrapping_sub(1)))
        .map_or(HEAD_PAD, |b| i32::from_le_bytes(*b))
}

/// Appends the node whose 16 lanes are `lanes` (one 64-byte store on a
/// little-endian target).
#[inline(always)]
fn push_node(nodes: &mut Vec<Node>, lanes: &[i32; FANOUT]) {
    let mut node = [0u8; 64];
    for (out, h) in node.as_chunks_mut::<4>().0.iter_mut().zip(lanes) {
        *out = h.to_le_bytes();
    }
    nodes.push(Node(node));
}

/// Appends the levels above `leaves`, a tree's level 0 already in `nodes`
/// (and `levels`); returns the tree's number of levels. Each level takes
/// its heads (the largest of each child node) from the nodes just written,
/// so it allocates nothing beyond what `nodes` and `levels` were sized for
/// ([`tree_shape`]). Upper levels hold a fifteenth of a tree's nodes, so
/// their lane-by-lane fill is off the build's hot path.
fn push_upper(leaves: Level, nodes: &mut Vec<Node>, levels: &mut Vec<Level>) -> usize {
    let mut count = 1;
    let mut below = leaves;
    loop {
        let entries = below.entries.div_ceil(FANOUT);
        if entries <= 1 {
            return count;
        }
        let level = Level {
            start: nodes.len(),
            entries,
        };
        levels.push(level);
        count += 1;
        for j in 0..entries.div_ceil(FANOUT) {
            let mut lanes = [HEAD_PAD; FANOUT];
            for (lane, out) in lanes.iter_mut().enumerate() {
                let i = FANOUT * j + lane;
                if i < entries {
                    *out = node_last(nodes, below, i);
                }
            }
            push_node(nodes, &lanes);
        }
        below = level;
    }
}

/// Appends a tree over the `m` heads `head(0..m)` (`m >= 1`) to `nodes`
/// and `levels`, leaves first; returns the number of levels. A run's
/// head-B tree, whose heads are taken from the keys as the leaves are
/// written; [`push_tree_heads`] builds the head-A tree from its column.
fn push_tree(
    m: usize,
    head: impl Fn(usize) -> i32,
    nodes: &mut Vec<Node>,
    levels: &mut Vec<Level>,
) -> usize {
    let leaves = Level {
        start: nodes.len(),
        entries: m,
    };
    levels.push(leaves);
    for j in 0..m.div_ceil(FANOUT) {
        let base = FANOUT * j;
        let real = m.saturating_sub(base).min(FANOUT);
        let mut lanes = [HEAD_PAD; FANOUT];
        for (lane, out) in lanes.iter_mut().enumerate().take(real) {
            *out = head(base + lane);
        }
        push_node(nodes, &lanes);
    }
    push_upper(leaves, nodes, levels)
}

/// [`push_tree`] over the head column `heads` (non-empty): the leaves are
/// whole 16-head chunks of the column, copied a node at a time, and the
/// last chunk padded with `HEAD_PAD`.
fn push_tree_heads(heads: &[i32], nodes: &mut Vec<Node>, levels: &mut Vec<Level>) -> usize {
    let leaves = Level {
        start: nodes.len(),
        entries: heads.len(),
    };
    levels.push(leaves);
    let (full, rest) = heads.as_chunks::<FANOUT>();
    for lanes in full {
        push_node(nodes, lanes);
    }
    if !rest.is_empty() {
        let mut lanes = [HEAD_PAD; FANOUT];
        for (out, h) in lanes.iter_mut().zip(rest) {
            *out = *h;
        }
        push_node(nodes, &lanes);
    }
    push_upper(leaves, nodes, levels)
}

/// Whether `heads` may hold a run of more than 16 equal heads: such a run
/// has equal heads 16 apart, whatever the order of the rest. One
/// branch-free pass the compiler vectorizes; when it finds no such pair
/// (no 17 consecutive index entries share a head A, as in a table of
/// distinct keys), the build skips the two run passes.
fn may_have_long_run(heads: &[i32]) -> bool {
    let ahead = heads.get(FANOUT..).unwrap_or_default();
    heads
        .iter()
        .zip(ahead)
        .fold(false, |any, (a, b)| any | (a == b))
}

/// Lower bound of `h` in the tree whose levels (leaves first) are
/// `levels`, over `nodes`.
#[inline]
fn land(nodes: &[Node], levels: &[Level], h: i32, k: &Kernels) -> Landing {
    let total = levels.first().map_or(0, |l| l.entries);
    let past = Landing {
        lt: total,
        le: total,
        open: false,
    };
    // `x` is the node's index within its level.
    let mut x = 0usize;
    for (depth, level) in levels.iter().enumerate().rev() {
        let Some(node) = nodes.get(level.start + x) else {
            return past;
        };
        let base = FANOUT * x;
        let real = level.entries.saturating_sub(base).min(FANOUT);
        let (lt, le) = k.rank16_i32(&node.0, h);
        let (lt, le) = ((lt as usize).min(real), (le as usize).min(real));
        if depth == 0 {
            return Landing {
                lt: base + lt,
                le: base + le,
                open: le == real && base + real < level.entries,
            };
        }
        if lt >= real {
            // Every child's largest head is below `h`: only at the root,
            // where it means every entry is below the needle.
            return past;
        }
        x = base + lt;
    }
    past
}

/// First `i` in `lo..hi` with `key(i) >= key` (comparing from byte `off`,
/// which every key there shares with `key`), given every entry before `lo`
/// is below `key`; or `hi`. Also whether `key(i) == key` (false when no
/// compare was made at the result).
#[inline]
fn settle<K: FenceKeys + ?Sized>(
    keys: &K,
    key: &[u8],
    off: usize,
    mut lo: usize,
    mut hi: usize,
    k: &Kernels,
) -> (usize, bool) {
    let mut eq = false;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match cmp_from(k, keys.key(mid), key, off) {
            Ordering::Less => lo = mid + 1,
            o => {
                eq = o == Ordering::Equal;
                hi = mid;
            }
        }
    }
    // `eq` records the compare at the final `hi`, where the search ends.
    // When no compare was made there, `hi` is the initial bound, whose
    // entry (if any) has a larger head than the needle and so differs.
    (lo, eq)
}

impl FenceIndex {
    /// Builds the index over `keys`.
    ///
    /// Sizes every buffer exactly before it fills it (slice 049a, ruling
    /// 8): the build allocates the bytes the index keeps
    /// ([`memory_bytes`](Self::memory_bytes)) and one transient, the head-A
    /// column (`4 n` bytes, no more than the index's leaf nodes), with no
    /// growth and no shrink.
    pub fn build<K: FenceKeys + ?Sized>(keys: &K) -> FenceIndex {
        let n = keys.count();
        if n == 0 {
            return FenceIndex::default();
        }
        let cp = common_prefix(keys.key(0), keys.key(n - 1));
        let heads: Vec<i32> = (0..n).map(|i| head_at(keys.key(i), cp)).collect();
        // The runs of more than 16 equal heads A: counted, then described,
        // by the same walk; skipped when no two heads 16 apart are equal.
        let run_len = |start: usize| {
            let rest = heads.get(start..).unwrap_or_default();
            match rest.split_first() {
                Some((h, tail)) => 1 + tail.iter().take_while(|&x| x == h).count(),
                None => 1,
            }
        };
        let long_runs = may_have_long_run(&heads);
        let mut n_runs = 0;
        let mut start = 0;
        while long_runs && start < n {
            let len = run_len(start);
            if len > FANOUT {
                n_runs += 1;
            }
            start += len;
        }
        // Each run's prefix, levels and nodes follow the head-A tree's.
        let (a_levels, a_nodes) = tree_shape(n);
        let mut runs = Vec::with_capacity(n_runs);
        let (mut n_levels, mut n_nodes, mut n_prefix) = (a_levels, a_nodes, cp);
        let mut start = 0;
        while n_runs > 0 && start < n {
            let len = run_len(start);
            if len > FANOUT {
                let rcp = common_prefix(keys.key(start), keys.key(start + len - 1));
                let (lv_len, nodes) = tree_shape(len);
                runs.push(Run {
                    start,
                    len,
                    rcp,
                    p_off: n_prefix,
                    lv_start: n_levels,
                    lv_len,
                });
                n_prefix += rcp.saturating_sub(cp);
                n_levels += lv_len;
                n_nodes += nodes;
            }
            start += len;
        }
        let mut idx = FenceIndex {
            n,
            cp,
            prefixes: Vec::with_capacity(n_prefix),
            nodes: Vec::with_capacity(n_nodes),
            levels: Vec::with_capacity(n_levels),
            a_levels,
            leaf_run: vec![NO_RUN; n.div_ceil(FANOUT)],
            runs: Vec::new(),
        };
        idx.prefixes
            .extend_from_slice(keys.key(0).get(..cp).unwrap_or_default());
        push_tree_heads(&heads, &mut idx.nodes, &mut idx.levels);
        drop(heads);
        for (r, run) in runs.iter().enumerate() {
            idx.prefixes
                .extend_from_slice(keys.key(run.start).get(cp..run.rcp).unwrap_or_default());
            let (s, rcp) = (run.start, run.rcp);
            push_tree(
                run.len,
                |i| head_at(keys.key(s + i), rcp),
                &mut idx.nodes,
                &mut idx.levels,
            );
            if let Some(slot) = idx.leaf_run.get_mut(s / FANOUT) {
                *slot = r;
            }
        }
        idx.runs = runs;
        debug_assert_eq!(idx.nodes.len(), idx.nodes.capacity());
        debug_assert_eq!(idx.levels.len(), idx.levels.capacity());
        debug_assert_eq!(idx.prefixes.len(), idx.prefixes.capacity());
        debug_assert_eq!(idx.runs.len(), idx.runs.capacity());
        idx
    }

    /// Number of entries the index was built over.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether the index has no entries.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Bytes of memory the index holds (slice 017, requirement 3): its
    /// heap buffers, counted by length, which is deterministic.
    pub fn memory_bytes(&self) -> usize {
        size_of::<Node>() * self.nodes.len()
            + size_of::<Level>() * self.levels.len()
            + size_of::<usize>() * self.leaf_run.len()
            + size_of::<Run>() * self.runs.len()
            + self.prefixes.len()
    }

    /// `partition_point` of `cmp_internal(key(i), seq(i), key, snapshot) ==
    /// Less` over `keys`, which must be the entries the index was built
    /// from. In `0..=len()`.
    pub fn search_get<K: FenceKeys + ?Sized>(
        &self,
        keys: &K,
        key: &[u8],
        snapshot: Seq,
        kernels: &Kernels,
    ) -> usize {
        count_search();
        let (p, eq) = self.lower_bound(keys, key, kernels);
        if !eq {
            return p;
        }
        // Entries from `p` on with the needle's key, newest first, while
        // their seqs are above the snapshot, sort below `(key, snapshot)`.
        let n = self.n.min(keys.count());
        let above = |i: usize| {
            i < n && keys.seq(i) > snapshot && cmp_from(kernels, keys.key(i), key, self.cp).is_eq()
        };
        if !above(p) {
            return p;
        }
        // Gallop: `above` holds for `p..lo`.
        let mut lo = p + 1;
        let mut step = 1usize;
        let hi = loop {
            let probe = lo.saturating_add(step - 1);
            if probe >= n || !above(probe) {
                break probe.min(n);
            }
            lo = probe + 1;
            step = step.saturating_mul(2);
        };
        let (mut lo, mut hi) = (lo, hi);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if above(mid) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// `partition_point` of `key(i) < key` over `keys`, which must be the
    /// entries the index was built from. In `0..=len()`.
    pub fn search_seek<K: FenceKeys + ?Sized>(
        &self,
        keys: &K,
        key: &[u8],
        kernels: &Kernels,
    ) -> usize {
        count_search();
        self.lower_bound(keys, key, kernels).0
    }

    /// The number of entries whose user key is below `key`, and whether
    /// the entry there has user key `key`.
    #[inline]
    fn lower_bound<K: FenceKeys + ?Sized>(
        &self,
        keys: &K,
        key: &[u8],
        k: &Kernels,
    ) -> (usize, bool) {
        let n = self.n.min(keys.count());
        if n == 0 {
            return (0, false);
        }
        let cp = self.cp;
        match against_prefix(k, key, self.prefixes.get(..cp).unwrap_or_default()) {
            Ordering::Less => return (0, false),
            Ordering::Greater => return (n, false),
            Ordering::Equal => {}
        }
        let a_levels = self.levels.get(..self.a_levels).unwrap_or_default();
        let a = land(&self.nodes, a_levels, head_at(key, cp), k);
        if a.lt >= a.le {
            // No entry's head A equals the needle's: entry `lt` (if any) is
            // above it, every earlier one below.
            return (a.lt.min(n), false);
        }
        let lo = a.lt;
        if !a.open {
            return settle(keys, key, cp, lo, a.le.min(n), k);
        }
        // The equal heads A run on past this node.
        let run = self
            .leaf_run
            .get(lo / FANOUT)
            .and_then(|&r| self.runs.get(r))
            .filter(|r| r.start == lo);
        let Some(run) = run else {
            // A run of at most 16 (longer ones have a head-B tree).
            return settle(keys, key, cp, lo, lo.saturating_add(FANOUT).min(n), k);
        };
        self.lower_bound_in_run(keys, key, run, n, k)
    }

    /// As `lower_bound`, for a needle whose head A is that of `run`.
    #[inline]
    fn lower_bound_in_run<K: FenceKeys + ?Sized>(
        &self,
        keys: &K,
        key: &[u8],
        run: &Run,
        n: usize,
        k: &Kernels,
    ) -> (usize, bool) {
        let end = (run.start + run.len).min(n);
        let rcp = run.rcp;
        // The needle starts with the common prefix; check the rest of the
        // run's.
        let prefix = self
            .prefixes
            .get(run.p_off..run.p_off + rcp.saturating_sub(self.cp))
            .unwrap_or_default();
        match against_prefix(k, key.get(self.cp..).unwrap_or_default(), prefix) {
            Ordering::Less => return (run.start, false),
            Ordering::Greater => return (end, false),
            Ordering::Equal => {}
        }
        let levels = self
            .levels
            .get(run.lv_start..run.lv_start + run.lv_len)
            .unwrap_or_default();
        let b = land(&self.nodes, levels, head_at(key, rcp), k);
        let lo = run.start + b.lt;
        if b.lt >= b.le {
            return (lo.min(end), false);
        }
        let hi = if b.open { end } else { run.start + b.le };
        settle(keys, key, rcp, lo, hi.min(end), k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gluon_simd::SimdLevel;

    struct Keys(Vec<(Vec<u8>, Seq)>);

    impl FenceKeys for Keys {
        fn count(&self) -> usize {
            self.0.len()
        }
        fn key(&self, i: usize) -> &[u8] {
            &self.0[i].0
        }
        fn seq(&self, i: usize) -> Seq {
            self.0[i].1
        }
    }

    fn shape3(t: u64, e: u64, id: u64) -> Vec<u8> {
        format!("tenant{t:03}:entity{e:05}:{id:08}").into_bytes()
    }

    /// Shape-3 keys tie on head A for a whole tenant; head B, taken after
    /// the run's own prefix, separates them, so a search compares few
    /// full keys.
    #[test]
    fn shape3_runs_get_head_b() {
        let mut v = Vec::new();
        for t in 0..20 {
            for e in 0..40 {
                v.push((shape3(t, e, 15), 1));
            }
        }
        let keys = Keys(v);
        let f = FenceIndex::build(&keys);
        assert_eq!(f.runs.len(), 20, "one long run per tenant");
        for r in &f.runs {
            assert_eq!(r.len, 40);
            // `tenantTTT:entity000` is shared within a tenant.
            assert_eq!(r.rcp, "tenant000:entity000".len());
        }
        let k = Kernels::for_level(SimdLevel::Scalar).unwrap();
        for (i, (key, _)) in keys.0.iter().enumerate() {
            assert_eq!(f.search_seek(&keys, key, k), i);
        }
    }

    fn all_levels() -> Vec<&'static Kernels> {
        SimdLevel::available()
            .into_iter()
            .map(|l| Kernels::for_level(l).unwrap())
            .collect()
    }

    /// Checks every probe at every level against `partition_point`.
    fn check(keys: &Keys, probes: &[Vec<u8>], snaps: &[Seq]) {
        let f = FenceIndex::build(keys);
        for k in all_levels() {
            for p in probes {
                let want = keys.0.partition_point(|(x, _)| x.as_slice() < p.as_slice());
                assert_eq!(f.search_seek(keys, p, k), want, "seek {p:?}");
                for &s in snaps {
                    let want = keys.0.partition_point(|(x, xs)| {
                        crate::key::cmp_internal(x, *xs, p, s) == Ordering::Less
                    });
                    assert_eq!(f.search_get(keys, p, s, k), want, "get {p:?} at {s}");
                }
            }
        }
    }

    /// Every key of length 0 to 5 over `00 01 FF`: zero tails (equal
    /// zero-padded heads that are not a shared prefix), `FF` runs (heads
    /// equal to the pad), and long head runs whose own prefix is shorter
    /// than the head. Each subset by stride, so runs start at every lane.
    #[test]
    fn exhaustive_small_alphabet() {
        let mut all: Vec<Vec<u8>> = vec![vec![]];
        let mut last = vec![vec![]];
        for _ in 0..5 {
            let mut next = Vec::new();
            for k in &last {
                for b in [0x00u8, 0x01, 0xFF] {
                    let mut x: Vec<u8> = k.clone();
                    x.push(b);
                    next.push(x);
                }
            }
            all.extend(next.iter().cloned());
            last = next;
        }
        all.sort();
        let mut probes = all.clone();
        probes.push(vec![0x02]);
        probes.push(vec![0xFF; 7]);
        probes.push(vec![0x00; 7]);
        for stride in [1usize, 2, 3, 5] {
            for skip in 0..stride.min(3) {
                let keys = Keys(
                    all.iter()
                        .skip(skip)
                        .step_by(stride)
                        .enumerate()
                        .map(|(i, k)| (k.clone(), i as Seq % 3 + 1))
                        .collect(),
                );
                check(&keys, &probes, &[0, 1, 2, 3, crate::key::MAX_SEQ]);
            }
        }
    }

    /// Runs of 15 to 40 equal heads A (equal first 4 bytes, then a
    /// counter), starting at every lane of a node, and runs of one key at
    /// many seqs straddling nodes.
    #[test]
    fn runs_at_every_offset() {
        for lead in 0..17u8 {
            for len in [15u8, 16, 17, 31, 32, 33, 40] {
                let mut v: Vec<(Vec<u8>, Seq)> = (0..lead).map(|i| (vec![b'a', i], 1)).collect();
                for i in 0..len {
                    v.push((vec![b'm', b'm', b'm', b'm', i], 1));
                }
                // One key at many seqs, then a tail.
                for s in (1..=len as Seq).rev() {
                    v.push((b"n".to_vec(), s * 2));
                }
                v.push((b"z".to_vec(), 1));
                let keys = Keys(v);
                let mut probes: Vec<Vec<u8>> = keys.0.iter().map(|(k, _)| k.clone()).collect();
                for i in 0..=len {
                    probes.push(vec![b'm', b'm', b'm', b'm', i, 0]);
                }
                probes.extend([b"mmm".to_vec(), b"mmmm".to_vec(), b"mmmn".to_vec()]);
                let snaps: Vec<Seq> = (0..=2 * len as Seq + 1).collect();
                check(&keys, &probes, &snaps);
            }
        }
    }

    /// The tree build before slice 049a's ruling 8 (level by level through
    /// a copy of the heads), as the oracle for `push_tree`'s layout.
    fn reference_tree(heads: &[i32]) -> (Vec<[u8; 64]>, Vec<(usize, usize)>) {
        let (mut nodes, mut levels) = (Vec::new(), Vec::new());
        let mut cur = heads.to_vec();
        loop {
            levels.push((nodes.len(), cur.len()));
            let mut next = Vec::new();
            for chunk in cur.chunks(FANOUT) {
                let mut node = [0u8; 64];
                for (lane, out) in node.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let h = chunk.get(lane).copied().unwrap_or(HEAD_PAD);
                    out.copy_from_slice(&h.to_le_bytes());
                }
                nodes.push(node);
                next.extend(chunk.last());
            }
            if next.len() <= 1 {
                return (nodes, levels);
            }
            cur = next;
        }
    }

    /// Slice 049a, ruling 8: the exactly sized build lays out the same
    /// nodes and levels as the reference, at every size up to four levels
    /// deep, with `tree_shape` predicting both counts.
    #[test]
    fn exact_build_keeps_the_tree_layout() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for m in (1..=300).chain([4095, 4096, 4097, 65_536, 65_537]) {
            let mut heads: Vec<i32> = (0..m)
                .map(|_| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    (rng >> 40) as i32 - (1 << 23)
                })
                .collect();
            heads.sort_unstable();
            let (want_nodes, want_levels) = reference_tree(&heads);
            let (lv, nd) = tree_shape(m);
            let (mut nodes, mut levels) = (Vec::with_capacity(nd), Vec::with_capacity(lv));
            let got = push_tree(m, |i| heads[i], &mut nodes, &mut levels);
            assert_eq!(
                (got, levels.len(), nodes.len()),
                (lv, lv, nd),
                "m = {m}: shape"
            );
            assert_eq!(nodes.capacity(), nd, "m = {m}: nodes grew");
            assert_eq!(levels.capacity(), lv, "m = {m}: levels grew");
            let got_levels: Vec<(usize, usize)> =
                levels.iter().map(|l| (l.start, l.entries)).collect();
            assert_eq!(got_levels, want_levels, "m = {m}: levels");
            let got_nodes: Vec<[u8; 64]> = nodes.iter().map(|n| n.0).collect();
            assert!(got_nodes == want_nodes, "m = {m}: node bytes");
        }
    }

    /// The head-A tree's column path (`push_tree_heads`, whole-chunk leaf
    /// copies) lays out the same nodes and levels as the reference and as
    /// `push_tree`, with ties and at every size up to four levels deep.
    #[test]
    fn column_build_keeps_the_tree_layout() {
        let mut rng = 0x2545_F491_4F6C_DD1Du64;
        for m in (1..=300).chain([4095, 4096, 4097, 65_536, 65_537]) {
            let mut heads: Vec<i32> = (0..m)
                .map(|_| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    // Few distinct values at small sizes: ties and runs.
                    ((rng >> 40) as i32 - (1 << 23)) / (1 << (20 - (m % 21)))
                })
                .collect();
            heads.sort_unstable();
            let (want_nodes, want_levels) = reference_tree(&heads);
            let (lv, nd) = tree_shape(m);
            let (mut nodes, mut levels) = (Vec::with_capacity(nd), Vec::with_capacity(lv));
            let got = push_tree_heads(&heads, &mut nodes, &mut levels);
            assert_eq!(
                (got, levels.len(), nodes.len()),
                (lv, lv, nd),
                "m = {m}: shape"
            );
            assert_eq!(nodes.capacity(), nd, "m = {m}: nodes grew");
            assert_eq!(levels.capacity(), lv, "m = {m}: levels grew");
            let got_levels: Vec<(usize, usize)> =
                levels.iter().map(|l| (l.start, l.entries)).collect();
            assert_eq!(got_levels, want_levels, "m = {m}: levels");
            let got_nodes: Vec<[u8; 64]> = nodes.iter().map(|n| n.0).collect();
            assert!(got_nodes == want_nodes, "m = {m}: node bytes");
        }
    }

    /// `may_have_long_run` never misses a run of more than 16 equal heads,
    /// in any order, and on sorted heads finds exactly those.
    #[test]
    fn long_run_check_misses_no_run() {
        let longest = |h: &[i32]| {
            h.chunk_by(|a, b| a == b)
                .map(<[i32]>::len)
                .max()
                .unwrap_or(0)
        };
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for m in 0..200usize {
            for distinct in [1i32, 2, 5, 9, 13, 40, 1000] {
                let mut heads: Vec<i32> = (0..m)
                    .map(|_| {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        (rng % distinct as u64) as i32
                    })
                    .collect();
                if longest(&heads) > FANOUT {
                    assert!(may_have_long_run(&heads), "m = {m}, unsorted");
                }
                heads.sort_unstable();
                assert_eq!(
                    may_have_long_run(&heads),
                    longest(&heads) > FANOUT,
                    "m = {m}, distinct = {distinct}, sorted"
                );
            }
        }
    }

    #[test]
    fn heads_order_like_keys() {
        assert!(head_at(b"ab", 0) == head_at(b"ab\0", 0));
        assert!(head_at(b"ab", 0) < head_at(b"ab\x01", 0));
        assert!(head_at(b"\x7f", 0) < head_at(b"\x80", 0));
        assert_eq!(head_at(b"ab", 5), head(b""));
    }
}
