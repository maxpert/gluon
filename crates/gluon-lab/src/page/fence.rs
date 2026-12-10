//! Fence index: the first key's head of each page, searched with SIMD
//! (design 03 §5.1 stage S4; the fence columns of design 02 §6.2).
//!
//! A static 16-ary tree of 4-byte heads. Level 0 holds one head per page
//! (the page's first user key), padded to whole 64-byte nodes with
//! `HEAD_PAD`. Level `k + 1` holds one head per node of level `k`: that
//! node's last key. The top level is one node. A search ranks the needle's
//! head in one node per level with `rank16_i32`.
//!
//! **Node-local prefixes** (design 02 §6.2, "Degenerate heads"). Every node
//! takes its heads after its own prefix length `npl`: the common prefix of
//! the key just before the node's first page and the node's last key (for
//! the leftmost node of a level, the common prefix of every fence, `tcp`).
//! A descent only enters a node whose key interval `(before, last]` holds
//! the needle, so the needle shares that prefix and its head at `npl`
//! compares exactly as its full key does, up to ties. With sequential or
//! `tenant:entity:id` keys, where heads after one table-wide prefix
//! collapse into long runs of equal values, the node-local heads stay
//! distinct.
//!
//! **Ties.** Equal heads decide nothing; a tie run inside a node is settled
//! by binary search on the full first keys (at most 16 entries), read from
//! the pages (in memory) or from the separator copy (file mode).

use std::cmp::Ordering;

use gluon_simd::Kernels;
use gluon_storage::key::{HEAD_PAD, head};

use super::Page;
use super::layout::{FLAG_CONT_PREV, PageView, cmp_bytes};

/// One node: 16 little-endian `i32` heads, one cache line.
#[derive(Debug, Clone, Copy)]
#[repr(C, align(64))]
struct Node([u8; 64]);

/// One level of the tree: its nodes are `nodes[start..start + count]`, and
/// it has `entries` real (unpadded) entries.
#[derive(Debug, Clone, Copy)]
struct Level {
    start: usize,
    entries: usize,
}

/// Where the full first key of a page comes from when heads tie.
pub(crate) trait FirstKeys {
    /// Order of page `page`'s first user key against `key`. An unreadable
    /// page compares `Greater`, which only makes a search land earlier.
    fn cmp_first(&self, page: usize, key: &[u8], k: &Kernels) -> Ordering;
}

impl FirstKeys for [Page] {
    #[inline]
    fn cmp_first(&self, page: usize, key: &[u8], k: &Kernels) -> Ordering {
        self.get(page)
            .and_then(|p| PageView::parse(&p.bytes).ok())
            .and_then(|v| v.cmp_key(0, key, k).ok())
            .unwrap_or(Ordering::Greater)
    }
}

/// The pages' first keys, copied: the tie source when pages are not in
/// memory (design 02 §6.2 reads them from the index block on a tie).
#[derive(Debug, Default)]
pub struct Separators {
    keys: Vec<u8>,
    ends: Vec<u32>,
}

impl Separators {
    /// A copy of `keys`, in order.
    pub fn from_keys(keys: &[Vec<u8>]) -> Separators {
        let mut s = Separators::default();
        for k in keys {
            s.keys.extend_from_slice(k);
            s.ends.push(s.keys.len() as u32);
        }
        s
    }

    fn key(&self, i: usize) -> Option<&[u8]> {
        let end = *self.ends.get(i)? as usize;
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        self.keys.get(start..end)
    }

    /// Bytes of memory the copy uses.
    pub fn bytes(&self) -> usize {
        self.keys.len() + 4 * self.ends.len()
    }
}

impl FirstKeys for Separators {
    #[inline]
    fn cmp_first(&self, page: usize, key: &[u8], k: &Kernels) -> Ordering {
        match self.key(page) {
            Some(f) => cmp_bytes(k, f, key),
            None => Ordering::Greater,
        }
    }
}

/// One fence per page: the head of the page's first key. Ties on the head
/// are settled against the full first key, read from the page.
#[derive(Debug, Default)]
pub struct FenceIndex {
    nodes: Vec<Node>,
    /// Prefix length of each node, parallel to `nodes`.
    npl: Vec<u16>,
    /// Levels, leaves first; the last is the root (one node).
    levels: Vec<Level>,
    /// The prefix every fence shares.
    tcp: Vec<u8>,
    /// Bit `p`: page `p` has `CONT_PREV`.
    cont_prev: Vec<u64>,
    pages: usize,
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl FenceIndex {
    /// Builds the fences for `pages`.
    pub fn build(pages: &[Page]) -> FenceIndex {
        let mut firsts = Vec::with_capacity(pages.len());
        let mut cont = Vec::with_capacity(pages.len());
        for p in pages {
            let (key, c) = match PageView::parse(&p.bytes) {
                Ok(v) => (v.key(0).unwrap_or_default(), v.flags & FLAG_CONT_PREV != 0),
                Err(_) => (Vec::new(), false),
            };
            firsts.push(key);
            cont.push(c);
        }
        Self::from_first_keys(&firsts, &cont)
    }

    /// Builds the fences from each page's first user key and `CONT_PREV`
    /// flag. Keys must be non-decreasing.
    pub fn from_first_keys(firsts: &[Vec<u8>], cont_prev: &[bool]) -> FenceIndex {
        let p = firsts.len();
        let mut idx = FenceIndex {
            pages: p,
            cont_prev: vec![0; p.div_ceil(64)],
            ..FenceIndex::default()
        };
        for (i, &c) in cont_prev.iter().enumerate().take(p) {
            if c {
                idx.cont_prev[i / 64] |= 1 << (i % 64);
            }
        }
        if p == 0 {
            return idx;
        }
        let tcp = common_prefix(&firsts[0], &firsts[p - 1]);
        idx.tcp = firsts[0][..tcp].to_vec();

        // Per entry of the current level: the first and last page it covers.
        let mut lo: Vec<usize> = (0..p).collect();
        let mut hi: Vec<usize> = (0..p).collect();
        loop {
            let entries = lo.len();
            let start = idx.nodes.len();
            idx.levels.push(Level { start, entries });
            let (mut next_lo, mut next_hi) = (Vec::new(), Vec::new());
            for (node_lo, node_hi) in lo.chunks(16).zip(hi.chunks(16)) {
                let (first_page, last_page) = (node_lo[0], node_hi[node_hi.len() - 1]);
                let last = &firsts[last_page];
                let npl = if first_page == 0 {
                    tcp
                } else {
                    common_prefix(&firsts[first_page - 1], last).max(tcp)
                };
                let mut node = [0u8; 64];
                for (lane, chunk) in node.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let h = match node_hi.get(lane) {
                        Some(&page) => head(firsts[page].get(npl..).unwrap_or_default()),
                        None => HEAD_PAD,
                    };
                    chunk.copy_from_slice(&h.to_le_bytes());
                }
                idx.nodes.push(Node(node));
                idx.npl.push(npl as u16);
                next_lo.push(first_page);
                next_hi.push(last_page);
            }
            if idx.nodes.len() - start == 1 {
                break;
            }
            (lo, hi) = (next_lo, next_hi);
        }
        idx
    }

    /// Number of fences (one per page).
    pub fn len(&self) -> usize {
        self.pages
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes of memory the index uses, for the "bytes of index per key"
    /// report.
    pub fn index_bytes(&self) -> usize {
        64 * self.nodes.len()
            + 2 * self.npl.len()
            + std::mem::size_of::<Level>() * self.levels.len()
            + self.tcp.len()
            + 8 * self.cont_prev.len()
    }

    /// Number of tree levels (diagnostics).
    pub fn depth(&self) -> usize {
        self.levels.len()
    }

    /// The page where a lookup of `key` starts, in `0..pages.len()` for a
    /// non-empty set. `pages` must be the pages the index was built from.
    pub fn search(&self, pages: &[Page], key: &[u8], kernels: &Kernels) -> usize {
        self.search_by(pages, key, kernels, &mut 0)
    }

    /// As [`FenceIndex::search`], settling ties with `src`, and adding the
    /// number of full-key comparisons made to `ties`.
    #[inline]
    pub(crate) fn search_by<S: FirstKeys + ?Sized>(
        &self,
        src: &S,
        key: &[u8],
        k: &Kernels,
        ties: &mut u64,
    ) -> usize {
        let p = self.pages;
        if p == 0 {
            return 0;
        }
        let (lower, eq) = self.lower_bound(src, key, k, ties);
        // The lookup starts on the page holding the key's first entry: page
        // `lower` when its first key is the needle and does not continue an
        // earlier page; otherwise the page before it.
        // The clamp only matters for an inconsistent index.
        if lower < p && eq && !self.is_cont_prev(lower) {
            lower
        } else {
            lower.saturating_sub(1).min(p - 1)
        }
    }

    fn is_cont_prev(&self, page: usize) -> bool {
        self.cont_prev
            .get(page / 64)
            .is_some_and(|w| w >> (page % 64) & 1 != 0)
    }

    /// The number of fences below `key`, and whether the fence at that
    /// position equals `key`.
    #[inline]
    fn lower_bound<S: FirstKeys + ?Sized>(
        &self,
        src: &S,
        key: &[u8],
        k: &Kernels,
        ties: &mut u64,
    ) -> (usize, bool) {
        let tcp = self.tcp.as_slice();
        let m = k.mismatch(key, tcp);
        if m < tcp.len() {
            return match key.get(m) {
                Some(&x) if x > tcp[m] => (self.pages, false),
                _ => (0, false),
            };
        }
        // `x` is the node's index within its level.
        let mut x = 0usize;
        for lvl in (0..self.levels.len()).rev() {
            let level = self.levels[lvl];
            let node = level.start + x;
            let (Some(heads), Some(&npl)) = (self.nodes.get(node), self.npl.get(node)) else {
                return (self.pages, false);
            };
            let h = head(key.get(usize::from(npl)..).unwrap_or_default());
            let (lt, le) = k.rank16_i32(&heads.0, h);
            let real = level.entries.saturating_sub(16 * x).min(16);
            let (lt, le) = ((lt as usize).min(real), (le as usize).min(real));
            let (c, eq) = if lt < le {
                self.settle_tie(src, lvl, x, lt, le, key, k, ties)
            } else {
                (lt, false)
            };
            if lvl == 0 {
                return (16 * x + c, eq);
            }
            if c >= real {
                // Past every key of this node: only possible at the root,
                // where it means past every fence.
                return (self.pages, false);
            }
            x = 16 * x + c;
        }
        (self.pages, false)
    }

    /// Entries `lt..le` of node `x` at level `lvl` tie on the head. Returns
    /// the position of the first of them whose key is `>= key`, and whether
    /// that key equals `key`.
    #[allow(clippy::too_many_arguments)]
    fn settle_tie<S: FirstKeys + ?Sized>(
        &self,
        src: &S,
        lvl: usize,
        x: usize,
        mut lo: usize,
        le: usize,
        key: &[u8],
        k: &Kernels,
        ties: &mut u64,
    ) -> (usize, bool) {
        let mut hi = le;
        let mut eq = false;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            *ties += 1;
            match src.cmp_first(self.entry_page(lvl, 16 * x + mid), key, k) {
                Ordering::Less => lo = mid + 1,
                o => {
                    eq = o == Ordering::Equal;
                    hi = mid;
                }
            }
        }
        // `hi` only moves down, and `eq` records the comparison at its
        // final value, which is where the search ends (`lo == hi`). When
        // every comparison was `Less`, `hi` stayed at `le` and `eq` is false.
        (lo, eq)
    }

    /// The page whose first key is entry `e` of level `lvl`: the last page
    /// covered by that entry.
    fn entry_page(&self, lvl: usize, e: usize) -> usize {
        // An entry of level `lvl` covers 16^lvl pages (fewer at the end).
        let span = 16usize.saturating_pow(lvl as u32);
        (e.saturating_add(1).saturating_mul(span) - 1).min(self.pages.saturating_sub(1))
    }
}
