//! Slice 049b, acceptance §4.4: **allocation and memory** of the fragment
//! library, under a counting `GlobalAlloc` that forwards to `System`.
//!
//! Counts and live bytes are kept **per thread** (every measured call runs
//! on the test's own thread), so tests running in parallel do not disturb
//! each other.
//!
//! - `FragList::cover` and `MemFrags::cover` allocate nothing, at every
//!   size and snapshot.
//! - `FragListBuilder` with exact capacity allocates at most once per
//!   column ([`COLUMNS`], the seven heap columns of design 05 §3.1:
//!   `heads`, `start_off`, `end_off`, `keys`, `seq_off`, `seqs`, `newest`),
//!   exactly `column_bytes(...)` bytes, never grows a column (no allocation
//!   while pushing), and `finish` allocates only the fence: exactly what
//!   `FenceIndex::build` over the same starts allocates, and nothing at 16
//!   fragments or fewer.
//! - `memory_bytes()` is the exact heap a list holds (the bytes allocated
//!   on this thread by the call that made it, and still live): for the
//!   builder's lists and every fragmenter output.
//! - `MemFrags::bytes()` is the exact heap a `MemFrags` holds. **Decision
//!   (the slice leaves it open):** the top's heap bytes include its leaves'
//!   `Arc` allocations (`ArcInner` header plus the `FragList` struct), since
//!   the top owns them; without them `bytes()` would not be the heap.
//! - A narrow `MemFrags::insert` allocates at most `A × new leaves + B`,
//!   where (from the structure, §4.4) `A = COLUMNS + 1` (the leaf's columns
//!   and its `Arc`) plus the leaf's fence (what `FenceIndex::build`
//!   allocates over its starts, when it has more than 16 fragments), and
//!   `B = 1` (the top's boxed slice of leaves) plus the top's fence (what
//!   `FenceIndex::build` allocates over the leaves' first starts). The
//!   count less both fences' allocations is **the same at 100 and at 4,000
//!   fragments live** (the fences' own counts grow with their entry count
//!   by `Vec` growth inside `FenceIndex::build`, which this slice does not
//!   own: that is the one part allowed to differ).
//! - Fences are priced over the keys as they are, or (§5 bench ruling B1)
//!   over the keys past their common prefix when the heap the structure
//!   holds is that fence's (`fence_cost_of`).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_frag_alloc`.

mod rdel_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use gluon_storage::fence::{FenceIndex, FenceKeys};
use gluon_storage::fs::SimRng;
use gluon_storage::key::MAX_SEQ;
use gluon_storage::range_del::{self, FragList, FragListBuilder, MemFrags, Seq};

use rdel_util::oracle::{Frag, Tomb};
use rdel_util::{build_by_insert, frags_of, gens, mem_by_insert, totals};

// ---------------------------------------------------------------------------
// Counting allocator (per thread)

struct Counting;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
    static LIVE: Cell<i64> = const { Cell::new(0) };
}

fn count() {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
    }
}

fn live_add(n: i64) {
    let _ = LIVE.try_with(|c| c.set(c.get() + n));
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters touch only
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        live_add(layout.size() as i64);
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        live_add(layout.size() as i64);
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        live_add(new_size as i64 - layout.size() as i64);
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        live_add(-(layout.size() as i64));
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocations (`alloc`, `alloc_zeroed` and `realloc`) `f` makes on this
/// thread.
fn allocations<R>(f: impl FnOnce() -> R) -> (u64, R) {
    ALLOCS.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    (ALLOCS.with(Cell::get), r)
}

/// Bytes allocated on this thread and still live.
fn live() -> i64 {
    LIVE.with(Cell::get)
}

/// `f`'s allocations, and the heap bytes it left live (its result's).
fn measure<R>(f: impl FnOnce() -> R) -> (u64, i64, R) {
    let before = live();
    let (n, r) = allocations(f);
    (n, live() - before, r)
}

/// The seven heap columns of design 05 §3.1.
const COLUMNS: u64 = 7;

/// Size of the heap block of an `Arc<FragList>`: two counters, then the
/// list (`ArcInner`'s layout, `repr(C)`).
fn arc_block() -> u64 {
    let l = Layout::new::<[usize; 2]>()
        .extend(Layout::new::<FragList>())
        .expect("layout")
        .0
        .pad_to_align();
    l.size() as u64
}

// ---------------------------------------------------------------------------
// Fence allocation counts (FenceIndex is reused as it is)

struct Keys<'a>(Vec<&'a [u8]>);

impl FenceKeys for Keys<'_> {
    fn count(&self) -> usize {
        self.0.len()
    }
    fn key(&self, i: usize) -> &[u8] {
        self.0[i]
    }
    fn seq(&self, _: usize) -> Seq {
        0
    }
}

/// What `FenceIndex::build` allocates (count, live bytes) over `keys`.
fn fence_cost(keys: &[&[u8]]) -> (u64, i64) {
    let k = Keys(keys.to_vec());
    let (n, bytes, f) = measure(|| FenceIndex::build(&k));
    assert_eq!(
        bytes,
        f.memory_bytes() as i64,
        "FenceIndex::memory_bytes is its heap"
    );
    (n, bytes)
}

/// The fence cost over `keys` (`fence_cost`), or, when `held` (the heap
/// the structure holds beyond everything else) is the bytes of a fence
/// over the keys past their common prefix, that one's: §5 bench ruling B1
/// builds fences past the common prefix, and the price follows whichever
/// layout the code under test holds.
fn fence_cost_of(keys: &[&[u8]], held: Option<u64>) -> (u64, i64) {
    let full = fence_cost(keys);
    let cp = match keys {
        [] => 0,
        [first, .., last] => rdel_util::common_prefix(first, last),
        [only] => only.len(),
    };
    if cp == 0 {
        return full;
    }
    let past: Vec<&[u8]> = keys.iter().map(|k| &k[cp..]).collect();
    let past = fence_cost(&past);
    if held == Some(past.1 as u64) && held != Some(full.1 as u64) {
        past
    } else {
        full
    }
}

/// A list's fence cost: `fence_cost_of` its starts when it has more than
/// 16 fragments, else nothing.
fn list_fence_cost(l: &FragList) -> (u64, i64) {
    if l.len() <= range_del::FENCE_ABOVE {
        return (0, 0);
    }
    let starts: Vec<&[u8]> = (0..l.len()).map(|i| l.start(i)).collect();
    let cols = FragList::column_bytes(l.len() as u64, l.seq_count(), l.key_bytes());
    fence_cost_of(&starts, l.memory_bytes().checked_sub(cols))
}

/// The top fence's cost: over each leaf's first start.
fn top_fence_cost(m: &MemFrags) -> (u64, i64) {
    let starts: Vec<&[u8]> = m.leaves().iter().map(|l| l.start(0)).collect();
    let leaves: u64 = m
        .leaves()
        .iter()
        .map(|l| arc_block() + l.memory_bytes())
        .sum();
    let slice = size_of_val(m.leaves()) as u64;
    fence_cost_of(&starts, m.bytes().checked_sub(leaves + slice))
}

// ---------------------------------------------------------------------------
// Inputs

fn k6(i: u64) -> Vec<u8> {
    format!("k{i:06}").into_bytes()
}

/// `n` fragments `[k(2i), k(2i+1))`, lists of `list_len`, as plain data.
fn plain(n: usize, list_len: usize) -> Vec<Frag> {
    (0..n as u64)
        .map(|i| Frag {
            start: k6(2 * i),
            end: Some(k6(2 * i + 1)),
            seqs: (1..=list_len as Seq).rev().map(|s| s * 1000 + i).collect(),
        })
        .collect()
}

/// The `MemFrags` of `n` disjoint fragments inserted in shuffled order.
fn mem_of(n: u64, seed: u64) -> MemFrags {
    let mut rng = SimRng::new(seed);
    let mut order: Vec<u64> = (0..n).collect();
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let tombs: Vec<Tomb> = order
        .iter()
        .enumerate()
        .map(|(s, &i)| Tomb {
            start: k6(2 * i),
            end: Some(k6(2 * i + 1)),
            seq: s as Seq + 1,
        })
        .collect();
    mem_by_insert(&tombs)
}

fn probes_of(frags: &[Frag]) -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = vec![Vec::new(), vec![0xFF; 1024]];
    for f in frags {
        v.extend(gens::near(&[], &f.start));
        if let Some(e) = &f.end {
            v.extend(gens::near(&[], e));
        }
    }
    v
}

// ---------------------------------------------------------------------------
// Tests

/// §4.4: `FragList::cover` and `MemFrags::cover` allocate nothing, at
/// every size and snapshot.
#[test]
fn cover_allocates_nothing() {
    for n in [0usize, 1, 12, 16, 17, 256, 4096] {
        for list_len in [1usize, 2, 5, 16] {
            let frags = plain(n, list_len);
            let l = rdel_util::build(&frags);
            let probes = probes_of(&frags);
            let mut snaps: Vec<Seq> = vec![0, 1, 999, 1000, 5000, MAX_SEQ];
            snaps.extend((1..=list_len as Seq).map(|s| s * 1000 + n as Seq / 2));
            let _ = l.cover(b"warm", MAX_SEQ);
            let (a, sum) = allocations(|| {
                let mut sum = 0u64;
                for k in &probes {
                    for &s in &snaps {
                        sum = sum.wrapping_add(l.cover(k, s));
                    }
                }
                sum
            });
            assert_eq!(
                a, 0,
                "FragList::cover at {n} fragments, lists of {list_len}: {a} allocations"
            );
            std::hint::black_box(sum);
        }
        let m = mem_of(n as u64, 0xA110C ^ n as u64);
        let frags = frags_of(&m.to_list().expect("to_list"));
        let probes = probes_of(&frags);
        let snaps = [0, 1, n as Seq / 2, n as Seq, MAX_SEQ];
        let _ = m.cover(b"warm", MAX_SEQ);
        let (a, sum) = allocations(|| {
            let mut sum = 0u64;
            for k in &probes {
                for &s in &snaps {
                    sum = sum.wrapping_add(m.cover(k, s));
                }
            }
            sum
        });
        assert_eq!(a, 0, "MemFrags::cover at {n} fragments: {a} allocations");
        std::hint::black_box(sum);
    }
}

/// §4.4: `FragListBuilder` with exact capacity allocates once per column
/// and never grows one; `finish` allocates only the fence; and
/// `column_bytes + fence = memory_bytes` = the heap the list holds.
#[test]
fn builder_allocates_once_per_column() {
    for n in [0usize, 1, 2, 16, 17, 32, 33, 1000] {
        for list_len in [1usize, 3, 16] {
            let mut frags = plain(n, list_len);
            if let Some(last) = frags.last_mut() {
                last.end = None;
            }
            let ctx = format!("{n} fragments, lists of {list_len}");
            let (f, s, kb) = totals(&frags);
            let (a0, bytes0, mut b) = measure(|| FragListBuilder::with_capacity(f, s, kb));
            assert!(
                a0 <= COLUMNS,
                "{ctx}: with_capacity made {a0} allocations, at most {COLUMNS}"
            );
            let cols = FragList::column_bytes(f as u64, s as u64, kb as u64);
            assert_eq!(
                bytes0, cols as i64,
                "{ctx}: with_capacity bytes vs column_bytes"
            );
            let (a1, bytes1, ()) = measure(|| {
                for x in &frags {
                    b.push(&x.start, x.end.as_deref(), &x.seqs).expect("push");
                }
            });
            assert_eq!(a1, 0, "{ctx}: pushes allocated {a1} times (a column grew)");
            assert_eq!(
                bytes1, 0,
                "{ctx}: pushes changed the heap by {bytes1} bytes"
            );
            let (a2, bytes2, l) = measure(|| b.finish());
            let (fa, fb) = list_fence_cost(&l);
            assert_eq!(
                a2, fa,
                "{ctx}: finish made {a2} allocations, the fence alone {fa}"
            );
            assert_eq!(bytes2, fb, "{ctx}: finish's bytes vs the fence's");
            assert_eq!(
                l.memory_bytes(),
                cols + fb as u64,
                "{ctx}: memory_bytes vs column_bytes + fence"
            );
            assert_eq!(
                l.memory_bytes() as i64,
                bytes0 + bytes2,
                "{ctx}: memory_bytes vs the heap"
            );
            assert_eq!(frags_of(&l), frags, "{ctx}: content");
        }
    }
}

/// §4.1 / §4.4: `memory_bytes()` is the exact heap each fragmenter output
/// holds.
#[test]
fn memory_bytes_is_the_heap() {
    let e_cost = measure(FragList::empty);
    assert_eq!(
        e_cost.1,
        e_cost.2.memory_bytes() as i64,
        "empty: memory_bytes vs heap"
    );
    for seed in 0..8u64 {
        let c = gens::case(seed);
        let ctx = format!("seed {seed}");
        // Warm-up of anything lazily initialised.
        let _ = build_by_insert(&c.tombs[..1]);
        let mut l = FragList::empty();
        for (i, t) in c.tombs.iter().enumerate() {
            let (_, bytes, next) = measure(|| {
                range_del::insert(&l, &t.start, t.end.as_deref(), t.seq).expect("insert")
            });
            assert_eq!(
                bytes,
                next.memory_bytes() as i64,
                "{ctx}: insert {i}: memory_bytes vs heap"
            );
            l = next;
        }
        let half = c.tombs.len() / 2;
        let a = build_by_insert(&c.tombs[..half]);
        let b = build_by_insert(&c.tombs[half..]);
        let (_, bytes, m) = measure(|| range_del::merge(&[&a, &b], u64::MAX).expect("merge"));
        assert_eq!(bytes, m.memory_bytes() as i64, "{ctx}: merge");
        let oldest = c.tombs[c.tombs.len() / 3].seq;
        let (_, bytes, p) = measure(|| range_del::prune(&l, oldest, |s, _| s.len() % 2 == 1));
        assert_eq!(bytes, p.memory_bytes() as i64, "{ctx}: prune");
        let (_, bytes, x) = measure(|| range_del::clip(&l, Some(b"a"), Some(b"b\xFF")));
        assert_eq!(bytes, x.memory_bytes() as i64, "{ctx}: clip");
        let (_, bytes, y) = measure(|| range_del::canonical(&p));
        assert_eq!(bytes, y.memory_bytes() as i64, "{ctx}: canonical");
        let (_, bytes, z) = measure(|| l.clone());
        assert_eq!(bytes, z.memory_bytes() as i64, "{ctx}: clone");
        let mem = mem_by_insert(&c.tombs);
        let (_, bytes, t) = measure(|| mem.to_list().expect("to_list"));
        assert_eq!(bytes, t.memory_bytes() as i64, "{ctx}: to_list");
    }
}

/// `MemFrags::bytes()` is the exact heap the value holds (see the module
/// docs for the `Arc` blocks): built on this thread with every
/// intermediate value dropped, at several sizes.
#[test]
fn memfrags_bytes_is_the_heap() {
    let (_, bytes, m) = measure(MemFrags::new);
    assert_eq!(bytes, m.bytes() as i64, "empty MemFrags");
    for n in [1u64, 17, 33, 100, 1000, 4000] {
        let (_, bytes, m) = measure(|| mem_of(n, 0xB17E5 ^ n));
        let leaves: u64 = m.leaves().iter().map(|l| l.memory_bytes()).sum();
        assert_eq!(
            bytes,
            m.bytes() as i64,
            "{n} fragments: bytes() {} vs heap {bytes} (leaves' memory_bytes {leaves}, \
             {} leaves, Arc block {} B each)",
            m.bytes(),
            m.leaves().len(),
            arc_block()
        );
    }
}

/// The new leaves of `next` (not shared with `old`).
fn new_leaves<'a>(old: &MemFrags, next: &'a MemFrags) -> Vec<&'a Arc<FragList>> {
    next.leaves()
        .iter()
        .filter(|n| !old.leaves().iter().any(|o| Arc::ptr_eq(o, n)))
        .collect()
}

/// One narrow insert (inside the first fragment of a leaf with at most 30
/// fragments, preferring the fence class `fenced`): (allocations, new
/// leaves, their fences' allocations, the top fence's allocations).
fn narrow(m: &MemFrags, fenced: bool, ctx: &str) -> (u64, usize, u64, u64, bool) {
    let leaves = m.leaves();
    let pick = leaves
        .iter()
        .position(|l| l.len() <= 30 && (l.len() > 16) == fenced)
        .or_else(|| leaves.iter().position(|l| l.len() <= 30))
        .unwrap_or_else(|| panic!("{ctx}: no leaf with room"));
    let leaf = &leaves[pick];
    let s = leaf.start(0).to_vec();
    let mut e = s.clone();
    e.push(0);
    let r = m.max_seq() + 1;
    let _ = m.insert(b"warm", None, r).expect("warm-up insert");
    let (a, next) = allocations(|| m.insert(&s, Some(&e), r).expect("narrow insert"));
    let fresh = new_leaves(m, &next);
    let leaf_fences: u64 = fresh.iter().map(|l| list_fence_cost(l).0).sum();
    let (top, _) = top_fence_cost(&next);
    (a, fresh.len(), leaf_fences, top, leaf.len() > 16)
}

/// §4.4: a narrow `MemFrags::insert` allocates the same count at 100 and
/// at 4,000 fragments live (less the fences, see the module docs), and at
/// most `A × new leaves + B`.
#[test]
fn narrow_insert_allocations() {
    let small = mem_of(100, 0x100);
    let large = mem_of(4000, 0x4000);
    for fenced in [false, true] {
        let (a1, n1, lf1, top1, f1) = narrow(&small, fenced, "100 fragments");
        let (a2, n2, lf2, top2, f2) = narrow(&large, f1, "4,000 fragments");
        for (ctx, a, n, lf, top) in [("100", a1, n1, lf1, top1), ("4,000", a2, n2, lf2, top2)] {
            assert_eq!(
                n, 1,
                "{ctx} fragments: a narrow insert into a leaf with room made {n} new leaves"
            );
            let bound = (COLUMNS + 1) * n as u64 + lf + 1 + top;
            assert!(
                a <= bound,
                "{ctx} fragments: {a} allocations, at most {bound} ({COLUMNS} columns + Arc per new \
                 leaf, its fence {lf}, the top's slice and fence {top})"
            );
        }
        if f1 == f2 {
            let rest = |a: u64, lf: u64, top: u64| a as i64 - lf as i64 - top as i64;
            assert_eq!(
                rest(a1, lf1, top1),
                rest(a2, lf2, top2),
                "allocations less the fences: {a1} - {lf1} - {top1} at 100 fragments, \
                 {a2} - {lf2} - {top2} at 4,000"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Review 1, M1: `merge` is bounded

/// What `merge`'s `limit_bytes` is compared with: the output's columns.
fn column_bytes(t: &range_del::Totals) -> u64 {
    FragList::column_bytes(t.frags as u64, t.seqs as u64, t.key_bytes as u64)
}

/// The tombstones of `seed` split into `k` lists by sequence (each list in
/// sequence order).
fn split_lists(seed: u64, k: usize) -> Vec<FragList> {
    let c = gens::case(seed);
    let groups: Vec<Vec<Tomb>> = (0..k)
        .map(|j| {
            c.tombs
                .iter()
                .enumerate()
                .filter(|(i, _)| i % k == j)
                .map(|(_, t)| t.clone())
                .collect()
        })
        .collect();
    groups.iter().map(|g| build_by_insert(g)).collect()
}

/// M1: `merged_totals` is a counting pass that allocates nothing: over
/// the oracle's cases split into 1 to 8 lists, and over the blow-up case.
#[test]
fn merged_totals_allocates_nothing() {
    for seed in 0..8u64 {
        for k in [1usize, 2, 3, 8] {
            let lists = split_lists(seed, k);
            let refs: Vec<&FragList> = lists.iter().collect();
            let (a, t) = allocations(|| range_del::merged_totals(&refs));
            assert_eq!(
                a, 0,
                "seed {seed}, {k} lists: merged_totals made {a} allocations ({t:?})"
            );
        }
    }
    let (x, y) = rdel_util::blowup(2000, 2000);
    let (a, t) = allocations(|| range_del::merged_totals(&[&x, &y]));
    assert_eq!(a, 0, "blow-up: merged_totals made {a} allocations ({t:?})");
}

/// M1: `merge` counts before it allocates, so a refusal allocates
/// nothing: the blow-up at a small limit, and the oracle's cases one byte
/// under their output's columns (also with one input, whose output is a
/// copy).
#[test]
fn merge_allocates_nothing_when_it_refuses() {
    let (x, y) = rdel_util::blowup(2000, 2000);
    let small = 16 * (x.memory_bytes() + y.memory_bytes());
    let (a, r) = allocations(|| range_del::merge(&[&x, &y], small).map(|l| l.len()));
    assert_eq!(
        r,
        Err(range_del::FragError::TooLarge),
        "blow-up at {small} bytes"
    );
    assert_eq!(a, 0, "blow-up: the refusing merge made {a} allocations");
    for seed in 0..8u64 {
        for k in [1usize, 2, 3, 8] {
            let lists = split_lists(seed, k);
            let refs: Vec<&FragList> = lists.iter().collect();
            let cb = column_bytes(&range_del::merged_totals(&refs));
            let ctx = format!("seed {seed}, {k} lists, {cb} column bytes");
            let (a, r) = allocations(|| range_del::merge(&refs, cb - 1).map(|l| l.len()));
            assert_eq!(
                r,
                Err(range_del::FragError::TooLarge),
                "{ctx}: one byte under"
            );
            assert_eq!(a, 0, "{ctx}: the refusing merge made {a} allocations");
            // At the limit it succeeds, and the list holds exactly the
            // column bytes it was allowed, plus its fence.
            let (_, bytes, m) = measure(|| range_del::merge(&refs, cb).expect("at the limit"));
            assert_eq!(
                bytes,
                (cb + list_fence_cost(&m).1 as u64) as i64,
                "{ctx}: the heap of the merged list at the limit"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Review 2: the many-input path (more than 32 inputs, `Search` not `Walk`)

/// `n` lists of 20 fragments each (so each has a fence), interleaved:
/// list `j`'s fragment `i` is `[k(100i + j), k(100i + j + 50))`, with its
/// own two sequences.
fn interleaved_lists(n: u64) -> Vec<FragList> {
    (0..n)
        .map(|j| {
            let mut b = FragListBuilder::with_capacity(20, 40, 20 * 2 * 7);
            for i in 0..20u64 {
                let s = k6(i * 100 + j);
                let e = k6(i * 100 + j + 50);
                b.push(&s, Some(&e), &[1000 * j + 2 * i + 2, 1000 * j + 2 * i + 1])
                    .expect("push");
            }
            let l = b.finish();
            assert!(l.len() > range_del::FENCE_ABOVE, "input {j} has a fence");
            l
        })
        .collect()
}

/// Review 2: `merged_totals` and a refusing `merge` allocate nothing, and
/// `merge` at the limit holds exactly the column bytes plus the fence,
/// with the input counts around the 32-cursor boundary: 32 (the cursor
/// walk), 33 and 40 (the per-input search).
#[test]
fn many_inputs_merge_allocates_nothing_when_it_refuses() {
    for n in [32u64, 33, 40] {
        let lists = interleaved_lists(n);
        let refs: Vec<&FragList> = lists.iter().collect();
        let ctx = format!("{n} inputs");
        let (a, t) = allocations(|| range_del::merged_totals(&refs));
        assert_eq!(a, 0, "{ctx}: merged_totals made {a} allocations ({t:?})");
        let cb = column_bytes(&t);
        let (a, r) = allocations(|| range_del::merge(&refs, cb - 1).map(|l| l.len()));
        assert_eq!(
            r,
            Err(range_del::FragError::TooLarge),
            "{ctx}: one byte under {cb}"
        );
        assert_eq!(a, 0, "{ctx}: the refusing merge made {a} allocations");
        let (_, bytes, m) = measure(|| range_del::merge(&refs, cb).expect("at the limit"));
        assert_eq!(
            (m.len(), m.seq_count() as usize, m.key_bytes() as usize),
            (t.frags, t.seqs, t.key_bytes),
            "{ctx}: the merged list matches the totals"
        );
        assert_eq!(
            bytes,
            (cb + list_fence_cost(&m).1 as u64) as i64,
            "{ctx}: the heap of the merged list at the limit"
        );
    }
}
