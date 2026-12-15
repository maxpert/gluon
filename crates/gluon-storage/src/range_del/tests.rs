//! Slice 049b, acceptance §4.1: the column invariants of `FragList` (the
//! ones the public API does not show) and the SIMD differential tests of
//! `cover` (`rdel_diff_*`, the linux-gate filter of §7).
//!
//! - `heads[i]` is the first 8 bytes of `start(i)[c..]`, big-endian,
//!   zero-padded, and the fence (exactly when `len() > 16`) is over the
//!   `start(i)[c..]`, where `c` is 0 or `cp`, the common prefix length of
//!   the first and last start (§5 bench ruling B1 moves both past `cp`;
//!   the checks accept either layout, and each column on its own);
//!   `newest[i] = seqs(i)[0]`;
//! - `column_bytes(len, seq_count, key_bytes) + fence bytes =
//!   memory_bytes()` for a list built by `FragListBuilder::with_capacity`
//!   with exact totals (and `memory_bytes()` at least that for every
//!   list); the exact heap-byte identity is in `tests/rdel_frag_alloc.rs`.
//! - **§5 bench round 3, ruling D1:** a `MemFrags` leaf carries **no**
//!   fence at any size (its 17 to 32 starts are ranked by the heads tree's
//!   two nodes, and a tie across them falls back to the binary search over
//!   full keys), and its `memory_bytes()` is exactly its `column_bytes`.
//!   Flat lists (the builder's, `merge`'s, the other fragmenter outputs,
//!   `to_list`'s) keep the fence exactly above 16 fragments
//!   (`memtable_leaves_have_no_fence`, and [`Kind`] in every column check).
//! - `rdel_diff_cover_every_level`: `cover_with` at each available level
//!   equals `cover_with(scalar)` and the oracle (a binary search over full
//!   keys, then a linear scan of the list), at 1, 12, 16, 17, 256 and 4,096
//!   fragments, lists of 1, 2, 4, 5 and 16 sequences, every probe and
//!   snapshot.
//! - `rdel_diff_memfrags_every_level`: the same for `MemFrags::cover_with`.
//! - `rdel_diff_cover_shared_prefix` and `rdel_diff_memfrags_shared_prefix`
//!   (§5 bench ruling B1, heads and fences past the common prefix): the
//!   same oracle over lists whose starts share a prefix of 0, 1, 7, 8, 9,
//!   15, 16, 40 and 1,000 bytes, with probes shorter than it, equal to it,
//!   diverging inside it in both directions and right after it; and over
//!   `MemFrags` values whose top-level prefix stays, shrinks and covers a
//!   single leaf.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --lib range_del::`.

use super::*;

use gluon_simd::SimdLevel;

use crate::fence::{FenceIndex, FenceKeys};
use crate::fs::SimRng;
use crate::key::MAX_SEQ;

fn levels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).expect("available level has a table"))
        .collect()
}

fn scalar() -> &'static Kernels {
    Kernels::for_level(SimdLevel::Scalar).expect("scalar")
}

/// The starts of a list from byte `.1` on, as fence keys (seq 0, unused
/// by `search_seek`). `.1` is 0 (the whole starts) or the list's `cp`.
struct Starts<'a>(&'a FragList, usize);

impl FenceKeys for Starts<'_> {
    fn count(&self) -> usize {
        self.0.len()
    }
    fn key(&self, i: usize) -> &[u8] {
        &self.0.start(i)[self.1..]
    }
    fn seq(&self, _: usize) -> Seq {
        0
    }
}

/// Length of the common prefix of `a` and `b`.
fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// `cp` of a list (B1): the common prefix length of its first and last
/// start, which is that of all its starts (they are sorted); 0 when empty.
fn list_cp(l: &FragList) -> usize {
    match l.len() {
        0 => 0,
        n => common_prefix(l.start(0), l.start(n - 1)),
    }
}

/// The offsets the columns may be built from: 0, and `cp` when it differs.
fn head_offsets(l: &FragList) -> Vec<usize> {
    let cp = list_cp(l);
    if cp == 0 { vec![0] } else { vec![0, cp] }
}

/// The first 8 bytes of `k`, big-endian, zero-padded.
fn head_of(k: &[u8]) -> u64 {
    let mut b = [0u8; 8];
    for (d, s) in b.iter_mut().zip(k) {
        *d = *s;
    }
    u64::from_be_bytes(b)
}

type Plain = Vec<(Vec<u8>, Option<Vec<u8>>, Vec<Seq>)>;

fn plain(l: &FragList) -> Plain {
    (0..l.len())
        .map(|i| {
            (
                l.start(i).to_vec(),
                l.end(i).map(<[u8]>::to_vec),
                l.seqs(i).to_vec(),
            )
        })
        .collect()
}

fn build_plain(p: &Plain) -> FragList {
    let seqs = p.iter().map(|f| f.2.len()).sum();
    let kb = p
        .iter()
        .map(|f| f.0.len() + f.1.as_ref().map_or(0, Vec::len))
        .sum();
    let mut b = FragListBuilder::with_capacity(p.len(), seqs, kb);
    for (i, (s, e, q)) in p.iter().enumerate() {
        b.push(s, e.as_deref(), q)
            .unwrap_or_else(|err| panic!("push {i}: {err:?}"));
    }
    b.finish()
}

/// Which fence rule a list follows (§5 bench round 3, ruling D1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// A flat list (the builder's, the fragmenter's, `merge`'s,
    /// `to_list`'s): a fence exactly when `len() > FENCE_ABOVE`.
    Flat,
    /// A `MemFrags` leaf: no fence at any size, and `memory_bytes()` is
    /// exactly its `column_bytes` (D1).
    Leaf,
}

/// The column invariants of §3.1 / §4.1, for a flat list.
fn check_columns(l: &FragList, ctx: &str) {
    check_columns_as(l, ctx, Kind::Flat);
}

/// The column invariants of §3.1 / §4.1 and the fence rule of `kind`.
fn check_columns_as(l: &FragList, ctx: &str, kind: Kind) {
    let n = l.len();
    let heads = l.test_heads();
    let newest = l.test_newest();
    assert_eq!(heads.len(), n, "{ctx}: heads length");
    assert_eq!(newest.len(), n, "{ctx}: newest length");
    for (i, q) in newest.iter().enumerate() {
        assert_eq!(Some(q), l.seqs(i).first(), "{ctx}: newest[{i}]");
    }
    // `heads` over `start(i)[c..]` for one `c` in {0, cp} (B1).
    let offsets = head_offsets(l);
    assert!(
        offsets
            .iter()
            .any(|&c| (0..n).all(|i| heads[i] == head_of(&l.start(i)[c..]))),
        "{ctx}: heads {heads:x?} are neither the starts' first 8 bytes nor those past \
         the common prefix ({} bytes)",
        list_cp(l)
    );
    let fence_bytes = match (l.test_fence(), kind) {
        (Some(f), Kind::Leaf) => panic!(
            "{ctx}: a MemFrags leaf of {n} fragments has a fence of {} bytes (§5 bench round \
             3, ruling D1: leaves carry none)",
            f.memory_bytes()
        ),
        (Some(f), Kind::Flat) => {
            assert!(n > FENCE_ABOVE, "{ctx}: a fence at {n} fragments");
            assert_eq!(f.len(), n, "{ctx}: fence entries");
            let k = scalar();
            // The fence over `start(i)[c..]` for one `c` in {0, cp}: it seeks
            // every start to its index, and has the bytes of a fresh build.
            let fits = |c: usize| {
                let keys = Starts(l, c);
                FenceIndex::build(&keys).memory_bytes() == f.memory_bytes()
                    && (0..n).all(|i| f.search_seek(&keys, &l.start(i)[c..], k) == i)
            };
            assert!(
                offsets.iter().any(|&c| fits(c)),
                "{ctx}: the fence is over neither the starts nor the starts past the common \
                 prefix ({} bytes)",
                list_cp(l)
            );
            f.memory_bytes() as u64
        }
        (None, Kind::Flat) => {
            assert!(n <= FENCE_ABOVE, "{ctx}: no fence at {n} fragments");
            0
        }
        (None, Kind::Leaf) => 0,
    };
    let cols = FragList::column_bytes(n as u64, l.seq_count(), l.key_bytes());
    assert!(
        l.memory_bytes() >= cols + fence_bytes,
        "{ctx}: memory_bytes {} below column_bytes {cols} + fence {fence_bytes}",
        l.memory_bytes()
    );
    if kind == Kind::Leaf {
        // D1: a leaf is built from its exact totals and holds no fence, so
        // its charge is its columns.
        assert_eq!(
            l.memory_bytes(),
            cols,
            "{ctx}: a MemFrags leaf of {n} fragments: memory_bytes vs column_bytes (D1: no \
             fence)"
        );
    }
}

/// For a list built with exact totals: `column_bytes + fence = memory_bytes`.
fn check_exact(l: &FragList, ctx: &str) {
    check_columns(l, ctx);
    let fence = l.test_fence().map_or(0, |f| f.memory_bytes() as u64);
    assert_eq!(
        FragList::column_bytes(l.len() as u64, l.seq_count(), l.key_bytes()) + fence,
        l.memory_bytes(),
        "{ctx}: column_bytes + fence != memory_bytes"
    );
}

/// Keys for the unit tests: dense short keys, a head-tie family with the
/// top bit set, `0xFF` runs.
fn key_pool(rng: &mut SimRng) -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = vec![Vec::new()];
    for a in [0x00u8, 0x61, 0x62, 0xFF] {
        v.push(vec![a]);
        for b in [0x00u8, 0x61, 0xFF] {
            v.push(vec![a, b]);
        }
    }
    for _ in 0..24 {
        let mut k = vec![0x9C, 0x80, 0, 0, 0, 0, 0, 0xFF];
        for _ in 0..1 + rng.below(8) {
            k.push([0x00, 0x7F, 0x80, 0xFF][rng.below(4) as usize]);
        }
        v.push(k);
    }
    for n in [7usize, 8, 9, 1024] {
        v.push(vec![0xFF; n]);
    }
    v.sort();
    v.dedup();
    v
}

/// Random tombstones (in sequence order) over `pool`.
fn tombs(rng: &mut SimRng, pool: &[Vec<u8>], n: usize) -> Vec<(Vec<u8>, Option<Vec<u8>>, Seq)> {
    (0..n)
        .map(|i| {
            let a = rng.below(pool.len() as u64) as usize;
            let b = rng.below(pool.len() as u64) as usize;
            let (a, b) = (a.min(b), a.max(b));
            let end = if a == b || rng.chance(1, 10) {
                None
            } else {
                Some(pool[b].clone())
            };
            (pool[a].clone(), end, i as Seq + 1)
        })
        .collect()
}

/// §4.1: the column invariants hold after every function of §2.
#[test]
fn columns_after_every_function() {
    for seed in 0..20u64 {
        let ctx = format!("seed {seed}");
        let mut rng = SimRng::new(seed ^ 0x0C01);
        let pool = key_pool(&mut rng);
        let count = 1 + rng.below(60) as usize;
        let ts = tombs(&mut rng, &pool, count);
        let mut l = FragList::empty();
        check_exact(&l, &format!("{ctx}: empty"));
        let mut m = MemFrags::new();
        for (i, (s, e, r)) in ts.iter().enumerate() {
            l = insert(&l, s, e.as_deref(), *r).expect("insert");
            check_columns(&l, &format!("{ctx}: insert {i}"));
            m = m.insert(s, e.as_deref(), *r).expect("MemFrags::insert");
            for (j, leaf) in m.leaves().iter().enumerate() {
                check_columns_as(leaf, &format!("{ctx}: insert {i}, leaf {j}"), Kind::Leaf);
            }
        }
        check_exact(&build_plain(&plain(&l)), &format!("{ctx}: builder"));
        check_columns(&m.to_list().expect("to_list"), &format!("{ctx}: to_list"));
        let half = ts.len() / 2;
        let a = ts[..half].iter().fold(FragList::empty(), |x, (s, e, r)| {
            insert(&x, s, e.as_deref(), *r).expect("insert")
        });
        let b = ts[half..].iter().fold(FragList::empty(), |x, (s, e, r)| {
            insert(&x, s, e.as_deref(), *r).expect("insert")
        });
        check_columns(
            &merge(&[&a, &b], u64::MAX).expect("merge"),
            &format!("{ctx}: merge"),
        );
        let p = prune(&l, ts.len() as Seq / 2, |s, _| s.len() % 2 == 0);
        check_columns(&p, &format!("{ctx}: prune"));
        check_columns(&canonical(&p), &format!("{ctx}: canonical"));
        check_columns(
            &clip(&l, Some(b"a"), Some(&[0xFF, 0x61])),
            &format!("{ctx}: clip"),
        );
        check_columns(
            &clip(&l, None, Some(&[0x9C, 0x80])),
            &format!("{ctx}: clip below"),
        );
        check_columns(&l.clone(), &format!("{ctx}: clone"));
    }
}

/// A fence exactly above 16 fragments, at each size around it, for flat
/// lists built by the builder (exact) and by `insert` (D1 keeps it there;
/// `MemFrags` leaves are in `memtable_leaves_have_no_fence`).
#[test]
fn fence_exactly_above_16() {
    for n in [0usize, 1, 15, 16, 17, 18, 32, 33, 100] {
        let p: Plain = (0..n)
            .map(|i| {
                let s = format!("k{:04}", 2 * i).into_bytes();
                let e = format!("k{:04}", 2 * i + 1).into_bytes();
                (s, Some(e), vec![i as Seq + 1])
            })
            .collect();
        let l = build_plain(&p);
        check_exact(&l, &format!("{n} fragments (builder)"));
        assert_eq!(l.test_fence().is_some(), n > 16, "{n} fragments: fence");
        let mut x = FragList::empty();
        for (s, e, q) in &p {
            x = insert(&x, s, e.as_deref(), q[0]).expect("insert");
        }
        check_columns(&x, &format!("{n} fragments (insert)"));
        assert_eq!(
            x.test_fence().is_some(),
            n > 16,
            "{n} fragments (insert): fence"
        );
    }
}

/// §5 bench round 3, ruling D1: `MemFrags` leaves carry no fence at any
/// size, and each leaf's `memory_bytes()` is exactly its `column_bytes`.
/// The flat lists made from the same fragments keep the fence exactly
/// above 16: `to_list()`, and `merge` of the leaves (inputs without a
/// fence, so the output's fence is not inherited). Single leaves of 1 to
/// 32 fragments (inserted in key order, so no split), values of 33, 100
/// and 1,000 fragments inserted in shuffled order (leaves split at 33),
/// and a spanning insert that rewrites every leaf.
#[test]
fn memtable_leaves_have_no_fence() {
    let frag = |i: u64| -> (Vec<u8>, Vec<u8>) {
        (
            format!("k{:06}", 2 * i).into_bytes(),
            format!("k{:06}", 2 * i + 1).into_bytes(),
        )
    };
    // Checks every leaf and the flat lists; returns the leaves above 16.
    let check = |m: &MemFrags, ctx: &str, merge_leaves: bool| -> usize {
        let mut above = 0;
        for (j, leaf) in m.leaves().iter().enumerate() {
            assert!(
                (1..=LEAF_FRAGMENTS).contains(&leaf.len()),
                "{ctx}: leaf {j} of {} fragments",
                leaf.len()
            );
            check_columns_as(leaf, &format!("{ctx}: leaf {j}"), Kind::Leaf);
            above += usize::from(leaf.len() > FENCE_ABOVE);
        }
        let flat = m.to_list().expect("to_list");
        check_columns(&flat, &format!("{ctx}: to_list"));
        assert_eq!(
            flat.test_fence().is_some(),
            flat.len() > FENCE_ABOVE,
            "{ctx}: to_list of {} fragments: fence",
            flat.len()
        );
        if merge_leaves {
            // The leaves are disjoint and their sequences unique.
            let refs: Vec<&FragList> = m.leaves().iter().map(|l| &**l).collect();
            let merged = merge(&refs, u64::MAX).expect("merge of the leaves");
            assert_eq!(merged, flat, "{ctx}: merge of the leaves vs to_list");
            check_columns(&merged, &format!("{ctx}: merge of the leaves"));
            assert_eq!(
                merged.test_fence().is_some(),
                merged.len() > FENCE_ABOVE,
                "{ctx}: merge of the leaves, {} fragments: fence",
                merged.len()
            );
        }
        above
    };
    // One leaf of each size.
    for n in 1..=LEAF_FRAGMENTS as u64 {
        let mut m = MemFrags::new();
        for i in 0..n {
            let (s, e) = frag(i);
            m = m.insert(&s, Some(&e), i + 1).expect("insert");
        }
        let ctx = format!("one leaf of {n}");
        assert_eq!(m.leaves().len(), 1, "{ctx}: leaves");
        assert_eq!(m.leaves()[0].len() as u64, n, "{ctx}: fragments");
        check(&m, &ctx, true);
    }
    // Many leaves, split as they fill, then one insert over all of them.
    for n in [33u64, 100, 1000] {
        let mut rng = SimRng::new(0xD1 ^ n);
        let mut order: Vec<u64> = (0..n).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i as u64 + 1) as usize);
        }
        let mut m = MemFrags::new();
        for (q, &i) in order.iter().enumerate() {
            let (s, e) = frag(i);
            m = m.insert(&s, Some(&e), q as Seq + 1).expect("insert");
        }
        let ctx = format!("{n} fragments, {} leaves", m.leaves().len());
        let above = check(&m, &ctx, true);
        assert!(above > 0, "{ctx}: no leaf above 16 fragments to check");
        let r = m.max_seq() + 1;
        let all = m.insert(b"", None, r).expect("spanning insert");
        let ctx = format!(
            "{n} fragments, spanning insert, {} leaves",
            all.leaves().len()
        );
        let above = check(&all, &ctx, false);
        assert!(above > 0, "{ctx}: no leaf above 16 fragments to check");
    }
}

// ---------------------------------------------------------------------------
// SIMD differential tests

/// The oracle: a binary search over full keys for the last start `<= k`,
/// then a linear scan of the list.
fn ref_cover(l: &FragList, k: &[u8], s: Seq) -> Seq {
    let (mut lo, mut hi) = (0usize, l.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if l.start(mid) <= k {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == 0 {
        return 0;
    }
    let i = lo - 1;
    if l.end(i).is_some_and(|e| k >= e) {
        return 0;
    }
    l.seqs(i).iter().copied().find(|&q| q <= s).unwrap_or(0)
}

/// `n` distinct sorted start keys from mixed families: a head-tie family
/// (top bit set), short keys, `0xFF` runs and random 16-byte keys.
fn sorted_keys(rng: &mut SimRng, n: usize) -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = Vec::with_capacity(n + 8);
    while v.len() < n + n / 4 + 8 {
        let k = match rng.below(5) {
            0 => {
                let mut k = vec![0xE0, 0x80, 0x01, 0x00, 0xFF, 0x00, 0x7F, 0x80];
                for _ in 0..1 + rng.below(8) {
                    k.push(rng.below(256) as u8);
                }
                k
            }
            1 => (0..1 + rng.below(3))
                .map(|_| [0x00, 0x61, 0x62, 0xFF][rng.below(4) as usize])
                .collect(),
            2 => {
                let mut k = vec![0xFF; 1 + rng.below(12) as usize];
                if rng.chance(1, 2) {
                    k.push(rng.below(256) as u8);
                }
                k
            }
            _ => (0..16).map(|_| rng.below(256) as u8).collect(),
        };
        v.push(k);
    }
    v.sort();
    v.dedup();
    v.truncate(n.max(1));
    v
}

/// A list of `n` fragments with lists of exactly `list_len` sequences
/// (from 1..=64, so snapshots 0..=65 cover every case): fragment `i` is
/// `[key i, key i+1)` or a shorter piece of it (leaving a gap), the last
/// one unbounded in one list of three.
fn diff_list(rng: &mut SimRng, n: usize, list_len: usize) -> FragList {
    let keys = sorted_keys(rng, n + 1);
    let mut p: Plain = Vec::with_capacity(n);
    for i in 0..n.min(keys.len().saturating_sub(1)) {
        let s = keys[i].clone();
        let end = if rng.chance(1, 3) {
            // A gap after this fragment: end at `s ‖ 0x00` (always below key i+1).
            let mut e = s.clone();
            e.push(0);
            if e.len() > 1024 {
                keys[i + 1].clone()
            } else {
                e
            }
        } else {
            keys[i + 1].clone()
        };
        let mut q: Vec<Seq> = Vec::with_capacity(list_len);
        while q.len() < list_len {
            let x = 1 + rng.below(64);
            if !q.contains(&x) {
                q.push(x);
            }
        }
        q.sort_unstable_by(|a, b| b.cmp(a));
        p.push((s, Some(end), q));
    }
    if rng.chance(1, 3)
        && let Some(last) = p.last_mut()
    {
        last.1 = None;
    }
    build_plain(&p)
}

/// Probes for a list: every start and end, each `‖ 0x00`, each start with
/// its last byte decremented, `""`, `0xFF × 1,024`, and random keys.
fn diff_probes(rng: &mut SimRng, l: &FragList) -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = vec![Vec::new(), vec![0xFF; 1024], vec![0xE0, 0x80, 0x01, 0x00]];
    let mut add = |k: &[u8]| {
        v.push(k.to_vec());
        if k.len() < 1024 {
            let mut x = k.to_vec();
            x.push(0);
            v.push(x);
        }
        if let Some((&last, rest)) = k.split_last() {
            let mut x = rest.to_vec();
            x.push(last.wrapping_sub(1));
            v.push(x);
        }
    };
    for i in 0..l.len() {
        add(l.start(i));
        if let Some(e) = l.end(i) {
            add(e);
        }
    }
    for _ in 0..64 {
        v.push((0..rng.below(20)).map(|_| rng.below(256) as u8).collect());
    }
    v
}

fn diff_snaps() -> Vec<Seq> {
    (0..=65).chain([MAX_SEQ - 1, MAX_SEQ]).collect()
}

/// §4.1 "Every SIMD level": `FragList::cover_with` at each available level
/// equals `cover_with(scalar)` and the oracle.
#[test]
fn rdel_diff_cover_every_level() {
    let snaps = diff_snaps();
    for n in [1usize, 12, 16, 17, 256, 4096] {
        for list_len in [1usize, 2, 4, 5, 16] {
            let mut rng = SimRng::new((n as u64) << 8 | list_len as u64);
            let l = diff_list(&mut rng, n, list_len);
            check_columns(&l, &format!("{n} x {list_len}"));
            let probes = diff_probes(&mut rng, &l);
            for k in &probes {
                for &s in &snaps {
                    let want = ref_cover(&l, k, s);
                    let sc = l.cover_with(scalar(), k, s);
                    assert_eq!(
                        sc, want,
                        "{n} fragments, lists of {list_len}: scalar cover({k:02x?}, {s})"
                    );
                    for kern in levels() {
                        let got = l.cover_with(kern, k, s);
                        assert_eq!(
                            got,
                            want,
                            "{n} fragments, lists of {list_len}: level {} cover({k:02x?}, {s})",
                            kern.level()
                        );
                    }
                    assert_eq!(
                        l.cover(k, s),
                        want,
                        "{n} x {list_len}: cover({k:02x?}, {s})"
                    );
                }
            }
        }
    }
}

/// §4.1: `MemFrags::cover_with` at each available level equals
/// `cover_with(scalar)` and the oracle over `to_list()`.
#[test]
fn rdel_diff_memfrags_every_level() {
    let snaps: Vec<Seq> = (0..=200).chain([MAX_SEQ]).collect();
    for n in [1usize, 12, 16, 17, 256, 4096] {
        let mut rng = SimRng::new(0x3E3 ^ n as u64);
        let keys = sorted_keys(&mut rng, 2 * n + 1);
        let pairs = keys.len() / 2;
        let mut order: Vec<usize> = (0..pairs).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i as u64 + 1) as usize);
        }
        // Disjoint ranges in random key order, then repeats over some of
        // them (lists up to 16) and a few wide ones (lists over gaps).
        let mut m = MemFrags::new();
        let mut seq: Seq = 0;
        let mut put = |m: &MemFrags, s: &[u8], e: Option<&[u8]>| -> MemFrags {
            seq += 1;
            m.insert(s, e, seq).expect("MemFrags::insert")
        };
        for &i in &order {
            m = put(&m, &keys[2 * i], Some(&keys[2 * i + 1]));
        }
        for _ in 0..(n / 4).clamp(1, 150) {
            let i = rng.below(pairs as u64) as usize;
            for _ in 0..rng.below(15) {
                m = put(&m, &keys[2 * i], Some(&keys[2 * i + 1]));
            }
        }
        for _ in 0..3 {
            let a = rng.below(keys.len() as u64) as usize;
            let b = rng.below(keys.len() as u64) as usize;
            if a < b {
                m = put(&m, &keys[a], Some(&keys[b]));
            }
        }
        let flat = m.to_list().expect("to_list");
        check_columns(&flat, &format!("MemFrags {n}: to_list"));
        let mut probes = diff_probes(&mut rng, &flat);
        for leaf in m.leaves() {
            probes.push(leaf.start(0).to_vec());
            if let Some(e) = leaf.end(leaf.len() - 1) {
                probes.push(e.to_vec());
            }
        }
        for k in &probes {
            for &s in &snaps {
                let want = ref_cover(&flat, k, s);
                assert_eq!(
                    m.cover_with(scalar(), k, s),
                    want,
                    "MemFrags {n}: scalar cover({k:02x?}, {s})"
                );
                for kern in levels() {
                    let got = m.cover_with(kern, k, s);
                    assert_eq!(
                        got,
                        want,
                        "MemFrags {n}: level {} cover({k:02x?}, {s})",
                        kern.level()
                    );
                }
                assert_eq!(m.cover(k, s), want, "MemFrags {n}: cover({k:02x?}, {s})");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// §5 bench ruling B1: heads and fences past the common prefix

/// The shared-prefix lengths B1's tests use: none, around the 8-byte head,
/// around two heads, long, and near `MAX_KEY_LEN`.
const PREFIX_LENS: [usize; 9] = [0, 1, 7, 8, 9, 15, 16, 40, 1000];

/// A prefix of `p` bytes: random edge bytes, all `0xFF`, all `0x00`, or
/// the bench shape (`k000…`), by `mode`.
fn prefix_of(rng: &mut SimRng, p: usize, mode: u64) -> Vec<u8> {
    match mode % 4 {
        0 => (0..p)
            .map(|_| [0x00, 0x01, 0x61, 0x7F, 0x80, 0xFE, 0xFF][rng.below(7) as usize])
            .collect(),
        1 => vec![0xFF; p],
        2 => vec![0x00; p],
        _ => (0..p).map(|i| if i == 0 { b'k' } else { b'0' }).collect(),
    }
}

/// `n` sorted distinct starts sharing exactly `prefix` (for `n >= 2`): the
/// smallest is `prefix` itself or `prefix ‖ 00`, the largest
/// `prefix ‖ FF FF FF x` (`x < FF`), and those between `prefix ‖ s` with
/// `s[0] < FF`: short dense suffixes (prefixes of one another), suffixes
/// that tie on their first 8 bytes past the prefix, and random ones.
fn prefix_starts(rng: &mut SimRng, prefix: &[u8], n: usize) -> Vec<Vec<u8>> {
    let with = |s: &[u8]| -> Vec<u8> { prefix.iter().chain(s).copied().collect() };
    let lo = if rng.chance(1, 2) {
        prefix.to_vec()
    } else {
        with(&[0x00])
    };
    let hi = with(&[0xFF, 0xFF, 0xFF, rng.below(0xFF) as u8]);
    if n == 1 {
        return vec![if rng.chance(1, 2) { lo } else { hi }];
    }
    let tie: [u8; 8] = [0x80, 0x00, 0xFF, 0x00, 0x61, 0x7F, 0x01, 0xFE];
    let mut mid: Vec<Vec<u8>> = Vec::new();
    let mut guard = 0;
    while mid.len() < n - 2 && guard < 100 * n {
        guard += 1;
        let first = [0x00, 0x01, 0x61, 0x7F, 0x80, 0xFE][rng.below(6) as usize];
        let mut s = vec![first];
        match rng.below(3) {
            0 => {
                for _ in 0..rng.below(3) {
                    s.push([0x00, 0x61, 0xFF][rng.below(3) as usize]);
                }
            }
            1 => {
                s = tie.to_vec();
                for _ in 0..1 + rng.below(4) {
                    s.push(rng.below(256) as u8);
                }
            }
            _ => {
                for _ in 0..8 + rng.below(8) {
                    s.push(rng.below(256) as u8);
                }
            }
        }
        let k = with(&s);
        if k != lo && !mid.contains(&k) {
            mid.push(k);
        }
    }
    let mut v = vec![lo];
    v.extend(mid);
    v.push(hi);
    v.sort();
    v.dedup();
    v
}

/// A list over `starts`: each fragment ends at the next start, at its own
/// start `‖ 00`, or (the last one) unbounded, just past its start, at
/// `prefix ‖ FF × 8`, or above the prefix. Lists of 1 to 8 sequences from
/// 1..=60.
fn prefix_list(rng: &mut SimRng, prefix: &[u8], starts: &[Vec<u8>]) -> FragList {
    let n = starts.len();
    let mut p: Plain = Vec::with_capacity(n);
    for i in 0..n {
        let s = starts[i].clone();
        let mut tight = s.clone();
        tight.push(0);
        let end = if i + 1 < n {
            if rng.chance(1, 2) {
                Some(starts[i + 1].clone())
            } else {
                Some(tight)
            }
        } else {
            let mut ff = prefix.to_vec();
            ff.extend([0xFF; 8]);
            match rng.below(4) {
                0 => None,
                1 => Some(tight),
                2 if ff > s => Some(ff),
                _ => above_prefix(prefix)
                    .or(Some(vec![0xFF; 1024]))
                    .filter(|e| *e > s),
            }
        };
        let len = [1usize, 1, 2, 3, 5, 8][rng.below(6) as usize];
        let mut q: Vec<Seq> = Vec::with_capacity(len);
        while q.len() < len {
            let x = 1 + rng.below(60);
            if !q.contains(&x) {
                q.push(x);
            }
        }
        q.sort_unstable_by(|a, b| b.cmp(a));
        p.push((s, end, q));
    }
    build_plain(&p)
}

/// The smallest key above every key that starts with `prefix`: the prefix
/// cut after its last byte below `FF`, that byte plus one. `None` when the
/// prefix is empty or all `FF`.
fn above_prefix(prefix: &[u8]) -> Option<Vec<u8>> {
    let j = prefix.iter().rposition(|&b| b < 0xFF)?;
    let mut k = prefix[..j].to_vec();
    k.push(prefix[j] + 1);
    Some(k)
}

/// The probes B1 needs, for keys sharing `prefix`: shorter than it (each
/// of its own prefixes), equal to it, diverging inside it below and above
/// (with and without a tail), right after it, every start and end with
/// its neighbours, and the extremes.
fn prefix_probes(rng: &mut SimRng, prefix: &[u8], l: &FragList) -> Vec<Vec<u8>> {
    let p = prefix.len();
    let mut v: Vec<Vec<u8>> = vec![Vec::new(), vec![0xFF; 1024], vec![0x00; 1024]];
    let cuts: Vec<usize> = if p <= 40 {
        (0..=p).collect()
    } else {
        vec![0, 1, p / 2, p - 2, p - 1, p]
    };
    for &j in &cuts {
        v.push(prefix[..j].to_vec());
        if j < p {
            let b = prefix[j];
            for (d, ok) in [(b.wrapping_sub(1), b > 0), (b.wrapping_add(1), b < 0xFF)] {
                if ok {
                    let mut k = prefix[..j].to_vec();
                    k.push(d);
                    v.push(k.clone());
                    k.extend([0xFF, 0x00, 0x80]);
                    v.push(k);
                }
            }
        }
    }
    for b in [0x00u8, 0x01, 0x7F, 0x80, 0xFE, 0xFF] {
        let mut k = prefix.to_vec();
        k.push(b);
        v.push(k.clone());
        k.extend([0xFF; 9]);
        v.push(k);
    }
    v.extend(above_prefix(prefix));
    v.extend(diff_probes(rng, l));
    for _ in 0..16 {
        let mut k = prefix.to_vec();
        for _ in 0..rng.below(12) {
            k.push(rng.below(256) as u8);
        }
        v.push(k);
    }
    v.retain(|k| k.len() <= 1024);
    v.sort();
    v.dedup();
    v
}

/// B1: `FragList::cover_with` at every level equals the full-key oracle
/// on lists whose starts share a prefix of each length in [`PREFIX_LENS`],
/// at 1, 2, 12, 16 (`rank16_u64`), 17, 64 and 300 (fence) fragments.
#[test]
fn rdel_diff_cover_shared_prefix() {
    let snaps: Vec<Seq> = (0..=61).chain([MAX_SEQ]).collect();
    for (pi, &p) in PREFIX_LENS.iter().enumerate() {
        for mode in 0..4u64 {
            for n in [1usize, 2, 12, 16, 17, 64, 300] {
                let mut rng = SimRng::new(0xB1 << 32 | (pi as u64) << 16 | mode << 12 | n as u64);
                let prefix = prefix_of(&mut rng, p, mode);
                let starts = prefix_starts(&mut rng, &prefix, n);
                let l = prefix_list(&mut rng, &prefix, &starts);
                let ctx = format!("prefix {p} (mode {mode}), {} fragments", l.len());
                check_columns(&l, &ctx);
                if l.len() >= 2 {
                    assert_eq!(list_cp(&l), p, "{ctx}: the starts' common prefix");
                }
                let probes = prefix_probes(&mut rng, &prefix, &l);
                for k in &probes {
                    for &s in &snaps {
                        let want = ref_cover(&l, k, s);
                        for kern in levels() {
                            let got = l.cover_with(kern, k, s);
                            assert_eq!(
                                got,
                                want,
                                "{ctx}: level {} cover({k:02x?}, {s})",
                                kern.level()
                            );
                        }
                        assert_eq!(l.cover(k, s), want, "{ctx}: cover({k:02x?}, {s})");
                    }
                }
            }
        }
    }
}

/// The leaves' first starts' common prefix: the top level's `cp` (B1).
fn top_cp(m: &MemFrags) -> usize {
    let lv = m.leaves();
    match lv.len() {
        0 => 0,
        n => common_prefix(lv[0].start(0), lv[n - 1].start(0)),
    }
}

/// B1 at the top level: `MemFrags::cover_with` at every level equals the
/// full-key oracle over `to_list()` while the leaves' first starts share a
/// prefix that stays (inserts inside it), shrinks (a range diverging below
/// it inside the prefix, ranges above it that open a new last leaf, a
/// range with a different first byte), and with a single leaf.
#[test]
fn rdel_diff_memfrags_shared_prefix() {
    let snaps: Vec<Seq> = (0..=8)
        .chain([40, 80, 120, 159, 160, 161, 239, 240, 241, MAX_SEQ])
        .collect();
    for (pi, &p) in PREFIX_LENS.iter().enumerate() {
        let mut rng = SimRng::new(0xB1_3E3 ^ (pi as u64) << 20);
        let prefix = prefix_of(&mut rng, p, pi as u64);
        let starts = prefix_starts(&mut rng, &prefix, 160);
        let mut m = MemFrags::new();
        let mut seq: Seq = 0;
        let mut cps: Vec<usize> = Vec::new();
        let check = |m: &MemFrags, rng: &mut SimRng, what: &str| {
            let flat = m.to_list().expect("to_list");
            let ctx = format!(
                "prefix {p}, {what}: {} leaves, top cp {}",
                m.leaves().len(),
                top_cp(m)
            );
            let mut probes = prefix_probes(rng, &prefix, &flat);
            for leaf in m.leaves() {
                probes.push(leaf.start(0).to_vec());
                if let Some(e) = leaf.end(leaf.len() - 1) {
                    probes.push(e.to_vec());
                }
            }
            for k in &probes {
                for &s in &snaps {
                    let want = ref_cover(&flat, k, s);
                    for kern in levels() {
                        let got = m.cover_with(kern, k, s);
                        assert_eq!(
                            got,
                            want,
                            "{ctx}: level {} cover({k:02x?}, {s})",
                            kern.level()
                        );
                    }
                }
            }
        };
        // One leaf: single-key ranges on the first starts.
        for s in starts.iter().take(5) {
            let mut e = s.clone();
            e.push(0);
            seq += 1;
            m = m.insert(s, Some(&e), seq).expect("insert");
        }
        assert_eq!(m.leaves().len(), 1, "prefix {p}: one leaf");
        cps.push(top_cp(&m));
        check(&m, &mut rng, "one leaf");
        // Many leaves inside the prefix: the top cp stays at `p` or above.
        let mut order: Vec<usize> = (5..starts.len() - 1).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i as u64 + 1) as usize);
        }
        for &i in &order {
            seq += 1;
            m = m
                .insert(&starts[i], Some(&starts[i + 1]), seq)
                .expect("insert");
        }
        cps.push(top_cp(&m));
        assert!(m.leaves().len() > 2, "prefix {p}: several leaves");
        check(&m, &mut rng, "inside the prefix");
        // An unbounded tail from the last start: the top cp stays, and keys
        // diverging above the prefix are covered.
        seq += 1;
        m = m
            .insert(&starts[starts.len() - 1], None, seq)
            .expect("insert tail");
        assert!(top_cp(&m) >= p, "prefix {p}: the tail keeps the top cp");
        check(&m, &mut rng, "unbounded tail");
        // Diverging below inside the prefix, as deep as it can: a new first
        // start, and the top cp shrinks to where it diverges.
        if let Some(j) = prefix.iter().rposition(|&b| b > 0) {
            let mut s = prefix[..j].to_vec();
            s.push(prefix[j] - 1);
            s.push(0x80);
            let mut e = s.clone();
            e.push(0);
            seq += 1;
            m = m.insert(&s, Some(&e), seq).expect("insert below");
            assert_eq!(top_cp(&m), j, "prefix {p}: the top cp after a range below");
            cps.push(top_cp(&m));
            check(&m, &mut rng, "below inside the prefix");
        }
        // Above the prefix: enough ranges to open a new last leaf.
        if let Some(a) = above_prefix(&prefix) {
            for i in 0..40u8 {
                let mut s = a.clone();
                s.extend([i, 0x01]);
                let mut e = s.clone();
                e.push(0);
                seq += 1;
                m = m.insert(&s, Some(&e), seq).expect("insert above");
            }
            cps.push(top_cp(&m));
            check(&m, &mut rng, "above the prefix");
        }
        // A different first byte (below everything) and a wide range.
        seq += 1;
        m = m
            .insert(b"", Some(&[0x00, 0x00]), seq)
            .expect("insert first byte");
        cps.push(top_cp(&m));
        check(&m, &mut rng, "another first byte");
        seq += 1;
        m = m.insert(&prefix, None, seq).expect("insert wide");
        check(&m, &mut rng, "wide");
        assert_eq!(top_cp(&m), 0, "prefix {p}: the top cp ends at 0 ({cps:?})");
        assert!(seq <= 240, "the snapshots cover the sequences");
    }
}
