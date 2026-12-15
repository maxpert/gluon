//! Implementer's tests for §5 bench rulings B1 and B3 (the heads tree past
//! the common prefix, and `MemFrags`'s spliced top level): the internals
//! the public API does not show.
//!
//! - `rdel_diff_rank_tree_every_level`: `rank_tree` over the heads tree
//!   at every SIMD level against a brute-force count, at sizes around
//!   every node and level boundary, with tie runs inside a node and
//!   across nodes (`open`), and heads with the top bit set.
//! - `tied_runs_across_nodes`: lists and `MemFrags` whose starts share 8
//!   bytes past `cp` over more than one tree node, so the search takes
//!   the fence (`FragList`) or the binary search (`MemFrags`'s top):
//!   `count_start_le` and `cover` against brute force at every level.
//! - `rdel_diff_memfrags_leaf_ties_unfenced` (§5 bench round 3, ruling
//!   D1): a `MemFrags` leaf of 17 to 32 fragments has no fence, so a run
//!   of starts tied on 8 bytes past the leaf's `cp` across its two heads
//!   tree nodes is settled by the binary search over full keys;
//!   `MemFrags::cover_with` at every level against a brute-force oracle
//!   over the tombstones, at every snapshot.
//! - `top_heads_match_a_rebuild`: after every insert, `MemFrags`'s top
//!   `cp` and heads column (spliced from the previous value's while `cp`
//!   stays) equal a rebuild from the leaves, through inserts that keep,
//!   shrink and grow `cp`.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --lib range_del::`.

use gluon_simd::SimdLevel;

use super::*;
use crate::fs::SimRng;
use crate::key::MAX_SEQ;

fn levels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).expect("available level has a table"))
        .collect()
}

/// A heads tree over `level0` (sorted), as `build_levels` makes it.
fn tree(level0: &[u64]) -> Vec<u64> {
    let mut v = level0.to_vec();
    build_levels(&mut v, level0.len());
    v
}

/// `n` sorted heads: runs of equal values of length 1 to 40 (so some
/// span a node), drawn near 0, near the top bit and near `u64::MAX`.
fn sorted_heads(rng: &mut SimRng, n: usize) -> Vec<u64> {
    let mut v: Vec<u64> = Vec::with_capacity(n);
    while v.len() < n {
        let base = match rng.below(3) {
            0 => rng.below(1 << 20),
            1 => (1u64 << 63) - (1 << 19) + rng.below(1 << 20),
            _ => u64::MAX - rng.below(1 << 20),
        };
        let run = match rng.below(4) {
            0 => 1 + rng.below(40),
            _ => 1,
        };
        for _ in 0..run {
            v.push(base);
        }
    }
    v.truncate(n);
    v.sort_unstable();
    v
}

#[test]
fn heads_tree_has_its_lanes() {
    let mut rng = SimRng::new(0x7EE1);
    for n in (0..=600).chain([4095, 4096, 4097, 65_536, 65_537]) {
        let t = tree(&sorted_heads(&mut rng, n));
        assert_eq!(t.len(), head_lanes(n), "{n}: lanes");
        assert_eq!(head_lanes_u64(n as u64), t.len() as u64, "{n}: u64 lanes");
    }
    assert_eq!(head_lanes_u64(u64::MAX), u64::MAX, "saturates");
}

#[test]
fn rdel_diff_rank_tree_every_level() {
    let mut rng = SimRng::new(0x7EE2);
    let sizes: Vec<usize> = (0..=40)
        .chain([255, 256, 257, 271, 272, 273, 4095, 4096, 4097, 5000])
        .collect();
    for &n in &sizes {
        for round in 0..3 {
            let level0 = sorted_heads(&mut rng, n);
            let t = tree(&level0);
            let mut needles: Vec<u64> = vec![0, 1, u64::MAX, 1 << 63, (1 << 63) - 1];
            for &h in &level0 {
                needles.extend([h, h.wrapping_sub(1), h.wrapping_add(1)]);
            }
            for &h in &needles {
                let lt = level0.iter().filter(|&&x| x < h).count();
                let le = level0.iter().filter(|&&x| x <= h).count();
                let want = rank_tree(Kernels::for_level(SimdLevel::Scalar).unwrap(), &t, n, h);
                for k in levels() {
                    let ctx = format!("n {n} round {round} needle {h:#x} level {}", k.level());
                    let got = rank_tree(k, &t, n, h).unwrap_or_else(|| panic!("{ctx}: None"));
                    assert_eq!(Some(got), want, "{ctx}: level differs from scalar");
                    let (glt, gle, open) = got;
                    assert_eq!(glt, lt, "{ctx}: lt");
                    if open {
                        assert!(
                            glt < gle && gle <= le,
                            "{ctx}: open ({glt}, {gle}), le {le}"
                        );
                        assert!(gle < n, "{ctx}: open at the end");
                    } else {
                        assert_eq!(gle, le, "{ctx}: le");
                    }
                }
            }
        }
    }
}

/// `count` starts `prefix ‖ T ‖ i` (`T` 8 equal bytes, `i` two bytes),
/// plus starts below and above that run, each a fragment `[s, s ‖ 00)`.
fn tied_list(prefix: &[u8], count: u16) -> FragList {
    let mut starts: Vec<Vec<u8>> = Vec::new();
    let with = |tail: &[u8]| -> Vec<u8> { prefix.iter().chain(tail).copied().collect() };
    starts.push(with(&[0x10]));
    starts.push(with(&[0x10, 0xFF]));
    for i in 0..count {
        let mut s = with(&[0x80; 8]);
        s.extend(i.to_be_bytes());
        starts.push(s);
    }
    starts.push(with(&[0x80; 8]));
    starts.push(with(&[0xF0]));
    starts.sort();
    let mut b = FragListBuilder::with_capacity(starts.len(), starts.len(), 0);
    for (i, s) in starts.iter().enumerate() {
        let mut e = s.clone();
        e.push(0);
        b.push(s, Some(&e), &[i as Seq + 1]).expect("push");
    }
    b.finish()
}

/// Probes around every start of `l`, and outside its prefix.
fn probes_of(l: &FragList, prefix: &[u8]) -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = vec![Vec::new(), vec![0xFF; 40], prefix.to_vec()];
    for i in 0..l.len() {
        let s = l.start(i).to_vec();
        let mut a = s.clone();
        a.push(0);
        let mut b = s.clone();
        b.push(0xFF);
        v.extend([s.clone(), a, b, s[..s.len() - 1].to_vec()]);
    }
    v
}

#[test]
fn tied_runs_across_nodes() {
    for prefix in [&b""[..], b"k000000", b"k0000000000"] {
        for count in [15u16, 16, 17, 33, 40, 300] {
            let l = tied_list(prefix, count);
            assert!(l.len() > FENCE_ABOVE, "a fence");
            // The tied run reaches past one node: the fence path.
            let cp = l.cp;
            let tied = head_of(&[0x80; 8]);
            let scalar = Kernels::for_level(SimdLevel::Scalar).expect("scalar");
            if count >= 17 {
                let r = rank_tree(scalar, &l.heads, l.len(), tied).expect("tree");
                assert!(
                    r.2,
                    "prefix {prefix:?} count {count}: tie not open (cp {cp})"
                );
            }
            let probes = probes_of(&l, prefix);
            for k in levels() {
                for p in &probes {
                    let le = (0..l.len()).filter(|&i| l.start(i) <= p.as_slice()).count();
                    let ctx = format!("prefix {prefix:?} count {count} level {}", k.level());
                    assert_eq!(l.count_start_le(k, p), le, "{ctx}: count_start_le({p:x?})");
                    let want = (0..l.len())
                        .find(|&i| {
                            l.start(i) <= p.as_slice() && l.end(i).is_none_or(|e| p.as_slice() < e)
                        })
                        .map_or(0, |i| l.seqs(i)[0]);
                    assert_eq!(l.cover_with(k, p, MAX_SEQ), want, "{ctx}: cover({p:x?})");
                }
            }
            // The same fragments in a `MemFrags`: leaves of at most 32 whose
            // first starts tie past the top `cp` over more than one node.
            let mut m = MemFrags::new();
            for i in 0..l.len() {
                let e = l.end(i).map(<[u8]>::to_vec);
                m = m
                    .insert(l.start(i), e.as_deref(), i as Seq + 1)
                    .expect("insert");
            }
            if count == 300 {
                let (heads, top) = m.test_top();
                let n = m.leaves().len();
                let r = rank_tree(scalar, heads, n, tied).expect("top tree");
                assert_eq!(top, cp, "top cp");
                assert!(r.2, "prefix {prefix:?}: top tie not open over {n} leaves");
            }
            for k in levels() {
                for p in &probes {
                    assert_eq!(
                        m.cover_with(k, p, MAX_SEQ),
                        l.cover_with(k, p, MAX_SEQ),
                        "MemFrags prefix {prefix:?} count {count} level {}: cover({p:x?})",
                        k.level()
                    );
                }
            }
        }
    }
}

/// A tombstone `[start, end) @ seq` of the D1 leaf test.
type LeafTomb = (Vec<u8>, Option<Vec<u8>>, Seq);

/// The brute-force oracle: the sequences of the tombstones with `start <=
/// k < end`, descending. `cover(k, s)` is the first of them `<= s`, or 0.
fn brute_covering(tombs: &[LeafTomb], k: &[u8]) -> Vec<Seq> {
    let mut v: Vec<Seq> = tombs
        .iter()
        .filter(|(a, e, _)| a.as_slice() <= k && e.as_ref().is_none_or(|e| k < e.as_slice()))
        .map(|t| t.2)
        .collect();
    v.sort_unstable_by(|a, b| b.cmp(a));
    v
}

/// The `l` starts of one leaf: `low` below the tied run (`prefix` itself,
/// then `prefix ‖ 10 ‖ i`), `l - low - high` in the run (`prefix ‖ t ‖
/// tail`, sorted distinct tails, the first empty so one run start is a
/// prefix of the others), and `high` above it (`prefix ‖ F0 ‖ i`; only
/// when `t` is not all `FF`).
fn tied_leaf_starts(
    rng: &mut SimRng,
    prefix: &[u8],
    t: &[u8; 8],
    l: usize,
    low: usize,
    high: usize,
) -> Vec<Vec<u8>> {
    let with = |tail: &[u8]| -> Vec<u8> { prefix.iter().chain(tail).copied().collect() };
    let mut starts: Vec<Vec<u8>> = Vec::with_capacity(l);
    for i in 0..low {
        starts.push(if i == 0 {
            prefix.to_vec()
        } else {
            with(&[0x10, i as u8])
        });
    }
    let run = l - low - high;
    let mut tails: Vec<Vec<u8>> = vec![Vec::new()];
    while tails.len() < run {
        let len = 1 + rng.below(12) as usize;
        let tail: Vec<u8> = (0..len)
            .map(|_| [0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF][rng.below(6) as usize])
            .collect();
        if !tails.contains(&tail) {
            tails.push(tail);
        }
    }
    tails.sort();
    for tail in &tails {
        let mut s = with(t);
        s.extend_from_slice(tail);
        starts.push(s);
    }
    for i in 0..high {
        starts.push(with(&[0xF0, i as u8]));
    }
    assert!(starts.windows(2).all(|w| w[0] < w[1]), "starts sorted");
    starts
}

/// Probes around the starts and ends of `tombs`, inside and outside the
/// prefix, and around the tied bytes `t`.
fn tied_leaf_probes(
    rng: &mut SimRng,
    prefix: &[u8],
    t: &[u8; 8],
    tombs: &[LeafTomb],
) -> Vec<Vec<u8>> {
    let with = |tail: &[u8]| -> Vec<u8> { prefix.iter().chain(tail).copied().collect() };
    let mut v: Vec<Vec<u8>> = vec![Vec::new(), vec![0xFF; 40], prefix.to_vec()];
    if let Some((&last, head)) = prefix.split_last() {
        // Shorter than the prefix, and diverging inside it both ways.
        v.push(head.to_vec());
        for d in [last.wrapping_sub(1), last.wrapping_add(1)] {
            let mut k = head.to_vec();
            k.push(d);
            v.push(k);
        }
    }
    v.push(with(t));
    v.push(with(&t[..7]));
    let mut below = with(&t[..7]);
    below.push(t[7].wrapping_sub(1));
    below.extend([0xFF; 4]);
    v.push(below);
    let mut above = with(t);
    above.extend([0xFF; 20]);
    v.push(above);
    for _ in 0..16 {
        let mut k = with(t);
        for _ in 0..rng.below(14) {
            k.push([0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF][rng.below(6) as usize]);
        }
        v.push(k);
    }
    let mut edges: Vec<&[u8]> = Vec::new();
    for (s, e, _) in tombs {
        edges.push(s);
        if let Some(e) = e {
            edges.push(e);
        }
    }
    for b in edges {
        let mut a = b.to_vec();
        a.push(0);
        let mut f = b.to_vec();
        f.push(0xFF);
        v.extend([b.to_vec(), a, f]);
        if let Some((_, head)) = b.split_last() {
            v.push(head.to_vec());
        }
    }
    v
}

/// §5 bench round 3, ruling D1: a `MemFrags` leaf of 17 to 32 fragments
/// carries no fence, so a run of starts that share 8 bytes past the
/// leaf's `cp` across its two heads-tree nodes (fragments 15 and 16 both
/// in the run) falls back to the binary search over full keys.
/// `MemFrags::cover_with` at every SIMD level equals the brute-force
/// oracle over the tombstones at every snapshot, for every leaf size from
/// 17 to 32, runs starting at fragment 0, 1, 7 or 15 and ending at the
/// leaf's end or one or two fragments before it, tied bytes `80 × 8` and
/// `FF × 8`, prefixes of 0, 7 and 11 bytes, ends touching the next start,
/// single-key, or long, the last one unbounded or not, and lists of 1 to
/// 4 sequences (overlays on runs of touching fragments, which add no
/// boundary). The leaves without a fence are asserted last, so a fenced
/// leaf fails only that assertion.
#[test]
fn rdel_diff_memfrags_leaf_ties_unfenced() {
    let mut fenced: Vec<String> = Vec::new();
    let mut cases = 0usize;
    for (pi, prefix) in [&b""[..], b"k000000", b"k0000000000"]
        .into_iter()
        .enumerate()
    {
        for (ti, t) in [[0x80u8; 8], [0xFF; 8]].iter().enumerate() {
            for l in 17..=LEAF_FRAGMENTS {
                for low in [0usize, 1, 7, 15] {
                    for high in [0usize, 1, 2] {
                        // Some start outside the run keeps `cp` at the prefix;
                        // the run holds fragments 15 and 16; nothing sorts
                        // above an `FF × 8` run past the prefix.
                        if low + high == 0 || l - high < 17 || (t[0] == 0xFF && high > 0) {
                            continue;
                        }
                        let seed = ((pi as u64) << 40)
                            | ((ti as u64) << 32)
                            | ((l as u64) << 16)
                            | ((low as u64) << 8)
                            | high as u64;
                        let ctx = format!(
                            "prefix {prefix:?}, tie {t:02x?}, leaf of {l}, {low} below and \
                             {high} above the run (seed {seed:#x})"
                        );
                        let mut rng = SimRng::new(0xD1_7E5 ^ seed);
                        let starts = tied_leaf_starts(&mut rng, prefix, t, l, low, high);
                        // Fragment `i`: `[s_i, e_i)`, `e_i` touching `s_{i+1}`,
                        // or `s_i ‖ 00`, or `s_i ‖ FF × 3` when below `s_{i+1}`;
                        // the last one sometimes unbounded.
                        let mut frags: Vec<(Vec<u8>, Option<Vec<u8>>)> = Vec::new();
                        for (i, s) in starts.iter().enumerate() {
                            let next = starts.get(i + 1);
                            let mut single = s.clone();
                            single.push(0);
                            let mut long = s.clone();
                            long.extend([0xFF; 3]);
                            let e = match (next, rng.below(3)) {
                                (None, 0) => None,
                                (None, 1) => Some(single),
                                (None, _) => Some(long),
                                (Some(n), 0) => Some(n.clone()),
                                (Some(n), 1) if single < *n => Some(single),
                                (Some(n), _) if long < *n => Some(long),
                                (Some(n), _) => Some(n.clone()),
                            };
                            frags.push((s.clone(), e));
                        }
                        // First round, in a shuffled order: one tombstone per
                        // fragment.
                        let mut order: Vec<usize> = (0..l).collect();
                        for i in (1..order.len()).rev() {
                            order.swap(i, rng.below(i as u64 + 1) as usize);
                        }
                        let mut tombs: Vec<LeafTomb> = Vec::new();
                        for &i in &order {
                            let (s, e) = &frags[i];
                            tombs.push((s.clone(), e.clone(), tombs.len() as Seq + 1));
                        }
                        // Overlays: runs of touching fragments, so no new
                        // boundary appears.
                        for _ in 0..rng.below(3 * l as u64) {
                            let a = rng.below(l as u64) as usize;
                            let mut b = a;
                            while b + 1 < l
                                && rng.chance(1, 2)
                                && frags[b].1.as_deref() == Some(frags[b + 1].0.as_slice())
                            {
                                b += 1;
                            }
                            tombs.push((
                                frags[a].0.clone(),
                                frags[b].1.clone(),
                                tombs.len() as Seq + 1,
                            ));
                        }
                        let mut m = MemFrags::new();
                        for (s, e, q) in &tombs {
                            m = m
                                .insert(s, e.as_deref(), *q)
                                .unwrap_or_else(|err| panic!("{ctx}: insert {q}: {err:?}"));
                        }
                        // The shape under test: one leaf of `l`, its `cp` the
                        // prefix, fragments 15 and 16 tied on 8 bytes past it.
                        assert_eq!(m.leaves().len(), 1, "{ctx}: leaves");
                        let leaf = &m.leaves()[0];
                        assert_eq!(leaf.len(), l, "{ctx}: fragments in the leaf");
                        let cp = leaf
                            .start(0)
                            .iter()
                            .zip(leaf.start(l - 1))
                            .take_while(|(a, b)| a == b)
                            .count();
                        assert_eq!(cp, prefix.len(), "{ctx}: the leaf's cp");
                        for i in [15, 16] {
                            assert_eq!(
                                leaf.start(i).get(cp..cp + 8),
                                Some(&t[..]),
                                "{ctx}: start {i} is in the tied run"
                            );
                        }
                        // Every snapshot around every sequence.
                        let top = tombs.len() as Seq;
                        let mut snaps: Vec<Seq> = vec![0, MAX_SEQ];
                        snaps.extend(0..=top + 1);
                        let probes = tied_leaf_probes(&mut rng, prefix, t, &tombs);
                        for p in &probes {
                            let cov = brute_covering(&tombs, p);
                            for &s in &snaps {
                                let want = cov.iter().copied().find(|&q| q <= s).unwrap_or(0);
                                for k in levels() {
                                    assert_eq!(
                                        m.cover_with(k, p, s),
                                        want,
                                        "{ctx}, level {}: cover({p:02x?}, {s})",
                                        k.level()
                                    );
                                }
                            }
                        }
                        if leaf.test_fence().is_some() {
                            fenced.push(ctx);
                        }
                        cases += 1;
                    }
                }
            }
        }
    }
    assert!(cases > 500, "{cases} cases");
    assert!(
        fenced.is_empty(),
        "§5 bench round 3, ruling D1: {} of {cases} MemFrags leaves of 17 to 32 fragments \
         carry a fence (leaves carry none); the first: {}",
        fenced.len(),
        fenced[0]
    );
}

/// The top `cp` and heads column a value should hold, rebuilt from its
/// leaves.
fn rebuilt_top(m: &MemFrags) -> (Vec<u64>, usize) {
    let lv = m.leaves();
    let cp = match lv.len() {
        0 => 0,
        n => lv[0]
            .start(0)
            .iter()
            .zip(lv[n - 1].start(0))
            .take_while(|(a, b)| a == b)
            .count(),
    };
    let level0: Vec<u64> = lv.iter().map(|l| head_of(&l.start(0)[cp..])).collect();
    (tree(&level0), cp)
}

#[test]
fn top_heads_match_a_rebuild() {
    for seed in 0..8u64 {
        let mut rng = SimRng::new(0x7EE3 ^ seed);
        let mut m = MemFrags::new();
        let mut seq = 0;
        for step in 0..1200u64 {
            // Mostly narrow ranges under one prefix (the top `cp` stays);
            // now and then one below or above it (`cp` shrinks), or a
            // wide one.
            let (s, e): (Vec<u8>, Option<Vec<u8>>) = match rng.below(40) {
                0 => (b"a".to_vec(), Some(b"a\x01".to_vec())),
                1 => (b"z".to_vec(), None),
                2 => (b"k0000".to_vec(), Some(b"k0001".to_vec())),
                _ => {
                    let j = rng.below(5000);
                    let s = format!("k{j:015}").into_bytes();
                    let mut e = s.clone();
                    e.push(0);
                    (s, Some(e))
                }
            };
            seq += 1;
            m = m.insert(&s, e.as_deref(), seq).expect("insert");
            let (heads, cp) = m.test_top();
            let (want, want_cp) = rebuilt_top(&m);
            assert_eq!(cp, want_cp, "seed {seed} step {step}: top cp");
            assert_eq!(heads, want.as_slice(), "seed {seed} step {step}: top heads");
        }
    }
}
