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
