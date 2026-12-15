//! Slice 049b, acceptance §4.1: the column invariants of `FragList` (the
//! ones the public API does not show) and the SIMD differential tests of
//! `cover` (`rdel_diff_*`, the linux-gate filter of §7).
//!
//! - `heads[i]` is the first 8 bytes of `start(i)`, big-endian,
//!   zero-padded; `newest[i] = seqs(i)[0]`;
//! - a fence exactly when `len() > 16`, over the starts;
//! - `column_bytes(len, seq_count, key_bytes) + fence bytes =
//!   memory_bytes()` for a list built by `FragListBuilder::with_capacity`
//!   with exact totals (and `memory_bytes()` at least that for every
//!   list); the exact heap-byte identity is in `tests/rdel_frag_alloc.rs`.
//! - `rdel_diff_cover_every_level`: `cover_with` at each available level
//!   equals `cover_with(scalar)` and the oracle (a binary search over full
//!   keys, then a linear scan of the list), at 1, 12, 16, 17, 256 and 4,096
//!   fragments, lists of 1, 2, 4, 5 and 16 sequences, every probe and
//!   snapshot.
//! - `rdel_diff_memfrags_every_level`: the same for `MemFrags::cover_with`.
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

/// The starts of a list, as fence keys (seq 0, unused by `search_seek`).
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

/// The column invariants of §3.1 / §4.1.
fn check_columns(l: &FragList, ctx: &str) {
    let n = l.len();
    let heads = l.test_heads();
    let newest = l.test_newest();
    assert_eq!(heads.len(), n, "{ctx}: heads length");
    assert_eq!(newest.len(), n, "{ctx}: newest length");
    for i in 0..n {
        assert_eq!(heads[i], head_of(l.start(i)), "{ctx}: heads[{i}]");
        assert_eq!(Some(&newest[i]), l.seqs(i).first(), "{ctx}: newest[{i}]");
    }
    let fence_bytes = match l.test_fence() {
        Some(f) => {
            assert!(n > FENCE_ABOVE, "{ctx}: a fence at {n} fragments");
            assert_eq!(f.len(), n, "{ctx}: fence entries");
            let k = scalar();
            for i in 0..n {
                let s = l.start(i);
                assert_eq!(
                    f.search_seek(&Starts(l), s, k),
                    i,
                    "{ctx}: fence seek of start {i}"
                );
            }
            let rebuilt = FenceIndex::build(&Starts(l));
            assert_eq!(
                f.memory_bytes(),
                rebuilt.memory_bytes(),
                "{ctx}: fence bytes"
            );
            f.memory_bytes() as u64
        }
        None => {
            assert!(n <= FENCE_ABOVE, "{ctx}: no fence at {n} fragments");
            0
        }
    };
    let cols = FragList::column_bytes(n as u64, l.seq_count(), l.key_bytes());
    assert!(
        l.memory_bytes() >= cols + fence_bytes,
        "{ctx}: memory_bytes {} below column_bytes {cols} + fence {fence_bytes}",
        l.memory_bytes()
    );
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
                check_columns(leaf, &format!("{ctx}: insert {i}, leaf {j}"));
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

/// A fence exactly above 16 fragments, at each size around it, for lists
/// built by the builder (exact) and by `insert`.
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
