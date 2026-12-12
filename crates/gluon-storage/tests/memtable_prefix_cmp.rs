//! Slice 016, requirement 1 and acceptance 2
//! (`the design notes`): the memtable key carries
//! an inline `u64` prefix (the first 8 bytes of the user key, big-endian and
//! zero-padded) and compares it first, but the order stays exactly
//! [`key::cmp_internal`]'s.
//!
//! - The prefix itself: golden values, an independent byte-by-byte oracle,
//!   and the property the comparator relies on (a prefix difference never
//!   contradicts key order).
//! - The comparator, differential against `key::cmp_internal` over a fixed
//!   edge set (the empty key, every length 1..=17 of `00`, `01`, `7F`,
//!   `80`, `FE` and `FF` runs, short keys followed by real `0x00` bytes,
//!   keys equal in their first 8 bytes that differ at later positions, long
//!   and maximum-size `FF` runs) and over seeded random keys biased to the
//!   same edges.
//! - The seek path: `get` and `range` probe with keys that are not in the
//!   memtable (for example `b"ab\0"` next to `b"ab"`), checked against a
//!   `BTreeMap` model.
//!
//! Seeds: `GLUON_MEMTABLE_SEEDS=n` sets the seeded test's count, and
//! `GLUON_MEMTABLE_SEED=n` replays one. A failure names its seed.
//!
//! The kernel level is whatever `gluon_simd::kernels()` picks; run with
//! `GLUON_SIMD=scalar` to cover the scalar fallback.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::sync::Arc;

use gluon_storage::fs::SimRng;
use gluon_storage::key::{Kind, MAX_SEQ, Seq, cmp_internal};
use gluon_storage::memtable::{InternalKey, Memtable, key_prefix};

/// The largest key: 1 KiB, engine-wide (decision Q1, API-12; slice 033).
/// Written out rather than taken from `key::MAX_KEY_LEN` so that the
/// maximum-size scenarios pin the limit.
const MAX_KEY_LEN: usize = 1024;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The prefix oracle, byte by byte: the first 8 bytes, big-endian, missing
/// bytes read as zero. Shares no code with the implementation.
fn oracle_prefix(key: &[u8]) -> u64 {
    let mut p = 0u64;
    for i in 0..8 {
        p = (p << 8) | u64::from(key.get(i).copied().unwrap_or(0));
    }
    p
}

fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{:02x?}..({} bytes)", &k[..12], k.len())
    } else {
        format!("{k:02x?}")
    }
}

fn seeds(default: u64) -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_MEMTABLE_SEED") {
        return vec![s.trim().parse().expect("GLUON_MEMTABLE_SEED must be a u64")];
    }
    let n: u64 = env::var("GLUON_MEMTABLE_SEEDS")
        .map(|s| {
            s.trim()
                .parse()
                .expect("GLUON_MEMTABLE_SEEDS must be a u64")
        })
        .unwrap_or(default);
    (0..n).collect()
}

/// The fixed edge set, sorted and deduplicated.
fn edge_keys() -> Vec<Vec<u8>> {
    let mut set: BTreeSet<Vec<u8>> = BTreeSet::new();
    set.insert(Vec::new());

    // Runs of one byte at every length 1..=17: below, at and past the
    // 8-byte prefix, including runs that are prefixes of one another.
    for b in [0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF] {
        for n in 1..=17 {
            set.insert(vec![b; n]);
        }
    }

    // Zero padding against a real 0x00: short keys, then the same keys with
    // 0..=10 real 0x00 bytes appended (crossing the 8-byte boundary), and
    // each of those followed by 0x01 or 0xFF.
    let bases: [&[u8]; 8] = [
        b"a",
        b"ab",
        b"abc",
        b"abcdefg",
        &[0xFF],
        &[0xFF; 7],
        &[0x00, 0xFF],
        &[0x80, 0x00, 0x7F],
    ];
    for base in bases {
        for z in 0..=10 {
            let mut k = base.to_vec();
            k.extend(std::iter::repeat_n(0x00, z));
            for last in [None, Some(0x01), Some(0xFF)] {
                let mut k = k.clone();
                k.extend(last);
                set.insert(k);
            }
        }
    }

    // Equal in the first 8 bytes, differing (or ending) at later positions,
    // so the full-key fallback decides, including across vector widths.
    for head in [*b"abcdefgh", [0xFF; 8], [0x00; 8]] {
        for p in [0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65] {
            for filler in [0x00, 0xFF] {
                let mut k = head.to_vec();
                k.extend(std::iter::repeat_n(filler, p));
                set.insert(k.clone());
                for d in [0x00, 0x01, 0x80, 0xFE, 0xFF] {
                    let mut k = k.clone();
                    k.push(d);
                    set.insert(k);
                }
            }
        }
    }

    // FF runs ending in 0x00 at every position up to past the prefix, and
    // long FF runs.
    for n in 0..=10 {
        let mut k = vec![0xFF; n];
        k.push(0x00);
        set.insert(k);
    }
    for n in [31, 32, 33, 63, 64, 65, 1024] {
        set.insert(vec![0xFF; n]);
    }

    // Maximum-size keys.
    set.insert(vec![0xFF; MAX_KEY_LEN]);
    set.insert(vec![0xFF; MAX_KEY_LEN - 1]);
    let mut k = vec![0xFF; MAX_KEY_LEN];
    k[MAX_KEY_LEN - 1] = 0xFE;
    set.insert(k);

    // Keys shaped like `gluon-bench`'s (big-endian u64, then zero bytes),
    // and their neighbours that share all 8 prefix bytes.
    for n in [0u64, 1, 2, 255, 256, 1 << 32, u64::MAX - 1, u64::MAX] {
        let be = n.to_be_bytes();
        set.insert(be.to_vec());
        for z in [7, 8] {
            let mut k = be.to_vec();
            k.extend(std::iter::repeat_n(0x00, z));
            set.insert(k.clone());
            k.push(0x01);
            set.insert(k);
        }
    }

    set.into_iter().collect()
}

/// Compares `x` and `y` both ways against `cmp_internal`; `Err` describes
/// the first disagreement.
fn check_pair(x: &InternalKey, y: &InternalKey) -> Result<(), String> {
    let (a, aseq, b, bseq) = (x.user_key(), x.seq(), y.user_key(), y.seq());
    let want = cmp_internal(a, aseq, b, bseq);
    let got = x.cmp(y);
    let back = y.cmp(x);
    if got != want || back != want.reverse() {
        return Err(format!(
            "cmp(({}, {aseq}), ({}, {bseq})) = {got:?} (reversed {back:?}), cmp_internal says {want:?}",
            show(a),
            show(b)
        ));
    }
    if x.partial_cmp(y) != Some(want) {
        return Err(format!(
            "partial_cmp(({}, {aseq}), ({}, {bseq})) disagrees with cmp",
            show(a),
            show(b)
        ));
    }
    if (x == y) != (want == Ordering::Equal) {
        return Err(format!(
            "eq(({}, {aseq}), ({}, {bseq})) = {}, cmp_internal says {want:?}",
            show(a),
            show(b),
            x == y
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The prefix
// ---------------------------------------------------------------------------

#[test]
fn key_prefix_golden_values() {
    let cases: &[(&[u8], u64)] = &[
        (b"", 0),
        (&[0x00], 0),
        (&[0x00; 8], 0),
        (&[0x00; 9], 0),
        (&[0x01], 0x0100_0000_0000_0000),
        (&[0, 0, 0, 0, 0, 0, 0, 1], 1),
        (&[0, 0, 0, 0, 0, 0, 0, 1, 0xFF], 1),
        (b"ab", 0x6162_0000_0000_0000),
        (b"ab\0", 0x6162_0000_0000_0000),
        (b"abcdefgh", 0x6162_6364_6566_6768),
        (b"abcdefghi", 0x6162_6364_6566_6768),
        (&[0xFF; 3], 0xFFFF_FF00_0000_0000),
        (&[0xFF; 8], u64::MAX),
        (&[0xFF; 1024], u64::MAX),
        (&[0x80, 0x7F], 0x807F_0000_0000_0000),
    ];
    for &(key, want) in cases {
        assert_eq!(
            key_prefix(key),
            want,
            "key_prefix({}) = {:#018x}, want {want:#018x}",
            show(key),
            key_prefix(key)
        );
    }
    assert_eq!(key_prefix(&vec![0xFF; MAX_KEY_LEN]), u64::MAX);
}

/// Every edge key's prefix matches the oracle, `InternalKey` carries it,
/// and for every pair a prefix difference agrees with key order.
#[test]
fn key_prefix_matches_oracle_and_never_contradicts_key_order() {
    let keys = edge_keys();
    let prefixes: Vec<u64> = keys.iter().map(|k| key_prefix(k)).collect();
    for (k, &p) in keys.iter().zip(&prefixes) {
        assert_eq!(
            p,
            oracle_prefix(k),
            "key_prefix({}) = {p:#018x}, oracle says {:#018x}",
            show(k),
            oracle_prefix(k)
        );
        for seq in [0, 1, MAX_SEQ] {
            assert_eq!(
                InternalKey::new(k, seq).prefix(),
                p,
                "InternalKey::new({}, {seq}).prefix() is not key_prefix of its key",
                show(k)
            );
        }
    }
    for (i, a) in keys.iter().enumerate() {
        for (j, b) in keys.iter().enumerate() {
            let by_prefix = prefixes[i].cmp(&prefixes[j]);
            if by_prefix != Ordering::Equal {
                assert_eq!(
                    by_prefix,
                    a.as_slice().cmp(b.as_slice()),
                    "prefixes of {} and {} disagree with key order",
                    show(a),
                    show(b)
                );
            }
        }
    }
}

/// Zero padding is not a real `0x00`: these pairs share a prefix, so only
/// the length (or full key) can order them.
#[test]
fn padding_ties_are_broken_by_length() {
    let pairs: &[(&[u8], &[u8])] = &[
        (b"", &[0x00]),
        (b"", &[0x00; 8]),
        (&[0x00], &[0x00, 0x00]),
        (&[0x00; 7], &[0x00; 8]),
        (&[0x00; 8], &[0x00; 9]),
        (b"ab", b"ab\0"),
        (b"ab", b"ab\0\0\0\0\0\0"),
        (b"ab\0", b"ab\0\0"),
        (
            &[0xFF; 7],
            &[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00],
        ),
        (b"abcdefg", b"abcdefg\0"),
    ];
    for &(short, long) in pairs {
        assert_eq!(
            key_prefix(short),
            key_prefix(long),
            "{} and {} must share a prefix",
            show(short),
            show(long)
        );
        for (s, t) in [(1, 1), (1, MAX_SEQ), (MAX_SEQ, 1), (0, 0)] {
            let x = InternalKey::new(short, s);
            let y = InternalKey::new(long, t);
            assert_eq!(
                x.cmp(&y),
                Ordering::Less,
                "({}, {s}) must sort before ({}, {t})",
                show(short),
                show(long)
            );
            assert_eq!(y.cmp(&x), Ordering::Greater);
            assert!(x != y);
        }
    }
}

// ---------------------------------------------------------------------------
// The comparator, differential against cmp_internal
// ---------------------------------------------------------------------------

/// Every ordered pair of (edge key, seq) items, both directions.
#[test]
fn ord_matches_cmp_internal_on_edge_keys() {
    let keys = edge_keys();
    let items: Vec<InternalKey> = keys
        .iter()
        .flat_map(|k| [1, MAX_SEQ].map(|s| InternalKey::new(k, s)))
        .collect();
    let mut failed = 0usize;
    let mut first = None;
    for x in &items {
        for y in &items {
            if let Err(e) = check_pair(x, y) {
                failed += 1;
                first.get_or_insert(e);
            }
        }
    }
    if let Some(first) = first {
        panic!(
            "{failed} of {} pairs disagree with cmp_internal; first: {first}",
            items.len() * items.len()
        );
    }
}

/// Equal user keys at every seq pair, including the extremes and 0.
#[test]
fn equal_keys_order_by_seq_descending() {
    let seqs = [0, 1, 2, 7, MAX_SEQ - 1, MAX_SEQ];
    for k in edge_keys() {
        for &s in &seqs {
            for &t in &seqs {
                let (x, y) = (InternalKey::new(&k, s), InternalKey::new(&k, t));
                check_pair(&x, &y).unwrap_or_else(|e| panic!("{e}"));
            }
        }
    }
}

/// Sorting with the comparator and inserting into a `BTreeSet` give the
/// same sequence as sorting with `cmp_internal` (which also exercises
/// transitivity across prefix ties and fallbacks).
#[test]
fn sort_and_set_order_match_cmp_internal() {
    let keys = edge_keys();
    let mut model: Vec<(Vec<u8>, Seq)> = Vec::new();
    for (i, k) in keys.iter().enumerate() {
        // A few versions per key, inserted in a scrambled order.
        for s in [1 + (i as Seq % 3), 9, MAX_SEQ - (i as Seq % 2)] {
            model.push((k.clone(), s));
        }
    }
    model.dedup();
    let mut rng = SimRng::new(0x0160_5017);
    for i in (1..model.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        model.swap(i, j);
    }

    let mut sorted: Vec<InternalKey> = model.iter().map(|(k, s)| InternalKey::new(k, *s)).collect();
    sorted.sort();
    let set: BTreeSet<InternalKey> = model.iter().map(|(k, s)| InternalKey::new(k, *s)).collect();
    let mut want = model;
    want.sort_by(|x, y| cmp_internal(&x.0, x.1, &y.0, y.1));
    want.dedup();

    assert_eq!(set.len(), want.len(), "BTreeSet merged distinct keys");
    for (i, ((g, s), w)) in sorted.iter().zip(&set).zip(&want).enumerate() {
        assert!(
            g.user_key() == w.0.as_slice() && g.seq() == w.1,
            "sort position {i}: got ({}, {}), want ({}, {})",
            show(g.user_key()),
            g.seq(),
            show(&w.0),
            w.1
        );
        assert!(
            s.user_key() == w.0.as_slice() && s.seq() == w.1,
            "set position {i}: got ({}, {}), want ({}, {})",
            show(s.user_key()),
            s.seq(),
            show(&w.0),
            w.1
        );
    }
}

/// A key biased to the prefix edges: short, around 8 bytes, or long, drawn
/// mostly from `00 01 7F 80 FE FF`.
fn gen_key(rng: &mut SimRng) -> Vec<u8> {
    const ALPHABET: [u8; 7] = [0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF, b'a'];
    let len = match rng.below(8) {
        0..=3 => rng.below(10) as usize,
        4..=6 => 6 + rng.below(30) as usize,
        _ => rng.below(300) as usize,
    };
    (0..len)
        .map(|_| {
            if rng.chance(3, 4) {
                ALPHABET[rng.below(ALPHABET.len() as u64) as usize]
            } else {
                rng.next_u64() as u8
            }
        })
        .collect()
}

/// A key sharing a prefix with `base` (often cut near byte 8), then ending,
/// padded with real zeros, or diverging.
fn near(rng: &mut SimRng, base: &[u8]) -> Vec<u8> {
    let p = if rng.chance(1, 2) {
        rng.below(base.len().min(12) as u64 + 1) as usize
    } else {
        rng.below(base.len() as u64 + 1) as usize
    };
    let mut k = base[..p].to_vec();
    match rng.below(6) {
        0 => {}
        1 => k.extend(std::iter::repeat_n(0x00, 1 + rng.below(10) as usize)),
        2 => k.push(base.get(p).map_or(0x00, |b| b.wrapping_add(1))),
        3 => k.push(base.get(p).map_or(0xFF, |b| b.wrapping_sub(1))),
        4 => k.extend(std::iter::repeat_n(0xFF, 1 + rng.below(10) as usize)),
        _ => {
            let n = rng.below(40) as usize;
            k.extend((0..n).map(|_| rng.next_u64() as u8));
        }
    }
    k
}

fn rand_seq(rng: &mut SimRng) -> Seq {
    match rng.below(4) {
        0 => MAX_SEQ,
        1 => rng.below(4),
        _ => rng.below(MAX_SEQ + 1),
    }
}

/// Seeded random pairs near a random base key, then a sort of all of them,
/// against `cmp_internal`; and every key's prefix against the oracle.
#[test]
fn ord_differential_on_seeded_random_keys() {
    for seed in seeds(64) {
        let ctx = format!("seed {seed} (replay with GLUON_MEMTABLE_SEED={seed})");
        let mut rng = SimRng::new(seed ^ 0x0160_C0DE);
        let base = gen_key(&mut rng);
        let mut all: Vec<(Vec<u8>, Seq)> = Vec::new();
        for _ in 0..400 {
            let a = if rng.chance(1, 4) {
                gen_key(&mut rng)
            } else {
                near(&mut rng, &base)
            };
            let b = if rng.chance(1, 8) {
                a.clone()
            } else {
                near(&mut rng, &a)
            };
            let (s, t) = (rand_seq(&mut rng), rand_seq(&mut rng));
            let (x, y) = (InternalKey::new(&a, s), InternalKey::new(&b, t));
            for (k, ik) in [(&a, &x), (&b, &y)] {
                assert_eq!(
                    ik.prefix(),
                    oracle_prefix(k),
                    "{ctx}: prefix of {}",
                    show(k)
                );
            }
            check_pair(&x, &y).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            all.push((a, s));
            all.push((b, t));
        }

        let mut got: Vec<InternalKey> = all.iter().map(|(k, s)| InternalKey::new(k, *s)).collect();
        got.sort();
        all.sort_by(|x, y| cmp_internal(&x.0, x.1, &y.0, y.1));
        for (i, (g, w)) in got.iter().zip(&all).enumerate() {
            assert!(
                g.user_key() == w.0.as_slice() && g.seq() == w.1,
                "{ctx}: sorted position {i}: got ({}, {}), want ({}, {})",
                show(g.user_key()),
                g.seq(),
                show(&w.0),
                w.1
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The seek path: get and range probe with keys that are not present
// ---------------------------------------------------------------------------

type Model = BTreeMap<(Vec<u8>, Reverse<Seq>), (Kind, Vec<u8>)>;

fn model_get(model: &Model, key: &[u8], snapshot: Seq) -> Option<(Seq, Kind, Vec<u8>)> {
    let ((k, Reverse(s)), (kind, v)) = model.range((key.to_vec(), Reverse(snapshot))..).next()?;
    (k.as_slice() == key).then(|| (*s, *kind, v.clone()))
}

/// Every other edge key gets three versions (some tombstones); then every
/// edge key, present or not, is a `get` probe at several snapshots and a
/// `range` start.
#[test]
fn get_and_range_probe_edge_keys_against_a_model() {
    let keys = edge_keys();
    let m = Arc::new(Memtable::new());
    let mut model = Model::new();
    let mut seq: Seq = 0;
    for round in 0..3u64 {
        for (i, k) in keys.iter().enumerate().filter(|(i, _)| i % 2 == 0) {
            seq += 1;
            let (kind, value) = if (i as u64 + round).is_multiple_of(5) {
                (Kind::Tombstone, Vec::new())
            } else {
                (Kind::Value, seq.to_le_bytes().to_vec())
            };
            m.insert(k, seq, kind, &value);
            model.insert((k.clone(), Reverse(seq)), (kind, value));
        }
    }

    let snapshots = [0, 1, seq / 3, seq / 3 + 1, 2 * seq / 3, seq, MAX_SEQ];
    for k in &keys {
        for &snap in &snapshots {
            assert_eq!(
                m.get(k, snap),
                model_get(&model, k, snap),
                "get({}, {snap})",
                show(k)
            );
        }
    }

    for start in &keys {
        let got: Vec<_> = m.range(start).collect();
        let want: Vec<_> = model
            .range((start.clone(), Reverse(MAX_SEQ))..)
            .map(|((k, Reverse(s)), (kind, v))| (k.clone(), *s, *kind, v.clone()))
            .collect();
        assert!(
            got.len() == want.len()
                && got
                    .iter()
                    .zip(&want)
                    .all(|(g, w)| g.0 == w.0 && g.1 == w.1 && g.2 == w.2 && g.3 == w.3),
            "range({}): got {} items, want {}; first got {:?}, first want {:?}",
            show(start),
            got.len(),
            want.len(),
            got.first().map(|e| (show(&e.0), e.1)),
            want.first().map(|e| (show(&e.0), e.1))
        );
    }

    let all: Vec<_> = m.iter().collect();
    assert_eq!(all.len(), model.len(), "iter length");
    for (g, ((k, Reverse(s)), _)) in all.iter().zip(&model) {
        assert!(
            g.0 == *k && g.1 == *s,
            "iter order: got ({}, {}), want ({}, {s})",
            show(&g.0),
            g.1,
            show(k)
        );
    }
}
