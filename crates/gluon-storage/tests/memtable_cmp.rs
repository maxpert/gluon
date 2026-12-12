//! Slice F1, acceptance 5 (`the design notes`,
//! requirement 2): the memtable's internal-key `Ord`, which finds the first
//! differing byte with the SIMD `mismatch` kernel, agrees with the naive
//! order: user key ascending by unsigned bytes, a proper prefix first, then
//! seq descending.
//!
//! Every shared-prefix length from 0 to 1,024 bytes is covered, so the
//! mismatch lands at every position across 16-, 32- and 64-byte vector
//! widths and their tails. Bytes on either side of the mismatch include the
//! sign boundary (`0x7F`/`0x80`) and `0x00`/`0xFF`.
//!
//! The kernel level is whatever `gluon_simd::kernels()` picks; run with
//! `GLUON_SIMD=scalar` (and each level CI has) to cover the others.
//!
//! Seeds: `GLUON_MEMTABLE_SEEDS=n` sets the count of the seeded test, and
//! `GLUON_MEMTABLE_SEED=n` replays one. A failure names its seed.

use std::cmp::Ordering;
use std::env;

use gluon_storage::fs::SimRng;
use gluon_storage::key::{MAX_SEQ, Seq};
use gluon_storage::memtable::InternalKey;

/// The largest key: 1 KiB, engine-wide (decision Q1, API-12; slice 033).
/// Written out rather than taken from `key::MAX_KEY_LEN` so that the
/// maximum-size scenarios pin the limit.
const MAX_KEY_LEN: usize = 1024;

/// The oracle: unsigned lexicographic bytes (a proper prefix sorts first),
/// then the larger seq first. Written out byte by byte so that it shares no
/// code with the comparator under test.
fn naive(a: &[u8], aseq: Seq, b: &[u8], bseq: Seq) -> Ordering {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i < n {
        if a[i] != b[i] {
            return if a[i] < b[i] {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        i += 1;
    }
    if a.len() != b.len() {
        return if a.len() < b.len() {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    if aseq > bseq {
        Ordering::Less
    } else if aseq < bseq {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{:02x?}..({} bytes)", &k[..12], k.len())
    } else {
        format!("{k:02x?}")
    }
}

/// Checks `Ord`, `PartialOrd`, `Eq` and `PartialEq` of the pair, both ways,
/// against the oracle.
fn check(a: &[u8], aseq: Seq, b: &[u8], bseq: Seq, ctx: &str) {
    let x = InternalKey::new(a, aseq);
    let y = InternalKey::new(b, bseq);
    assert_eq!(x.user_key(), a, "{ctx}: user_key round trip");
    assert_eq!(x.seq(), aseq, "{ctx}: seq round trip");
    let want = naive(a, aseq, b, bseq);
    let got = x.cmp(&y);
    assert_eq!(
        got,
        want,
        "{ctx}: cmp(({}, {aseq}), ({}, {bseq}))",
        show(a),
        show(b)
    );
    assert_eq!(
        y.cmp(&x),
        want.reverse(),
        "{ctx}: reversed cmp(({}, {bseq}), ({}, {aseq}))",
        show(b),
        show(a)
    );
    assert_eq!(x.partial_cmp(&y), Some(want), "{ctx}: partial_cmp");
    assert_eq!(x == y, want == Ordering::Equal, "{ctx}: eq");
    assert_eq!(x.cmp(&x), Ordering::Equal, "{ctx}: cmp with itself");
}

/// Byte pairs to put at the first difference: neighbours across the sign
/// boundary and both ends.
const DIFF_PAIRS: &[(u8, u8)] = &[
    (0x00, 0x01),
    (0x01, 0x00),
    (0x7F, 0x80),
    (0x80, 0x7F),
    (0xFE, 0xFF),
    (0xFF, 0xFE),
    (0x00, 0xFF),
    (0xFF, 0x00),
    (b'a', b'b'),
];

/// Seq pairs for the tie-break: both orders, equal, and the extremes.
const SEQ_PAIRS: &[(Seq, Seq)] = &[
    (1, 2),
    (2, 1),
    (7, 7),
    (0, MAX_SEQ),
    (MAX_SEQ, 0),
    (MAX_SEQ, MAX_SEQ),
    (MAX_SEQ - 1, MAX_SEQ),
];

/// For every shared-prefix length 0..=1024 and three fillers: keys that
/// differ right after the prefix (with tails of different lengths, so a
/// length-first compare is caught), keys where one is the prefix of the
/// other, and equal keys that only the seq orders.
#[test]
fn ord_matches_naive_order_at_every_shared_prefix_length() {
    let mut rng = SimRng::new(0xC0FF_EE00);
    for p in 0..=1024usize {
        for filler in 0..3 {
            let prefix: Vec<u8> = match filler {
                0 => vec![0x00; p],
                1 => vec![0xFF; p],
                _ => (0..p).map(|_| rng.next_u64() as u8).collect(),
            };
            let ctx = format!("prefix {p}, filler {filler}");

            for &(x, y) in DIFF_PAIRS {
                let mut a = prefix.clone();
                a.push(x);
                let mut b = prefix.clone();
                b.push(y);
                // The shorter tail on the larger byte: byte order must win
                // over length.
                b.extend(std::iter::repeat_n(0xFF, 1 + p % 37));
                check(&a, 5, &b, 5, &ctx);
                check(&a, 1, &b, MAX_SEQ, &ctx);
                check(&b, MAX_SEQ, &a, 1, &ctx);
            }

            // One key is a proper prefix of the other.
            for z in [0x00, 0x80, 0xFF] {
                let mut longer = prefix.clone();
                longer.push(z);
                check(&prefix, 3, &longer, 3, &ctx);
                check(&prefix, 1, &longer, MAX_SEQ, &ctx);
                check(&longer, 1, &prefix, MAX_SEQ, &ctx);
            }

            // Equal user keys: the seq decides.
            for &(s, t) in SEQ_PAIRS {
                check(&prefix, s, &prefix, t, &ctx);
            }
        }
    }
}

/// Keys of `MAX_KEY_LEN` bytes differing at the first byte, the last byte,
/// in length only, or not at all.
#[test]
fn ord_on_maximum_size_keys() {
    let base = vec![0xFF; MAX_KEY_LEN];
    let mut last = base.clone();
    last[MAX_KEY_LEN - 1] = 0xFE;
    let mut first = base.clone();
    first[0] = 0x00;
    let mut mid = base.clone();
    mid[MAX_KEY_LEN / 2 + 3] = 0x80;
    let short = base[..MAX_KEY_LEN - 1].to_vec();
    let keys = [&base, &last, &first, &mid, &short];
    for (i, a) in keys.iter().enumerate() {
        for (j, b) in keys.iter().enumerate() {
            for &(s, t) in SEQ_PAIRS {
                check(a, s, b, t, &format!("max-size keys {i} and {j}"));
            }
        }
    }
}

/// The empty key sorts before every other key, and among its versions by
/// seq descending.
#[test]
fn ord_with_the_empty_key() {
    for other in [&[0x00][..], &[0xFF], &[0xFF; 1024]] {
        check(b"", 1, other, 1, "empty vs non-empty");
        check(b"", MAX_SEQ, other, 0, "empty vs non-empty");
        check(other, 0, b"", MAX_SEQ, "non-empty vs empty");
    }
    for &(s, t) in SEQ_PAIRS {
        check(b"", s, b"", t, "empty vs empty");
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

/// A random key sharing a random prefix of 0..=1024 bytes with `base`, then
/// diverging (or stopping) there.
fn near(rng: &mut SimRng, base: &[u8]) -> Vec<u8> {
    let p = rng.below(base.len() as u64 + 1) as usize;
    let mut k = base[..p].to_vec();
    match rng.below(4) {
        0 => {}
        1 => k.push(base.get(p).map_or(0x00, |b| b.wrapping_add(1))),
        2 => k.push(base.get(p).map_or(0xFF, |b| b.wrapping_sub(1))),
        _ => {
            let n = rng.below(40) as usize;
            k.extend((0..n).map(|_| rng.next_u64() as u8));
        }
    }
    k
}

/// Seeded random pairs with shared prefixes of 0 to 1,024 bytes, then a
/// sort of random internal keys compared with the naive sort (which also
/// exercises transitivity).
#[test]
fn ord_differential_on_random_keys() {
    for seed in seeds(32) {
        let ctx = format!("seed {seed} (replay with GLUON_MEMTABLE_SEED={seed})");
        let mut rng = SimRng::new(seed ^ 0x5EED_C0DE);
        let base_len = rng.below(1025) as usize;
        let fill = [0x00, 0xFF, 0x80, 0x7F][rng.below(4) as usize];
        let base: Vec<u8> = (0..base_len)
            .map(|_| {
                if rng.chance(3, 4) {
                    fill
                } else {
                    rng.next_u64() as u8
                }
            })
            .collect();
        let rand_seq = |rng: &mut SimRng| match rng.below(4) {
            0 => MAX_SEQ,
            1 => rng.below(4),
            _ => rng.below(MAX_SEQ + 1),
        };

        let mut keys: Vec<(Vec<u8>, Seq)> = Vec::new();
        for _ in 0..400 {
            let a = near(&mut rng, &base);
            let b = if rng.chance(1, 8) {
                a.clone()
            } else {
                near(&mut rng, &base)
            };
            let (s, t) = (rand_seq(&mut rng), rand_seq(&mut rng));
            check(&a, s, &b, t, &ctx);
            keys.push((a, s));
        }

        let mut got: Vec<InternalKey> = keys.iter().map(|(k, s)| InternalKey::new(k, *s)).collect();
        got.sort();
        let mut want = keys;
        want.sort_by(|x, y| naive(&x.0, x.1, &y.0, y.1));
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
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
