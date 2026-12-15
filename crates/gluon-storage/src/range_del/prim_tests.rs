//! Implementer's tests for §5 bench round 2 rulings (C1 to C4): the
//! loop-free key primitives and the two-half rank of 17 to 32 heads.
//!
//! - `head_of_matches_a_byte_loop`, `compares_match_slice_order`: every
//!   key of 0 to 20 bytes over an alphabet with the edge bytes, against
//!   the obvious byte loop and `<[u8]>::cmp`.
//! - `rdel_diff_rank_heads_halves`: `rank_heads` at 17 to 32 heads (two
//!   independent nodes) at every SIMD level against a brute-force count.
//! - `builder_blocks_are_exact`: the three blocks of a built list, over
//!   and under reserved builders included.
//! - `end_heads_against_brute_force`: step 3 through the end heads (above
//!   32 fragments), head ties included.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --lib range_del::`.

use gluon_simd::SimdLevel;

use super::*;
use crate::fs::SimRng;

fn levels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).expect("available level has a table"))
        .collect()
}

/// The head as the round-2 byte loop computed it.
fn head_loop(k: &[u8]) -> u64 {
    let mut v = 0u64;
    for (i, &b) in k.iter().take(8).enumerate() {
        v |= u64::from(b) << (56 - 8 * i);
    }
    v
}

/// Keys of 0 to `max` bytes over the edge bytes, random beyond 3 bytes.
fn keys(rng: &mut SimRng, max: usize) -> Vec<Vec<u8>> {
    const ALPHA: [u8; 5] = [0x00, 0x01, 0x7F, 0x80, 0xFF];
    let mut v: Vec<Vec<u8>> = vec![Vec::new()];
    for len in 1..=3 {
        let mut cur: Vec<Vec<u8>> = vec![Vec::new()];
        for _ in 0..len {
            cur = cur
                .iter()
                .flat_map(|p| {
                    ALPHA.iter().map(move |&b| {
                        let mut q = p.clone();
                        q.push(b);
                        q
                    })
                })
                .collect();
        }
        v.extend(cur);
    }
    for _ in 0..400 {
        let len = 4 + rng.below((max - 3) as u64) as usize;
        v.push((0..len).map(|_| ALPHA[rng.below(5) as usize]).collect());
    }
    v
}

#[test]
fn head_of_matches_a_byte_loop() {
    let mut rng = SimRng::new(0xC4_01);
    for k in keys(&mut rng, 20) {
        assert_eq!(head_of(&k), head_loop(&k), "{k:x?}");
    }
}

#[test]
fn compares_match_slice_order() {
    let mut rng = SimRng::new(0xC4_02);
    let ks = keys(&mut rng, 40);
    let kern = levels();
    for (ai, a) in ks.iter().enumerate() {
        // Every key against a sample, plus its own prefixes and extensions.
        let mut others: Vec<Vec<u8>> = (0..24)
            .map(|_| ks[rng.below(ks.len() as u64) as usize].clone())
            .collect();
        others.push(a.clone());
        for cut in 0..a.len() {
            others.push(a[..cut].to_vec());
        }
        let mut ext = a.clone();
        ext.push(0);
        others.push(ext);
        for b in &others {
            let want = a.as_slice().cmp(b.as_slice());
            for &k in &kern {
                let ctx = format!("{ai}: {a:x?} vs {b:x?} at {}", k.level());
                assert_eq!(cmp_keys(k, a, b), want, "{ctx}: cmp_keys");
                assert_eq!(cmp_headed(k, a, head_of(a), b), want, "{ctx}: cmp_headed");
            }
            if a.len() == b.len() && a.len() <= 32 {
                assert_eq!(cmp_same_len(a, b), want, "{a:x?} vs {b:x?}: cmp_same_len");
            }
        }
    }
}

#[test]
fn rdel_diff_rank_heads_halves() {
    let mut rng = SimRng::new(0xC4_03);
    for n in 17..=32usize {
        for round in 0..20 {
            let mut level0: Vec<u64> = (0..n)
                .map(|_| match rng.below(3) {
                    0 => rng.below(8),
                    1 => (1 << 63) + rng.below(8),
                    _ => u64::MAX - rng.below(8),
                })
                .collect();
            level0.sort_unstable();
            let mut t = level0.clone();
            build_levels(&mut t, n);
            let mut needles = vec![0, u64::MAX, 1 << 63, (1 << 63) - 1];
            for &h in &level0 {
                needles.extend([h, h.wrapping_sub(1), h.wrapping_add(1)]);
            }
            for &h in &needles {
                let lt = level0.iter().filter(|&&x| x < h).count();
                let le = level0.iter().filter(|&&x| x <= h).count();
                for k in levels() {
                    let got = rank_heads(k, &t, n, h);
                    assert_eq!(
                        got,
                        Some((lt, le, false)),
                        "n {n} round {round} needle {h:#x} level {}",
                        k.level()
                    );
                }
            }
        }
    }
}

/// A fragment: start, end, list.
type Frag = (Vec<u8>, Option<Vec<u8>>, Vec<Seq>);

/// The blocks hold exactly what the accessors say, whatever the builder
/// reserved.
#[test]
fn builder_blocks_are_exact() {
    for n in [0usize, 1, 2, 16, 17, 33, 300] {
        let frags: Vec<Frag> = (0..n)
            .map(|i| {
                let s = format!("p{:05}", 3 * i).into_bytes();
                let e = (i + 1 < n).then(|| format!("p{:05}", 3 * i + 1).into_bytes());
                let q: Vec<Seq> = (0..1 + i % 3)
                    .rev()
                    .map(|t| (t * n + i + 1) as Seq)
                    .collect();
                (s, e, q)
            })
            .collect();
        let seqs: usize = frags.iter().map(|f| f.2.len()).sum();
        let kb: usize = frags
            .iter()
            .map(|f| f.0.len() + f.1.as_ref().map_or(0, Vec::len))
            .sum();
        for (cf, cs, ck) in [
            (n, seqs, kb),
            (0, 0, 0),
            (n + 5, seqs + 9, kb + 3),
            (n / 2, 1, 0),
        ] {
            let mut b = FragListBuilder::with_capacity(cf, cs, ck);
            for (s, e, q) in &frags {
                b.push(s, e.as_deref(), q).expect("push");
            }
            let l = b.finish();
            let ctx = format!("{n} fragments, reserved ({cf}, {cs}, {ck})");
            assert_eq!(l.len(), n, "{ctx}");
            assert_eq!(l.seq_count(), seqs as u64, "{ctx}");
            assert_eq!(l.key_bytes(), kb as u64, "{ctx}");
            for (i, (s, e, q)) in frags.iter().enumerate() {
                assert_eq!(l.start(i), s.as_slice(), "{ctx}: start {i}");
                assert_eq!(l.end(i), e.as_deref(), "{ctx}: end {i}");
                assert_eq!(l.seqs(i), q.as_slice(), "{ctx}: seqs {i}");
                assert_eq!(l.test_newest()[i], q[0], "{ctx}: newest {i}");
                assert_eq!(l.test_heads()[i], head_of(&s[l.cp..]), "{ctx}: head {i}");
                let mut probe = s.clone();
                probe.push(0);
                assert_eq!(l.cover(&probe, MAX_SEQ), q[0], "{ctx}: cover {i}");
            }
            if cf == n && cs == seqs && ck == kb {
                assert_eq!(
                    l.memory_bytes(),
                    FragList::column_bytes(n as u64, seqs as u64, kb as u64)
                        + l.test_fence().map_or(0, |f| f.memory_bytes() as u64),
                    "{ctx}: exact"
                );
            }
        }
    }
}

/// Above 32 fragments `cover`'s step 3 reads the end heads: ends whose
/// first 8 bytes past `cp` tie the key's (so the bytes past them decide),
/// ends of 1 to 12 bytes past `cp`, and keys at, below and above every
/// end, against brute force at every level.
#[test]
fn end_heads_against_brute_force() {
    for (n, tail) in [(33usize, 0usize), (40, 1), (100, 9), (300, 4)] {
        let mut b = FragListBuilder::with_capacity(n, n, 0);
        let mut frags: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for i in 0..n {
            // Start `pp ‖ i(2) ‖ 00 × tail`, end the same with `0x80` or
            // `T ‖ 0x01` past it, so start and end tie on 8 bytes when
            // `tail >= 6`.
            let mut s = b"pp".to_vec();
            s.extend((i as u16).to_be_bytes());
            s.extend(std::iter::repeat_n(0u8, tail));
            let mut e = s.clone();
            if i % 2 == 0 {
                e.push(0x80);
            } else {
                e.extend([0x00, 0x01]);
            }
            b.push(&s, Some(&e), &[i as Seq + 1]).expect("push");
            frags.push((s, e));
        }
        let l = b.finish();
        assert_eq!(l.end_heads().len(), n, "{n}: end heads");
        let mut probes: Vec<Vec<u8>> = vec![Vec::new(), b"pp".to_vec(), vec![0xFF; 20]];
        for (s, e) in &frags {
            for x in [s, e] {
                probes.push(x.clone());
                let mut a = x.clone();
                a.push(0);
                probes.push(a);
                probes.push(x[..x.len() - 1].to_vec());
                let mut c = x.clone();
                if let Some(last) = c.last_mut() {
                    *last = last.wrapping_add(1);
                }
                probes.push(c);
            }
        }
        for k in levels() {
            for p in &probes {
                let want = frags
                    .iter()
                    .position(|(s, e)| s.as_slice() <= p.as_slice() && p.as_slice() < e.as_slice())
                    .map_or(0, |i| i as Seq + 1);
                assert_eq!(
                    l.cover_with(k, p, MAX_SEQ),
                    want,
                    "{n} tail {tail} level {}: cover({p:x?})",
                    k.level()
                );
            }
        }
    }
}
