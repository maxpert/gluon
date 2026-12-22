//! The seeded op generator of the range-delete tests: puts, point deletes
//! and range deletes — bounded and unbounded, nested inside an earlier
//! range, touching an earlier range's end, single-key (`[k, k ‖ 00)`),
//! with an empty start — over a key universe with the empty key, short
//! keys over a small alphabet with `00` and `FF`, keys that tie on their
//! first 8 bytes, `FF` runs and 1,024-byte keys.

use gluon_storage::fs::SimRng;

use super::model::{Model, Op};

fn bytes(rng: &mut SimRng, n: usize, alphabet: &[u8]) -> Vec<u8> {
    (0..n)
        .map(|_| alphabet[rng.below(alphabet.len() as u64) as usize])
        .collect()
}

/// The keys a seed draws from (sorted, distinct).
pub fn universe(rng: &mut SimRng) -> Vec<Vec<u8>> {
    const ALPHA: &[u8] = &[0x00, 0x01, b'a', b'b', b'm', 0xFE, 0xFF];
    let mut u = vec![
        Vec::new(),
        vec![0x00],
        vec![0xFF],
        vec![0xFF; 8],
        vec![0xFF; 24],
    ];
    for _ in 0..80 {
        let n = 1 + rng.below(12) as usize;
        u.push(bytes(rng, n, ALPHA));
    }
    let head = bytes(rng, 8, ALPHA);
    for _ in 0..12 {
        let mut k = head.clone();
        let n = rng.below(6) as usize;
        k.extend(bytes(rng, n, ALPHA));
        u.push(k);
    }
    for last in [0x00u8, 0xFF] {
        let mut k = vec![0xFF; 1024];
        k[1023] = last;
        u.push(k);
        let mut k = vec![b'L'; 1024];
        k[1023] = last;
        u.push(k);
    }
    u.sort();
    u.dedup();
    u
}

pub fn pick(rng: &mut SimRng, u: &[Vec<u8>]) -> Vec<u8> {
    u[rng.below(u.len() as u64) as usize].clone()
}

/// A value of 0 to 600 bytes (some above the 512-byte inline cutoff).
pub fn value(rng: &mut SimRng, tag: u64) -> Vec<u8> {
    let n = match rng.below(30) {
        0 => 0,
        1..=2 => 513 + rng.below(80) as usize,
        _ => 1 + rng.below(40) as usize,
    };
    let b = (tag as u8).wrapping_mul(31);
    let mut v: Vec<u8> = tag.to_le_bytes().to_vec();
    v.extend((0..n).map(|i| b.wrapping_add(i as u8)));
    v
}

/// `k ‖ 00`: the successor of `k` in byte order, so `[k, succ(k))` holds
/// `k` alone. A 1,024-byte key has no successor of at most 1,024 bytes:
/// then the smallest key above every key starting with `k`'s prefix up to
/// its last byte below `FF` (incremented), or `None` (all `FF`), which a
/// range op takes as no upper bound.
pub fn succ(k: &[u8]) -> Option<Vec<u8>> {
    if k.len() < 1024 {
        let mut s = k.to_vec();
        s.push(0x00);
        return Some(s);
    }
    let i = k.iter().rposition(|&b| b != 0xFF)?;
    let mut s = k[..=i].to_vec();
    s[i] += 1;
    Some(s)
}

/// A random range op over `u`, shaped by `m`'s earlier ranges.
pub fn range(rng: &mut SimRng, u: &[Vec<u8>], m: &Model) -> Op {
    let prior = m.ranges();
    let pair = |rng: &mut SimRng| {
        let a = pick(rng, u);
        let b = pick(rng, u);
        if a < b { (a, Some(b)) } else { (b, succ(&a)) }
    };
    match rng.below(10) {
        // Unbounded, sometimes from the empty start.
        0 => {
            let s = if rng.chance(1, 4) {
                Vec::new()
            } else {
                pick(rng, u)
            };
            Op::Range(s, None)
        }
        // Single key.
        1 => {
            let k = pick(rng, u);
            Op::Range(k.clone(), succ(&k))
        }
        // Nested inside an earlier bounded range.
        2 | 3 if !prior.is_empty() => {
            let r = &prior[rng.below(prior.len() as u64) as usize];
            let inside: Vec<&Vec<u8>> = u
                .iter()
                .filter(|k| super::model::holds(&r.start, r.end.as_deref(), k))
                .collect();
            if inside.len() >= 2 {
                let a = inside[rng.below(inside.len() as u64) as usize].clone();
                let b = inside[rng.below(inside.len() as u64) as usize].clone();
                let (a, b) = if a < b { (a, Some(b)) } else { (b, succ(&a)) };
                Op::Range(a, b)
            } else {
                Op::Range(r.start.clone(), r.end.clone())
            }
        }
        // Touching an earlier range's end.
        4 if prior.iter().any(|r| r.end.is_some()) => {
            let ends: Vec<&Vec<u8>> = prior.iter().filter_map(|r| r.end.as_ref()).collect();
            let s = ends[rng.below(ends.len() as u64) as usize].clone();
            let e = pick(rng, u);
            if s < e {
                Op::Range(s, Some(e))
            } else {
                Op::Range(s.clone(), succ(&s))
            }
        }
        // Empty start, bounded.
        5 => {
            let e = pick(rng, u);
            if e.is_empty() {
                Op::Range(Vec::new(), Some(vec![0x00]))
            } else {
                Op::Range(Vec::new(), Some(e))
            }
        }
        _ => {
            let (a, b) = pair(rng);
            Op::Range(a, b)
        }
    }
}

/// A random point op or range op; `range_pct` of them range deletes.
pub fn op(rng: &mut SimRng, u: &[Vec<u8>], m: &Model, range_pct: u64, tag: u64) -> Op {
    let r = rng.below(100);
    if r < range_pct {
        range(rng, u, m)
    } else if r < range_pct + (100 - range_pct) / 5 {
        Op::Del(pick(rng, u))
    } else {
        Op::Put(pick(rng, u), value(rng, tag))
    }
}

/// A batch of 1 to `max` ops.
pub fn batch(
    rng: &mut SimRng,
    u: &[Vec<u8>],
    m: &Model,
    range_pct: u64,
    max: u64,
    tag: u64,
) -> Vec<Op> {
    let n = 1 + rng.below(max);
    (0..n)
        .map(|i| op(rng, u, m, range_pct, tag * 64 + i))
        .collect()
}
