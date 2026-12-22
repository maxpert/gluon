//! Generators, seeded by `SimRng`.
//!
//! - **Keys** ([`pool`]): a dense alphabet for nesting and touching (every
//!   key of length 0 to 3 over `{0x00, 0x61, 0x62, 0xFF}`, the empty key
//!   included); 16-byte keys that tie on their first 8 bytes (three
//!   prefixes, one with the top bit of the head set, one all `0xFF`); keys
//!   over `0xFF` runs; 1,024-byte keys.
//! - **Tombstones** ([`tombstones`]): 1 to 200 per seed, in sequence order
//!   (each sequence above the previous, gaps of 1 to 3; some seeds end at
//!   `MAX_SEQ`). A mix of nested, touching, unbounded, empty-start,
//!   single-key (`k`, `k ‖ 0x00`), spanning-everything and random ranges.
//! - **Probes** ([`probes`]): every boundary `b`, `b ‖ 0x00`, the pool key
//!   just below `b`, `""`, `0xFF × 1,024`, and 64 random keys.
//! - **Snapshots** ([`snapshots`]): 0, 1, each tombstone's `seq − 1`,
//!   `seq` and `seq + 1`, and `MAX_SEQ`.

use gluon_storage::fs::SimRng;
use gluon_storage::key::MAX_SEQ;
use gluon_storage::range_del::Seq;

use super::oracle::Tomb;

/// Longest key or bound (`MAX_KEY_LEN`).
pub const MAX_KEY: usize = 1024;

const ALPHA: [u8; 4] = [0x00, 0x61, 0x62, 0xFF];

/// Every key of length 0 to 3 over [`ALPHA`]: 85 keys.
pub fn dense() -> Vec<Vec<u8>> {
    let mut out = vec![Vec::new()];
    let mut layer = vec![Vec::new()];
    for _ in 0..3 {
        let mut next = Vec::new();
        for k in &layer {
            for &c in &ALPHA {
                let mut x: Vec<u8> = k.clone();
                x.push(c);
                next.push(x);
            }
        }
        out.extend(next.iter().cloned());
        layer = next;
    }
    out.sort();
    out
}

/// 16-byte keys sharing their first 8 bytes with `prefix`.
pub fn tie_keys(rng: &mut SimRng, prefix: [u8; 8], n: usize) -> Vec<Vec<u8>> {
    (0..n)
        .map(|_| {
            let mut k = prefix.to_vec();
            for _ in 0..8 {
                // A small alphabet, so the tie keys also share longer
                // prefixes among themselves.
                k.push([0x00, 0x41, 0x80, 0xFF][rng.below(4) as usize]);
            }
            k
        })
        .collect()
}

/// The three tie prefixes: ASCII, the head's top bit set, all `0xFF`.
pub const TIE_PREFIXES: [[u8; 8]; 3] = [*b"tie_tie_", [0x80, 0, 0, 0, 0, 0, 0, 1], [0xFF; 8]];

/// Keys over `0xFF` runs and 1,024-byte keys.
pub fn edge_keys() -> Vec<Vec<u8>> {
    let mut v = Vec::new();
    for n in [4usize, 7, 8, 9, 16, 17, 1023, MAX_KEY] {
        v.push(vec![0xFF; n]);
    }
    for n in [4usize, 8, 9, 1023] {
        let mut k = vec![0xFF; n];
        k.push(0x00);
        v.push(k);
    }
    v.push(vec![0x61; MAX_KEY]);
    let mut k = vec![0x61; MAX_KEY - 1];
    k.push(0x62);
    v.push(k);
    v.push(vec![0x00; MAX_KEY]);
    v
}

/// The key pool of one seed, sorted and deduplicated. The mode is drawn
/// from the seed: dense only, everything, or tie-heavy.
pub fn pool(rng: &mut SimRng) -> Vec<Vec<u8>> {
    let mut v = Vec::new();
    match rng.below(3) {
        0 => v.extend(dense()),
        1 => {
            v.extend(dense());
            for p in TIE_PREFIXES {
                v.extend(tie_keys(rng, p, 8));
            }
            v.extend(edge_keys());
        }
        _ => {
            v.extend(dense().into_iter().filter(|k| k.len() <= 1));
            for p in TIE_PREFIXES {
                v.extend(tie_keys(rng, p, 24));
            }
            v.extend(edge_keys());
        }
    }
    v.sort();
    v.dedup();
    v
}

fn pick<'a>(rng: &mut SimRng, pool: &'a [Vec<u8>]) -> &'a [u8] {
    &pool[rng.below(pool.len() as u64) as usize]
}

/// Two distinct pool keys, ordered; `None` when the pool has one key.
fn pair(rng: &mut SimRng, pool: &[Vec<u8>]) -> Option<(Vec<u8>, Vec<u8>)> {
    if pool.len() < 2 {
        return None;
    }
    let a = rng.below(pool.len() as u64) as usize;
    let mut b = rng.below(pool.len() as u64 - 1) as usize;
    if b >= a {
        b += 1;
    }
    let (a, b) = (a.min(b), a.max(b));
    Some((pool[a].clone(), pool[b].clone()))
}

/// A random range of one of the shapes above, given the tombstones so far.
pub fn range(rng: &mut SimRng, pool: &[Vec<u8>], prior: &[Tomb]) -> (Vec<u8>, Option<Vec<u8>>) {
    loop {
        let shape = rng.below(100);
        let r = match shape {
            // Random.
            0..=29 => pair(rng, pool).map(|(s, e)| (s, Some(e))),
            // Nested inside an earlier tombstone.
            30..=49 if !prior.is_empty() => {
                let t = &prior[rng.below(prior.len() as u64) as usize];
                let inside: Vec<Vec<u8>> = pool
                    .iter()
                    .filter(|k| super::oracle::contains(&t.start, t.end.as_deref(), k))
                    .cloned()
                    .collect();
                let mut keys = inside;
                if let Some(e) = &t.end {
                    keys.push(e.clone());
                }
                keys.sort();
                keys.dedup();
                pair(rng, &keys).map(|(s, e)| (s, Some(e)))
            }
            // Touching an earlier tombstone, after its end or before its start.
            50..=64 if !prior.is_empty() => {
                let t = &prior[rng.below(prior.len() as u64) as usize];
                if rng.chance(1, 2) {
                    t.end.as_ref().map(|e| {
                        let above: Vec<&Vec<u8>> = pool.iter().filter(|k| *k > e).collect();
                        if above.is_empty() || rng.chance(1, 5) {
                            (e.clone(), None)
                        } else {
                            let x = above[rng.below(above.len() as u64) as usize];
                            (e.clone(), Some(x.clone()))
                        }
                    })
                } else {
                    let below: Vec<&Vec<u8>> = pool.iter().filter(|k| **k < t.start).collect();
                    (!below.is_empty()).then(|| {
                        let x = below[rng.below(below.len() as u64) as usize];
                        (x.clone(), Some(t.start.clone()))
                    })
                }
            }
            // Unbounded.
            65..=72 => Some((pick(rng, pool).to_vec(), None)),
            // Empty start.
            73..=80 => {
                if rng.chance(1, 8) {
                    Some((Vec::new(), None))
                } else {
                    let k = pick(rng, pool);
                    (!k.is_empty()).then(|| (Vec::new(), Some(k.to_vec())))
                }
            }
            // A single key: `[k, k ‖ 0x00)`.
            81..=95 => {
                let k = pick(rng, pool);
                (k.len() < MAX_KEY).then(|| {
                    let mut e = k.to_vec();
                    e.push(0);
                    (k.to_vec(), Some(e))
                })
            }
            // Everything.
            96..=99 => Some((Vec::new(), None)),
            _ => None,
        };
        if let Some(r) = r {
            return r;
        }
    }
}

/// `n` tombstones in sequence order: each sequence above the last, with
/// gaps of 1 to 3; one seed in four ends near `MAX_SEQ`.
pub fn tombstones(rng: &mut SimRng, pool: &[Vec<u8>], n: usize) -> Vec<Tomb> {
    let high = rng.chance(1, 4);
    let mut seq: Seq = if high { MAX_SEQ - 3 * n as Seq } else { 0 };
    let mut out: Vec<Tomb> = Vec::with_capacity(n);
    for i in 0..n {
        seq += if high && i + 1 == n {
            MAX_SEQ - seq
        } else {
            1 + rng.below(3)
        };
        let (start, end) = range(rng, pool, &out);
        out.push(Tomb { start, end, seq });
    }
    out
}

/// The probes for these tombstones (see the module docs).
pub fn probes(rng: &mut SimRng, pool: &[Vec<u8>], tombs: &[Tomb]) -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = Vec::new();
    let mut bounds: Vec<Vec<u8>> = Vec::new();
    for t in tombs {
        bounds.push(t.start.clone());
        if let Some(e) = &t.end {
            bounds.push(e.clone());
        }
    }
    bounds.sort();
    bounds.dedup();
    for b in &bounds {
        v.extend(near(pool, b));
    }
    v.push(Vec::new());
    v.push(vec![0xFF; MAX_KEY]);
    for _ in 0..64 {
        if rng.chance(3, 4) {
            v.push(pick(rng, pool).to_vec());
        } else {
            let len = rng.below(20) as usize;
            v.push(
                (0..len)
                    .map(|_| {
                        [0x00, 0x60, 0x61, 0x62, 0x7F, 0x80, 0xFE, 0xFF][rng.below(8) as usize]
                    })
                    .collect(),
            );
        }
    }
    v.sort();
    v.dedup();
    v
}

/// `b`, `b ‖ 0x00` (when within `MAX_KEY`) and the pool key just below `b`.
pub fn near(pool: &[Vec<u8>], b: &[u8]) -> Vec<Vec<u8>> {
    let mut v = vec![b.to_vec()];
    if b.len() < MAX_KEY {
        let mut x = b.to_vec();
        x.push(0);
        v.push(x);
    }
    let i = pool.partition_point(|k| k.as_slice() < b);
    if i > 0 {
        v.push(pool[i - 1].clone());
    }
    v
}

/// The snapshots to read at: 0, 1, each `seq − 1`, `seq`, `seq + 1`,
/// `MAX_SEQ`.
pub fn snapshots(tombs: &[Tomb]) -> Vec<Seq> {
    let mut v = vec![0, 1, MAX_SEQ];
    for t in tombs {
        v.push(t.seq - 1);
        v.push(t.seq);
        if t.seq < MAX_SEQ {
            v.push(t.seq + 1);
        }
    }
    v.sort_unstable();
    v.dedup();
    v
}

/// The full input of one seed.
#[derive(Debug, Clone)]
pub struct Case {
    pub seed: u64,
    pub pool: Vec<Vec<u8>>,
    pub tombs: Vec<Tomb>,
    pub probes: Vec<Vec<u8>>,
    pub snaps: Vec<Seq>,
}

/// The case of `seed`: its pool, 1 to 200 tombstones, its probes and
/// snapshots.
pub fn case(seed: u64) -> Case {
    let mut rng = SimRng::new(seed ^ 0x049B_0000_0000);
    let pool = pool(&mut rng);
    let n = 1 + rng.below(200) as usize;
    let tombs = tombstones(&mut rng, &pool, n);
    let probes = probes(&mut rng, &pool, &tombs);
    let snaps = snapshots(&tombs);
    Case {
        seed,
        pool,
        tombs,
        probes,
        snaps,
    }
}
