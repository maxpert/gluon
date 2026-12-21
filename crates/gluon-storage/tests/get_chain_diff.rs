//! Slice 024, acceptance 1: `get`, `get_at`, `multi_get`, `scan` and
//! `scan_at` checked against a `BTreeMap` model across flushes,
//! compactions and block-cache eviction churn, with `GLUON_PREFETCH` on and
//! off and at every SIMD level this CPU has (`scalar` and `neon` on the dev
//! Mac).
//!
//! - [`diff_in_this_process`] runs the model check under the process's own
//!   environment, so the gate's `GLUON_SIMD=scalar` run covers it too.
//! - [`diff_across_prefetch_and_simd`] re-runs it in a child process for
//!   each pair (`GLUON_PREFETCH` unset, `1` or `0`) × (`GLUON_SIMD` level):
//!   both variables are read once per process.
//!
//! The store runs `Background::Inline`, so every flush and compaction
//! happens at a known point and a seed replays exactly. Keys cover the
//! empty key, `FF` runs, keys sharing a 64-byte prefix, and short random
//! keys; values run from empty to larger than a block. The cache is small
//! enough (16 KiB to 1 MiB, one to two shards) that blocks are evicted and
//! re-read throughout.
//!
//! Seeds: `GLUON_GET_CHAIN_SEEDS` (default 3), `GLUON_GET_CHAIN_SEED`
//! replays one; `GLUON_GET_CHAIN_OPS` sets the operations per seed
//! (default 3,000). Every failure names the seed, the operation and the
//! mode.

mod get_chain_util;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use get_chain_util::{run_child, seeds};
use gluon_simd::SimdLevel;
use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Options, Snapshot, WriteBatch};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

const DIR: &str = "/db";

fn ops_per_seed() -> usize {
    std::env::var("GLUON_GET_CHAIN_OPS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(3000)
}

/// The mode this process runs in, for messages.
fn mode() -> String {
    format!(
        "GLUON_PREFETCH={:?}, SIMD level {}",
        std::env::var("GLUON_PREFETCH").ok(),
        gluon_simd::kernels().level()
    )
}

/// The key space of one seed: about 400 keys of mixed shapes.
fn key_space(rng: &mut SimRng) -> Vec<Vec<u8>> {
    let mut ks: Vec<Vec<u8>> = vec![Vec::new()];
    for n in 1..=20 {
        ks.push(vec![0xFF; n]);
    }
    for n in 1..=8 {
        let mut k = vec![0xFF; n];
        k.push(0x00);
        ks.push(k);
        ks.push(vec![0x00; n]);
    }
    let long = vec![b'p'; 64];
    for i in 0..60u32 {
        let mut k = long.clone();
        k.extend_from_slice(format!("{i:04}").as_bytes());
        ks.push(k);
    }
    for i in 0..200u32 {
        ks.push(format!("user{:06}", i * 7).into_bytes());
    }
    for _ in 0..100 {
        let len = 1 + rng.below(24) as usize;
        let k: Vec<u8> = (0..len)
            .map(|_| match rng.below(4) {
                0 => 0xFF,
                1 => 0x00,
                _ => rng.next_u64() as u8,
            })
            .collect();
        ks.push(k);
    }
    ks.sort();
    ks.dedup();
    ks
}

/// A key not (usually) in the key space: a key-space key with a byte
/// appended or changed, or random bytes.
fn probe_key(rng: &mut SimRng, ks: &[Vec<u8>]) -> Vec<u8> {
    let mut k = ks[rng.below(ks.len() as u64) as usize].clone();
    match rng.below(4) {
        0 => k.push(rng.next_u64() as u8),
        1 if !k.is_empty() => {
            let i = rng.below(k.len() as u64) as usize;
            k[i] = k[i].wrapping_add(1);
        }
        2 => k = (0..rng.below(6)).map(|_| rng.next_u64() as u8).collect(),
        _ => {}
    }
    k
}

fn value(rng: &mut SimRng) -> Vec<u8> {
    let len = if rng.chance(1, 30) {
        1500 + rng.below(4000)
    } else if rng.chance(1, 10) {
        0
    } else {
        1 + rng.below(200)
    };
    (0..len).map(|_| rng.next_u64() as u8).collect()
}

fn options(rng: &mut SimRng) -> Options {
    let block_bytes = [256usize, 1024, 4096][rng.below(3) as usize];
    let cache = [16u64 << 10, 64 << 10, 1 << 20][rng.below(3) as usize];
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 4096 + rng.below(12_288) as usize;
        o.wal_segment_bytes = 64 << 10;
        o.block_bytes = block_bytes;
        o.table_bytes = 16 << 10;
        o.l0_compaction_trigger = 3 + rng.below(3) as usize;
        o.level_base_bytes = 48 << 10;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o.block_cache_bytes = cache;
        o.background = Background::Inline;
        o
    }
}

/// The model's live pairs in `[start, end)`, at most `limit`.
fn model_scan(
    m: &Model,
    start: &[u8],
    end: Option<&[u8]>,
    limit: usize,
) -> Vec<(Vec<u8>, Vec<u8>)> {
    if end.is_some_and(|e| start >= e) {
        return Vec::new();
    }
    m.range(start.to_vec()..)
        .take_while(|(k, _)| end.is_none_or(|e| k.as_slice() < e))
        .take(limit)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// Every key-space key, by `get` and in `multi_get` chunks, and one full
/// scan, against `m`.
fn check_all(db: &Db, m: &Model, ks: &[Vec<u8>], ctx: &str) {
    for k in ks {
        assert_eq!(
            db.get(k).unwrap().as_ref(),
            m.get(k),
            "{ctx}: full check, get {k:02x?}"
        );
    }
    for chunk in ks.chunks(37) {
        let refs: Vec<&[u8]> = chunk.iter().map(Vec::as_slice).collect();
        let got = db.multi_get(&refs).unwrap();
        for (k, g) in chunk.iter().zip(&got) {
            assert_eq!(
                g.as_ref(),
                m.get(k),
                "{ctx}: full check, multi_get {k:02x?}"
            );
        }
    }
    let got = db.scan(b"", None, usize::MAX).unwrap();
    let want = model_scan(m, b"", None, usize::MAX);
    assert!(
        got == want,
        "{ctx}: full scan: {} pairs, model {}; first difference at {:?}",
        got.len(),
        want.len(),
        got.iter().zip(&want).position(|(a, b)| a != b)
    );
}

/// One seed of the model check.
fn run_seed(seed: u64, ops: usize) {
    let mut rng = SimRng::new(seed ^ 0x0024_D1FF);
    let ks = key_space(&mut rng);
    let opts = options(&mut rng);
    let ctx0 = format!(
        "seed {seed} ({}; block {} B, cache {} B)",
        mode(),
        opts.block_bytes,
        opts.block_cache_bytes
    );
    let db = Db::open(Arc::new(SimFs::new()), Path::new(DIR), opts).unwrap();
    let mut m = Model::new();
    let mut snaps: Vec<(Snapshot, Model)> = Vec::new();
    let (mut flushes, mut compactions) = (0u32, 0u32);

    for op in 0..ops {
        let ctx = format!("{ctx0}, op {op}");
        let r = rng.below(1000);
        if r < 420 {
            let k = ks[rng.below(ks.len() as u64) as usize].clone();
            let v = value(&mut rng);
            db.put(&k, &v).unwrap();
            m.insert(k, v);
        } else if r < 520 {
            let k = ks[rng.below(ks.len() as u64) as usize].clone();
            db.delete(&k).unwrap();
            m.remove(&k);
        } else if r < 560 {
            // A batch of puts and deletes.
            let mut b = WriteBatch::new();
            for _ in 0..1 + rng.below(30) {
                let k = ks[rng.below(ks.len() as u64) as usize].clone();
                if rng.chance(1, 4) {
                    b.delete(&k);
                    m.remove(&k);
                } else {
                    let v = value(&mut rng);
                    b.put(&k, &v);
                    m.insert(k, v);
                }
            }
            db.write(&b, false).unwrap();
        } else if r < 720 {
            let k = if rng.chance(1, 3) {
                probe_key(&mut rng, &ks)
            } else {
                ks[rng.below(ks.len() as u64) as usize].clone()
            };
            assert_eq!(
                db.get(&k).unwrap().as_ref(),
                m.get(&k),
                "{ctx}: get {k:02x?}"
            );
        } else if r < 790 {
            let n = 1 + rng.below(40) as usize;
            let keys: Vec<Vec<u8>> = (0..n)
                .map(|_| {
                    if rng.chance(1, 4) {
                        probe_key(&mut rng, &ks)
                    } else {
                        ks[rng.below(ks.len() as u64) as usize].clone()
                    }
                })
                .collect();
            let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
            let got = db.multi_get(&refs).unwrap();
            assert_eq!(got.len(), n, "{ctx}: multi_get length");
            for (k, g) in keys.iter().zip(&got) {
                assert_eq!(g.as_ref(), m.get(k), "{ctx}: multi_get {k:02x?}");
            }
        } else if r < 850 {
            let start = probe_key(&mut rng, &ks);
            let end = rng.chance(1, 2).then(|| probe_key(&mut rng, &ks));
            let limit = [1usize, 2, 7, 50, usize::MAX][rng.below(5) as usize];
            let got = db.scan(&start, end.as_deref(), limit).unwrap();
            let want = model_scan(&m, &start, end.as_deref(), limit);
            assert!(
                got == want,
                "{ctx}: scan from {start:02x?} to {end:02x?} limit {limit}: {} pairs, model {}",
                got.len(),
                want.len()
            );
        } else if r < 900 {
            // Snapshots: take, read at, release.
            if snaps.len() < 3 && rng.chance(1, 2) {
                snaps.push((db.snapshot(), m.clone()));
            } else if !snaps.is_empty() {
                let i = rng.below(snaps.len() as u64) as usize;
                let (s, sm) = &snaps[i];
                for _ in 0..8 {
                    let k = if rng.chance(1, 4) {
                        probe_key(&mut rng, &ks)
                    } else {
                        ks[rng.below(ks.len() as u64) as usize].clone()
                    };
                    assert_eq!(
                        db.get_at(s, &k).unwrap().as_ref(),
                        sm.get(&k),
                        "{ctx}: get_at snapshot {i} (seq {}), key {k:02x?}",
                        s.seq()
                    );
                }
                let start = probe_key(&mut rng, &ks);
                let got = db.scan_at(s, &start, None, 40).unwrap();
                assert!(
                    got == model_scan(sm, &start, None, 40),
                    "{ctx}: scan_at snapshot {i} from {start:02x?}"
                );
                if rng.chance(1, 3) {
                    snaps.swap_remove(i);
                }
            }
        } else if r < 960 {
            db.flush().unwrap();
            flushes += 1;
        } else if r < 990 {
            db.compact().unwrap();
            compactions += 1;
        } else {
            db.compact_all().unwrap();
            compactions += 1;
        }
        if op % 500 == 499 {
            check_all(&db, &m, &ks, &format!("{ctx}, periodic"));
            for (i, (s, sm)) in snaps.iter().enumerate() {
                for k in ks.iter().step_by(3) {
                    assert_eq!(
                        db.get_at(s, k).unwrap().as_ref(),
                        sm.get(k),
                        "{ctx}: periodic get_at snapshot {i}, key {k:02x?}"
                    );
                }
            }
        }
    }
    db.flush().unwrap();
    check_all(&db, &m, &ks, &format!("{ctx0}, after the last flush"));
    db.compact_all().unwrap();
    check_all(&db, &m, &ks, &format!("{ctx0}, after compact_all"));
    // A second pass over a warm cache: hits only where the cache holds the
    // blocks, misses elsewhere; results must not differ.
    check_all(&db, &m, &ks, &format!("{ctx0}, warm"));
    assert!(
        flushes > 0 && compactions > 0,
        "{ctx0}: premise: {flushes} flushes, {compactions} compactions"
    );
    let shape = db.shape();
    assert!(
        shape.tables.iter().sum::<usize>() > 0,
        "{ctx0}: premise: no table at the end"
    );
    eprintln!(
        "{ctx0}: {ops} ops, {} keys live, {flushes} flushes, {compactions} compactions, \
         tables per level {:?}, cache {} B in {} blocks",
        m.len(),
        shape.tables,
        db.cache_usage(),
        db.cache_entries()
    );
}

/// Acceptance 1 under this process's environment.
#[test]
fn diff_in_this_process() {
    let ops = ops_per_seed();
    for seed in seeds("GET_CHAIN", 3) {
        run_seed(seed, ops);
    }
}

/// Acceptance 1 with `GLUON_PREFETCH` unset, `1` and `0`, at every SIMD
/// level this CPU has, each in its own process.
#[test]
fn diff_across_prefetch_and_simd() {
    let levels = SimdLevel::available();
    assert!(levels.contains(&SimdLevel::Scalar));
    for prefetch in [None, Some("1"), Some("0")] {
        for level in &levels {
            run_child(
                "diff_in_this_process",
                &[
                    ("GLUON_PREFETCH", prefetch),
                    ("GLUON_SIMD", Some(level.name())),
                ],
            );
        }
    }
}
