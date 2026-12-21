//! Slice 021 (the block cache holds right-sized blocks), acceptance 5:
//! `get`, `multi_get` and scans against a `BTreeMap` model, on a store
//! whose `Fs` returns every block inside an oversized aligned buffer
//! (`SizedFs`, modes `Aligned` and `Wide`, see `cache_sized_util`) and
//! whose cache is small, so that eviction churns. Writes, deletes,
//! flushes, compactions and a reopen run between the reads. Every byte
//! outside a block's range in its buffer is junk, so a copy of the wrong
//! range shows as a wrong result.
//!
//! Also: the cache's charge stays within its capacity, and the same
//! workload under an exact-size `Fs` gives the same transcript.
//!
//! Slice 040 re-baseline: table v2 reads whole pages at page offsets, so
//! only `Wide` must oversize (the premise at the end of `run`).
//!
//! Seeds: `GLUON_CACHE_SIZED_DIFF_SEEDS` (default 6, every mode and size once);
//! `GLUON_CACHE_SIZED_DIFF_SEED` replays one. The seed picks the mode,
//! the block size and the cache size. Failure messages name the seed.

mod cache_sized_util;

use std::collections::BTreeMap;
use std::ops::Bound;
use std::path::Path;
use std::sync::Arc;

use cache_sized_util::{Mode, SizedFs, seeds};
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, Options};

const DIR: &str = "/db";
const KIB: u64 = 1 << 10;

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

/// The seed's configuration: `(mode, block_bytes, cache bytes)`.
fn config(seed: u64) -> (Mode, usize, u64) {
    let mode = if seed.is_multiple_of(2) {
        Mode::Aligned
    } else {
        Mode::Wide
    };
    let (block, cache) = match (seed / 2) % 3 {
        0 => (4096, 48 * KIB),
        1 => (1024, 24 * KIB),
        _ => (4096, 640 * KIB),
    };
    (mode, block, cache)
}

fn opts(block: usize, cache: u64) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 48 << 10;
        o.wal_segment_bytes = 64 << 10;
        o.block_bytes = block;
        o.table_bytes = 96 << 10;
        o.l0_compaction_trigger = 3;
        o.level_base_bytes = 256 << 10;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o.block_cache_bytes = cache;
        o
    }
}

fn key(rng: &mut SimRng) -> Vec<u8> {
    let i = rng.below(1500);
    if rng.chance(1, 50) {
        // Keys of 0xFF bytes sort last.
        let mut k = vec![0xFF; 1 + (i % 40) as usize];
        k.extend_from_slice(&i.to_le_bytes());
        k
    } else {
        format!("key{i:06}").into_bytes()
    }
}

fn value(rng: &mut SimRng) -> Vec<u8> {
    let len = if rng.chance(1, 30) {
        3000 + rng.below(6000)
    } else {
        rng.below(300)
    } as usize;
    (0..len).map(|_| rng.next_u64() as u8).collect()
}

/// The model's live pairs in `[start, end)`, at most `limit`.
fn model_scan(
    m: &Model,
    start: &[u8],
    end: Option<&[u8]>,
    limit: usize,
) -> Vec<(Vec<u8>, Vec<u8>)> {
    let hi = end.map_or(Bound::Unbounded, Bound::Excluded);
    if end.is_some_and(|e| e <= start) {
        return Vec::new();
    }
    m.range::<[u8], _>((Bound::Included(start), hi))
        .take(limit)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// Reads against the model; appends a digest of every result to `log`.
fn check(db: &Db, m: &Model, rng: &mut SimRng, cap: u64, ctx: &str, log: &mut Vec<u64>) {
    for _ in 0..24 {
        let k = key(rng);
        let got = db.get(&k).unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
        assert_eq!(
            got.as_ref(),
            m.get(&k),
            "{ctx}: get {}",
            String::from_utf8_lossy(&k)
        );
        log.push(got.map_or(u64::MAX, |v| v.len() as u64));
    }
    let n = 1 + rng.below(24) as usize;
    let keys: Vec<Vec<u8>> = (0..n)
        .map(|i| {
            if i > 0 && rng.chance(1, 5) {
                // A duplicate key.
                key(&mut SimRng::new(i as u64))
            } else {
                key(rng)
            }
        })
        .collect();
    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let got = db
        .multi_get(&refs)
        .unwrap_or_else(|e| panic!("{ctx}: multi_get: {e}"));
    assert_eq!(got.len(), n, "{ctx}: multi_get length");
    for (k, g) in keys.iter().zip(&got) {
        assert_eq!(
            g.as_ref(),
            m.get(k),
            "{ctx}: multi_get {}",
            String::from_utf8_lossy(k)
        );
    }
    for _ in 0..3 {
        let start = if rng.chance(1, 6) {
            Vec::new()
        } else {
            key(rng)
        };
        let end = if rng.chance(1, 3) {
            None
        } else {
            Some(key(rng))
        };
        let limit = if rng.chance(1, 4) {
            usize::MAX
        } else {
            rng.below(200) as usize
        };
        let got = db
            .scan(&start, end.as_deref(), limit)
            .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
        let want = model_scan(m, &start, end.as_deref(), limit);
        assert!(
            got == want,
            "{ctx}: scan from {} to {:?} limit {limit}: {} pairs, model {}",
            String::from_utf8_lossy(&start),
            end.as_deref().map(String::from_utf8_lossy),
            got.len(),
            want.len()
        );
        log.push(got.len() as u64);
    }
    let u = db.cache_usage();
    assert!(u <= cap, "{ctx}: usage {u} above capacity {cap}");
}

/// One seeded run; returns the transcript digest.
fn run(seed: u64, mode: Mode) -> Vec<u64> {
    let (_, block, cap) = config(seed);
    let ctx = |phase: &str| format!("seed {seed}, {mode:?}, block {block}, cache {cap}: {phase}");
    let fs = SizedFs::new(Arc::new(SimFs::new()), mode);
    let mut db = Db::open(fs.arc(), Path::new(DIR), opts(block, cap)).unwrap();
    let mut m = Model::new();
    let mut rng = SimRng::new(seed);
    let mut log = Vec::new();
    for step in 0..2500u32 {
        let k = key(&mut rng);
        if rng.chance(1, 6) {
            db.delete(&k).unwrap();
            m.remove(&k);
        } else {
            let v = value(&mut rng);
            db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        if rng.chance(1, 400) {
            db.flush().unwrap();
        }
        if rng.chance(1, 900) {
            db.compact().unwrap();
        }
        if step % 50 == 49 {
            let mut crng = SimRng::new(seed ^ u64::from(step));
            check(
                &db,
                &m,
                &mut crng,
                cap,
                &ctx(&format!("step {step}")),
                &mut log,
            );
        }
        if step == 1500 {
            db.sync_wal().unwrap();
            drop(db);
            db = Db::open(fs.arc(), Path::new(DIR), opts(block, cap)).unwrap();
            let mut crng = SimRng::new(seed ^ 0x5EED);
            check(&db, &m, &mut crng, cap, &ctx("after reopen"), &mut log);
        }
    }
    db.flush().unwrap();
    db.compact().unwrap();
    let all = db.scan(b"", None, usize::MAX).unwrap();
    let want = model_scan(&m, b"", None, usize::MAX);
    assert!(all == want, "{}", ctx("final scan"));
    let mut crng = SimRng::new(seed ^ 0xF1A1);
    check(&db, &m, &mut crng, cap, &ctx("final"), &mut log);
    // Slice 040 re-baseline: table v2 reads whole pages at page offsets,
    // so `Aligned` returns exact buffers and only `Wide` oversizes (v1's
    // unaligned blocks made both oversize).
    if mode == Mode::Wide {
        assert!(
            fs.ctl.oversized() > 0,
            "{}",
            ctx("premise: oversized reads")
        );
    }
    log
}

#[test]
fn oversized_reads_with_eviction_churn_match_the_model() {
    for seed in seeds("CACHE_SIZED_DIFF", 6) {
        let (mode, _, _) = config(seed);
        let over = run(seed, mode);
        let exact = run(seed, Mode::Forward);
        assert!(
            over == exact,
            "seed {seed}: the transcript under {mode:?} reads differs from exact reads"
        );
    }
}

/// Keys of `0xFF` bytes and an empty start key reach the last and first
/// blocks under oversized reads (boundary positions).
#[test]
fn boundary_keys_under_oversized_reads() {
    for mode in [Mode::Aligned, Mode::Wide] {
        let fs = SizedFs::new(Arc::new(SimFs::new()), mode);
        let fs_dyn: Arc<dyn Fs> = fs.arc();
        let db = Db::open(fs_dyn, Path::new(DIR), opts(4096, 32 * KIB)).unwrap();
        let mut m = Model::new();
        m.insert(Vec::new(), b"empty key".to_vec());
        for i in 0..400u32 {
            m.insert(format!("k{i:05}").into_bytes(), vec![i as u8; 90]);
        }
        for n in [1usize, 2, 255, 1024] {
            m.insert(vec![0xFF; n], vec![0xEE; n % 300]);
        }
        for (k, v) in &m {
            db.put(k, v).unwrap();
        }
        db.flush().unwrap();
        for _ in 0..2 {
            for (k, v) in &m {
                assert_eq!(db.get(k).unwrap().as_ref(), Some(v), "{mode:?}: get");
            }
            let all = db.scan(b"", None, usize::MAX).unwrap();
            assert!(
                all == model_scan(&m, b"", None, usize::MAX),
                "{mode:?}: scan"
            );
            let tail = db.scan(&[0xFF], None, usize::MAX).unwrap();
            assert_eq!(tail.len(), 4, "{mode:?}: the 0xFF keys");
            assert_eq!(
                db.get(&[0xFF; 3]).unwrap(),
                None,
                "{mode:?}: absent 0xFF key"
            );
        }
    }
}
