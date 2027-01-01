//! `Db::scan` and `Db::scan_at` against a naive `BTreeMap` model, over stores with
//! memtables, L0 tables and levels, flushes, compactions and snapshots. It runs at the
//! process's SIMD level (set `GLUON_SIMD` to force one).
//!
//! Keys mix edge keys (the empty key, `\0` runs, keys tying on their 8-byte prefix with
//! and without zero padding, `FF` runs, long keys sharing a prefix) with random keys
//! over a small alphabet, so prefix ties are common. The merge itself, at every SIMD
//! level and against its own oracle, is tested in `src/iter.rs`; damaged tables under a
//! scan in `frame_damage.rs`.
//!
//! Seeds: `GLUON_SCAN_SEEDS=n` sets every seeded test's count;
//! `GLUON_SCAN_SEED=n` replays one seed. A failure names its seed.

use std::collections::BTreeMap;
use std::env;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::{Kind, Seq};
use gluon_storage::{Db, Options, Snapshot};

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

// ---------------------------------------------------------------------------
// Seeds and failure reporting
// ---------------------------------------------------------------------------

fn seeds(default: u64) -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_SCAN_SEED") {
        return vec![s.trim().parse().expect("GLUON_SCAN_SEED must be a u64")];
    }
    let n: u64 = env::var("GLUON_SCAN_SEEDS")
        .map(|s| s.trim().parse().expect("GLUON_SCAN_SEEDS must be a u64"))
        .unwrap_or(default);
    (0..n).collect()
}

fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    e.downcast_ref::<String>()
        .cloned()
        .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "non-string panic".to_string())
}

/// Runs `f` for each seed; a panic is re-raised naming the seed.
fn for_each_seed(test: &str, default: u64, f: impl Fn(u64)) {
    for seed in seeds(default) {
        if let Err(e) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            panic!(
                "{test}: seed {seed} failed (replay with GLUON_SCAN_SEED={seed}): {}",
                panic_text(&*e)
            );
        }
    }
}

fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{:02x?}..({} bytes)", &k[..16], k.len())
    } else {
        format!("{k:02x?}")
    }
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

/// One version as the test wrote it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct E {
    key: Vec<u8>,
    seq: Seq,
    kind: Kind,
    value: Vec<u8>,
}

/// The naive model: per user key, the newest version at or below
/// `snapshot`, dropped if a tombstone; then the range and the limit.
fn model_scan(all: &[E], snapshot: Seq, start: &[u8], end: Option<&[u8]>, limit: usize) -> Pairs {
    let mut newest: BTreeMap<&[u8], &E> = BTreeMap::new();
    for e in all.iter().filter(|e| e.seq <= snapshot) {
        let slot = newest.entry(e.key.as_slice()).or_insert(e);
        if e.seq > slot.seq {
            *slot = e;
        }
    }
    newest
        .into_iter()
        .filter(|(k, _)| *k >= start && end.is_none_or(|end| *k < end))
        .filter(|(_, e)| e.kind == Kind::Value)
        .take(limit)
        .map(|(k, e)| (k.to_vec(), e.value.clone()))
        .collect()
}

// ---------------------------------------------------------------------------
// Random stores
// ---------------------------------------------------------------------------

/// Keys that stress the prefix compare: the empty key, zero runs, keys
/// tying on the 8-byte prefix with and without zero padding, `FF` runs
/// across the prefix boundary, and long keys sharing a prefix.
fn edge_keys() -> Vec<Vec<u8>> {
    let mut k: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"\0".to_vec(),
        b"\0\0".to_vec(),
        vec![0; 7],
        vec![0; 8],
        vec![0; 9],
        vec![0; 16],
        b"ab".to_vec(),
        b"ab\0".to_vec(),
        b"ab\0\0".to_vec(),
        b"ab\0\0\0\0\0\0".to_vec(),
        b"ab\0\0\0\0\0\0\0".to_vec(),
        b"ab\x01".to_vec(),
        b"abcdefg".to_vec(),
        b"abcdefg\0".to_vec(),
        b"abcdefg\0\0".to_vec(),
        b"abcdefgh".to_vec(),
        b"abcdefgh\0".to_vec(),
        b"abcdefgh\0\0".to_vec(),
        b"abcdefgh\x01".to_vec(),
        b"abcdefgh\xff".to_vec(),
        b"abcdefghi".to_vec(),
        b"abcdefghij".to_vec(),
        b"abcdefgi".to_vec(),
        b"abcdefg\xff".to_vec(),
        b"abcdefg\xff\xff".to_vec(),
    ];
    for n in [1usize, 2, 7, 8, 9, 15, 16, 17, 33] {
        k.push(vec![0xFF; n]);
    }
    let mut ff0 = vec![0xFF; 8];
    ff0.push(0);
    k.push(ff0);
    let mut ff7 = vec![0xFF; 7];
    ff7.push(0xFE);
    k.push(ff7);
    let mut long = b"commonpr".to_vec();
    long.extend(std::iter::repeat_n(b'x', 300));
    k.push(long.clone());
    long.push(0);
    k.push(long.clone());
    *long.last_mut().unwrap() = 1;
    k.push(long);
    let mut ffl = vec![0xFF; 8];
    ffl.extend(std::iter::repeat_n(0xFF, 120));
    k.push(ffl);
    k
}

/// A key pool: some edge keys and random keys built from a few 8-byte
/// stems plus short tails over a small alphabet, so that many keys tie on
/// their prefix.
fn key_pool(rng: &mut SimRng) -> Vec<Vec<u8>> {
    const ALPHA: [u8; 8] = [0x00, 0x01, b'a', b'b', 0x7F, 0x80, 0xFE, 0xFF];
    let edge = edge_keys();
    let mut pool: Vec<Vec<u8>> = edge.into_iter().filter(|_| rng.chance(1, 2)).collect();
    let stems: Vec<Vec<u8>> = (0..3)
        .map(|_| {
            (0..8)
                .map(|_| ALPHA[rng.below(ALPHA.len() as u64) as usize])
                .collect()
        })
        .collect();
    let n = 8 + rng.below(40);
    for _ in 0..n {
        let mut k = if rng.chance(3, 4) {
            let s = &stems[rng.below(stems.len() as u64) as usize];
            s[..rng.below(9) as usize].to_vec()
        } else {
            Vec::new()
        };
        for _ in 0..rng.below(13) {
            k.push(ALPHA[rng.below(ALPHA.len() as u64) as usize]);
        }
        pool.push(k);
    }
    pool.sort();
    pool.dedup();
    pool
}

/// Bounds to scan with: stored keys, keys just below and above them, and
/// some random ones.
fn bound_keys(all: &[E]) -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = vec![Vec::new(), vec![0xFF; 40]];
    for e in all {
        v.push(e.key.clone());
        let mut above = e.key.clone();
        above.push(0);
        v.push(above);
        if let Some(&last) = e.key.last() {
            let mut below = e.key.clone();
            below.pop();
            if last > 0 {
                below.push(last - 1);
                below.push(0xFF);
            }
            v.push(below);
        }
    }
    v.sort();
    v.dedup();
    v
}

fn random_limit(rng: &mut SimRng) -> usize {
    match rng.below(7) {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => rng.below(40) as usize,
        _ => usize::MAX,
    }
}

// ---------------------------------------------------------------------------
// Db: the engine's own sources against the model
// ---------------------------------------------------------------------------

fn db_opts(rng: &mut SimRng) -> Options {
    {
        let mut o = Options::plain();
        o.memtable_bytes = 1024 + rng.below(4096) as usize;
        o.wal_segment_bytes = 4096;
        let _ = [0usize, 64, 256, 4096][rng.below(4) as usize]; // keeps the draws after it
        o.table_bytes = 1024 + rng.below(4096);
        o.l0_compaction_trigger = 2 + rng.below(4) as usize;
        o.level_base_bytes = 4096 + rng.below(8192);
        o.level_multiplier = 2 + rng.below(3);
        o.sync_writes = false;
        o.block_cache_bytes = [0u64, 4096, 1 << 20][rng.below(3) as usize];
        o
    }
}

/// `Db::scan` and `Db::scan_at` against the model, over a store built by
/// random puts, deletes, flushes and compactions (so memtables, L0 tables
/// and levels all hold versions), with snapshots held throughout.
#[test]
fn db_scan_matches_the_model() {
    for_each_seed("db_scan_matches_the_model", 12, |seed| {
        let mut rng = SimRng::new(seed ^ 0xDB19);
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        let db = Db::open(fs, Path::new("/db"), db_opts(&mut rng)).unwrap();
        let pool = key_pool(&mut rng);
        let mut all: Vec<E> = Vec::new();
        let mut last: Seq = 0;
        let mut snaps: Vec<(Snapshot, Seq)> = Vec::new();
        let ops = 200 + rng.below(600);
        for op in 0..ops {
            let key = pool[rng.below(pool.len() as u64) as usize].clone();
            match rng.below(100) {
                0..=59 => {
                    let mut v = format!("v{op}-").into_bytes();
                    v.extend(std::iter::repeat_n(b'.', rng.below(60) as usize));
                    last = db.put(&key, &v).unwrap();
                    all.push(E {
                        key,
                        seq: last,
                        kind: Kind::Value,
                        value: v,
                    });
                }
                60..=84 => {
                    last = db.delete(&key).unwrap();
                    all.push(E {
                        key,
                        seq: last,
                        kind: Kind::Tombstone,
                        value: Vec::new(),
                    });
                }
                85..=89 => db.flush().unwrap(),
                90..=92 => db.compact().unwrap(),
                93..=96 => snaps.push((db.snapshot(), last)),
                _ => {
                    if !snaps.is_empty() {
                        let i = rng.below(snaps.len() as u64) as usize;
                        snaps.swap_remove(i);
                    }
                }
            }
            if op % 25 == 0 || op + 1 == ops {
                let bounds = bound_keys(&all);
                let start = bounds[rng.below(bounds.len() as u64) as usize].clone();
                let end = if rng.chance(1, 2) {
                    None
                } else {
                    Some(bounds[rng.below(bounds.len() as u64) as usize].clone())
                };
                let limit = random_limit(&mut rng);
                let got = db.scan(&start, end.as_deref(), limit).unwrap();
                let want = model_scan(&all, last, &start, end.as_deref(), limit);
                assert_eq!(got, want, "Db::scan at op {op}, start {}", show(&start));
                let full = db.scan(b"", None, usize::MAX).unwrap();
                assert_eq!(
                    full,
                    model_scan(&all, last, b"", None, usize::MAX),
                    "full scan at op {op}"
                );
                for (s, seq) in &snaps {
                    let got = db.scan_at(s, &start, end.as_deref(), limit).unwrap();
                    let want = model_scan(&all, *seq, &start, end.as_deref(), limit);
                    assert_eq!(
                        got,
                        want,
                        "Db::scan_at({seq}) at op {op}, start {}",
                        show(&start)
                    );
                }
            }
        }
    });
}
