//! Slice 017, acceptance 3: index search ns/op before (`partition_point`,
//! as `Table` searched before the slice) and after (the fence index), at
//! 1M keys, and a cached `Db::get`. Reports only; not a gate.
//!
//! ```sh
//! scripts/heavy cargo test -p gluon-storage --release --test fence_bench -- --ignored --nocapture
//! GLUON_SIMD=scalar scripts/heavy cargo test -p gluon-storage --release --test fence_bench -- --ignored --nocapture db_get
//! ```
//!
//! - **Index search** (`index_search_ns_per_op`): 1M keys of shapes 1-3
//!   (as P1: 16 random bytes; big-endian `2i` then 8 zero bytes;
//!   `tenantTTT:entityEEEEE:IIIIIIII` with even ids), one index entry per
//!   32 keys (a 4 KiB block of about 100-byte values), so 31,250 entries.
//!   1M probes in a seeded random order, half stored keys and half misses
//!   (the next key: odd `i`, odd id, or the key plus one), at `MAX_SEQ`.
//!   `before` is the old `resolve_get` over the same handle layout
//!   (`partition_point` with `cmp_internal`); `after` is
//!   `FenceIndex::search_get` at `scalar` and at every other level this
//!   CPU has. Also reports key reads per search (each full-key compare and
//!   prefix read is one `FenceKeys::key` call).
//! - **Cached get** (`db_get_cached_ns_per_op`): `Db` on `SimFs` with 1M
//!   keys and 100-byte values, 4 KiB blocks, compacted, a 1 GiB block cache
//!   warmed with every key; then 1M hit gets in random order. Uses the
//!   process-wide kernels, so run it once more with `GLUON_SIMD=scalar`.
//!   It uses only the `Db` API, so the same function runs on `main` for the
//!   "before" number.
//!
//! Every figure is the median of 5 timed passes; the passes of the methods
//! are interleaved.

use std::cell::Cell;
use std::cmp::Ordering;
use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::fence::{FenceIndex, FenceKeys};
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::{MAX_SEQ, Seq, cmp_internal};
use gluon_storage::{Db, Options, WriteBatch};

const KEYS: u64 = 1_000_000;
const PER_BLOCK: usize = 32;
const PASSES: usize = 5;

fn shape2(i: u64) -> Vec<u8> {
    let mut k = (2 * i).to_be_bytes().to_vec();
    k.extend_from_slice(&[0; 8]);
    k
}

fn shape3(t: u64, e: u64, id: u64) -> Vec<u8> {
    format!("tenant{t:03}:entity{e:05}:{id:08}").into_bytes()
}

/// 1M sorted keys of `shape` and, per key, a miss next to it.
fn keys_and_misses(shape: u32) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    match shape {
        1 => {
            let mut rng = SimRng::new(1);
            let mut v: Vec<Vec<u8>> = (0..KEYS)
                .map(|_| {
                    let a = rng.next_u64().to_be_bytes();
                    let b = rng.next_u64().to_be_bytes();
                    [a, b].concat()
                })
                .collect();
            v.sort();
            v.dedup();
            let misses = v
                .iter()
                .map(|k| {
                    let x = u128::from_be_bytes(k.as_slice().try_into().unwrap());
                    x.wrapping_add(1).to_be_bytes().to_vec()
                })
                .collect();
            (v, misses)
        }
        2 => (
            (0..KEYS).map(shape2).collect(),
            (0..KEYS)
                .map(|i| {
                    let mut k = (2 * i + 1).to_be_bytes().to_vec();
                    k.extend_from_slice(&[0; 8]);
                    k
                })
                .collect(),
        ),
        _ => {
            let mut v = Vec::new();
            let mut m = Vec::new();
            for t in 0..100 {
                for e in 0..625 {
                    for id in 0..16 {
                        v.push(shape3(t, e, 2 * id));
                        m.push(shape3(t, e, 2 * id + 1));
                    }
                }
            }
            (v, m)
        }
    }
}

/// The table's index layout before slice 017: a handle per block with a
/// range into one key buffer.
#[allow(dead_code)]
struct Handle {
    key_start: usize,
    key_end: usize,
    seq: Seq,
    offset: u64,
    len: u32,
}

struct Index {
    handles: Vec<Handle>,
    keys: Vec<u8>,
    /// `FenceKeys::key` calls, for the key-reads-per-search figure.
    reads: Cell<u64>,
}

impl Index {
    fn hk(&self, h: &Handle) -> &[u8] {
        &self.keys[h.key_start..h.key_end]
    }

    /// `Table::resolve_get` before slice 017.
    fn before(&self, key: &[u8], snapshot: Seq) -> usize {
        self.handles
            .partition_point(|h| cmp_internal(self.hk(h), h.seq, key, snapshot) == Ordering::Less)
    }
}

impl FenceKeys for Index {
    fn count(&self) -> usize {
        self.handles.len()
    }
    fn key(&self, i: usize) -> &[u8] {
        self.reads.set(self.reads.get() + 1);
        self.hk(&self.handles[i])
    }
    fn seq(&self, i: usize) -> Seq {
        self.handles[i].seq
    }
}

fn index_of(keys: &[Vec<u8>]) -> Index {
    let mut ix = Index {
        handles: Vec::new(),
        keys: Vec::new(),
        reads: Cell::new(0),
    };
    let mut ends: Vec<usize> = (PER_BLOCK - 1..keys.len()).step_by(PER_BLOCK).collect();
    if ends.last() != Some(&(keys.len() - 1)) {
        ends.push(keys.len() - 1);
    }
    for (b, &i) in ends.iter().enumerate() {
        let start = ix.keys.len();
        ix.keys.extend_from_slice(&keys[i]);
        ix.handles.push(Handle {
            key_start: start,
            key_end: ix.keys.len(),
            seq: i as Seq + 1,
            offset: b as u64 * 4096,
            len: 4096,
        });
    }
    ix
}

/// Half hits, half misses, in a seeded random order.
fn probes(keys: &[Vec<u8>], misses: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut rng = SimRng::new(17);
    (0..keys.len())
        .map(|_| {
            let i = rng.below(keys.len() as u64) as usize;
            if rng.chance(1, 2) {
                keys[i].clone()
            } else {
                misses[i].clone()
            }
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// ns/op of `f` over `probes`, one pass.
fn time_pass(probes: &[Vec<u8>], mut f: impl FnMut(&[u8]) -> usize) -> f64 {
    let t = Instant::now();
    let mut sum = 0usize;
    for p in probes {
        sum = sum.wrapping_add(f(black_box(p)));
    }
    black_box(sum);
    t.elapsed().as_nanos() as f64 / probes.len() as f64
}

fn levels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).unwrap())
        .collect()
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn index_search_ns_per_op() {
    let kernels = levels();
    println!(
        "| shape | entries | before (partition_point) | {} | key reads/search | fence B/entry | index B/entry (handles + keys) | fence B/key | index B/key |",
        kernels
            .iter()
            .map(|k| format!("after {}", k.level()))
            .collect::<Vec<_>>()
            .join(" | ")
    );
    println!(
        "|---|---|---|{}---|---|---|---|---|",
        "---|".repeat(kernels.len())
    );
    for shape in 1..=3 {
        let (keys, misses) = keys_and_misses(shape);
        let ix = index_of(&keys);
        let fence = FenceIndex::build(&ix);
        let probes = probes(&keys, &misses);

        // Same answers everywhere, and the key reads per search.
        ix.reads.set(0);
        for p in &probes {
            let want = ix.before(p, MAX_SEQ);
            for k in &kernels {
                assert_eq!(fence.search_get(&ix, p, MAX_SEQ, k), want);
            }
        }
        let reads = ix.reads.get() as f64 / (probes.len() * kernels.len()) as f64;

        let mut before = Vec::new();
        let mut after: Vec<Vec<f64>> = vec![Vec::new(); kernels.len()];
        for _ in 0..PASSES {
            before.push(time_pass(&probes, |p| ix.before(p, MAX_SEQ)));
            for (j, k) in kernels.iter().enumerate() {
                after[j].push(time_pass(&probes, |p| fence.search_get(&ix, p, MAX_SEQ, k)));
            }
        }
        let entries = ix.handles.len();
        let fence_bytes = fence.memory_bytes() as f64;
        let index_bytes = (std::mem::size_of::<Handle>() * ix.handles.len() + ix.keys.len()) as f64;
        println!(
            "| {shape} | {entries} | {:.1} | {} | {reads:.2} | {:.2} | {:.1} | {:.3} | {:.3} |",
            median(before),
            after
                .into_iter()
                .map(|v| format!("{:.1}", median(v)))
                .collect::<Vec<_>>()
                .join(" | "),
            fence_bytes / entries as f64,
            index_bytes / entries as f64,
            fence_bytes / keys.len() as f64,
            index_bytes / keys.len() as f64,
        );
    }
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn db_get_cached_ns_per_op() {
    println!(
        "level {}: cached Db::get, 1M hits",
        gluon_simd::kernels().level()
    );
    println!("| shape | ns/op (median of {PASSES}) |");
    println!("|---|---|");
    for shape in 1..=3 {
        let (keys, _) = keys_and_misses(shape);
        let sim = SimFs::new();
        let opts = {
            let mut o = Options::legacy_runs();
            o.block_bytes = 4096;
            o.block_cache_bytes = 1 << 30;
            // Slice 028: these shares exceed the 256 MiB default budget.
            o.memory_budget = 1 << 40;
            o
        };
        let db = Db::open(Arc::new(sim), Path::new("/db"), opts).unwrap();
        let value = [7u8; 100];
        for chunk in keys.chunks(1000) {
            let mut b = WriteBatch::new();
            for k in chunk {
                b.put(k, &value);
            }
            db.write(&b, false).unwrap();
        }
        db.flush().unwrap();
        db.compact().unwrap();
        for k in &keys {
            assert!(db.get(k).unwrap().is_some());
        }
        let mut rng = SimRng::new(23);
        let order: Vec<&[u8]> = (0..keys.len())
            .map(|_| keys[rng.below(keys.len() as u64) as usize].as_slice())
            .collect();
        let mut passes = Vec::new();
        for _ in 0..PASSES {
            let t = Instant::now();
            let mut n = 0usize;
            for k in &order {
                n += db.get(black_box(k)).unwrap().map_or(0, |v| v.len());
            }
            black_box(n);
            passes.push(t.elapsed().as_nanos() as f64 / order.len() as f64);
        }
        println!("| {shape} | {:.1} |", median(passes));
    }
}
