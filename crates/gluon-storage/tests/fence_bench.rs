//! ns/op of a cached `Db::get`, at 1M keys. Reports only; asserts no time.
//!
//! ```sh
//! cargo test -p gluon-storage --release --test fence_bench -- --ignored --nocapture
//! GLUON_SIMD=scalar cargo test -p gluon-storage --release --test fence_bench -- --ignored --nocapture
//! ```
//!
//! `Db` on `SimFs` with 1M keys and 100-byte values, compacted, a 1 GiB block cache
//! warmed with every key; then 1M hit gets in random order. The keys have three
//! shapes: 16 random bytes; big-endian `2i` then 8 zero bytes; and
//! `tenantTTT:entityEEEEE:IIIIIIII` with even ids. It uses the process-wide kernels
//! and only the `Db` API.
//!
//! Every figure is the median of 5 timed passes.

use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

const KEYS: u64 = 1_000_000;
const PASSES: usize = 5;

fn shape2(i: u64) -> Vec<u8> {
    let mut k = (2 * i).to_be_bytes().to_vec();
    k.extend_from_slice(&[0; 8]);
    k
}

fn shape3(t: u64, e: u64, id: u64) -> Vec<u8> {
    format!("tenant{t:03}:entity{e:05}:{id:08}").into_bytes()
}

/// 1M sorted keys of `shape`.
fn keys(shape: u32) -> Vec<Vec<u8>> {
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
            v
        }
        2 => (0..KEYS).map(shape2).collect(),
        _ => {
            let mut v = Vec::new();
            for t in 0..100 {
                for e in 0..625 {
                    v.extend((0..16).map(|id| shape3(t, e, 2 * id)));
                }
            }
            v
        }
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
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
        let keys = keys(shape);
        let sim = SimFs::new();
        let opts = {
            let mut o = Options::plain();
            o.block_cache_bytes = 1 << 30;
            // These shares exceed the 256 MiB default budget.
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
