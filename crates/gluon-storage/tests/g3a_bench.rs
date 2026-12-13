//! Slice 038 (G3a), acceptance 8: the speed microbenchmarks, table v2
//! against v1 tables holding the same keys, interleaved A/B, at the scalar
//! level and at the best level this CPU has (NEON on the Mac). `#[ignore]`:
//! run with approval, release, on a RAM disk, nothing else heavy running,
//! and profile any cell slower than v1:
//!
//! ```sh
//! GLUON_RUN_APPROVAL=<token> GLUON_BENCH_DIR=$ram/bench scripts/heavy cargo test \
//!     -p gluon-storage --release --test g3a_bench -- --ignored --nocapture --test-threads 1
//! ```
//!
//! Cells (each reported per level as v1 ns, v2 ns and v2 / v1):
//!
//! - **cached get**: a point lookup of a present key in one table, every
//!   page already cached (v1: its block cache holds every data block; v2:
//!   a warm `PageCache`), the value copied out (v1's `get` returns a fresh
//!   `Vec`; v2's `get` + `read_value` fill a reused one);
//! - **iterate**: ns per entry over the whole table (v1: `TableIter::next`,
//!   which returns an owned entry; v2: the lending `Table2Iter::next`);
//! - **open**: ns per open (v1: footer, index and filter blocks; v2: two
//!   reads, the fence built from index level 0).
//!
//! Every timed round is printed (`round`: v1, v2, ratio) and each cell is
//! judged by the median of its per-round ratios. Rounds alternate which
//! table goes first. The first round is a warm-up and not counted.
//!
//! Env: `GLUON_G3A_BENCH_ENTRIES` (default 200,000), `GLUON_G3A_BENCH_VALUE`
//! (value bytes, default 100), `GLUON_G3A_BENCH_ROUNDS` (default 7, plus
//! the warm-up), `GLUON_G3A_BENCH_PROBES` (default 200,000),
//! `GLUON_G3A_BENCH_OPENS` (opens per round, default 50), `GLUON_BENCH_DIR`
//! (where the tables go; the system temp dir otherwise).

mod g1_util;
mod g2_util;
mod g3a_util;

use std::hash::{BuildHasher, RandomState};
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use g3a_util::*;
use gluon_storage::fs::StdFs;
use gluon_storage::testing::{Table, TableBuilder, TableOptions, open_with_cache_and_kernels};

/// A fresh scratch directory, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let root =
            std::env::var_os("GLUON_BENCH_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let r = RandomState::new().hash_one((std::process::id(), name));
        let p = root.join(format!("gluon-038-{name}-{r:016x}"));
        std::fs::create_dir_all(&p).unwrap();
        Scratch(p)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// The levels to measure: scalar and the best available.
fn bench_levels() -> Vec<&'static Kernels> {
    let all = levels();
    let mut out = vec![all[0]];
    if all.len() > 1 {
        out.push(all[all.len() - 1]);
    }
    out
}

/// One cell: `rounds` timed rounds (after a warm-up) of `a` (v1) and `b`
/// (v2), alternating which goes first; each returns ns per operation.
fn cell(
    name: &str,
    level: SimdLevel,
    rounds: usize,
    a: &mut dyn FnMut() -> f64,
    b: &mut dyn FnMut() -> f64,
) -> (f64, f64, f64) {
    let _ = (a(), b());
    let (mut va, mut vb, mut vr) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..rounds {
        let (x, y) = if r % 2 == 0 {
            let x = a();
            (x, b())
        } else {
            let y = b();
            (a(), y)
        };
        println!(
            "round {r} {name} level {level}: v1 {x:.1} ns, v2 {y:.1} ns, v2/v1 {:.3}",
            y / x
        );
        va.push(x);
        vb.push(y);
        vr.push(y / x);
    }
    let m = (median(&mut va), median(&mut vb), median(&mut vr));
    println!(
        "cell {name} level {level}: median v1 {:.1} ns, v2 {:.1} ns, median of ratios v2/v1 {:.3}",
        m.0, m.1, m.2
    );
    m
}

#[test]
#[ignore = "benchmark: run with approval (the guidelines Checkpoint)"]
fn v2_against_v1_cached_get_iterate_open() {
    let n = env_count("GLUON_G3A_BENCH_ENTRIES", 200_000);
    let vlen = env_count("GLUON_G3A_BENCH_VALUE", 100) as usize;
    let rounds = env_count("GLUON_G3A_BENCH_ROUNDS", 7) as usize;
    let probes_n = env_count("GLUON_G3A_BENCH_PROBES", 200_000) as usize;
    let opens = env_count("GLUON_G3A_BENCH_OPENS", 50) as usize;

    // The same keys and values in both tables: random 16-byte keys.
    let mut rng = SimRng::new(0x0038_BE4C);
    let mut keys: Vec<Vec<u8>> = (0..n).map(|_| random_bytes(&mut rng, 16)).collect();
    keys.sort();
    keys.dedup();
    let value = |i: usize| -> Vec<u8> { (0..vlen).map(|j| (i * 31 + j) as u8).collect() };

    let dir = Scratch::new("g3a-bench");
    let fs: Arc<dyn Fs> = StdFs::uncached();
    let p1 = dir.0.join("0000000000000001.gtb");
    let p2 = dir.0.join("0000000000000002.gtb");
    let id2 = ObjectIdentity { object_id: 2, ..ID };
    {
        let mut b1 = TableBuilder::new(&fs, &p1, 1, TableOptions::default()).unwrap();
        for (i, k) in keys.iter().enumerate() {
            b1.add(k, 1 + i as u64, Kind::Value, &value(i)).unwrap();
        }
        b1.finish().unwrap();
    }
    let pages2 = {
        let sink = FileSink::create(&fs, &p2).unwrap();
        let mut b2 = Table2Builder::new(sink, Table2Options::default(), id2).unwrap();
        for (i, k) in keys.iter().enumerate() {
            b2.add(k, 1 + i as u64, Kind::Value, &value(i)).unwrap();
        }
        b2.finish().unwrap().1.pages
    };
    fs.sync_dir(&dir.0).unwrap();
    let s1 = std::fs::metadata(&p1).unwrap().len();
    let s2 = std::fs::metadata(&p2).unwrap().len();
    println!(
        "g3a bench: {} keys of 16 B, values {vlen} B; v1 {s1} B, v2 {s2} B ({pages2} pages), \
         v2 options {:?}",
        keys.len(),
        Table2Options::default()
    );

    let mut probe_ix: Vec<usize> = (0..probes_n)
        .map(|_| rng.below(keys.len() as u64) as usize)
        .collect();
    probe_ix.dedup();

    for k in bench_levels() {
        let lv = k.level();
        let t1 = open_with_cache_and_kernels(&fs, &p1, 1, 1 << 30, k).unwrap();
        let t2 = Table2::open_with_kernels(&fs, &p2, pages2, id2, k).unwrap();
        let mut cache = PageCache::new();
        let mut buf = Vec::new();
        // Warm both caches with every key.
        for key in &keys {
            black_box(t1.get(key, MAX_SEQ).unwrap());
            let f = t2.get(key, MAX_SEQ, &mut cache).unwrap().unwrap();
            t2.read_value(&f, &mut cache, &mut buf).unwrap();
        }

        let mut get1 = || {
            let t = Instant::now();
            for &i in &probe_ix {
                black_box(t1.get(&keys[i], MAX_SEQ).unwrap());
            }
            t.elapsed().as_nanos() as f64 / probe_ix.len() as f64
        };
        let mut get2 = || {
            let t = Instant::now();
            for &i in &probe_ix {
                let f = t2.get(&keys[i], MAX_SEQ, &mut cache).unwrap().unwrap();
                t2.read_value(&f, &mut cache, &mut buf).unwrap();
                black_box(buf.len());
            }
            t.elapsed().as_nanos() as f64 / probe_ix.len() as f64
        };
        cell("cached get", lv, rounds, &mut get1, &mut get2);

        let mut it1 = || {
            let t = Instant::now();
            let mut it = t1.iter();
            let mut c = 0u64;
            while let Some(e) = it.next().unwrap() {
                black_box(e.value.len());
                c += 1;
            }
            t.elapsed().as_nanos() as f64 / c as f64
        };
        let mut it2 = || {
            let t = Instant::now();
            let mut it = t2.iter();
            let mut c = 0u64;
            while let Some(e) = it.next().unwrap() {
                black_box(e.value.len());
                c += 1;
            }
            t.elapsed().as_nanos() as f64 / c as f64
        };
        cell("iterate per entry", lv, rounds, &mut it1, &mut it2);

        let mut open1 = || {
            let t = Instant::now();
            for _ in 0..opens {
                black_box(Table::open_with_kernels(&fs, &p1, 1, k).unwrap());
            }
            t.elapsed().as_nanos() as f64 / opens as f64
        };
        let mut open2 = || {
            let t = Instant::now();
            for _ in 0..opens {
                black_box(Table2::open_with_kernels(&fs, &p2, pages2, id2, k).unwrap());
            }
            t.elapsed().as_nanos() as f64 / opens as f64
        };
        cell("open", lv, rounds, &mut open1, &mut open2);
    }
    let _ = Path::new(".");
}
