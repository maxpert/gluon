//! Slice 038 follow-up (speed pass): read microbenchmarks, table v2 against
//! v1 holding the same keys, interleaved A/B, at the scalar level and the
//! best level this CPU has, plus the space table. `#[ignore]`: run with
//! approval, release, on a RAM disk, nothing else heavy running:
//!
//! ```sh
//! GLUON_RUN_APPROVAL=<token> GLUON_BENCH_DIR=$ram/bench scripts/heavy cargo test \
//!     -p gluon-storage --release --test g3a_read_bench -- --ignored --nocapture --test-threads 1
//! ```
//!
//! Cells (v1 ns, v2 ns, v2 / v1 per round; judged by the median of the
//! per-round ratios; rounds alternate which engine goes first; the first
//! round is a warm-up and not counted):
//!
//! - **cached get_value**: a point lookup of a present key, its value
//!   copied out, every page cached (v1: `Table::get` over its warm block
//!   cache; v2: `Table2::get_value` over a warm `PageCache`, one pass);
//! - **iterate warm**: ns per entry over the whole table, both from cache
//!   (v1: `TableIter` over its warm block cache; v2: `iter_cached` over a
//!   warm `PageCache`);
//! - **iterate cold**: ns per entry, both bypassing any cache, both through
//!   `StdFs::uncached()` (direct I/O, no OS read-ahead hints): v1 opened
//!   without a block cache reads each data block; v2's `iter` reads ahead
//!   up to 256 KiB per read.
//!
//! The space test prints bytes per entry, v2 against v1, at 100 B, 512 B,
//! 1.5 KB and 4 KB values (C = 512, O = 0, defaults otherwise), and v2's
//! mean entries per key page.
//!
//! Env: `GLUON_G3A_BENCH_ENTRIES` (default 200,000), `GLUON_G3A_BENCH_VALUE`
//! (default 100), `GLUON_G3A_BENCH_ROUNDS` (default 7), `GLUON_G3A_BENCH_PROBES`
//! (default 200,000), `GLUON_G3A_SPACE_ENTRIES` (default 20,000),
//! `GLUON_BENCH_DIR`.

mod g1_util;
mod g2_util;
mod g3a_util;

use std::hash::{BuildHasher, RandomState};
use std::hint::black_box;
use std::path::PathBuf;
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

fn cell(
    name: &str,
    level: SimdLevel,
    rounds: usize,
    a: &mut dyn FnMut() -> f64,
    b: &mut dyn FnMut() -> f64,
) {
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
    println!(
        "cell {name} level {level}: median v1 {:.1} ns, v2 {:.1} ns, median of ratios v2/v1 {:.3}",
        median(&mut va),
        median(&mut vb),
        median(&mut vr)
    );
}

/// Sorted distinct random 16-byte keys and a value maker.
fn keys(n: u64, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = SimRng::new(seed);
    let mut keys: Vec<Vec<u8>> = (0..n).map(|_| random_bytes(&mut rng, 16)).collect();
    keys.sort();
    keys.dedup();
    keys
}

fn value(i: usize, vlen: usize) -> Vec<u8> {
    (0..vlen).map(|j| (i * 31 + j) as u8).collect()
}

/// Builds both tables in `dir`; returns v2's page count.
fn build_both(
    fs: &Arc<dyn Fs>,
    dir: &std::path::Path,
    keys: &[Vec<u8>],
    vlen: usize,
    opts: Table2Options,
) -> (PathBuf, PathBuf, ObjectIdentity, Table2Meta) {
    let p1 = dir.join("0000000000000001.gtb");
    let p2 = dir.join("0000000000000002.gtb");
    let id2 = ObjectIdentity { object_id: 2, ..ID };
    let mut b1 = TableBuilder::new(fs, &p1, 1, TableOptions::default()).unwrap();
    for (i, k) in keys.iter().enumerate() {
        b1.add(k, 1 + i as u64, Kind::Value, &value(i, vlen))
            .unwrap();
    }
    b1.finish().unwrap();
    let sink = FileSink::create(fs, &p2).unwrap();
    let mut b2 = Table2Builder::new(sink, opts, id2).unwrap();
    for (i, k) in keys.iter().enumerate() {
        b2.add(k, 1 + i as u64, Kind::Value, &value(i, vlen))
            .unwrap();
    }
    let meta = b2.finish().unwrap().1;
    fs.sync_dir(dir).unwrap();
    (p1, p2, id2, meta)
}

#[test]
#[ignore = "benchmark: run with approval (the guidelines Checkpoint)"]
fn v2_against_v1_get_value_and_iterate() {
    let n = env_count("GLUON_G3A_BENCH_ENTRIES", 200_000);
    let vlen = env_count("GLUON_G3A_BENCH_VALUE", 100) as usize;
    let rounds = env_count("GLUON_G3A_BENCH_ROUNDS", 7) as usize;
    let probes_n = env_count("GLUON_G3A_BENCH_PROBES", 200_000) as usize;

    let keys = keys(n, 0x0038_BE4C);
    let dir = Scratch::new("g3a-read-bench");
    let fs: Arc<dyn Fs> = StdFs::uncached();
    let (p1, p2, id2, meta) = build_both(&fs, &dir.0, &keys, vlen, Table2Options::default());
    println!(
        "g3a read bench: {} keys of 16 B, values {vlen} B; v1 {} B, v2 {} B ({} pages)",
        keys.len(),
        std::fs::metadata(&p1).unwrap().len(),
        std::fs::metadata(&p2).unwrap().len(),
        meta.pages
    );
    let mut rng = SimRng::new(0x0003_89E7);
    let mut probe_ix: Vec<usize> = (0..probes_n)
        .map(|_| rng.below(keys.len() as u64) as usize)
        .collect();
    probe_ix.dedup();

    for k in bench_levels() {
        let lv = k.level();
        let t1 = open_with_cache_and_kernels(&fs, &p1, 1, 1 << 30, k).unwrap();
        let t2 = Table2::open_with_kernels(&fs, &p2, meta.pages, id2, k).unwrap();
        let mut cache = PageCache::new();
        let mut buf = Vec::new();
        // Warm both caches with every key and a full scan.
        for key in &keys {
            black_box(t1.get(key, MAX_SEQ).unwrap());
            t2.get_value(key, MAX_SEQ, &mut cache, &mut buf)
                .unwrap()
                .unwrap();
        }
        {
            let mut it = t1.iter();
            while it.next().unwrap().is_some() {}
            let mut it = t2.iter_cached(&mut cache);
            while it.next().unwrap().is_some() {}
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
                t2.get_value(&keys[i], MAX_SEQ, &mut cache, &mut buf)
                    .unwrap();
                black_box(buf.len());
            }
            t.elapsed().as_nanos() as f64 / probe_ix.len() as f64
        };
        cell("cached get_value", lv, rounds, &mut get1, &mut get2);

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
            let mut it = t2.iter_cached(&mut cache);
            let mut c = 0u64;
            while let Some(e) = it.next().unwrap() {
                black_box(e.value.len());
                c += 1;
            }
            t.elapsed().as_nanos() as f64 / c as f64
        };
        cell("iterate warm per entry", lv, rounds, &mut it1, &mut it2);

        // Cold: no cache on either side, direct I/O.
        let c1 = Table::open_with_kernels(&fs, &p1, 1, k).unwrap();
        let mut cold1 = || {
            let t = Instant::now();
            let mut it = c1.iter();
            let mut c = 0u64;
            while let Some(e) = it.next().unwrap() {
                black_box(e.value.len());
                c += 1;
            }
            t.elapsed().as_nanos() as f64 / c as f64
        };
        let mut cold2 = || {
            let t = Instant::now();
            let mut it = t2.iter();
            let mut c = 0u64;
            while let Some(e) = it.next().unwrap() {
                black_box(e.value.len());
                c += 1;
            }
            t.elapsed().as_nanos() as f64 / c as f64
        };
        cell("iterate cold per entry", lv, rounds, &mut cold1, &mut cold2);
    }
}

#[test]
#[ignore = "benchmark: run with approval (the guidelines Checkpoint)"]
fn space_v2_against_v1() {
    let n = env_count("GLUON_G3A_SPACE_ENTRIES", 20_000);
    let keys = keys(n, 0x0038_5ACE);
    let opts = Table2Options::default();
    assert_eq!(
        (opts.groups.inline_max, opts.groups.old_inline_max),
        (512, 0),
        "the space table is at C = 512, O = 0"
    );
    let fs: Arc<dyn Fs> = StdFs::uncached();
    println!("space: {} keys of 16 B; v2 options {opts:?}", keys.len());
    for vlen in [100usize, 512, 1536, 4096] {
        let dir = Scratch::new(&format!("g3a-space-{vlen}"));
        let (p1, p2, _, meta) = build_both(&fs, &dir.0, &keys, vlen, opts);
        let s1 = std::fs::metadata(&p1).unwrap().len();
        let s2 = std::fs::metadata(&p2).unwrap().len();
        let f = &meta.footer;
        let e = keys.len() as f64;
        println!(
            "space value {vlen} B: v1 {:.1} B/entry, v2 {:.1} B/entry, v2/v1 {:.3}; \
             v2 mean entries per key page {:.2}; v2 pages: key {}, run {}, large {}, \
             filter {}, index {}, footer 1 (total {})",
            s1 as f64 / e,
            s2 as f64 / e,
            s2 as f64 / s1 as f64,
            e / f64::from(f.key_pages),
            f.key_pages,
            f.group_pages - f.key_pages,
            f.large_pages,
            u32::from(f.filter_planes) * f.filter_pages_per_plane,
            f.index_pages,
            meta.pages
        );
    }
}
