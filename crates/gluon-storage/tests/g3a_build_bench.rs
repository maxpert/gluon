//! Slice 038 follow-up: table build speed, v2 (`Table2Builder` into a
//! `FileSink`) against v1 (`TableBuilder`) on the same keys, interleaved
//! A/B, at 100 B and 1.5 KB values. `#[ignore]`: run with approval,
//! release, on a RAM disk, nothing else heavy running:
//!
//! ```sh
//! GLUON_RUN_APPROVAL=<token> GLUON_SIMD=scalar GLUON_BENCH_DIR=$ram/bench scripts/heavy \
//!     cargo test -p gluon-storage --release --test g3a_build_bench -- --ignored --nocapture --test-threads 1
//! GLUON_RUN_APPROVAL=<token> GLUON_SIMD=neon GLUON_BENCH_DIR=$ram/bench scripts/heavy \
//!     cargo test -p gluon-storage --release --test g3a_build_bench -- --ignored --nocapture --test-threads 1
//! ```
//!
//! v1's builder takes no kernels, so the level is the process's
//! (`GLUON_SIMD`), and both builders use it.
//!
//! A build is: create the file, add every entry, finish (which syncs), then
//! `sync_dir`; the file is removed after each build, outside the timing.
//! Both write through `StdFs::uncached()` (direct I/O on both). Each cell
//! reports per round v1 and v2 in MB/s of input (key + value bytes) and
//! the time ratio v2 / v1 (below 1: v2 builds faster), and is judged by the
//! median of its per-round ratios. Rounds alternate which builder goes
//! first; the first round is a warm-up and not counted.
//!
//! Env: `GLUON_G3A_BUILD_ENTRIES` (default 200,000 at 100 B, a quarter of
//! it at 1.5 KB), `GLUON_G3A_BENCH_ROUNDS` (default 7, plus the warm-up),
//! `GLUON_BENCH_DIR` (where the tables go; the system temp dir otherwise).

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
use gluon_storage::testing::{TableBuilder, TableOptions};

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

/// The same entries for both builders: sorted distinct 16-byte keys, and
/// value `i` a `vlen`-byte window of a random pool.
struct Input {
    keys: Vec<Vec<u8>>,
    pool: Vec<u8>,
    vlen: usize,
}

impl Input {
    fn new(n: u64, vlen: usize, seed: u64) -> Input {
        let mut rng = SimRng::new(seed);
        let mut keys: Vec<Vec<u8>> = (0..n).map(|_| random_bytes(&mut rng, 16)).collect();
        keys.sort();
        keys.dedup();
        let pool = random_bytes(&mut rng, 1 << 16);
        Input { keys, pool, vlen }
    }

    fn value(&self, i: usize) -> &[u8] {
        let at = (i * 97) % (self.pool.len() - self.vlen);
        &self.pool[at..at + self.vlen]
    }

    fn bytes(&self) -> u64 {
        (self.keys.len() * (16 + self.vlen)) as u64
    }
}

/// Builds v1 at `path`; returns seconds.
fn build_v1(fs: &Arc<dyn Fs>, dir: &Path, path: &Path, number: u64, input: &Input) -> f64 {
    let t = Instant::now();
    let mut b = TableBuilder::new(fs, path, number, TableOptions::default()).unwrap();
    for (i, k) in input.keys.iter().enumerate() {
        b.add(k, 1 + i as u64, Kind::Value, input.value(i)).unwrap();
    }
    black_box(b.finish().unwrap());
    fs.sync_dir(dir).unwrap();
    t.elapsed().as_secs_f64()
}

/// Builds v2 at `path`; returns seconds.
fn build_v2(fs: &Arc<dyn Fs>, dir: &Path, path: &Path, number: u64, input: &Input) -> f64 {
    let t = Instant::now();
    let id = ObjectIdentity {
        object_id: number,
        ..ID
    };
    let sink = FileSink::create(fs, path).unwrap();
    let mut b = Table2Builder::new(sink, Table2Options::default(), id).unwrap();
    for (i, k) in input.keys.iter().enumerate() {
        b.add(k, 1 + i as u64, Kind::Value, input.value(i)).unwrap();
    }
    black_box(b.finish().unwrap().1.pages);
    fs.sync_dir(dir).unwrap();
    t.elapsed().as_secs_f64()
}

fn cell(name: &str, input: &Input, rounds: usize) {
    let level = gluon_simd::kernels().level();
    let dir = Scratch::new(name);
    let fs: Arc<dyn Fs> = StdFs::uncached();
    let mb = input.bytes() as f64 / 1e6;
    let mut number = 0u64;
    let mut run = |v2: bool| -> f64 {
        number += 1;
        let p = dir.0.join(format!("{number:016x}.gtb"));
        let s = if v2 {
            build_v2(&fs, &dir.0, &p, number, input)
        } else {
            build_v1(&fs, &dir.0, &p, number, input)
        };
        std::fs::remove_file(&p).unwrap();
        s
    };
    let _ = (run(false), run(true));
    let (mut v1s, mut v2s, mut ratios) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..rounds {
        let (a, b) = if r % 2 == 0 {
            let a = run(false);
            (a, run(true))
        } else {
            let b = run(true);
            (run(false), b)
        };
        println!(
            "round {r} build {name} level {level}: v1 {:.1} MB/s, v2 {:.1} MB/s, time v2/v1 {:.3}",
            mb / a,
            mb / b,
            b / a
        );
        v1s.push(mb / a);
        v2s.push(mb / b);
        ratios.push(b / a);
    }
    println!(
        "cell build {name} level {level}: {} entries, {mb:.1} MB input; median v1 {:.1} MB/s, \
         v2 {:.1} MB/s, median of ratios time v2/v1 {:.3}",
        input.keys.len(),
        median(&mut v1s),
        median(&mut v2s),
        median(&mut ratios)
    );
}

#[test]
#[ignore = "benchmark: run with approval (the guidelines Checkpoint)"]
fn v2_against_v1_build_throughput() {
    let n = env_count("GLUON_G3A_BUILD_ENTRIES", 200_000);
    let rounds = env_count("GLUON_G3A_BENCH_ROUNDS", 7) as usize;
    let small = Input::new(n, 100, 0x0038_B1D1);
    cell("100B", &small, rounds);
    drop(small);
    let big = Input::new((n / 4).max(1), 1536, 0x0038_B1D2);
    cell("1.5KB", &big, rounds);
}
