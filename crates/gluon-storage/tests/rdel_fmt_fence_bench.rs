//! Slice 049a, ruling 8: the targeted microbenchmark of
//! `FenceIndex::build` (`#[ignore]`; not a red test; runs only with the
//! maintainer's approval token). It uses only the public `fence` API,
//! unchanged since slice 017, so the same file builds A (`main` with this
//! file copied in) and B (the slice head).
//!
//! Cells, single-threaded (a build runs on the thread that loads a table
//! or finishes a list): `build` over `n` keys of each shape, ns per build
//! (the median of `GLUON_FENCE_BUILD_BENCH_REPS` timed batches, default
//! 9, after one warm batch), and ns per key.
//!
//! - `seq16`: 16-byte sequential keys (`k` and 15 digits), a table index's
//!   shape on the bench stores: no long run.
//! - `shape3`: `tenantTTT:entityEEEEE:IIIIIIII`, 40 keys per tenant: one
//!   head-B run per tenant.
//! - `one_key`: one key at `n` seqs: one run of `n`.
//!
//! Sizes `GLUON_FENCE_BUILD_BENCH_SIZES` (default `94,1500,8192,262144`).
//!
//! ```sh
//! A=...; B=...   # the test binaries, from `--no-run`
//! for pass in 1 2 3; do
//!   GLUON_FENCE_BUILD_BENCH_LABEL=A GLUON_FENCE_BUILD_BENCH_PASS=$pass $A --ignored --nocapture --exact fence_build_bench
//!   GLUON_FENCE_BUILD_BENCH_LABEL=B GLUON_FENCE_BUILD_BENCH_PASS=$pass $B --ignored --nocapture --exact fence_build_bench
//! done | grep 'fence_build_bench row:'
//! ```
//!
//! Each row: `fence_build_bench row: label=.. pass=.. shape=.. n=..
//! builds=.. ns_per_build=.. ns_per_key=..`.

use std::hint::black_box;
use std::time::Instant;

use gluon_storage::fence::{FenceIndex, FenceKeys};
use gluon_storage::key::Seq;

struct Keys(Vec<(Vec<u8>, Seq)>);

impl FenceKeys for Keys {
    fn count(&self) -> usize {
        self.0.len()
    }
    fn key(&self, i: usize) -> &[u8] {
        &self.0[i].0
    }
    fn seq(&self, i: usize) -> Seq {
        self.0[i].1
    }
}

fn env_str(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_owned())
}

fn shape(name: &str, n: usize) -> Keys {
    Keys(match name {
        "seq16" => (0..n)
            .map(|i| (format!("k{:015}", i * 7).into_bytes(), 1))
            .collect(),
        "shape3" => (0..n)
            .map(|i| {
                let (t, e) = (i / 40, i % 40);
                (
                    format!("tenant{t:03}:entity{e:05}:{:08}", 15).into_bytes(),
                    1,
                )
            })
            .collect(),
        _ => (0..n)
            .rev()
            .map(|s| (b"one-key".to_vec(), s as Seq + 1))
            .collect(),
    })
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn fence_build_bench() {
    let label = env_str("GLUON_FENCE_BUILD_BENCH_LABEL", "?");
    let pass = env_str("GLUON_FENCE_BUILD_BENCH_PASS", "0");
    let reps: usize = env_str("GLUON_FENCE_BUILD_BENCH_REPS", "9")
        .parse()
        .expect("reps");
    let sizes: Vec<usize> = env_str("GLUON_FENCE_BUILD_BENCH_SIZES", "94,1500,8192,262144")
        .split(',')
        .map(|s| s.trim().parse().expect("size"))
        .collect();
    for name in ["seq16", "shape3", "one_key"] {
        for &n in &sizes {
            let keys = shape(name, n);
            // About 4M keys built per batch, at least one build.
            let builds = (4_000_000 / n).max(1);
            let batch = || {
                let t = Instant::now();
                for _ in 0..builds {
                    black_box(FenceIndex::build(black_box(&keys)));
                }
                t.elapsed().as_nanos() as f64 / builds as f64
            };
            batch();
            let mut v: Vec<f64> = (0..reps).map(|_| batch()).collect();
            v.sort_by(f64::total_cmp);
            let ns = v[v.len() / 2];
            println!(
                "fence_build_bench row: label={label} pass={pass} shape={name} n={n} \
                 builds={builds} ns_per_build={ns:.0} ns_per_key={:.2}",
                ns / n as f64
            );
        }
    }
}
