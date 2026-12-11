//! Slice 016, requirement 3 (`the design notes`):
//! `gluon_simd` offers no static entry point for `mismatch`, only the
//! runtime kernel table (an indirect call through a function pointer). This
//! measures what that indirect call costs on the memtable's tie path, where
//! the comparator calls `mismatch` on the bytes after the 8-byte prefix,
//! against the scalar kernel called directly (inlinable).
//!
//! Reported, not a gate: ignored, and it reads the wall clock.
//!
//! ```sh
//! scripts/heavy cargo test -p gluon-storage --release --test memtable_prefix_dispatch_bench -- --ignored --nocapture --test-threads=1
//! ```

use std::hint::black_box;
use std::time::Instant;

const ITERS: usize = 20_000_000;

/// `n` pairs of `len`-byte tails equal except in the last byte, as the
/// `tied` bench shape's keys are after their shared 8-byte prefix.
fn pairs(len: usize, n: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
    (0..n)
        .map(|i| {
            let mut a = vec![0x5A; len];
            let mut b = a.clone();
            a[len - 1] = i as u8;
            b[len - 1] = (i as u8).wrapping_add(1);
            (a, b)
        })
        .collect()
}

fn time(label: &str, len: usize, pairs: &[(Vec<u8>, Vec<u8>)], f: impl Fn(&[u8], &[u8]) -> usize) {
    let t = Instant::now();
    let mut acc = 0usize;
    for i in 0..ITERS {
        let (a, b) = &pairs[i % pairs.len()];
        acc = acc.wrapping_add(f(black_box(a), black_box(b)));
    }
    let ns = t.elapsed().as_nanos() as f64 / ITERS as f64;
    black_box(acc);
    println!("memtable_dispatch_bench len={len} {label} ns_per_call={ns:.2}");
}

#[test]
#[ignore = "microbenchmark: run explicitly in release"]
fn bench_mismatch_dispatch_cost() {
    if cfg!(debug_assertions) {
        println!("memtable_dispatch_bench: WARNING debug build; run with --release");
    }
    let k = gluon_simd::kernels();
    println!("memtable_dispatch_bench level={:?}", k.level());
    for len in [8usize, 24, 64] {
        let p = pairs(len, 256);
        for (a, b) in &p {
            assert_eq!(k.mismatch(a, b), gluon_simd::scalar::mismatch(a, b));
        }
        time("table", len, &p, |a, b| k.mismatch(a, b));
        time("table_via_kernels", len, &p, |a, b| {
            gluon_simd::kernels().mismatch(a, b)
        });
        time("scalar_direct", len, &p, gluon_simd::scalar::mismatch);
    }
}
