//! Slice 035 (G2), acceptance 6 (report half): each kernel's ns per call
//! at each level against scalar, at its typical size. `#[ignore]`: run it
//! with approval, release, on a RAM disk, with nothing else heavy running:
//!
//! ```sh
//! GLUON_RUN_APPROVAL=<token> scripts/heavy cargo test -p gluon-simd --release \
//!     --test g2_bench -- --ignored --nocapture
//! ```
//!
//! Typical sizes (the slice): one page for K1, K4 and K10 to K13; one group
//! for K15. A page here is a key page of 150 entries (the density of P3's
//! K1 at 100 to 512 B values) with 12-byte suffixes and seq width 2:
//!
//! - K1: one 4,088-byte checksum; one 4,096-byte `rhash`.
//! - K4: `validate_groups` over the 150 entries.
//! - K10: 10 calls of `heads16` (150 entries).
//! - K11: `kend` and `vend` (`u16`, 150 each) and `rend` (`u32`, 150); the
//!   leaf position sum per call.
//! - K12: the seq column of 150 seqs at width 2.
//! - K13: a stitch of 150 keys (a 4-byte head piece and a 12-byte suffix
//!   each) and one 2,048-byte value copy.
//! - K15: one group of 150 entries, a contiguous slice and an alternating
//!   mask.
//!
//! Rounds (`GLUON_G2_BENCH_ROUNDS`, default 9, the first a warm-up)
//! interleave the levels, scalar first in each round; the report is the
//! median ns per call over rounds and the median of the per-round ratios
//! against scalar. After each row a `rounds:` line prints every timed
//! round's ns and ratio, in round order, so a run can be judged round by
//! round.

mod g2_util;

use std::hint::black_box;
use std::time::Instant;

use g2_util::*;
use gluon_simd::Kernels;
use gluon_simd::page::{CHECKSUM_LEN, PAGE_LEN};

const ENTRIES: usize = 150;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// `[a, b, ...]` with `prec` decimals, in the order given (round order).
fn list(v: &[f64], prec: usize) -> String {
    let items: Vec<String> = v.iter().map(|x| format!("{x:.prec$}")).collect();
    format!("[{}]", items.join(", "))
}

/// ns per call of `f` over `iters` calls.
fn time(iters: usize, mut f: impl FnMut()) -> f64 {
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    t.elapsed().as_nanos() as f64 / iters as f64
}

type Bench<'a> = (&'static str, Box<dyn Fn(&Kernels) + 'a>);

#[test]
#[ignore = "benchmark: run with approval, release, on a RAM disk"]
fn kernel_ns_per_call_per_level_against_scalar() {
    let rounds = env_count("GLUON_G2_BENCH_ROUNDS", 9).max(2) as usize;
    let iters = env_count("GLUON_G2_BENCH_ITERS", 20_000) as usize;
    let mut rng = Rng::new(0xBE7C);
    let page: [u8; PAGE_LEN] = {
        let mut p = [0u8; PAGE_LEN];
        rng.fill(&mut p);
        p
    };
    let p88: [u8; CHECKSUM_LEN] = page[..CHECKSUM_LEN].try_into().unwrap();
    let k4 = synth(&mut rng, ENTRIES, 2);
    let raws: Vec<[u8; 64]> = (0..ENTRIES.div_ceil(16))
        .map(|_| {
            let mut r = [0u8; 64];
            rng.fill(&mut r);
            r
        })
        .collect();
    let valid = [4u8; 16];
    let l16: Vec<u16> = (0..ENTRIES).map(|_| 12).collect();
    let l32: Vec<u32> = (0..ENTRIES).map(|_| rng.range(64, 1536) as u32).collect();
    let run = [3u8; 16];
    let seqs: Vec<u64> = (0..ENTRIES).map(|i| 1_000_000 + i as u64).collect();
    let suffixes: Vec<Vec<u8>> = (0..ENTRIES).map(|_| rng.bytes(12)).collect();
    let value = rng.bytes(2048);
    let rend = rend_bytes(&{
        let mut acc = 0u32;
        (0..ENTRIES)
            .map(|_| {
                acc += 1000;
                acc
            })
            .collect::<Vec<u32>>()
    });
    let slice_mask = [u64::MAX << 10, u64::MAX, (1 << 22) - 1, 0];
    let alt_mask = [0x5555_5555_5555_5555; 4];

    let benches: Vec<Bench> = vec![
        (
            "K1 xxh3_4088 (one page)",
            Box::new(|k| {
                black_box(k.xxh3_4088(black_box(&p88), 7));
            }),
        ),
        (
            "K1 xxh3_4096 (one page)",
            Box::new(|k| {
                black_box(k.xxh3_4096(black_box(&page), 7));
            }),
        ),
        (
            "K4 validate_groups (150 entries)",
            Box::new(|k| {
                black_box(k.validate_groups(black_box(&k4.page), &k4.check));
            }),
        ),
        (
            "K10 heads16 x10 (150 entries)",
            Box::new(|k| {
                for r in &raws {
                    black_box(k.heads16(black_box(r), &valid, 16));
                }
            }),
        ),
        (
            "K11 kend+vend+rend (150 entries)",
            Box::new(|k| {
                let mut o16 = [0u16; ENTRIES];
                let mut o32 = [0u32; ENTRIES];
                k.prefix_sum_u16(black_box(&l16), 7, &mut o16);
                black_box(&o16);
                k.prefix_sum_u16(black_box(&l16), 0, &mut o16);
                black_box(&o16);
                k.prefix_sum_u32(black_box(&l32), 0, &mut o32);
                black_box(&o32);
            }),
        ),
        (
            "K11 leaf_position_sum (one call)",
            Box::new(|k| {
                black_box(k.leaf_position_sum(black_box(&run), 11));
            }),
        ),
        (
            "K12 seq_column (150, width 2)",
            Box::new(|k| {
                let mut out = [0u8; 2 * ENTRIES];
                k.seq_column(black_box(&seqs), 1_000_000, 2, &mut out);
                black_box(&out);
            }),
        ),
        (
            "K13 stitch 150 keys + 2 KiB value",
            Box::new(|k| {
                let mut dst = [0u8; 4096];
                let mut at = 0;
                for s in &suffixes {
                    k.copy_slack(&mut dst, at, &s[..4]);
                    at += 4;
                    k.copy_slack(&mut dst, at, s);
                    at += s.len();
                }
                k.copy_slack(&mut dst, 1024, &value);
                black_box(&dst);
            }),
        ),
        (
            "K15 wanted_pages (one group, slice)",
            Box::new(|k| {
                black_box(k.wanted_pages(black_box(&slice_mask), &rend));
            }),
        ),
        (
            "K15 wanted_pages (one group, alternating)",
            Box::new(|k| {
                black_box(k.wanted_pages(black_box(&alt_mask), &rend));
            }),
        ),
    ];

    let lv = levels();
    println!("| kernel | level | ns per call (median) | ratio to scalar (median of rounds) |");
    println!("|---|---|---:|---:|");
    for (name, f) in &benches {
        let mut ns: Vec<Vec<f64>> = vec![Vec::new(); lv.len()];
        let mut ratios: Vec<Vec<f64>> = vec![Vec::new(); lv.len()];
        for round in 0..rounds {
            let mut this = Vec::with_capacity(lv.len());
            for k in &lv {
                this.push(time(iters, || f(k)));
            }
            if round == 0 {
                continue;
            }
            for (i, t) in this.iter().enumerate() {
                ns[i].push(*t);
                ratios[i].push(t / this[0]);
            }
        }
        for (i, k) in lv.iter().enumerate() {
            // Per-round values in round order, before `median` sorts them.
            let (ns_rounds, ratio_rounds) = (list(&ns[i], 1), list(&ratios[i], 3));
            println!(
                "| {name} | {} | {:.1} | {:.3} |",
                k.level(),
                median(&mut ns[i]),
                median(&mut ratios[i])
            );
            println!(
                "rounds: {name} | {} | ns {ns_rounds} | ratio {ratio_rounds}",
                k.level()
            );
        }
    }
}
