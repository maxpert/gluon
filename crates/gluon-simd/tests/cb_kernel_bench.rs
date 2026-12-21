//! Slice CB, C3's speed proof (design 06 §8.3 C3: "Kernel ns per page
//! within 2%", plan: K4/K17 ≤ 1.02× `main`, same run). `#[ignore]`: the
//! maintainer runs it, release, on a RAM disk, nothing else heavy
//! running, **once on `main` and once on the slice's tree**. The file uses
//! only APIs `main` has (`validate_groups`, `value_rules`, `g2_util::synth`),
//! so the same file is copied into a `main` worktree unchanged:
//!
//! ```sh
//! GLUON_RUN_APPROVAL=<token> scripts/heavy cargo test -p gluon-simd --release \
//!     --test cb_kernel_bench -- --ignored --nocapture
//! ```
//!
//! Pages: 150 entries (G2's typical key page, `g2_bench`), seq width 2.
//! The **codec-0** rows (kinds 0, 1, 3 and 4 only, every page valid on both
//! trees) are the proof: `ns(slice) / ns(main) ≤ 1.02` per kernel and
//! level. The **packed** rows (kinds 2 and 5 mixed in) are report-only:
//! on `main` such a page is rejected, so its time there is not comparable.
//!
//! Rows: `cb_kernel_bench row: kernel=<K4|K17> pages=<codec0|packed>
//! level=<level> ns=<median ns per page> ok=<verdict>`. Rounds:
//! `GLUON_CB_BENCH_ROUNDS` (default 11, the first a warm-up), levels
//! interleaved in each round.

mod g2_util;

use std::hint::black_box;
use std::time::Instant;

use g2_util::{Rng, kinds_at, levels, synth};
use gluon_simd::page::{self, PAGE_LEN, ValueCheck, ValueRole};

const ENTRIES: usize = 150;
const ITERS: usize = 20_000;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// A K17 page of [`ENTRIES`] entries whose codes cycle through `codes`
/// (`vend` at 0x880, `rend` at 0xA80), valid under `(C, O)` = (512, 0).
fn k17_page(codes: &[u8]) -> ([u8; PAGE_LEN], ValueCheck) {
    let (vend_at, rend_at) = (0x880usize, 0xA80usize);
    let mut b = [0u8; PAGE_LEN];
    let (mut v, mut r) = (0u32, 0u32);
    for i in 0..ENTRIES {
        let code = codes[i % codes.len()];
        let (vlen, step) = match code {
            0 => (17 + (i as u32 % 50), 0),
            1 => (0, 0),
            2 => (100 + (i as u32 % 300), 0),
            3 => (16, 0),
            _ => (0, 600 + (i as u32 % 900)),
        };
        b[kinds_at(i)] = code;
        v += vlen;
        r += step;
        b[vend_at + 2 * i..vend_at + 2 * i + 2].copy_from_slice(&(v as u16).to_le_bytes());
        b[rend_at + 4 * i..rend_at + 4 * i + 4].copy_from_slice(&r.to_le_bytes());
    }
    let p = ValueCheck {
        n: ENTRIES as u16,
        vend_off: vend_at as u16,
        vheap_off: 0xE80,
        vheap_len: v as u16,
        rend_off: rend_at as u16,
        role: ValueRole::Key {
            inline_max: 512,
            old_inline_max: 0,
        },
    };
    (b, p)
}

/// G2's K4 page with every code forced into `codes` (the head-count and
/// `SAME_KEY` bits kept), so it is the same page on both trees.
fn k4_page(codes: &[u8]) -> g2_util::Synth {
    let mut rng = Rng::new(0xCB_BE7C);
    let mut s = synth(&mut rng, ENTRIES, 2);
    for i in 0..ENTRIES {
        let at = kinds_at(i);
        s.page[at] = (s.page[at] & !7) | codes[i % codes.len()];
    }
    s
}

#[test]
#[ignore]
fn cb_kernel_ns_per_page() {
    let rounds = std::env::var("GLUON_CB_BENCH_ROUNDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(11usize)
        .max(2);
    let codec0: &[u8] = &[0, 0, 0, 1, 0, 3, 0, 4];
    let packed: &[u8] = &[0, 2, 0, 1, 5, 3, 2, 4];
    for (pages, codes) in [("codec0", codec0), ("packed", packed)] {
        let k4 = k4_page(codes);
        let (k17, p17) = k17_page(codes);
        for kernel in ["K4", "K17"] {
            let ls = levels();
            let mut times: Vec<Vec<f64>> = vec![Vec::new(); ls.len()];
            let mut ok = vec![false; ls.len()];
            for round in 0..rounds {
                for (li, k) in ls.iter().enumerate() {
                    let t0 = Instant::now();
                    let mut v = false;
                    for _ in 0..ITERS {
                        v = if kernel == "K4" {
                            k.validate_groups(black_box(&k4.page), black_box(&k4.check))
                        } else {
                            k.value_rules(black_box(&k17), black_box(&p17)).ok
                        };
                        black_box(v);
                    }
                    let ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;
                    ok[li] = v;
                    if round > 0 {
                        times[li].push(ns);
                    }
                }
            }
            for (li, k) in ls.iter().enumerate() {
                println!(
                    "cb_kernel_bench row: kernel={kernel} pages={pages} level={} ns={:.2} ok={}",
                    k.level(),
                    median(&mut times[li]),
                    ok[li]
                );
            }
        }
    }
    // The scalar reference, for the record (no level table).
    let (k17, p17) = k17_page(codec0);
    println!(
        "cb_kernel_bench scalar reference K17 codec0 ok={}",
        page::value_rules(&k17, &p17).ok
    );
}
