//! Slice 042, Contents 1: the step breakdown of page verification, ns per
//! page, through the `page::testing` hook (so it builds only where the hook
//! exists: the first slice 042 commit, which adds the hook to the verifier
//! of `434e670` unchanged, and later). `#[ignore]`: run only with the
//! maintainer's approval, release, on a RAM disk:
//!
//! ```sh
//! GLUON_RUN_APPROVAL=<token> scripts/heavy cargo test -p gluon-storage --release \
//!     --test g42_steps -- --ignored --nocapture --test-threads 1
//! ```
//!
//! The verifier stops after each step (`testing::Step`): the time of a
//! step is the difference of two stops. Steps:
//!
//! - `K1`: the trailer, with the checksum by K1 at 4,088 bytes;
//! - `header`: the header, section offsets, zero gaps, `prefix16`;
//! - `K4`: `validate_groups`;
//! - `columns`: K16 (`order_heads`), K17 (`value_rules`) and the page-wide
//!   rules;
//! - `keys`: the pass over the keys (length, tag, tied order);
//! - `collect`: index level 0 only, the key collection (`KeyCollect`).
//!
//! (At the first slice 042 commit, `1721acc`, the verifier of `434e670`
//! has no `Columns` stop: its table has one `entries` column, the
//! per-entry loop and the page-wide rules, in place of `columns` and
//! `keys`.)
//!
//! Also, per level: K1 alone (`xxh3_4088`) and a 4,088-byte `memcpy`, the
//! bandwidth bound to judge K1 by (P2 measured 47.4 GB/s for `memcpy`).
//!
//! Each cell is measured in `GLUON_G42_STEPS_ROUNDS` rounds (default 7,
//! the first a warm-up), the stops interleaved within a round; the table
//! shows medians. Corpora: `g42_bench_util` (`kp100`, `runs1500`, `pv`,
//! and the index pages of `kp100` and `pv`).

mod g1_util;
mod g2_util;
mod g3a_util;
mod g42_bench_util;

use std::hint::black_box;
use std::time::Instant;

use g3a_util::*;
use g42_bench_util::*;
use gluon_storage::page::testing::{Step, test_check_until};

/// One set of pages verified as one role.
struct Set<'c> {
    name: String,
    c: &'c Corpus,
    pages: Vec<u32>,
    index_level: Option<u8>,
}

/// ns per page of every page of `s` verified up to `step` (with key
/// collection when `collect`), `reps` times.
fn time_step(
    s: &Set<'_>,
    k: &'static Kernels,
    step: Step,
    collect: bool,
    reps: usize,
    bytes: &mut Vec<u8>,
    ends: &mut Vec<usize>,
) -> f64 {
    let t = Instant::now();
    let mut ok = 0usize;
    for _ in 0..reps {
        for &p in &s.pages {
            let page = black_box(&s.c.pages[p as usize]);
            let c = if collect {
                Some((&mut *bytes, &mut *ends))
            } else {
                None
            };
            ok +=
                usize::from(test_check_until(step, page, p, &s.c.ctx, s.index_level, k, c).is_ok());
        }
    }
    let ns = t.elapsed().as_nanos() as f64;
    assert_eq!(ok, reps * s.pages.len(), "{}: a page is rejected", s.name);
    ns / ok as f64
}

fn rounds() -> usize {
    env_count("GLUON_G42_STEPS_ROUNDS", 7).max(2) as usize
}

/// The stops, in order; the last one runs every rule.
const STEPS: [Step; 5] = [
    Step::K1,
    Step::Header,
    Step::Groups,
    Step::Columns,
    Step::All,
];

fn steps_of(s: &Set<'_>, k: &'static Kernels) {
    let reps = (200_000 / s.pages.len()).max(1);
    let l0 = s.index_level == Some(0);
    let (mut bytes, mut ends) = (Vec::new(), Vec::new());
    // One column per stop, then the full run with collection.
    let mut cols: [Vec<f64>; 6] = Default::default();
    for round in 0..rounds() {
        let mut t = [0f64; 6];
        for (i, step) in STEPS.into_iter().enumerate() {
            t[i] = time_step(s, k, step, false, reps, &mut bytes, &mut ends);
        }
        if l0 {
            t[5] = time_step(s, k, Step::All, true, reps, &mut bytes, &mut ends);
        }
        if round > 0 {
            for i in 0..6 {
                cols[i].push(t[i]);
            }
        }
    }
    let m: Vec<f64> = cols
        .iter_mut()
        .map(|c| if c.is_empty() { 0.0 } else { median(c) })
        .collect();
    let collect = if l0 {
        format!("{:.0}", m[5] - m[4])
    } else {
        "-".into()
    };
    let total = if l0 { m[5] } else { m[4] };
    println!(
        "| {} | {} | {} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} | {collect} | {total:.0} |",
        s.name,
        k.level(),
        s.pages.len(),
        m[0],
        m[1] - m[0],
        m[2] - m[1],
        m[3] - m[2],
        m[4] - m[3],
    );
}

fn k1_bound(k: &'static Kernels, c: &Corpus) {
    let reps = 100_000 / c.pages.len().max(1) + 1;
    let mut buf = [0u8; 4088];
    let (mut h, mut m) = (Vec::new(), Vec::new());
    for round in 0..rounds() {
        let t = Instant::now();
        let mut acc = 0u64;
        for _ in 0..reps {
            for p in &c.pages {
                let d: &[u8; 4088] = black_box(p).first_chunk().unwrap();
                acc ^= k.xxh3_4088(d, 7);
            }
        }
        black_box(acc);
        let th = t.elapsed().as_nanos() as f64 / (reps * c.pages.len()) as f64;
        let t = Instant::now();
        for _ in 0..reps {
            for p in &c.pages {
                buf.copy_from_slice(&black_box(p)[..4088]);
                black_box(&mut buf);
            }
        }
        let tm = t.elapsed().as_nanos() as f64 / (reps * c.pages.len()) as f64;
        if round > 0 {
            h.push(th);
            m.push(tm);
        }
    }
    let (h, m) = (median(&mut h), median(&mut m));
    println!(
        "K1 at {}: xxh3_4088 {h:.0} ns ({:.1} GB/s), memcpy 4,088 B {m:.0} ns ({:.1} GB/s)",
        k.level(),
        4088.0 / h,
        4088.0 / m
    );
}

/// The page sets of the breakdown: each corpus's key pages, then each
/// index level of `kp100` and `pv`.
fn sets<'c>(a: &'c Corpus, r: &'c Corpus, p: &'c Corpus) -> Vec<Set<'c>> {
    let mut sets = Vec::new();
    for c in [a, r, p] {
        sets.push(Set {
            name: format!("{} key pages", c.name),
            c,
            pages: c.key_pages.clone(),
            index_level: None,
        });
    }
    for c in [a, p] {
        for level in 0..c.footer.index_levels {
            let pages: Vec<u32> = c
                .index_pages
                .iter()
                .filter(|(_, l)| *l == level)
                .map(|(p, _)| *p)
                .collect();
            sets.push(Set {
                name: format!("{} index level {level}", c.name),
                c,
                pages,
                index_level: Some(level),
            });
        }
    }
    sets
}

/// The corpus has the shapes the breakdown names, and every page passes
/// every step at every level (with collection on index level 0): the
/// harness is sound before anything is timed.
#[test]
fn corpus_shapes_and_every_step_accepts() {
    let (a, r, p) = (kp100(), runs1500(), pv());
    let h = |c: &Corpus, q: u32| hdr(&c.pages[q as usize]);
    assert!(a.key_pages.len() > 100, "kp100: {}", a.key_pages.len());
    assert!(
        a.key_pages.iter().all(|&q| h(&a, q).run_pages == 0)
            && a.key_pages[..a.key_pages.len() - 1]
                .iter()
                .all(|&q| h(&a, q).n >= 20),
        "kp100: every page inline, 20 or more entries but the last"
    );
    assert!(
        r.key_pages
            .iter()
            .all(|&q| h(&r, q).flags & HAS_RUN != 0 && h(&r, q).vheap_len == 0),
        "runs1500: every key page key-only with a run"
    );
    assert!(!r.run_pages.is_empty(), "runs1500: run pages");
    assert!(
        p.key_pages.iter().all(|&q| h(&p, q).cp >= 19),
        "pv: a shared prefix of 19 bytes or more"
    );
    assert!(
        p.key_pages
            .iter()
            .any(|&q| h(&p, q).flags & UNIQUE_KEYS == 0),
        "pv: old versions"
    );
    let all = sets(&a, &r, &p);
    assert!(
        all.iter()
            .any(|s| s.index_level == Some(0) && !s.pages.is_empty()),
        "index level 0 pages"
    );
    let (mut bytes, mut ends) = (Vec::new(), Vec::new());
    for k in levels() {
        for s in &all {
            for step in STEPS {
                time_step(s, k, step, false, 1, &mut bytes, &mut ends);
            }
            if s.index_level == Some(0) {
                time_step(s, k, Step::All, true, 1, &mut bytes, &mut ends);
                assert!(!ends.is_empty(), "{}: nothing collected", s.name);
            }
        }
    }
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture and an approval token"]
fn verification_steps_ns_per_page() {
    let (a, r, p) = (kp100(), runs1500(), pv());
    for c in [&a, &r, &p] {
        println!(
            "corpus {}: digest {:016x}, {} key pages, {} run pages, {} index pages",
            c.name,
            c.digest(),
            c.key_pages.len(),
            c.run_pages.len(),
            c.index_pages.len()
        );
    }
    let sets = sets(&a, &r, &p);
    println!("| pages | level | count | K1 | header | K4 | columns | keys | collect | total |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for k in levels() {
        for s in &sets {
            steps_of(s, k);
        }
    }
    for k in levels() {
        k1_bound(k, &a);
    }
}
