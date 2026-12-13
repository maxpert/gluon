//! Slice 035 (G2), acceptances 6 to 8: the measurement harnesses. All
//! `#[ignore]`: run them with approval, release, on a RAM disk, with
//! nothing else heavy running:
//!
//! ```sh
//! GLUON_RUN_APPROVAL=<token> scripts/heavy cargo test -p gluon-storage --release \
//!     --test g2_bench -- --ignored --nocapture --test-threads 1
//! ```
//!
//! - [`gb2_against_gb1_build_and_parse_bound`] (acceptance 6, the bound):
//!   `GB2` build and parse at every level against `GB1`, interleaved A/B,
//!   judged by the median of per-round ratios at the best level. Fails,
//!   naming the cells, when a cell is over 1.0 (then report it with a
//!   profile before going further).
//! - [`page_stage_ns_per_level`] (acceptance 6, the report): ns per page
//!   for K4 at page level (`validate_key_page`) and the view's parse, and
//!   ns per search for K2 (`seek`) and K3 (`get`), each level against
//!   scalar. The kernel-only report is `gluon-simd/tests/g2_bench.rs`.
//! - [`t1_tie_min_fill_search_cost`] (acceptance 7, experiment T1): ns per
//!   cached `get` and per seek on shape 3 at 16, 32 and 64 keys per entity,
//!   `tie_min_fill` 0, 75 and 100, per level. A report, not a test: it
//!   prints the kill line (seeks at 75 over 1.5× those at 0) and never
//!   fails on it.
//! - [`runvalue_fast_path_question`] (acceptance 8): on key-only pages at
//!   `C` = 0, ns per K3 lookup with its value location through the view
//!   (`get` + `value`), and a model of the step the fast path would change,
//!   with and without the "every kind is `RunValue`" test; and K7's mask
//!   step alone, modelled (K7 arrives with G6).
//!
//! - [`k1_against_xxhash_rust_ns`] (report only, no bound, never fails):
//!   K1 at 4,096 and 4,088 bytes at each level against
//!   `xxhash_rust::xxh3::xxh3_64_with_seed` on the same pages, interleaved
//!   per round.
//!
//! Every harness prints, besides its tables of medians, one `rounds:` line
//! per cell with every timed round's values in round order (the A and B ns
//! and the ratio), so a run can be judged round by round.
//!
//! Env: `GLUON_G2_BENCH_ENTRIES` (default 200,000), `GLUON_G2_BENCH_ROUNDS`
//! (default 7, the first a warm-up), `GLUON_G2_BENCH_PROBES` (default
//! 200,000).

mod g1_util;
mod g2_util;

use std::hint::black_box;
use std::time::Instant;

use g1_util::*;
use g2_util::*;
use gluon_simd::page::{CHECKSUM_LEN, PAGE_LEN};
use gluon_storage::testing::{BLOCK_MAX_ENTRIES, BlockBuilder, BlockReader};

const GB1_BLOCK_BYTES: usize = 4096;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// `[a, b, ...]` with `prec` decimals, in the order given (round order).
fn list(v: &[f64], prec: usize) -> String {
    let items: Vec<String> = v.iter().map(|x| format!("{x:.prec$}")).collect();
    format!("[{}]", items.join(", "))
}

fn rounds() -> usize {
    env_count("GLUON_G2_BENCH_ROUNDS", 7).max(2) as usize
}

fn entries(len: usize, n: usize) -> Vec<(Vec<u8>, Seq, Vec<u8>)> {
    let mut rng = SimRng::new(0xBE7C + len as u64);
    let mut keys: Vec<Vec<u8>> = (0..n).map(|_| random_bytes(&mut rng, 16)).collect();
    keys.sort_unstable();
    keys.dedup();
    keys.into_iter()
        .enumerate()
        .map(|(i, k)| (k, 1_000_000 + i as u64, value_bytes(&mut rng, len)))
        .collect()
}

/// Builds into `pages` (cleared, capacity kept): the bound test passes the
/// previous round's `region.pages` back in.
fn gb2_build(
    es: &[(Vec<u8>, Seq, Vec<u8>)],
    c: &BuilderConfig,
    k: &'static Kernels,
    pages: Vec<PageBuf>,
) -> GroupRegion {
    let mut b = GroupBuilder::with_buffer(*c, ID, k, pages).expect("with_buffer");
    for (key, s, v) in es {
        b.add(key, *s, Kind::Value, v).expect("add");
    }
    b.finish().expect("finish")
}

fn gb1_build(es: &[(Vec<u8>, Seq, Vec<u8>)]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut b = BlockBuilder::new();
    for (k, s, v) in es {
        let entry = k.len() + v.len() + 24;
        if !b.is_empty()
            && (b.len() >= BLOCK_MAX_ENTRIES || b.estimated_size() + entry > GB1_BLOCK_BYTES)
        {
            out.push(b.finish());
            b = BlockBuilder::new();
        }
        b.add(k, *s, Kind::Value, v);
    }
    if !b.is_empty() {
        out.push(b.finish());
    }
    out
}

/// `GB2` parse: every key page through the view, every run page verified,
/// every entry read (as `g1_bench`'s parse reads `entries()`, and `GB1`'s
/// reads `entry(i)`).
fn gb2_parse(r: &GroupRegion, ctx: &TableContext, k: &'static Kernels) -> usize {
    let mut n = 0usize;
    let mut p = 0usize;
    while p < r.group_pages as usize {
        let v = KeyPageView::parse_with_kernels(&r.pages[p], p as u32, ctx, k).expect("parse");
        for j in 0..v.run_pages() {
            v.verify_run_page(j, &r.pages[p + 1 + j as usize])
                .expect("verify_run_page");
        }
        for i in 0..v.len() {
            black_box(v.entry(i));
            n += 1;
        }
        p += 1 + v.run_pages() as usize;
    }
    n
}

fn gb1_parse(blocks: &[Vec<u8>]) -> usize {
    let mut n = 0usize;
    for b in blocks {
        black_box(xxh3(b, SEED_FILE));
        let r = BlockReader::parse(b).expect("BlockReader::parse");
        for i in 0..r.len() {
            black_box(r.entry(i).expect("entry"));
            n += 1;
        }
    }
    n
}

#[test]
#[ignore = "benchmark: run with approval, release, on a RAM disk"]
fn gb2_against_gb1_build_and_parse_bound() {
    let n = env_count("GLUON_G2_BENCH_ENTRIES", 200_000) as usize;
    let rounds = rounds();
    let best = Kernels::for_level(SimdLevel::detect()).expect("best level");
    let c = cfg_co(512, 0);
    let mut misses = Vec::new();
    println!(
        "| value B | level | GB2 build | GB1 build | build ratio | GB2 parse | GB1 parse | parse ratio |"
    );
    println!("|---:|---|---:|---:|---:|---:|---:|---:|");
    for len in [16usize, 100, 512, 1536] {
        let es = entries(len, n);
        let ne = es.len() as f64;
        for k in levels() {
            let (mut b2, mut b1, mut p2, mut p1, mut rb, mut rp) = (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            // Allocator reuse on both sides: GB1's blocks come off the
            // allocator's free lists from the previous round, so GB2 builds
            // into the previous round's pages instead of faulting in a fresh
            // region each round (the warm-up round starts empty).
            let mut recycled: Vec<PageBuf> = Vec::new();
            for round in 0..rounds {
                let t = Instant::now();
                let r = black_box(gb2_build(&es, &c, k, std::mem::take(&mut recycled)));
                let d2 = t.elapsed().as_nanos() as f64 / ne;
                let t = Instant::now();
                let bl = black_box(gb1_build(&es));
                let d1 = t.elapsed().as_nanos() as f64 / ne;
                let ctx = ctx_of(&r, &c, ID);
                let t = Instant::now();
                assert_eq!(gb2_parse(&r, &ctx, k), es.len(), "GB2 entries");
                let q2 = t.elapsed().as_nanos() as f64 / ne;
                recycled = r.pages;
                let t = Instant::now();
                assert_eq!(gb1_parse(&bl), es.len(), "GB1 entries");
                let q1 = t.elapsed().as_nanos() as f64 / ne;
                if round > 0 {
                    b2.push(d2);
                    b1.push(d1);
                    p2.push(q2);
                    p1.push(q1);
                    rb.push(d2 / d1);
                    rp.push(q2 / q1);
                }
            }
            // Per-round values in round order, before `median` sorts them.
            let rounds_line = format!(
                "rounds: {len} B | {} | build GB2 ns {} | GB1 ns {} | ratio {} | parse GB2 ns {} | GB1 ns {} | ratio {}",
                k.level(),
                list(&b2, 1),
                list(&b1, 1),
                list(&rb, 3),
                list(&p2, 1),
                list(&p1, 1),
                list(&rp, 3)
            );
            let (mb, mp) = (median(&mut rb), median(&mut rp));
            println!(
                "| {len} | {} | {:.1} | {:.1} | {mb:.3} | {:.1} | {:.1} | {mp:.3} |",
                k.level(),
                median(&mut b2),
                median(&mut b1),
                median(&mut p2),
                median(&mut p1)
            );
            println!("{rounds_line}");
            if std::ptr::eq(k, best) {
                if mb > 1.0 {
                    misses.push(format!("build at {len} B: {mb:.3}"));
                }
                if mp > 1.0 {
                    misses.push(format!("parse at {len} B: {mp:.3}"));
                }
            }
        }
    }
    println!(
        "ns per entry, median of the timed rounds; ratios GB2/GB1, median of per-round ratios."
    );
    assert!(
        misses.is_empty(),
        "GB2 at the best level ({}) is slower than GB1 in: {misses:?}. Report with a profile.",
        best.level()
    );
}

/// Key pages of a region, each with its probe keys (every key in it).
fn pages_with_keys(
    r: &GroupRegion,
    c: &BuilderConfig,
    name: &str,
) -> Vec<(KeyPageCase, Vec<Vec<u8>>)> {
    key_page_cases(name, r, c)
        .into_iter()
        .map(|kp| {
            let keys = decoded(&kp)
                .entries()
                .iter()
                .map(|e| e.key.clone())
                .collect();
            (kp, keys)
        })
        .collect()
}

/// ns per call of `f` over the `(page, key)` probes, for each level,
/// interleaved; returns per level `(median ns, median ratio to scalar)`, and
/// prints each level's per-round ns and ratio as a `rounds:` line labelled
/// `label`.
fn time_probes(
    label: &str,
    pages: &[(KeyPageCase, Vec<Vec<u8>>)],
    probes: &[(usize, usize)],
    f: &dyn Fn(&KeyPageView<'_>, &[u8]) -> usize,
) -> Vec<(f64, f64)> {
    let lv = levels();
    let views: Vec<Vec<KeyPageView<'_>>> = lv
        .iter()
        .map(|&k| pages.iter().map(|(kp, _)| view_at(kp, k)).collect())
        .collect();
    let mut ns: Vec<Vec<f64>> = vec![Vec::new(); lv.len()];
    let mut ratio: Vec<Vec<f64>> = vec![Vec::new(); lv.len()];
    for round in 0..rounds() {
        let mut this = Vec::new();
        for vs in &views {
            let t = Instant::now();
            let mut acc = 0usize;
            for &(p, i) in probes {
                acc = acc.wrapping_add(f(&vs[p], &pages[p].1[i]));
            }
            black_box(acc);
            this.push(t.elapsed().as_nanos() as f64 / probes.len() as f64);
        }
        if round > 0 {
            for (i, t) in this.iter().enumerate() {
                ns[i].push(*t);
                ratio[i].push(t / this[0]);
            }
        }
    }
    (0..lv.len())
        .map(|i| {
            println!(
                "rounds: {label} | {} | ns {} | ratio {}",
                lv[i].level(),
                list(&ns[i], 1),
                list(&ratio[i], 3)
            );
            (median(&mut ns[i]), median(&mut ratio[i]))
        })
        .collect()
}

fn probe_list(pages: &[(KeyPageCase, Vec<Vec<u8>>)], n: usize, seed: u64) -> Vec<(usize, usize)> {
    let mut rng = SimRng::new(seed);
    (0..n)
        .map(|_| {
            let p = rng.below(pages.len() as u64) as usize;
            (p, rng.below(pages[p].1.len() as u64) as usize)
        })
        .collect()
}

#[test]
#[ignore = "benchmark: run with approval, release, on a RAM disk"]
fn page_stage_ns_per_level() {
    let nprobes = env_count("GLUON_G2_BENCH_PROBES", 200_000) as usize;
    let lv = levels();
    println!("| stage | data | level | ns (median) | ratio to scalar |");
    println!("|---|---|---|---:|---:|");
    for (name, m) in [
        (
            "random 16 B keys, 100 B values",
            random_model(1, Shape::Random16, 20_000, 0, 0, false),
        ),
        ("shape 3, 100 B values", entity_model(32, 600, 100)),
    ] {
        let c = cfg_co(0, 0);
        let r = build(&m, &c, name);
        let pages = pages_with_keys(&r, &c, name);
        // K4 and the view's parse: ns per page.
        for (stage, f) in [
            ("K4 validate_key_page (per page)", 0),
            ("view parse_with_kernels (per page)", 1),
        ] {
            let mut ns: Vec<Vec<f64>> = vec![Vec::new(); lv.len()];
            let mut ratio: Vec<Vec<f64>> = vec![Vec::new(); lv.len()];
            for round in 0..rounds() {
                let mut this = Vec::new();
                for &k in &lv {
                    let t = Instant::now();
                    for _ in 0..20 {
                        for (kp, _) in &pages {
                            if f == 0 {
                                black_box(
                                    validate_key_page(&kp.page, kp.page_no, &kp.ctx, k).is_ok(),
                                );
                            } else {
                                black_box(
                                    KeyPageView::parse_with_kernels(
                                        &kp.page, kp.page_no, &kp.ctx, k,
                                    )
                                    .is_ok(),
                                );
                            }
                        }
                    }
                    this.push(t.elapsed().as_nanos() as f64 / (20 * pages.len()) as f64);
                }
                if round > 0 {
                    for (i, t) in this.iter().enumerate() {
                        ns[i].push(*t);
                        ratio[i].push(t / this[0]);
                    }
                }
            }
            for (i, k) in lv.iter().enumerate() {
                println!(
                    "rounds: {stage} | {name} | {} | ns {} | ratio {}",
                    k.level(),
                    list(&ns[i], 1),
                    list(&ratio[i], 3)
                );
                println!(
                    "| {stage} | {name} | {} | {:.1} | {:.3} |",
                    k.level(),
                    median(&mut ns[i]),
                    median(&mut ratio[i])
                );
            }
        }
        let probes = probe_list(&pages, nprobes, 0x5EE4);
        for (stage, res) in [
            (
                "K2 seek (per search)",
                time_probes(&format!("K2 seek | {name}"), &pages, &probes, &|v, k| {
                    v.seek(k)
                }),
            ),
            (
                "K3 get (per search)",
                time_probes(&format!("K3 get | {name}"), &pages, &probes, &|v, k| {
                    v.get(k, MAX_SEQ).unwrap_or(0)
                }),
            ),
        ] {
            for (i, k) in lv.iter().enumerate() {
                println!(
                    "| {stage} | {name} | {} | {:.1} | {:.3} |",
                    k.level(),
                    res[i].0,
                    res[i].1
                );
            }
        }
    }
}

#[test]
#[ignore = "experiment T1: run with approval, release, on a RAM disk"]
fn t1_tie_min_fill_search_cost() {
    let nprobes = env_count("GLUON_G2_BENCH_PROBES", 200_000) as usize;
    let lv = levels();
    println!("T1: shape 3, 100 B values, C = 0; cached key pages; ns per in-page search");
    println!(
        "| keys per entity | tie_min_fill | level | key pages | longest head tie | get ns | seek ns |"
    );
    println!("|---:|---:|---|---:|---:|---:|---:|");
    let mut kill = Vec::new();
    for per in [16u64, 32, 64] {
        let m = entity_model(per, 32_768 / per, 100);
        let mut seek_at: Vec<[f64; 3]> = vec![[0.0; 3]; lv.len()];
        for (ti, tie) in [0u8, 75, 100].into_iter().enumerate() {
            let c = cfg(0, 0, tie, 128, 2);
            let r = build(&m, &c, "t1");
            let pages = pages_with_keys(&r, &c, "t1");
            let longest = pages
                .iter()
                .map(|(kp, _)| longest_head_tie(&kp.page))
                .max()
                .unwrap_or(0);
            let probes = probe_list(&pages, nprobes, 0x71 + per);
            let gets = time_probes(
                &format!("T1 get | {per} per entity | tie {tie}"),
                &pages,
                &probes,
                &|v, k| v.get(k, MAX_SEQ).unwrap_or(0),
            );
            let seeks = time_probes(
                &format!("T1 seek | {per} per entity | tie {tie}"),
                &pages,
                &probes,
                &|v, k| v.seek(k),
            );
            for (i, k) in lv.iter().enumerate() {
                seek_at[i][ti] = seeks[i].0;
                println!(
                    "| {per} | {tie} | {} | {} | {longest} | {:.1} | {:.1} |",
                    k.level(),
                    pages.len(),
                    gets[i].0,
                    seeks[i].0
                );
            }
        }
        for (i, k) in lv.iter().enumerate() {
            let ratio = seek_at[i][1] / seek_at[i][0];
            println!(
                "T1 {per} per entity, level {}: seek at 75 / seek at 0 = {ratio:.3}",
                k.level()
            );
            if ratio > 1.5 {
                kill.push(format!("{per} per entity at {}: {ratio:.3}", k.level()));
            }
        }
    }
    if kill.is_empty() {
        println!("T1 kill line (seeks at 75 over 1.5x those at 0): not crossed");
    } else {
        println!("T1 KILL LINE CROSSED: {kill:?}");
    }
}

#[test]
#[ignore = "experiment (acceptance 8): run with approval, release, on a RAM disk"]
fn runvalue_fast_path_question() {
    let nprobes = env_count("GLUON_G2_BENCH_PROBES", 200_000) as usize;
    let lv = levels();
    // Key-only pages at C = 0 with non-empty values: every kind RunValue.
    let m = random_model(2, Shape::Random16, 20_000, 0, 0, false);
    let mut all_run = Model::default();
    for e in m.entries() {
        if e.kind == Kind::Value && !e.value.is_empty() {
            all_run.put(&e.key, e.seq, e.kind, &e.value);
        }
    }
    let c = cfg_co(0, 0);
    let r = build(&all_run, &c, "all run");
    let pages = pages_with_keys(&r, &c, "all run");
    let share = pages
        .iter()
        .filter(|(kp, _)| {
            decoded(kp)
                .entries()
                .iter()
                .all(|e| e.kind == ValueKind::Run)
        })
        .count() as f64
        / pages.len() as f64;
    println!(
        "RunValue question: {} key pages, {:.1}% all RunValue",
        pages.len(),
        100.0 * share
    );
    let probes = probe_list(&pages, nprobes, 0x8);
    // The engine path: K3 then the value's location.
    let res = time_probes(
        "K3 get + value | all RunValue",
        &pages,
        &probes,
        &|v, k| match v.get(k, MAX_SEQ).map(|i| v.value(i)) {
            Some(ValueLoc::Run { end, .. }) => end as usize,
            _ => 0,
        },
    );
    for (i, k) in lv.iter().enumerate() {
        println!(
            "K3 get + value, level {}: {:.1} ns ({:.3} of scalar)",
            k.level(),
            res[i].0,
            res[i].1
        );
    }
    // Model of the step the fast path changes, on the page bytes: the value
    // location of entry i with the kind test (decode the kinds byte, branch
    // on the code) and without it (the page is all RunValue: read rend).
    let raw: Vec<(PageBuf, Hdr)> = pages
        .iter()
        .map(|(kp, _)| (kp.page, hdr(&kp.page)))
        .collect();
    let picks: Vec<(usize, usize)> = probes.iter().map(|&(p, i)| (p, i % raw[p].1.n)).collect();
    let mut with_test = Vec::new();
    let mut without = Vec::new();
    let mut step_ratio = Vec::new();
    for round in 0..rounds() {
        let t = Instant::now();
        let mut acc = 0u64;
        for &(p, i) in &picks {
            let (b, h) = &raw[p];
            let kind = b[kinds_at(i)] & 7;
            let start = if i == 0 {
                0
            } else {
                le32(b, h.rend_off + 4 * (i - 1))
            };
            acc = acc.wrapping_add(match kind {
                4 => u64::from(le32(b, h.rend_off + 4 * i) - start),
                0 => le16(b, h.vend_off + 2 * i) as u64,
                _ => 0,
            });
        }
        black_box(acc);
        let a = t.elapsed().as_nanos() as f64 / picks.len() as f64;
        let t = Instant::now();
        let mut acc = 0u64;
        for &(p, i) in &picks {
            let (b, h) = &raw[p];
            let start = if i == 0 {
                0
            } else {
                le32(b, h.rend_off + 4 * (i - 1))
            };
            acc = acc.wrapping_add(u64::from(le32(b, h.rend_off + 4 * i) - start));
        }
        black_box(acc);
        let z = t.elapsed().as_nanos() as f64 / picks.len() as f64;
        if round > 0 {
            with_test.push(a);
            without.push(z);
            step_ratio.push(z / a);
        }
    }
    println!(
        "rounds: K3 value step (model) | with the kind test ns {} | fast path ns {} | ratio fast/with {}",
        list(&with_test, 2),
        list(&without, 2),
        list(&step_ratio, 3)
    );
    println!(
        "K3 value step (model): with the kind test {:.2} ns, all-RunValue fast path {:.2} ns",
        median(&mut with_test),
        median(&mut without)
    );
    // K7's mask step alone (model): kinds to a tombstone mask per group of
    // 16 with match16 on the codes, against the fast path (all RunValue: no
    // tombstone, the mask is 0).
    for &k in &lv {
        let mut with_mask = Vec::new();
        for round in 0..rounds() {
            let t = Instant::now();
            let mut acc = 0u32;
            for _ in 0..50 {
                for (b, h) in &raw {
                    for g in 0..h.n.div_ceil(16) {
                        let at = 0x80 + 128 * g + 0x70;
                        let mut codes = [0u8; 16];
                        for (j, c) in codes.iter_mut().enumerate() {
                            *c = b[at + j] & 7;
                        }
                        acc = acc.wrapping_add(u32::from(k.match16_u8(&codes, 1)));
                    }
                }
            }
            black_box(acc);
            if round > 0 {
                with_mask.push(t.elapsed().as_nanos() as f64 / (50 * raw.len()) as f64);
            }
        }
        println!(
            "rounds: K7 mask step (model) | {} | ns per page {}",
            k.level(),
            list(&with_mask, 1)
        );
        println!(
            "K7 mask step (model), level {}: {:.1} ns per page with the kinds mask; 0 with the all-RunValue fast path",
            k.level(),
            median(&mut with_mask)
        );
    }
}

/// A random array of `N` bytes from `rng`.
fn random_array<const N: usize>(rng: &mut SimRng) -> [u8; N] {
    let mut a = [0u8; N];
    for b in &mut a {
        *b = rng.next_u64() as u8;
    }
    a
}

/// One K1 cell: for each level, `kernel` against the `xxhash-rust` crate on
/// the same pages and seed, interleaved per round (the crate, then the level,
/// for each level, so drift hits both alike). Each timed pass hashes `iters`
/// pages, cycling through `pages`. Prints the median ns for both, the median
/// of the per-round ratios (kernel over crate) and every round's values.
fn k1_cell<const N: usize>(
    label: &str,
    pages: &[[u8; N]],
    seed: u64,
    rounds: usize,
    iters: usize,
    kernel: impl Fn(&Kernels, &[u8; N], u64) -> u64,
) {
    let lv = levels();
    // The arithmetic check: the kernel must return the crate's digest on
    // every page. Reported, not asserted: this harness never fails.
    for k in &lv {
        let bad = pages
            .iter()
            .filter(|p| kernel(k, p, seed) != xxhash_rust::xxh3::xxh3_64_with_seed(&p[..], seed))
            .count();
        if bad != 0 {
            println!(
                "WARNING: {label} level {}: {bad} of {} pages hash differently from xxhash-rust; the timings below compare unlike work",
                k.level(),
                pages.len()
            );
        }
    }
    let mut crate_ns: Vec<Vec<f64>> = vec![Vec::new(); lv.len()];
    let mut kern_ns: Vec<Vec<f64>> = vec![Vec::new(); lv.len()];
    let mut ratio: Vec<Vec<f64>> = vec![Vec::new(); lv.len()];
    for round in 0..rounds {
        for (i, k) in lv.iter().enumerate() {
            let seed = black_box(seed);
            let t = Instant::now();
            let mut acc = 0u64;
            for j in 0..iters {
                let p = black_box(&pages[j % pages.len()]);
                acc ^= black_box(xxhash_rust::xxh3::xxh3_64_with_seed(&p[..], seed));
            }
            black_box(acc);
            let c = t.elapsed().as_nanos() as f64 / iters as f64;
            let t = Instant::now();
            let mut acc = 0u64;
            for j in 0..iters {
                let p = black_box(&pages[j % pages.len()]);
                acc ^= black_box(kernel(k, p, seed));
            }
            black_box(acc);
            let n = t.elapsed().as_nanos() as f64 / iters as f64;
            if round > 0 {
                crate_ns[i].push(c);
                kern_ns[i].push(n);
                ratio[i].push(n / c);
            }
        }
    }
    for (i, k) in lv.iter().enumerate() {
        // Per-round values in round order, before `median` sorts them.
        println!(
            "rounds: {label} | {} | crate ns {} | K1 ns {} | ratio {}",
            k.level(),
            list(&crate_ns[i], 1),
            list(&kern_ns[i], 1),
            list(&ratio[i], 3)
        );
        println!(
            "| {label} | {} | {:.1} | {:.1} | {:.3} |",
            k.level(),
            median(&mut crate_ns[i]),
            median(&mut kern_ns[i]),
            median(&mut ratio[i])
        );
    }
}

/// K1 (`xxh3_4096` and `xxh3_4088`) at each level against
/// `xxhash_rust::xxh3::xxh3_64_with_seed` on the same random pages, with a
/// non-zero seed. A report: no bound, and it does not fail (a digest
/// mismatch is printed as a WARNING).
#[test]
#[ignore = "benchmark: run with approval, release, on a RAM disk"]
fn k1_against_xxhash_rust_ns() {
    let rounds = rounds();
    let iters = env_count("GLUON_G2_BENCH_ITERS", 20_000) as usize;
    let seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rng = SimRng::new(0xBE7C_0001);
    let pages: Vec<[u8; PAGE_LEN]> = (0..16).map(|_| random_array(&mut rng)).collect();
    // The same bytes, cut to the checksummed 4,088.
    let pages88: Vec<[u8; CHECKSUM_LEN]> = pages
        .iter()
        .map(|p| p[..CHECKSUM_LEN].try_into().expect("4,088 bytes"))
        .collect();
    println!(
        "K1 against xxhash-rust: {} random pages, seed {seed:#x}, {iters} hashes per timed pass, ns per hash",
        pages.len()
    );
    println!(
        "| size | level | crate ns (median) | K1 ns (median) | K1 / crate (median of rounds) |"
    );
    println!("|---|---|---:|---:|---:|");
    k1_cell("4096 B", &pages, seed, rounds, iters, |k, p, s| {
        k.xxh3_4096(p, s)
    });
    k1_cell("4088 B", &pages88, seed, rounds, iters, |k, p, s| {
        k.xxh3_4088(p, s)
    });
}
