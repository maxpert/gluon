//! Slice 034 (G1), acceptance 9: speed. A targeted microbenchmark, `GB2`
//! against `GB1`, interleaved A/B. It reports and sets no bound (G2 makes
//! the kernels fast). `#[ignore]`: run it with approval, release, on a RAM
//! disk, with nothing else heavy running:
//!
//! ```sh
//! GLUON_RUN_APPROVAL=<token> scripts/heavy cargo test -p gluon-storage --release \
//!     --test g1_bench -- --ignored --nocapture
//! ```
//!
//! **What is timed**, per value length in {16, 100, 512, 1,536} B, 16-byte
//! random keys, one version per key, `GLUON_G1_BENCH_ENTRIES` entries
//! (default 200,000), `C` = 512 (`O` = 0, the other writer numbers at their
//! defaults):
//! - *build*: `GB2`, `GroupBuilder::add` for every entry and `finish`;
//!   `GB1`, M0's `BlockBuilder` cut the way `TableBuilder` cuts a block
//!   (4,096-byte target here, a page, and at most `BLOCK_MAX_ENTRIES`), with
//!   `finish` per block.
//! - *parse*: `GB2`, `parse_key_page` of every key page plus
//!   `verify_run_page` of each of its run pages, and reading every entry
//!   from `entries()`; `GB1`, `BlockReader::parse` of every block, XXH3-64
//!   of its bytes (the block checksum the table layer verifies), and
//!   `entry(i)` for every entry.
//!
//! Rounds alternate `GB2` and `GB1` (`GLUON_G1_BENCH_ROUNDS`, default 7, the
//! first one a warm-up), so drift hits both alike; the report gives the
//! median and the min, in ns per entry. Allocation and the large region
//! are out of the picture: no value here is large.

mod g1_util;

use std::hint::black_box;
use std::time::Instant;

use g1_util::*;
use gluon_storage::testing::{BLOCK_MAX_ENTRIES, BlockBuilder, BlockReader};

/// `GB1`'s block target in this benchmark: one page.
const GB1_BLOCK_BYTES: usize = 4096;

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

fn gb2_build(es: &[(Vec<u8>, Seq, Vec<u8>)]) -> GroupRegion {
    let mut b = GroupBuilder::new(cfg_co(512, 0), ID).expect("new");
    for (k, s, v) in es {
        b.add(k, *s, Kind::Value, v).expect("add");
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

fn gb2_parse(r: &GroupRegion, ctx: &TableContext) -> usize {
    let mut n = 0usize;
    let mut p = 0usize;
    while p < r.group_pages as usize {
        let kp = parse_key_page(&r.pages[p], p as u32, ctx).expect("parse_key_page");
        for j in 0..kp.run_pages() {
            kp.verify_run_page(j, &r.pages[p + 1 + j as usize])
                .expect("verify_run_page");
        }
        for e in kp.entries() {
            black_box(e);
            n += 1;
        }
        p += 1 + kp.run_pages() as usize;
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

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

#[test]
#[ignore = "benchmark: run with approval, release, on a RAM disk"]
fn gb2_against_gb1_build_and_parse_ns_per_entry() {
    let n = env_count("GLUON_G1_BENCH_ENTRIES", 200_000) as usize;
    let rounds = env_count("GLUON_G1_BENCH_ROUNDS", 7).max(2) as usize;
    println!(
        "| value B | entries | GB2 build | GB1 build | GB2 parse | GB1 parse | GB2 pages | GB1 blocks |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|");
    for len in [16usize, 100, 512, 1536] {
        let es = entries(len, n);
        let n = es.len() as f64;
        let (mut b2, mut b1, mut p2, mut p1) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut region = None;
        let mut blocks = Vec::new();
        for round in 0..rounds {
            let t = Instant::now();
            let r = black_box(gb2_build(&es));
            let d2 = t.elapsed().as_nanos() as f64 / n;
            let t = Instant::now();
            let bl = black_box(gb1_build(&es));
            let d1 = t.elapsed().as_nanos() as f64 / n;
            let c = cfg_co(512, 0);
            let ctx = ctx_of(&r, &c, ID);
            let t = Instant::now();
            assert_eq!(gb2_parse(&r, &ctx), es.len(), "GB2 entries");
            let q2 = t.elapsed().as_nanos() as f64 / n;
            let t = Instant::now();
            assert_eq!(gb1_parse(&bl), es.len(), "GB1 entries");
            let q1 = t.elapsed().as_nanos() as f64 / n;
            if round > 0 {
                b2.push(d2);
                b1.push(d1);
                p2.push(q2);
                p1.push(q1);
            }
            region = Some(r);
            blocks = bl;
        }
        let r = region.expect("a round ran");
        let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "| {len} | {} | {:.1} ({:.1}) | {:.1} ({:.1}) | {:.1} ({:.1}) | {:.1} ({:.1}) | {} | {} |",
            es.len(),
            median(&mut b2.clone()),
            min(&b2),
            median(&mut b1.clone()),
            min(&b1),
            median(&mut p2.clone()),
            min(&p2),
            median(&mut p1.clone()),
            min(&p1),
            r.group_pages + r.large_pages,
            blocks.len()
        );
    }
    println!("ns per entry, median (min) of the timed rounds.");
}
