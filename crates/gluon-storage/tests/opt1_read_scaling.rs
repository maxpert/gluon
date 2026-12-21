//! Slice OPT1 speed proof for the packed read path (slice file, "Speed
//! items from CD review", items 2 and 3, and the maintainer's measured
//! context on `5dbd488`: packed dictionary gets serialise on locks, 689 /
//! 1,480 / 6,401 ns per get at 1 / 4 / 8 readers against the raw twin's
//! 506 / 608 / 791). **`#[ignore]`: the maintainer runs it with a
//! token**, release, on a RAM disk, nothing else heavy running.
//!
//! Stores (on `SimFs`, cached whole and warmed before timing, each opened
//! under its fixture's options with a 64 MiB block cache and the default
//! `compression.decoder_contexts`):
//!
//! - **packed:** `tests/cc_util`'s packed store with a dictionary
//!   (`Spec::new(Shape::L1, layout, true)`), runs and ILV (`max_back` 4);
//! - **raw twin:** the same entries with every value raw
//!   (`.twin(Twin::Raw)`).
//!
//! Both read the packed store's packed keys (`Fixture::packed_keys`), each
//! reader its own fixed xorshift order of `GLUON_OPT1_SCALING_GETS` gets
//! (default 100,000). Readers 1, 4 and 8 start together at a barrier; a
//! cell's ns per get is the mean over its readers of each reader's own
//! elapsed time over its gets (the per-get latency a reader sees). Cells
//! are interleaved: every round runs readers 1, 4, 8, and at each the two
//! stores, the order of the two alternating by round. `GLUON_OPT1_SCALING_ROUNDS`
//! rounds (default 3) after one warm-up round that is dropped; each row is
//! the median.
//!
//! Rows (printed like `ce_speed_bench`, before any bar is checked):
//!
//! - `opt1_read_scaling row: cell=packed_get layout=<l> readers=<r> ns=<ns per get>`
//! - `opt1_read_scaling row: cell=raw_twin_get layout=<l> readers=<r> ns=<ns per get>`
//! - `opt1_read_scaling row: cell=bar layout=<l> readers=<r> packed=<ns> limit=<ns> ok=<bool>`
//!
//! Bars, per layout:
//!
//! 1. **Scaling:** at 4 and at 8 readers, packed ≤ raw + 1.3 × (packed −
//!    raw at 1 reader): the decode's extra cost grows by at most 30% under
//!    contention.
//! 2. **No single-reader regression:** packed at 1 reader ≤ 1.02 × `main`'s,
//!    read from `GLUON_OPT1_MAIN_1R_NS_RUNS` and `GLUON_OPT1_MAIN_1R_NS_ILV4`
//!    (ns per get). A missing variable fails the bar (it is not skipped).
//!
//! **`main`'s number.** This file uses only APIs `5dbd488` has (`Db`,
//! `tests/cc_util`'s `packed_store`, `Spec`, `Twin`, `ilv4`), so it is
//! copied unchanged into a worktree at `5dbd488` and run there; its
//! `packed_get ... readers=1` rows are the two numbers (its bar 1 is
//! expected to fail there, and bar 2 with them unset; only the rows are
//! read):
//!
//! ```sh
//! git worktree add $ram/main-5dbd488 5dbd488
//! cp crates/gluon-storage/tests/opt1_read_scaling.rs $ram/main-5dbd488/crates/gluon-storage/tests/
//! cd $ram/main-5dbd488 && GLUON_RUN_APPROVAL=<token> scripts/heavy cargo test -p gluon-storage \
//!     --release --test opt1_read_scaling -- --ignored --nocapture --test-threads 1 \
//!     | grep 'cell=packed_get .* readers=1 '
//! ```
//!
//! Then on the slice's tree:
//!
//! ```sh
//! GLUON_OPT1_MAIN_1R_NS_RUNS=<ns> GLUON_OPT1_MAIN_1R_NS_ILV4=<ns> GLUON_RUN_APPROVAL=<token> \
//!     scripts/heavy cargo test -p gluon-storage --release --test opt1_read_scaling \
//!     -- --ignored --nocapture --test-threads 1
//! ```

mod audit_util;
mod cc_util;
mod verify_util;

use std::hint::black_box;
use std::sync::Barrier;
use std::time::Instant;

use gluon_storage::db::ValueLayout;
use gluon_storage::{Db, Options, budget};

use cc_util::{Fixture, Shape, Spec, Twin, ilv4, packed_store};

const READERS: [usize; 3] = [1, 4, 8];

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().map_or(d, |s| {
        s.trim().parse().unwrap_or_else(|_| panic!("{k}: {s:?}"))
    })
}

fn env_f64(k: &str) -> Option<f64> {
    std::env::var(k)
        .ok()
        .map(|s| s.trim().parse().unwrap_or_else(|_| panic!("{k}: {s:?}")))
}

/// Raises `o.memory_budget` (never lowers it) so the shares fit (as
/// `cd_speed_bench` does).
fn fit_budget(o: &mut Options) {
    let memtables = (o.memtable_bytes as u64) * (o.max_imms as u64 + 1);
    let need = memtables
        + o.block_cache_bytes
        + budget::background_reserve(o)
        + budget::decoder_pool_bytes(o)
        + budget::MIN_METADATA_BYTES;
    o.memory_budget = o.memory_budget.max(need);
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// A fixed xorshift sequence of `len` indices below `n`, one per `seed`.
fn order(n: usize, len: usize, seed: u64) -> Vec<usize> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        })
        .collect()
}

/// The fixture's store, cached whole, every key read twice (and checked).
fn open_warm(fx: &Fixture, keys: &[Vec<u8>]) -> Db {
    let mut o = fx.opts.clone();
    o.block_cache_bytes = 64 << 20;
    fit_budget(&mut o);
    let db = Db::open(fx.dyn_fs(), verify_util::dir(), o)
        .unwrap_or_else(|e| panic!("{}: open: {e}", fx.what()));
    for _ in 0..2 {
        for k in keys {
            let got = db
                .get(k)
                .unwrap_or_else(|e| panic!("{}: warm get: {e}", fx.what()));
            assert_eq!(
                got.as_ref(),
                fx.model[k].as_ref(),
                "{}: warm get of {}",
                fx.what(),
                cc_util::show(k)
            );
        }
    }
    db
}

/// ns per get: `orders.len()` readers started together, each its own
/// order; the mean of each reader's elapsed time over its gets.
fn time_readers(db: &Db, keys: &[Vec<u8>], orders: &[Vec<usize>]) -> f64 {
    let gate = Barrier::new(orders.len());
    let per: Vec<f64> = std::thread::scope(|s| {
        let hs: Vec<_> = orders
            .iter()
            .map(|ord| {
                let gate = &gate;
                s.spawn(move || {
                    gate.wait();
                    let t = Instant::now();
                    let mut sum = 0usize;
                    for &i in ord {
                        sum += db
                            .get(black_box(&keys[i]))
                            .expect("get")
                            .map_or(0, |v| v.len());
                    }
                    black_box(sum);
                    t.elapsed().as_nanos() as f64 / ord.len() as f64
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("reader")).collect()
    });
    per.iter().sum::<f64>() / per.len() as f64
}

#[test]
#[ignore = "speed proof: the maintainer runs it with a token"]
fn packed_get_scales_with_readers() {
    let gets = env_usize("GLUON_OPT1_SCALING_GETS", 100_000).max(1);
    let rounds = env_usize("GLUON_OPT1_SCALING_ROUNDS", 3).max(1);
    let mut bars = Vec::new();
    for (name, layout, main_var) in [
        ("runs", ValueLayout::Runs, "GLUON_OPT1_MAIN_1R_NS_RUNS"),
        ("ilv4", ilv4(), "GLUON_OPT1_MAIN_1R_NS_ILV4"),
    ] {
        let spec = Spec::new(Shape::L1, layout, true);
        let fx = packed_store(&spec);
        let tw = packed_store(&spec.clone().twin(Twin::Raw));
        assert_eq!(fx.model, tw.model, "{name}: the raw twin's entries");
        let keys = fx.packed_keys();
        assert!(!keys.is_empty(), "{name}: no packed key");
        let packed = open_warm(&fx, &keys);
        let raw = open_warm(&tw, &keys);
        let orders: Vec<Vec<Vec<usize>>> = READERS
            .iter()
            .map(|&r| (0..r as u64).map(|s| order(keys.len(), gets, s)).collect())
            .collect();
        // [reader index][0 packed, 1 raw] → samples.
        let mut ns = vec![[Vec::new(), Vec::new()]; READERS.len()];
        for round in 0..=rounds {
            for (ri, ords) in orders.iter().enumerate() {
                let first_raw = round % 2 == 1;
                for which in [first_raw as usize, !first_raw as usize] {
                    let db = if which == 0 { &packed } else { &raw };
                    let v = time_readers(db, &keys, ords);
                    if round > 0 {
                        ns[ri][which].push(v);
                    }
                }
            }
        }
        packed.close().expect("close packed");
        raw.close().expect("close raw twin");
        let med: Vec<[f64; 2]> = ns.iter_mut().map(|[p, r]| [median(p), median(r)]).collect();
        for (ri, &r) in READERS.iter().enumerate() {
            println!(
                "opt1_read_scaling row: cell=packed_get layout={name} readers={r} ns={:.1}",
                med[ri][0]
            );
            println!(
                "opt1_read_scaling row: cell=raw_twin_get layout={name} readers={r} ns={:.1}",
                med[ri][1]
            );
        }
        let extra1 = med[0][0] - med[0][1];
        for (ri, &r) in READERS.iter().enumerate().skip(1) {
            let limit = med[ri][1] + 1.3 * extra1;
            let ok = med[ri][0] <= limit;
            println!(
                "opt1_read_scaling row: cell=bar layout={name} readers={r} packed={:.1} \
                 limit={limit:.1} ok={ok}",
                med[ri][0]
            );
            if !ok {
                bars.push(format!(
                    "{name}, {r} readers: packed {:.1} ns > raw {:.1} + 1.3 × (packed − raw at 1 \
                     reader, {extra1:.1}) = {limit:.1}",
                    med[ri][0], med[ri][1]
                ));
            }
        }
        match env_f64(main_var) {
            Some(main) => {
                let limit = 1.02 * main;
                let ok = med[0][0] <= limit;
                println!(
                    "opt1_read_scaling row: cell=bar layout={name} readers=1 packed={:.1} \
                     limit={limit:.1} ok={ok}",
                    med[0][0]
                );
                if !ok {
                    bars.push(format!(
                        "{name}, 1 reader: packed {:.1} ns > 1.02 × main's {main:.1} = {limit:.1}",
                        med[0][0]
                    ));
                }
            }
            None => {
                println!(
                    "opt1_read_scaling row: cell=bar layout={name} readers=1 packed={:.1} \
                     limit=n/a ok=false",
                    med[0][0]
                );
                bars.push(format!(
                    "{name}, 1 reader: {main_var} (main's packed ns per get at 1 reader) is not \
                     set; the bar is not checked"
                ));
            }
        }
    }
    assert!(bars.is_empty(), "bars missed:\n{}", bars.join("\n"));
}
