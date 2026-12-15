//! Slice 048b, acceptance §4.1: **reverse equals reversed forward**, the
//! core oracle (`the design notes`).
//!
//! Each seed builds a random store by puts, deletes, batches, flushes,
//! compactions (`compact`, `compact_all`, `Manual` steps), memtable
//! switches (a 32 KiB memtable) and live snapshots. At checkpoints (every
//! [`CHECK_EVERY`] ops and at the end), at the latest seq and at every
//! live snapshot, over random bounds `[lo, hi)` (and none):
//!
//! - `seek_to_last` then `prev` to the end, reversed, equals
//!   `seek_to_first` then `next` to the end, and both equal the
//!   `BTreeMap` model;
//! - `seek_for_prev(k)` then `prev` to the end, reversed, equals the
//!   forward walk's pairs `<= k`, and `seek(k)` then `next` to the end
//!   equals its pairs `>= k`, for random probes `k` (present, absent,
//!   below and above the bounds).
//!
//! Variations, drawn per seed: `Inline` or `Manual`; the block cache off,
//! 8 MiB or 8 pages; the 048a key universe (key lengths 0..=24 and
//! 1,024, 8- and 16-byte prefix ties, `FF` runs); a hot key written
//! hundreds of times under a snapshot, so its versions span key pages;
//! tombstones at every level (deletes before flushes and compactions);
//! inline, run and `LargeValue` values (65,537 B). `GLUON_SIMD=scalar` runs
//! in a child process ([`scalar_simd_child`]); this process runs the
//! native level.
//!
//! Seeds: `GLUON_REV_DIFF_SEEDS` (default 50; Medium 1,000),
//! `GLUON_REV_DIFF_SEED=n` replays one. A failure names its seed.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rev_diff`.

mod bg_util;
mod iter_util;
mod rdel_e2e_util;
mod rev_util;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::Command;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, IterOptions, Options, Snapshot, WriteBatch};

use bg_util::{panic_text, seeds};
use iter_util::*;
use rev_util::*;

const OPS: u64 = 600;
const CHECK_EVERY: u64 = 150;
const MAX_SNAPSHOTS: usize = 4;
/// Bounds drawn per seq at a checkpoint (besides no bounds).
const BOUNDS_PER_SEQ: usize = 2;
/// Probes per iterator at a checkpoint.
const PROBES: usize = 4;

fn for_each_seed(default: u64, f: impl Fn(u64)) {
    for seed in seeds("GLUON_REV_DIFF_SEEDS", "GLUON_REV_DIFF_SEED", default) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            panic!(
                "seed {seed} failed (replay with GLUON_REV_DIFF_SEED={seed}): {}",
                panic_text(&*p)
            );
        }
    }
}

fn options(seed: u64, rng: &mut SimRng) -> (Options, Background, u64) {
    let mode = if seed.is_multiple_of(2) {
        Background::Inline
    } else {
        Background::Manual
    };
    let cache = [0u64, 8 << 20, 8 * 4096][(seed / 2 % 3) as usize];
    let mut o = pin_opts(mode);
    o.memtable_bytes = 32 << 10;
    o.table_bytes = 64 << 10;
    o.l0_compaction_trigger = 2 + rng.below(3) as usize;
    o.level_base_bytes = 128 << 10;
    o.level_multiplier = 4;
    o.block_cache_bytes = cache;
    o.max_imms = 2;
    o.l0_stop_trigger = 64;
    (o, mode, cache)
}

/// The checks of one checkpoint (see the module docs).
fn checkpoint(
    db: &Db,
    vm: &VModel,
    last: Seq,
    snaps: &[Snapshot],
    u: &[Vec<u8>],
    rng: &mut SimRng,
    ctx: &str,
) {
    let mut reads: Vec<(Seq, Option<&Snapshot>)> = vec![(last, None)];
    reads.extend(snaps.iter().map(|s| (s.seq(), Some(s))));
    for (seq, snap) in reads {
        let mut all_bounds = vec![(None, None)];
        for _ in 0..BOUNDS_PER_SEQ {
            all_bounds.push(rand_bounds(rng, u));
        }
        for (lo, hi) in all_bounds {
            let ctx = format!(
                "{ctx}, seq {seq}{}, bounds [{}, {})",
                if snap.is_some() { " (snapshot)" } else { "" },
                lo.as_deref().map_or_else(|| "-".to_owned(), show),
                hi.as_deref().map_or_else(|| "-".to_owned(), show)
            );
            let want = bounded(vm, seq, lo.as_deref(), hi.as_deref());
            let mut io = IterOptions::default();
            if let Some(s) = snap {
                io = io.snapshot(s);
            }
            if let Some(l) = &lo {
                io = io.lower_bound(l);
            }
            if let Some(h) = &hi {
                io = io.upper_bound(h);
            }
            let mut it = db
                .iter(io)
                .unwrap_or_else(|e| panic!("{ctx}: Db::iter: {e}"));
            let fwd = walk_all(&mut it).unwrap_or_else(|e| panic!("{ctx}: forward walk: {e}"));
            let rev = walk_rev_all(&mut it).unwrap_or_else(|e| panic!("{ctx}: reverse walk: {e}"));
            assert_pairs(&fwd, &want, &format!("{ctx}: forward against the model"));
            assert_pairs(
                &reversed(&rev),
                &fwd,
                &format!("{ctx}: reverse reversed against forward"),
            );
            for _ in 0..PROBES {
                let k = probe(rng, u);
                let pctx = format!("{ctx}, probe {}", show(&k));
                it.seek_for_prev(&k)
                    .unwrap_or_else(|e| panic!("{pctx}: seek_for_prev: {e}"));
                let rev = rest_rev(&mut it).unwrap_or_else(|e| panic!("{pctx}: prev: {e}"));
                let le: Pairs = fwd.iter().filter(|(fk, _)| *fk <= k).cloned().collect();
                assert_pairs(
                    &reversed(&rev),
                    &le,
                    &format!("{pctx}: seek_for_prev then prev, reversed"),
                );
                it.seek(&k).unwrap_or_else(|e| panic!("{pctx}: seek: {e}"));
                let fwd_k = rest(&mut it).unwrap_or_else(|e| panic!("{pctx}: next: {e}"));
                let ge: Pairs = fwd.iter().filter(|(fk, _)| *fk >= k).cloned().collect();
                assert_pairs(&fwd_k, &ge, &format!("{pctx}: seek then next"));
            }
        }
    }
}

fn run_seed(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0x048B_D1FF);
    let (o, mode, cache) = options(seed, &mut rng);
    let u = universe(&mut rng);
    let sim = SimFs::new();
    let db = open_on(Arc::new(sim.clone()), &o, &format!("seed {seed}"));
    let mut vm = VModel::default();
    let mut last: Seq = 0;
    let mut snaps: Vec<Snapshot> = Vec::new();
    let key = |rng: &mut SimRng| u[rng.below(u.len() as u64) as usize].clone();
    for op in 0..OPS {
        let ctx = format!("seed {seed} ({mode:?}, cache {cache}), op {op}");
        if mode == Background::Manual && db.shape().imms >= 1 {
            drain(&db, &ctx);
        }
        match rng.below(100) {
            0..=39 => {
                let (k, v) = (key(&mut rng), rand_value(&mut rng));
                last = db.put(&k, &v).unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
                vm.put(&k, &v, last);
            }
            40..=54 => {
                let k = key(&mut rng);
                last = db
                    .delete(&k)
                    .unwrap_or_else(|e| panic!("{ctx}: delete: {e}"));
                vm.del(&k, last);
            }
            55..=61 => {
                let mut b = WriteBatch::new();
                let mut ops = Vec::new();
                for _ in 0..1 + rng.below(8) {
                    let k = key(&mut rng);
                    if rng.chance(1, 4) {
                        b.delete(&k);
                        ops.push((k, None));
                    } else {
                        let v = rand_value(&mut rng);
                        b.put(&k, &v);
                        ops.push((k, Some(v)));
                    }
                }
                last = db
                    .write(&b, false)
                    .unwrap_or_else(|e| panic!("{ctx}: batch: {e}"));
                let first = last + 1 - ops.len() as u64;
                for (i, (k, v)) in ops.iter().enumerate() {
                    match v {
                        Some(v) => vm.put(k, v, first + i as u64),
                        None => vm.del(k, first + i as u64),
                    }
                }
            }
            62..=63 => {
                // The hot key under a snapshot: its versions span key pages,
                // the newest sometimes a tombstone.
                if snaps.len() < MAX_SNAPSHOTS {
                    snaps.push(db.snapshot());
                }
                for i in 0..300 {
                    let v = format!("hot-{op}-{i:04}").into_bytes();
                    last = db.put(&hot_key(), &v).unwrap();
                    vm.put(&hot_key(), &v, last);
                    if mode == Background::Manual && db.shape().imms >= 1 {
                        drain(&db, &ctx);
                    }
                }
                if rng.chance(1, 3) {
                    last = db.delete(&hot_key()).unwrap();
                    vm.del(&hot_key(), last);
                }
                db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
            }
            64..=71 => db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}")),
            72..=76 => db
                .compact()
                .unwrap_or_else(|e| panic!("{ctx}: compact: {e}")),
            77..=78 => db
                .compact_all()
                .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}")),
            79..=82 => {
                if mode == Background::Manual {
                    drain(&db, &ctx);
                }
            }
            83..=88 => {
                if snaps.len() < MAX_SNAPSHOTS {
                    snaps.push(db.snapshot());
                }
            }
            _ => {
                if !snaps.is_empty() {
                    let i = rng.below(snaps.len() as u64) as usize;
                    snaps.swap_remove(i);
                }
            }
        }
        if (op + 1) % CHECK_EVERY == 0 {
            checkpoint(&db, &vm, last, &snaps, &u, &mut rng, &ctx);
        }
    }
    drop(snaps);
    db.close().unwrap();
}

/// The oracle in this process's SIMD level (native unless `GLUON_SIMD`
/// says otherwise).
#[test]
fn reverse_equals_reversed_forward() {
    for_each_seed(50, run_seed);
}

/// Runs [`reverse_equals_reversed_forward`] in a child process with
/// `GLUON_SIMD=scalar`, at 10 seeds (`GLUON_REV_DIFF_CHILD_SEEDS`).
#[test]
fn scalar_simd_child() {
    if std::env::var("GLUON_SIMD").is_ok() {
        return; // Already a child (or a run pinned to one level).
    }
    let n = std::env::var("GLUON_REV_DIFF_CHILD_SEEDS").unwrap_or_else(|_| "10".into());
    let exe = std::env::current_exe().unwrap();
    let out = Command::new(exe)
        .args([
            "reverse_equals_reversed_forward",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("GLUON_SIMD", "scalar")
        .env("GLUON_REV_DIFF_SEEDS", &n)
        .env_remove("GLUON_REV_DIFF_SEED")
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && text.contains("1 passed"),
        "the GLUON_SIMD=scalar child failed ({}):\n{text}",
        out.status
    );
}

// ---------------------------------------------------------------------------
// Slice 049d §4.2: range deletes (new function only; the workload lives in
// `rdel_e2e_util::iters`).

/// §4.2 and §5.6: with range deletes, whole reverse walks equal reversed
/// forward walks and the model, at the latest sequence and every live
/// snapshot, with random bounds; and random walks with direction
/// switches. Seeds as [`reverse_equals_reversed_forward`].
#[test]
fn reverse_equals_reversed_forward_with_range_deletes() {
    for_each_seed(50, rdel_e2e_util::iters::reverse_walks);
}
