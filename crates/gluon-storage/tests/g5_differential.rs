//! Slice 044a, acceptance 2 (`get` and `get_at`): **differentials against
//! the model, at `g` = 0, 1 and 4.**
//!
//! - `table_gets_follow_the_model_and_the_rule_on_random_tables`: random
//!   tables (`g5_util::random_fixture`: random `C`, `O`, `S`, `R`; keys of
//!   16 bytes, `FF` bytes, the empty key and 1,024-byte keys; duplicates as
//!   versions, dozens for some keys, so a key's versions span key pages;
//!   tombstones; empty, inline, run (one, two, 16 and 17 pages) and large
//!   values) read by `get_value_gap` at random snapshots, on cache states
//!   that change between gets (cleared, pages evicted, pages put in), each
//!   `get` checked against the model and, exactly, against
//!   `g5_util::expect_get` (reads, admitted pages, verifications). Gaps 0,
//!   1, 2 and 4 exactly, and 63 for values only.
//! - `engine_get_and_get_at_follow_the_model`: a store under random
//!   puts, deletes, flushes and compactions, snapshots held across them, the
//!   cache off, at 64 pages (evicting all the time) or at 8 MiB; `get` and
//!   `get_at` against the model (each snapshot against the model as it was)
//!   along the way, at the end, after `compact_all`, and after a reopen.
//!   Each seed takes its gap from `GAPS`, its cache and `C` (512 or 0) from
//!   the seed.
//! - `differential_in_this_process_mode`: a few seeds of both, run again
//!   by [`prefetch_off_scalar_simd_and_burst_cap_children`] in child
//!   processes with `GLUON_PREFETCH=0`, `GLUON_SIMD=scalar` and
//!   `GLUON_BURST_CAP=3584` (each read once per process).
//!
//! Seeds: `GLUON_G5_SEEDS` (default 20), `GLUON_G5_SEED` replays one; every
//! failure names its seed.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;

use std::collections::BTreeMap;
use std::process::Command;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::{MAX_SEQ, Seq};
use gluon_storage::{Db, Options, Snapshot};

use g3c_util::Model;
use g3d_util::PageClass2;
use g4_util::PAGE_COST;
use g5_util::*;

// ---------------------------------------------------------------------------
// Table level

/// Gets per gap per seed.
fn table_ops() -> u64 {
    knob("GLUON_G5_TABLE_OPS", 160)
}

fn table_seed(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0x0044_A5EE_D000);
    let fx = random_fixture(&mut rng, &format!("seed {seed}"));
    let donor = fx.donor();
    let pages: Vec<(u32, PageClass2)> = donor.pages.keys().copied().collect();
    let absent = absent_keys(&fx, &mut rng, 40);
    let max_seq = fx.entries.iter().map(|e| e.seq).max().unwrap_or(1);
    for g in [0u8, 1, 2, 4, 63] {
        let mut cache = G5Cache::new();
        for i in 0..table_ops() {
            let ctx = format!("{}: gap {g}, get {i}", fx.name);
            // Move the cache state.
            match rng.below(12) {
                0 => cache.clear(),
                1 => {
                    let r: Vec<_> = cache.resident().into_iter().collect();
                    for _ in 0..1 + rng.below(4) {
                        if !r.is_empty() {
                            let k = r[rng.below(r.len() as u64) as usize];
                            cache.evict(k.0, k.1);
                        }
                    }
                }
                2 => {
                    let n = 1 + rng.below(6);
                    let pick: Vec<_> = (0..n)
                        .map(|_| pages[rng.below(pages.len() as u64) as usize])
                        .collect();
                    donor.seed(&mut cache, pick);
                }
                _ => {}
            }
            let (key, snap): (Vec<u8>, Seq) = if rng.below(5) == 0 && !absent.is_empty() {
                (
                    absent[rng.below(absent.len() as u64) as usize].clone(),
                    MAX_SEQ,
                )
            } else {
                let e = &fx.entries[rng.below(fx.entries.len() as u64) as usize];
                let snap = match rng.below(4) {
                    0 => MAX_SEQ,
                    1 => e.seq,
                    2 => e.seq.saturating_sub(1),
                    _ => rng.below(max_seq + 2),
                };
                (e.key.clone(), snap)
            };
            if g == 63 {
                let got = run_get(&fx, &mut cache, &key, snap, g, &ctx);
                assert!(
                    ok_or_corruption(&fx, &got, &key, snap, &ctx),
                    "{ctx}: {}: Corruption on an intact table",
                    show(&key)
                );
                continue;
            }
            check_get(&fx, &mut cache, &key, snap, g, &ctx);
        }
    }
}

#[test]
fn table_gets_follow_the_model_and_the_rule_on_random_tables() {
    for seed in g5_seeds(20) {
        table_seed(seed);
    }
}

// ---------------------------------------------------------------------------
// Engine level

const LENS: [usize; 12] = [
    0, 1, 100, 100, 500, 700, 1_500, 1_500, 3_000, 5_000, 9_000, 600,
];

fn engine_opts(g: u8, cache: u64, c: u32) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 256 << 10;
    o.max_imms = 1;
    o.table_bytes = 512 << 10;
    o.level_base_bytes = 2 << 20;
    o.l0_compaction_trigger = 3;
    o.l0_stop_trigger = 64;
    o.background = Background::Inline;
    o.block_cache_bytes = cache;
    o.inline_value_max = c;
    o.read_gap_pages = g;
    o
}

/// Checks `get` of `keys` against `m`, and `get_at` of `keys` at each
/// held snapshot against its model.
fn check_reads(db: &Db, m: &Model, snaps: &[(Snapshot, Model)], keys: &[Vec<u8>], ctx: &str) {
    g3c_util::check_gets(db, m, keys, &format!("{ctx}: get"));
    for (i, (s, sm)) in snaps.iter().enumerate() {
        g3c_util::check_gets_at(db, s, sm, keys, &format!("{ctx}: get_at snapshot {i}"));
    }
}

fn engine_seed(seed: u64, steps: u64) {
    let g = GAPS[(seed % 3) as usize];
    let cache = [0u64, 64 * PAGE_COST, 8 << 20][((seed / 3) % 3) as usize];
    let c = [512u32, 0][((seed / 9) % 2) as usize];
    let ctx0 = format!("seed {seed}: gap {g}, cache {cache} B, C {c}");
    let mut rng = SimRng::new(seed ^ 0x0044_AE16_0000);
    let sim = SimFs::new();
    let db = Db::open(
        Arc::new(sim.clone()),
        g3c_util::dir(),
        engine_opts(g, cache, c),
    )
    .unwrap_or_else(|e| panic!("{ctx0}: open: {e}"));
    let universe = g3c_util::universe(240);
    let hot: Vec<Vec<u8>> = (0..6)
        .map(|_| universe[rng.below(universe.len() as u64) as usize].clone())
        .collect();
    let mut m: Model = BTreeMap::new();
    let mut snaps: Vec<(Snapshot, Model)> = Vec::new();
    for step in 0..steps {
        let ctx = format!("{ctx0}: step {step}");
        let k = if rng.below(4) == 0 {
            hot[rng.below(hot.len() as u64) as usize].clone()
        } else {
            universe[rng.below(universe.len() as u64) as usize].clone()
        };
        match rng.below(100) {
            0..=69 => {
                let len = match rng.below(40) {
                    0 => 65_536,
                    1 => 70_000 + rng.below(5_000) as usize,
                    _ => LENS[rng.below(LENS.len() as u64) as usize],
                };
                let v = g3c_util::value(&k, step, len);
                db.put(&k, &v).unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
                m.insert(k, v);
            }
            70..=79 => {
                db.delete(&k)
                    .unwrap_or_else(|e| panic!("{ctx}: delete: {e}"));
                m.remove(&k);
            }
            80..=82 => {
                if snaps.len() == 4 {
                    snaps.remove(rng.below(4) as usize);
                }
                snaps.push((db.snapshot(), m.clone()));
            }
            83..=85 => db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}")),
            86 => db
                .compact()
                .unwrap_or_else(|e| panic!("{ctx}: compact: {e}")),
            _ => {
                let keys: Vec<Vec<u8>> = (0..12)
                    .map(|_| universe[rng.below(universe.len() as u64) as usize].clone())
                    .chain(hot.iter().cloned())
                    .collect();
                check_reads(&db, &m, &snaps, &keys, &ctx);
            }
        }
    }
    check_reads(&db, &m, &snaps, &universe, &format!("{ctx0}: end"));
    db.flush().unwrap();
    check_reads(&db, &m, &snaps, &universe, &format!("{ctx0}: after flush"));
    db.compact_all()
        .unwrap_or_else(|e| panic!("{ctx0}: compact_all: {e}"));
    check_reads(
        &db,
        &m,
        &snaps,
        &universe,
        &format!("{ctx0}: after compact_all"),
    );
    snaps.clear();
    db.close().unwrap();
    let db = Db::open(Arc::new(sim), g3c_util::dir(), engine_opts(g, cache, c))
        .unwrap_or_else(|e| panic!("{ctx0}: reopen: {e}"));
    check_reads(&db, &m, &[], &universe, &format!("{ctx0}: reopened"));
    db.close().unwrap();
}

#[test]
fn engine_get_and_get_at_follow_the_model() {
    for seed in g5_seeds(20) {
        engine_seed(seed, knob("GLUON_G5_ENGINE_STEPS", 1_500));
    }
}

// ---------------------------------------------------------------------------
// Modes: GLUON_PREFETCH=0, GLUON_SIMD=scalar, GLUON_BURST_CAP

/// A few seeds of both differentials in this process's mode (whatever its
/// `GLUON_PREFETCH`, `GLUON_SIMD` and `GLUON_BURST_CAP`).
#[test]
fn differential_in_this_process_mode() {
    let n = knob("GLUON_G5_MODE_SEEDS", 3);
    for seed in 0..n {
        table_seed(1_000 + seed);
    }
    for seed in 0..2 * n {
        engine_seed(1_000 + seed, 600);
    }
}

/// Runs the test `name` of this binary in a child process with `env`.
fn run_child(name: &str, env: &[(&str, &str)]) {
    let exe = std::env::current_exe().unwrap();
    let mut cmd = Command::new(exe);
    cmd.args([name, "--exact", "--nocapture", "--test-threads=1"]);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && text.contains("1 passed"),
        "child `{name}` with {env:?} failed ({}):\n{text}",
        out.status
    );
}

#[test]
fn prefetch_off_scalar_simd_and_burst_cap_children() {
    for env in [
        &[("GLUON_PREFETCH", "0")][..],
        &[("GLUON_SIMD", "scalar")][..],
        &[("GLUON_BURST_CAP", "3584")][..],
    ] {
        run_child("differential_in_this_process_mode", env);
    }
}
