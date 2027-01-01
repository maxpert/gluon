//! `get` and `get_at` against a model.
//!
//! - `engine_get_and_get_at_follow_the_model`: a store under random
//!   puts, deletes, flushes and compactions, snapshots held across them, the
//!   cache off, at 64 pages (evicting all the time) or at 8 MiB, by the seed;
//!   `get` and `get_at` against the model (each snapshot against the model as it
//!   was) along the way, at the end, after `compact_all`, and after a reopen.
//! - `differential_in_this_process_mode`: a few seeds of it, run again
//!   by [`prefetch_off_and_scalar_simd_children`] in child
//!   processes with `GLUON_PREFETCH=0` and `GLUON_SIMD=scalar` (each read once per process).
//!
//! Seeds: `GLUON_G5_SEEDS` (default 20), `GLUON_G5_SEED` replays one; every
//! failure names its seed.

mod g3c_util;
mod g4_util;
mod g5_util;

use std::collections::BTreeMap;
use std::process::Command;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Options, Snapshot};

use g3c_util::Model;
use g4_util::PAGE_COST;
use g5_util::{g5_seeds, knob};

// ---------------------------------------------------------------------------
// Engine level

const LENS: [usize; 12] = [
    0, 1, 100, 100, 500, 700, 1_500, 1_500, 3_000, 5_000, 9_000, 600,
];

fn engine_opts(cache: u64) -> Options {
    let mut o = Options::plain();
    o.memtable_bytes = 256 << 10;
    o.max_imms = 1;
    o.table_bytes = 512 << 10;
    o.level_base_bytes = 2 << 20;
    o.l0_compaction_trigger = 3;
    o.l0_stop_trigger = 64;
    o.background = Background::Inline;
    o.block_cache_bytes = cache;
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
    let cache = [0u64, 64 * PAGE_COST, 8 << 20][(seed % 3) as usize];
    let ctx0 = format!("seed {seed}: cache {cache} B");
    let mut rng = SimRng::new(seed ^ 0x0044_AE16_0000);
    let sim = SimFs::new();
    let db = Db::open(Arc::new(sim.clone()), g3c_util::dir(), engine_opts(cache))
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
    let db = Db::open(Arc::new(sim), g3c_util::dir(), engine_opts(cache))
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
// Modes: GLUON_PREFETCH=0, GLUON_SIMD=scalar

/// A few seeds of the differential in this process's mode (whatever its
/// `GLUON_PREFETCH` and `GLUON_SIMD`).
#[test]
fn differential_in_this_process_mode() {
    let n = knob("GLUON_G5_MODE_SEEDS", 3);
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
fn prefetch_off_and_scalar_simd_children() {
    for env in [
        &[("GLUON_PREFETCH", "0")][..],
        &[("GLUON_SIMD", "scalar")][..],
    ] {
        run_child("differential_in_this_process_mode", env);
    }
}
