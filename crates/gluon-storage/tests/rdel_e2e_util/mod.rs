//! Slice 049d (`the design notes`):
//! shared helpers for `tests/rdel_e2e_*.rs` and for the new functions in
//! `iter_diff`, `rev_diff`, the entry cache files and the crash suites.
//!
//! - [`model`]: the multi-version model of §4 (shares no code with
//!   `range_del`).
//! - [`check`]: every read path against the model: `get`, `get_at`,
//!   `multi_get`, `scan`, `scan_at`, and `DbIter` forward, reverse, with
//!   direction switches and every positioning call.
//! - [`ops`]: the seeded op generator (puts, deletes, range deletes
//!   bounded and unbounded, nested, touching, single-key, with an empty
//!   start).
//! - [`crash`]: a crash-cycle harness over `SimFs` (`PowerLoss` and
//!   `Process`) for the crash suites' new cases (§4.8), and
//!   [`crash_cases`], one case per suite.
//! - [`disk`]: what the store wrote (manifest records, sections, WAL
//!   files), read without the engine's read paths.
//! - [`ec`]: the entry cache cases (§4.3) and the thread gate.
//! - [`iters`]: `iter_diff`'s and `rev_diff`'s new workloads (§4.2).
//!
//! Included by path where they need 049a's utilities (`g1_util`,
//! `g2_util`, `g3a_util`, `g3b_util`, `rdel_fmt_util`, `rdel_util`):
//! `built.rs` (hand-built stores), `get_cases.rs` (§4.4), `scan_cases.rs`
//! (§4.5), `carry_cases.rs` (§4.6), `charge_cases.rs` (§4.7, with 049a's
//! counting allocator). `rdel_e2e_canary.rs` includes them all.
//!
//! # The interface under test (this red commit)
//!
//! ```text
//! Db::delete_range(start, Option<end>) -> Result<Seq>
//! Db::write(&batch) accepting WriteBatch::delete_range (049a's op 3)
//! Options::{memtable_range_del_bytes, table_range_del_bytes}
//! Db::range_del_stats() -> db::RangeDelStats { rd_static, mem_flag, memtables, tables }
//! Db::table_load_counts() -> BTreeMap<u64, u64>; Db::empty_table_cache() -> u64
//! MemoryUsage::carry_refusals (decision 3)
//! page::canary::Canary::{EpochAfterPublish, ProbeIgnoresEpoch, CoverAfterFilter,
//!   NoEarlyStopCompare, LevelFragsFromCursor, BoundsIgnoreFragments, ClipDropsPiece,
//!   CarryDropsFragments, FlushPruneIgnoresSnapshot, RdEngineChargeAfterDecode}
//! ```
//!
//! **Seeds:** `GLUON_RDEL_SEEDS` sets the count (default 50, a fifth in
//! debug builds), `GLUON_RDEL_SEED=n` replays one; the crash cases use
//! `GLUON_CRASH_SEEDS` / `GLUON_CRASH_SEED`. A failure names its seed, the
//! op index, the key, `S` and the read path.
//!
//! Range ops are written with `Db::write` of a batch holding
//! `WriteBatch::delete_range` (049a), except where a test pins
//! `Db::delete_range` itself, so that the differential and crash
//! harnesses exercise batches mixing op 3 with point ops.

#![allow(dead_code, unused_imports)]

pub mod check;
pub mod crash;
pub mod crash_cases;
pub mod disk;
pub mod ec;
pub mod iters;
pub mod model;
pub mod ops;

use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Options, WriteBatch};

pub use model::{Model, Op, Pairs, holds, show};

pub const DIR: &str = "/db";

pub fn dir() -> &'static Path {
    Path::new(DIR)
}

/// The seeds to run: `GLUON_RDEL_SEED=n` alone, else
/// `0..GLUON_RDEL_SEEDS` (default `default`; a fifth of it, at least 1, in
/// debug builds).
pub fn seeds_or(default: u64) -> Vec<u64> {
    env_seeds("GLUON_RDEL_SEEDS", "GLUON_RDEL_SEED", default)
}

/// The seeds of §4: default 50.
pub fn seeds() -> Vec<u64> {
    seeds_or(50)
}

/// Seeds from `one` (replay one) or `count` (default `default`, a fifth in
/// debug builds).
pub fn env_seeds(count: &str, one: &str, default: u64) -> Vec<u64> {
    if let Ok(s) = std::env::var(one) {
        return vec![
            s.trim()
                .parse()
                .unwrap_or_else(|_| panic!("{one} must be a u64")),
        ];
    }
    let default = if cfg!(debug_assertions) {
        (default / 5).max(1)
    } else {
        default
    };
    let n = std::env::var(count)
        .ok()
        .map(|v| {
            v.trim()
                .parse::<u64>()
                .unwrap_or_else(|_| panic!("{count} must be a u64"))
        })
        .unwrap_or(default);
    (0..n).collect()
}

pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

/// Runs `f` for every seed; a failure names its test, its seed and how to
/// replay it (`replay` is the env var).
pub fn for_each_seed(name: &str, replay: &str, seeds: &[u64], f: impl Fn(u64)) {
    for &seed in seeds {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(seed)));
        if let Err(e) = r {
            panic!(
                "{name}: seed {seed} failed (replay: {replay}={seed}): {}",
                panic_text(&*e)
            );
        }
    }
}

/// `fs` as the engine's file system.
pub fn dynfs(fs: &SimFs) -> Arc<dyn Fs> {
    Arc::new(fs.clone())
}

pub fn open(fs: &SimFs, o: &Options) -> gluon_storage::Result<Db> {
    Db::open(dynfs(fs), dir(), o.clone())
}

pub fn open_ro(fs: &SimFs, o: &Options) -> gluon_storage::Result<Db> {
    let mut o = o.clone();
    o.read_only = true;
    Db::open(dynfs(fs), dir(), o)
}

pub fn open_ok(fs: &SimFs, o: &Options, ctx: &str) -> Db {
    open(fs, o).unwrap_or_else(|e| panic!("{ctx}: open: {e}"))
}

/// Small options: 64 KiB memtables and tables, 4 KiB WAL segments,
/// frequent flushes and compactions, no reserve file.
pub fn small(mode: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 10;
    o.wal_segment_bytes = 32 << 10;
    o.table_bytes = 16 << 10;
    o.l0_compaction_trigger = 3;
    o.level_base_bytes = 64 << 10;
    o.level_multiplier = 4;
    o.block_cache_bytes = 1 << 20;
    o.background = mode;
    o.max_imms = 2;
    o.l0_stop_trigger = 24;
    o.reserve_bytes = Some(0);
    o
}

/// A batch of `ops`.
pub fn batch(ops: &[Op]) -> WriteBatch {
    let mut b = WriteBatch::new();
    for op in ops {
        match op {
            Op::Put(k, v) => b.put(k, v),
            Op::Del(k) => b.delete(k),
            Op::Range(s, e) => b.delete_range(s, e.as_deref()),
        };
    }
    b
}

/// Writes `ops` as one batch and applies it to `m`.
pub fn write(db: &Db, m: &mut Model, ops: &[Op], sync: bool, ctx: &str) -> Seq {
    let last = db
        .write(&batch(ops), sync)
        .unwrap_or_else(|e| panic!("{ctx}: write {ops:?}: {e}"));
    m.apply_batch(ops, last);
    last
}

/// `delete_range` through a batch of one op 3.
pub fn range(db: &Db, m: &mut Model, s: &[u8], e: Option<&[u8]>, ctx: &str) -> Seq {
    write(
        db,
        m,
        &[Op::Range(s.to_vec(), e.map(<[u8]>::to_vec))],
        false,
        ctx,
    )
}

pub fn put(db: &Db, m: &mut Model, k: &[u8], v: &[u8], ctx: &str) -> Seq {
    write(db, m, &[Op::Put(k.to_vec(), v.to_vec())], false, ctx)
}

pub fn del(db: &Db, m: &mut Model, k: &[u8], ctx: &str) -> Seq {
    write(db, m, &[Op::Del(k.to_vec())], false, ctx)
}

/// The current visible sequence (through a snapshot taken and dropped).
pub fn visible(db: &Db) -> Seq {
    db.snapshot().seq()
}

/// Tables per level now.
pub fn tables(db: &Db) -> Vec<usize> {
    db.shape().tables
}

/// `k{i:05}` keys.
pub fn key(i: u64) -> Vec<u8> {
    format!("k{i:05}").into_bytes()
}

pub fn val(tag: &str, i: u64) -> Vec<u8> {
    format!("{tag}-{i:06}").into_bytes()
}

/// In `Manual` mode, runs background steps until fewer than `max_imms`
/// sealed memtables wait, so the next write never stalls on a seal (only
/// another thread's `run_background_once` could end that wait).
pub fn relieve(db: &Db, o: &Options, ctx: &str) {
    if o.background != Background::Manual {
        return;
    }
    let mut n = 0;
    while db.shape().imms >= o.max_imms {
        let ran = db
            .run_background_once()
            .unwrap_or_else(|e| panic!("{ctx}: run_background_once: {e}"));
        n += 1;
        assert!(
            ran && n < 64,
            "{ctx}: {} sealed memtables and no background work",
            db.shape().imms
        );
    }
}
