//! Slice 029: the derived `max_open_files`, and no process-wide side
//! effects.
//!
//! - `max_open_files = None` (the default) derives the bound from the
//!   process's `RLIMIT_NOFILE` soft limit: half of it, at least 64, at most
//!   65,536. Checked at this process's limit, and in child processes whose
//!   soft limit a shell lowered first (`ulimit -S -n`), so the floor, the
//!   halving and the ceiling are each reached where the hard limit allows.
//! - The engine never changes `RLIMIT_NOFILE`: the soft and hard limits are
//!   the same before and after a store on `StdFs` and on `SimFs` opens,
//!   writes, flushes, compacts, reads and closes.
//!
//! The limits are read through a child shell (`ulimit -S -n`, `ulimit -H -n`),
//! which inherits them, so the test needs no `unsafe`.

mod table_cache_util;

use std::env;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, StdFs};
use gluon_storage::{Db, Options, WriteBatch};
use table_cache_util::*;

const SOFT_VAR: &str = "GLUON_029_SOFT";

fn small(mode: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 16 << 10;
    o.block_bytes = 512;
    o.table_bytes = 4 << 10;
    o.l0_compaction_trigger = 2;
    o.level_base_bytes = 32 << 10;
    o.background = mode;
    o
}

fn derived_of(db: &Db) -> u64 {
    db.table_cache_stats().max_open_files
}

/// Opens a store, writes enough for a few levels of tables, flushes,
/// compacts, reads everything back, and closes.
fn exercise(fs: Arc<dyn Fs>, dir: &Path, mode: Background) {
    let db = Db::open(fs, dir, small(mode)).expect("open");
    let mut model = Model::new();
    for i in 0..3000u64 {
        let mut b = WriteBatch::new();
        let k = format!("x{i:05}").into_bytes();
        let v = vec![b'v'; 40 + (i % 60) as usize];
        b.put(&k, &v);
        model.insert(k, v);
        db.write(&b, false).expect("write");
    }
    db.flush().expect("flush");
    db.compact().expect("compact");
    assert_db_eq(&db, &model, &[], "exercise");
    db.close().expect("close");
}

#[test]
fn max_open_files_derives_from_this_process_soft_limit() {
    let (soft, _) = nofile_limits();
    let db = Db::open(
        Arc::new(SimFs::new()),
        Path::new(DIR),
        Options::legacy_runs(),
    )
    .unwrap();
    assert_eq!(
        derived_of(&db),
        derived_max_open_files(soft),
        "soft limit {soft:?}: max_open_files = clamp(soft / 2, 64, 65536)"
    );
    db.close().unwrap();
}

/// Soft limits that reach the floor (64 below 128), the halving, and the
/// ceiling (65,536 from 131,072), each where the hard limit allows it.
#[test]
fn max_open_files_derives_from_lowered_soft_limits() {
    let (_, hard) = nofile_limits();
    let mut ran = 0;
    for soft in [32u64, 64, 129, 256, 1000, 4096, 131_072, 200_000] {
        if hard.is_some_and(|h| soft > h) {
            continue;
        }
        let s = soft.to_string();
        run_child_with_soft_limit("derived_child", soft, &[(SOFT_VAR, s.as_str())]);
        ran += 1;
    }
    assert!(
        ran >= 5,
        "fixture: the hard limit {hard:?} allowed only {ran} cases"
    );
}

/// Run by `max_open_files_derives_from_lowered_soft_limits` at a lowered
/// soft limit; does nothing otherwise.
#[test]
#[ignore = "child of max_open_files_derives_from_lowered_soft_limits"]
fn derived_child() {
    let Ok(s) = env::var(SOFT_VAR) else {
        return;
    };
    let soft: u64 = s.parse().unwrap();
    let before = nofile_limits();
    assert_eq!(before.0, Some(soft), "the shell set the soft limit");
    for mode in [Background::Inline, Background::Threads] {
        let mut o = small(mode);
        o.max_open_files = None;
        let db = Db::open(Arc::new(SimFs::new()), Path::new(DIR), o).unwrap();
        assert_eq!(
            derived_of(&db),
            derived_max_open_files(Some(soft)),
            "soft limit {soft}, {mode:?}: max_open_files = clamp(soft / 2, 64, 65536)"
        );
        db.close().unwrap();
    }
    assert_eq!(nofile_limits(), before, "open changed RLIMIT_NOFILE");
}

#[test]
fn the_engine_never_changes_rlimit_nofile() {
    let before = nofile_limits();
    let tmp = TempDir::new("limits");
    for (i, mode) in [Background::Inline, Background::Threads]
        .into_iter()
        .enumerate()
    {
        exercise(Arc::new(StdFs), &tmp.path().join(format!("db{i}")), mode);
        assert_eq!(
            nofile_limits(),
            before,
            "a StdFs store in {mode:?} mode changed RLIMIT_NOFILE"
        );
    }
    exercise(Arc::new(SimFs::new()), Path::new(DIR), Background::Inline);
    assert_eq!(
        nofile_limits(),
        before,
        "a SimFs store changed RLIMIT_NOFILE"
    );
}

/// The same at a low soft limit, where an engine that raised it would
/// show.
#[test]
fn the_engine_never_raises_a_low_soft_limit() {
    let (_, hard) = nofile_limits();
    assert!(
        hard.is_none_or(|h| h >= 256),
        "fixture: hard limit {hard:?} below 256"
    );
    run_child_with_soft_limit("never_raises_child", 256, &[(SOFT_VAR, "256")]);
}

#[test]
#[ignore = "child of the_engine_never_raises_a_low_soft_limit"]
fn never_raises_child() {
    if env::var(SOFT_VAR).is_err() {
        return;
    }
    let before = nofile_limits();
    assert_eq!(before.0, Some(256), "the shell set the soft limit");
    let tmp = TempDir::new("never-raises");
    exercise(Arc::new(StdFs), &tmp.path().join("db"), Background::Threads);
    assert_eq!(nofile_limits(), before, "the engine changed RLIMIT_NOFILE");
}
