//! Slice 050, acceptance 2: **equivalence.** A store that pages its
//! metadata answers exactly as the resident store and a `BTreeMap` model.
//!
//! Per seed, the data (`meta_util::named::diff_build`): plain keys with
//! inline, run and large values (flushed to L0, then compacted); two hot
//! keys with thousands of versions and a snapshot after each, so their
//! `CONT_NEXT` chains cross key pages and index level 0 pages; deletes of
//! a tenth of the keys under a snapshot (tombstones kept); `compact_all`
//! with every snapshot held. The store is built in the session it is
//! checked in (snapshots do not survive a reopen), first at an unlimited
//! share (the resident reference, also checked against the model; it gives
//! `M` and the shell charge), then at the configuration's share.
//!
//! Checked (`named::diff_check`): `get` of every key, `get_at` of the hot
//! keys at every snapshot and of random keys at the oldest and newest,
//! absent keys between, before and after the tables, `multi_get`, full
//! scans latest and at snapshots, and partial scans from random starts
//! across index page boundaries.
//!
//! Configurations: every share (2×, shells only, below the shells) × cache
//! off, 64 pages, 8 MiB, and the reference: seed `s` runs configuration
//! `s % 10` (`named::config_of`), so the default 10 seeds cover each once.
//! The long-key variant (1 KiB keys, `index_levels` ≥ 3) cycles the same
//! way. `scalar_level_matches` reruns one case in a child with
//! `GLUON_SIMD=scalar`.
//!
//! Not testable yet: `seek_for_prev`, `seek_to_last` and `prev` have no
//! public API before slice 048b (the reverse iterator); forward `seek` and
//! `next` are exercised through `Db::scan` and `Db::scan_at`.
//!
//! Seeds: `GLUON_META_SEEDS` (default 10), `GLUON_META_SEED` replays one.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test meta_differential`.

mod meta_util;

use std::process::Command;

use meta_util::named::{DiffShape, config_of, differential};
use meta_util::*;

#[test]
fn every_share_and_cache_matches_the_model() {
    for_each_seed("every_share_and_cache_matches_the_model", 10, |seed| {
        let (share, cache) = config_of(seed);
        differential(seed, DiffShape::plain(), share, cache);
    });
}

#[test]
fn long_keys_match_the_model() {
    for_each_seed("long_keys_match_the_model", 10, |seed| {
        let (share, cache) = config_of(seed);
        differential(seed, DiffShape::long(), share, cache);
    });
}

/// One case, for the child of [`scalar_level_matches`].
#[test]
fn one_case_for_the_scalar_child() {
    if std::env::var("GLUON_META_CHILD").is_err() {
        return;
    }
    differential(4, DiffShape::plain(), Share::ShellsOnly, Cache::Cold);
    differential(1, DiffShape::long(), Share::TwoX, Cache::Off);
}

#[test]
fn scalar_level_matches() {
    let exe = std::env::current_exe().unwrap();
    let out = Command::new(exe)
        .args([
            "one_case_for_the_scalar_child",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("GLUON_SIMD", "scalar")
        .env("GLUON_META_CHILD", "1")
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
