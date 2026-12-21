//! Slice 040 (G3c), acceptance 2: a store whose tables were built at
//! different `C` (and `O`), opened, read and compacted.
//!
//! `C` and `O` are per table (each footer records its own, design 04
//! §1.6), so a reopen with another `Options::inline_value_max` must read
//! the old tables as they were written and write new ones at the new `C`;
//! a compaction rewrites its inputs at the current `C`.
//!
//! - `c0_then_c2048_then_compacted`: written at `C = 0` (every non-empty
//!   value a run or large value), reopened at 2,048, written again (L0 at
//!   2,048 over L1 at 0), read, compacted, read, reopened at 512, read.
//!   Snapshots taken before the compactions keep old versions, which the
//!   compaction rewrites at the new `C` and `O`.
//! - `c2048_then_c0_downgrade`: the reverse.
//! - `random_c_o_and_fill_per_session`: seeded; each session draws `C`,
//!   `O` (0 or `C`) and `tie_min_fill`, writes, flushes and compacts;
//!   every table's footer records the `(C, O)` of the session that wrote
//!   it. Seeds: `GLUON_G3C_SEEDS` (default 3), `GLUON_G3C_SEED`.
//! - `options_out_of_range_are_invalid_argument`: `C > 2048`, `O > C` and
//!   `tie_min_fill > 100` are refused at open with `InvalidArgument`
//!   (`Options::check`'s rule: a bad option is refused at open, never an
//!   error on the write path). This reading is ours; the slice names the
//!   fields, not their checks.
//!
//! This file sets the `Options` fields slice 040 adds; until the
//! maintainer adds them it does not compile (red).

mod g3c_util;

use std::collections::BTreeSet;
use std::sync::Arc;

use g3c_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, Error, Options};

fn opts(c: u32, o: u32) -> Options {
    let mut x = Options::legacy_runs();
    x.memtable_bytes = 128 << 10;
    x.table_bytes = 128 << 10;
    x.l0_compaction_trigger = 8;
    x.level_base_bytes = 512 << 10;
    x.level_multiplier = 4;
    x.block_cache_bytes = 128 << 10;
    x.background = Background::Inline;
    x.inline_value_max = c;
    x.old_version_inline_max = o;
    x
}

fn open(fs: &Arc<dyn Fs>, c: u32, o: u32, ctx: &str) -> Db {
    Db::open(Arc::clone(fs), dir(), opts(c, o)).unwrap_or_else(|e| panic!("{ctx}: open: {e}"))
}

/// Puts every `stride`-th key of `keys` from `from`, with lengths cycling
/// through `VALUE_LENS`, tagged `tag`.
fn write(db: &Db, m: &mut Model, keys: &[Vec<u8>], from: usize, stride: usize, tag: u64) {
    for (j, k) in keys.iter().enumerate().skip(from).step_by(stride) {
        let v = value(k, tag, VALUE_LENS[(j + tag as usize) % VALUE_LENS.len()]);
        db.put(k, &v).unwrap();
        m.insert(k.clone(), v);
    }
}

fn delete(db: &Db, m: &mut Model, keys: &[Vec<u8>], from: usize, stride: usize) {
    for k in keys.iter().skip(from).step_by(stride) {
        db.delete(k).unwrap();
        m.remove(k);
    }
}

/// The `(C, O)` pairs the live tables record.
fn cutoffs(fs: &Arc<dyn Fs>, ctx: &str) -> BTreeSet<(u16, u16)> {
    assert_store_v2(fs, ctx)
        .iter()
        .map(|t| (t.table.footer().inline_max, t.table.footer().old_inline_max))
        .collect()
}

fn switch(first: (u32, u32), second: (u32, u32), third: (u32, u32), name: &str) {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    let keys = universe(160);
    let mut m = Model::new();

    // Session 1 at `first`: L1, then L0 above it.
    let ctx = format!("{name}: session 1 at (C, O) {first:?}");
    let db = open(&fs, first.0, first.1, &ctx);
    write(&db, &mut m, &keys, 0, 1, 1);
    db.flush().unwrap();
    db.compact().unwrap();
    write(&db, &mut m, &keys, 0, 3, 2);
    delete(&db, &mut m, &keys, 1, 7);
    db.flush().unwrap();
    check_all(&db, &m, &keys, &ctx);
    db.close().unwrap();
    let c1 = cutoffs(&fs, &ctx);
    assert_eq!(
        c1,
        BTreeSet::from([(first.0 as u16, first.1 as u16)]),
        "{ctx}: footers"
    );

    // Session 2 at `second`: read the old tables, write new ones over them.
    let ctx = format!("{name}: session 2 at (C, O) {second:?}");
    let db = open(&fs, second.0, second.1, &ctx);
    check_all(&db, &m, &keys, &format!("{ctx}, before writing"));
    write(&db, &mut m, &keys, 1, 2, 3);
    delete(&db, &mut m, &keys, 2, 11);
    db.flush().unwrap();
    let both = cutoffs(&fs, &ctx);
    assert!(
        both.contains(&(first.0 as u16, first.1 as u16))
            && both.contains(&(second.0 as u16, second.1 as u16)),
        "{ctx}: the store should hold tables of both settings before compacting: {both:?}"
    );
    check_all(&db, &m, &keys, &format!("{ctx}, mixed tables"));

    // A snapshot over the mixed tables; then overwrite and compact.
    let snap = db.snapshot();
    let at_snap = m.clone();
    write(&db, &mut m, &keys, 0, 5, 4);
    db.flush().unwrap();
    db.compact().unwrap();
    check_all(&db, &m, &keys, &format!("{ctx}, after compact"));
    check_gets_at(
        &db,
        &snap,
        &at_snap,
        &keys,
        &format!("{ctx}, snapshot after compact"),
    );
    db.compact_all().unwrap();
    let ctx2 = format!("{ctx}, after compact_all");
    check_all(&db, &m, &keys, &ctx2);
    check_gets_at(&db, &snap, &at_snap, &keys, &ctx2);
    check_scan_at(&db, &snap, &at_snap, b"", None, usize::MAX, &ctx2);
    assert_eq!(
        cutoffs(&fs, &ctx2),
        BTreeSet::from([(second.0 as u16, second.1 as u16)]),
        "{ctx2}: compact_all rewrites every table at the current setting"
    );
    drop(snap);
    db.close().unwrap();

    // Session 3 at `third`: read everything back.
    let ctx = format!("{name}: session 3 at (C, O) {third:?}");
    let db = open(&fs, third.0, third.1, &ctx);
    check_all(&db, &m, &keys, &ctx);
    db.close().unwrap();
}

#[test]
fn c0_then_c2048_then_compacted() {
    switch((0, 0), (2048, 0), (512, 0), "C 0 -> 2048 -> 512");
}

#[test]
fn c2048_then_c0_downgrade() {
    switch((2048, 2048), (0, 0), (2048, 0), "C 2048 -> 0 -> 2048");
}

#[test]
fn random_c_o_and_fill_per_session() {
    for seed in seeds("GLUON_G3C_SEEDS", "GLUON_G3C_SEED", 3) {
        let mut rng = SimRng::new(seed ^ 0x6d69_7865);
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        let keys = universe(120);
        let mut m = Model::new();
        let mut written: BTreeSet<(u16, u16)> = BTreeSet::new();
        for session in 0..5u64 {
            let c = [0u32, 100, 512, 600, 2048][rng.below(5) as usize];
            let o = if rng.chance(1, 2) { 0 } else { c };
            let fill = [0u8, 50, 75, 100][rng.below(4) as usize];
            let ctx = format!(
                "seed {seed} (replay with GLUON_G3C_SEED={seed}), session {session} at C {c}, \
                 O {o}, tie_min_fill {fill}"
            );
            let mut x = opts(c, o);
            x.tie_min_fill = fill;
            let db = Db::open(Arc::clone(&fs), dir(), x).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            check_all(&db, &m, &keys, &format!("{ctx}, at open"));
            for step in 0..3 {
                let from = rng.below(4) as usize;
                let stride = 1 + rng.below(4) as usize;
                write(&db, &mut m, &keys, from, stride, session * 10 + step);
                if rng.chance(1, 2) {
                    delete(&db, &mut m, &keys, rng.below(9) as usize, 9);
                }
                db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
                written.insert((c as u16, o as u16));
            }
            if rng.chance(1, 2) {
                db.compact()
                    .unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
            } else {
                db.compact_all()
                    .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
            }
            check_all(&db, &m, &keys, &ctx);
            let live = cutoffs(&fs, &ctx);
            assert!(
                live.is_subset(&written),
                "{ctx}: tables record (C, O) {live:?}; only {written:?} were written"
            );
            db.close().unwrap();
        }
    }
}

/// A named change to the options.
type Case = (&'static str, Box<dyn Fn(&mut Options)>);

#[test]
fn options_out_of_range_are_invalid_argument() {
    let cases: [Case; 3] = [
        (
            "inline_value_max 2049",
            Box::new(|o| o.inline_value_max = 2049),
        ),
        (
            "old_version_inline_max above inline_value_max",
            Box::new(|o| {
                o.inline_value_max = 100;
                o.old_version_inline_max = 101;
            }),
        ),
        ("tie_min_fill 101", Box::new(|o| o.tie_min_fill = 101)),
    ];
    for (name, set) in cases {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        let mut o = Options::legacy_runs();
        set(&mut o);
        let r = Db::open(Arc::clone(&fs), dir(), o);
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "{name}: open gave {:?}",
            r.as_ref().map(|_| "a store")
        );
    }
    // The edges are accepted.
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    let mut o = Options::legacy_runs();
    o.inline_value_max = 2048;
    o.old_version_inline_max = 2048;
    o.tie_min_fill = 100;
    Db::open(Arc::clone(&fs), dir(), o)
        .expect("C = O = 2048 and tie_min_fill 100 are valid")
        .close()
        .unwrap();
}
