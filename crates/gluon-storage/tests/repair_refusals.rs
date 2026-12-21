//! Slice 059c §4 tests 7 and 8 (`the design notes`):
//! refusals and `dry_run`.
//!
//! - **Busy:** repair (and a dry run) of a store a `Db` holds open returns
//!   `Error::Busy` (the same `LOCK` as `Db::open`) and changes nothing.
//! - **OverBudget:** a store of 40 overlapping L0 tables, each with groups
//!   of about 60 run pages (values of 60,000 bytes), so the merge needs one
//!   cursor per table, each holding a group. Repaired with options whose
//!   background share (`budget::background_reserve`, the share repair is
//!   charged to: see `repair_util`'s decisions) is under half the cursors'
//!   groups, repair returns `OverBudget` and writes nothing (every file's
//!   name and bytes unchanged). The same store with a share well above the
//!   need repairs (the control).
//! - **Nothing to repair:** a directory with no table and no WAL returns
//!   `Err` and creates no store file.
//! - **dry_run** (test 8): on a damaged store, a clean store and a store
//!   whose `CURRENT` is damaged, a dry run leaves every file's name and
//!   bytes unchanged, and its report equals a real run's on an identical
//!   copy, except `dry_run`.

mod audit_util;
mod bg_util;
mod repair_util;
mod verify_util;

use std::path::Path;

use gluon_storage::budget::background_reserve;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::repair::{RepairOptions, RepairReport, repair};
use gluon_storage::{Db, Error, Options, WriteBatch};

use repair_util::named::{DamageKind, damage};
use repair_util::{arc, dir, fill, flip, key, opts, ropts, sim_tables};
use verify_util::image;

#[test]
fn busy_when_open() {
    let fs = repair_util::fresh();
    let db = Db::open(arc(&fs), dir(), opts()).expect("test: open");
    let before = image(&fs, dir());
    for dry in [false, true] {
        let mut ro = ropts();
        ro.dry_run = dry;
        match repair(arc(&fs), dir(), &ro) {
            Err(Error::Busy(_)) => {}
            other => panic!("dry_run {dry}: repair of an open store: want Busy, got {other:?}"),
        }
        assert!(
            image(&fs, dir()) == before,
            "dry_run {dry}: a refused repair changed the store"
        );
    }
    db.close().expect("test: close");
    // Closed, it runs.
    repair(arc(&fs), dir(), &ropts())
        .unwrap_or_else(|e| panic!("repair after close returned Err: {e:?}"));
}

// ───────────────────────────── OverBudget ─────────────────────────────

const L0_TABLES: u64 = 40;
const PER_TABLE: u64 = 8;
const BIG: usize = 60_000;

/// Options whose background share is near its floor (about 3.2 MiB).
fn small_opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 8 << 20;
    o.max_imms = 1;
    o.l0_compaction_trigger = 1;
    o.l0_stop_trigger = 1;
    o.table_bytes = 64 << 10;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o
}

/// 40 L0 tables, each over the whole key range (keys `t + 100 j`).
fn l0_store() -> SimFs {
    let fs = SimFs::new();
    let mut o = small_opts();
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.table_bytes = 64 << 20;
    let db = Db::open(arc(&fs), dir(), o).expect("test: open");
    for t in 0..L0_TABLES {
        let mut b = WriteBatch::new();
        for j in 0..PER_TABLE {
            let i = t + 100 * j;
            b.put(&key(i), &fill(i ^ (t << 32), BIG));
        }
        db.write(&b, true).expect("test: write");
        db.flush().expect("test: flush");
    }
    assert_eq!(
        db.shape().tables.first().copied(),
        Some(L0_TABLES as usize),
        "test bug: want {L0_TABLES} L0 tables: {:?}",
        db.shape()
    );
    db.close().expect("test: close");
    fs
}

/// Σ over tables of its largest group (key page and run pages), in bytes:
/// what one cursor per table holds at most at once.
fn cursor_need(fs: &SimFs) -> u64 {
    sim_tables(fs)
        .iter()
        .map(|t| {
            let run = t.key_pages().iter().map(|(_, r)| *r).max().unwrap_or(0);
            u64::from(1 + run) * 4096
        })
        .sum()
}

#[test]
fn over_budget_writes_nothing() {
    let fs = l0_store();
    let twin = fs.fork();
    let need = cursor_need(&fs);
    let small = small_opts();
    let share = background_reserve(&small);
    assert!(
        need >= 2 * share,
        "test bug: the cursors need {need} B, not twice the background share {share} B"
    );
    let before = image(&fs, dir());
    let ctx = format!("cursors need {need} B, background share {share} B");
    match repair(arc(&fs), dir(), &RepairOptions::new(small)) {
        Err(Error::OverBudget(_)) => {}
        other => panic!("{ctx}: want OverBudget, got {other:?}"),
    }
    assert!(
        image(&fs, dir()) == before,
        "{ctx}: a repair refused OverBudget changed the store"
    );

    // The control: a share well above the need (its hash term grows with
    // `table_bytes`).
    let mut big = small_opts();
    big.table_bytes = 256 << 20;
    let share = background_reserve(&big);
    assert!(
        share >= 3 * need,
        "test bug: the control's share {share} B is not well above {need} B"
    );
    repair(arc(&twin), dir(), &RepairOptions::new(big)).unwrap_or_else(|e| {
        panic!("control: need {need} B, share {share} B: repair returned Err: {e:?}")
    });
}

#[test]
fn nothing_to_repair_is_an_error() {
    let fs = SimFs::new();
    let d = Path::new("/empty");
    fs.create_dir_all(d).expect("test: mkdir");
    let mut f = fs.create(&d.join("notes.txt")).expect("test: create");
    f.append(b"not a store").expect("test: append");
    f.sync().expect("test: sync");
    drop(f);
    fs.sync_dir(d).expect("test: sync_dir");
    for rebuild in [false, true] {
        let mut ro = ropts();
        ro.rebuild_manifest = rebuild;
        let r = repair(arc(&fs), d, &ro);
        assert!(
            r.is_err(),
            "rebuild_manifest {rebuild}: repair of a directory with no table and no WAL: {r:?}"
        );
        let names = fs.list(d).unwrap_or_default();
        let made: Vec<&String> = names
            .iter()
            .filter(|n| {
                n.ends_with(".gtb") || n.starts_with("MANIFEST") || *n == "CURRENT" || *n == "wal"
            })
            .collect();
        assert!(
            made.is_empty(),
            "rebuild_manifest {rebuild}: a failed repair created {made:?}"
        );
    }
}

// ───────────────────────────── dry_run ─────────────────────────────

fn dry_equals_real(fs: SimFs, mut ro: RepairOptions, ctx: &str) -> RepairReport {
    let twin = fs.fork();
    let before = image(&fs, dir());
    ro.dry_run = true;
    let dry = repair(arc(&fs), dir(), &ro)
        .unwrap_or_else(|e| panic!("{ctx}: dry run returned Err: {e:?}"));
    let after = image(&fs, dir());
    assert!(
        after.1 == before.1,
        "{ctx}: the dry run changed the directories: {:?} -> {:?}",
        before.1,
        after.1
    );
    let changed: Vec<_> = before
        .0
        .iter()
        .filter(|(p, h)| after.0.get(*p) != Some(h))
        .map(|(p, _)| p.clone())
        .chain(
            after
                .0
                .keys()
                .filter(|p| !before.0.contains_key(*p))
                .cloned(),
        )
        .collect();
    assert!(
        changed.is_empty(),
        "{ctx}: the dry run created, changed or removed {changed:?}"
    );
    assert!(
        dry.dry_run,
        "{ctx}: the dry run's report says dry_run false"
    );
    ro.dry_run = false;
    let real = repair(arc(&twin), dir(), &ro)
        .unwrap_or_else(|e| panic!("{ctx}: real run returned Err: {e:?}"));
    assert!(!real.dry_run, "{ctx}: the real run's report says dry_run");
    let mut d = dry.clone();
    d.dry_run = false;
    assert_eq!(
        d, real,
        "{ctx}: the dry run's report differs from the real run's"
    );
    real
}

#[test]
fn dry_run_damaged() {
    let fs = repair_util::fresh();
    let ts = sim_tables(&fs);
    let a = damage(&fs, &ts, DamageKind::KeyPage);
    let b = damage(&fs, &ts, DamageKind::LargeDir);
    assert_ne!(
        a.table.meta.number, b.table.meta.number,
        "test bug: both damages in one table"
    );
    let r = dry_equals_real(fs, ropts(), "dry run, damaged store");
    assert!(r.lost(), "dry run, damaged store: lost()");
}

#[test]
fn dry_run_clean() {
    let r = dry_equals_real(repair_util::fresh(), ropts(), "dry run, clean store");
    assert!(!r.lost(), "dry run, clean store: lost()");
}

#[test]
fn dry_run_manifest_lost() {
    let fs = repair_util::fresh();
    flip(&*arc(&fs), &dir().join("CURRENT"), 9);
    let r = dry_equals_real(fs, ropts(), "dry run, CURRENT damaged");
    assert!(
        r.manifest_rebuilt,
        "dry run, CURRENT damaged: manifest_rebuilt"
    );
}
