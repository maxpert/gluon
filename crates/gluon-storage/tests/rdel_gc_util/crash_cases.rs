//! Slice 049e §5.7 (`the design notes`; design 05
//! §7): the compaction-GC cases the crash suites gain, one function per
//! suite, each run by a new `#[test]` in that suite's file over 049d's
//! harness (`rdel_e2e_util::crash`, read-only).
//!
//! Included by path, beside `mod rdel_e2e_util;` (it uses nothing else):
//!
//! ```ignore
//! #[path = "rdel_gc_util/crash_cases.rs"]
//! mod rdel_gc_crash;
//! ```
//!
//! | Suite | Function |
//! |---|---|
//! | `compact_all_crash` | [`compact_all_gc`] |
//! | `bg_crash` | [`cut_inside_gc_compaction`] |
//! | `flush_drop_crash` | [`snapshot_then_release_gc`] |
//! | `iter_crash` | [`iterators_across_skipping_compactions`] |
//! | `manifest_roll_crash` | [`roll_while_gc_job_waits`] |
//!
//! Each case checks, besides the harness's own checks (every read path
//! against the model in-cycle; the recovered store within its durable
//! bounds after each `PowerLoss` or `Process` crash), that the GC it
//! targets did happen in some cycle: the `range_del_stats` counter it
//! drives (`gc_versions_dropped`, `gc_floors_dropped`, `inputs_skipped`,
//! since each open) rose. `compact_all_gc` also checks the space after
//! every `compact_all` that returned `Ok` with no snapshot held: no
//! fragment remains, and the tables hold exactly the live keys (one
//! version each).
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 20, the Small limit),
//! `GLUON_CRASH_SEED=n` replays one. A failure names the case, the seed,
//! the cycle and the step.

#![allow(dead_code)]

use std::cell::Cell;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, IterOptions};

use crate::rdel_e2e_util::check;
use crate::rdel_e2e_util::crash::{Case, Track, View, run_seeds, seeds};
use crate::rdel_e2e_util::model::{Model, Op};
use crate::rdel_e2e_util::{disk, small};

const DEFAULT_SEEDS: u64 = 20;

/// The key `compact_all_gc` puts before each `compact_all` whose space it
/// checks (outside `k000..k199`; an unbounded range op may cover it).
const MARKER: &[u8] = b"zz-marker";

fn key(rng: &mut SimRng) -> Vec<u8> {
    format!("k{:03}", rng.below(200)).into_bytes()
}

fn value(rng: &mut SimRng, tag: u64) -> Vec<u8> {
    let mut v = format!("v{tag}-").into_bytes();
    v.resize(8 + rng.below(120) as usize, b'.');
    v
}

/// A bounded range op over `k000..k199`, or (one in ten) unbounded.
fn range_op(rng: &mut SimRng) -> Op {
    let a = rng.below(200);
    let b = a + 1 + rng.below(60);
    let s = format!("k{a:03}").into_bytes();
    if rng.chance(1, 10) {
        Op::Range(s, None)
    } else {
        Op::Range(s, Some(format!("k{b:03}").into_bytes()))
    }
}

/// A batch of 1 to 4 ops, `range_pct` percent of them range deletes.
fn batch(rng: &mut SimRng, range_pct: u64, tag: u64) -> Vec<Op> {
    (0..1 + rng.below(4))
        .map(|i| {
            let r = rng.below(100);
            if r < range_pct {
                range_op(rng)
            } else if r < range_pct + 15 {
                Op::Del(key(rng))
            } else {
                Op::Put(key(rng), value(rng, tag * 8 + i))
            }
        })
        .collect()
}

fn write_some(
    db: &Db,
    t: &mut Track,
    rng: &mut SimRng,
    range_pct: u64,
    i: u64,
) -> gluon_storage::Result<()> {
    let b = batch(rng, range_pct, i);
    t.write(db, &b, rng.chance(1, 10)).map(|_| ())
}

/// Arms the cycle's aimed cut (if its plan is aimed) within `window`
/// mutating ops, runs `op`, and notes where it landed.
fn aimed<T>(
    fs: &SimFs,
    t: &mut Track,
    rng: &mut SimRng,
    window: u64,
    op: impl FnOnce(&mut Track) -> gluon_storage::Result<T>,
) -> gluon_storage::Result<T> {
    let armed = t.aim(fs, rng, window);
    let r = op(t);
    if armed {
        t.note_aimed(fs, &r);
    }
    r
}

fn no_after(_: &Db, _: &SimFs, _: &View, _: &str) {}

/// The GC counters now: `(gc_versions_dropped, gc_floors_dropped,
/// inputs_skipped)`.
fn counters(db: &Db) -> (u64, u64, u64) {
    let s = db.range_del_stats();
    (s.gc_versions_dropped, s.gc_floors_dropped, s.inputs_skipped)
}

/// The rise of the counters across `op`, added to `seen`.
fn counted<T>(
    db: &Db,
    seen: &Cell<(u64, u64, u64)>,
    op: impl FnOnce() -> gluon_storage::Result<T>,
) -> gluon_storage::Result<T> {
    let a = counters(db);
    let r = op();
    let b = counters(db);
    let s = seen.get();
    seen.set((
        s.0 + b.0.saturating_sub(a.0),
        s.1 + b.1.saturating_sub(a.1),
        s.2 + b.2.saturating_sub(a.2),
    ));
    r
}

/// Walks a whole forward pass of `it` against `m` at `s`.
fn walk_whole(it: &mut gluon_storage::DbIter<'_>, m: &Model, s: u64, ctx: &str) {
    let got = check::walk_fwd(it, ctx);
    check::assert_pairs(&got, &m.bounded(s, None, None), ctx);
}

// ---------------------------------------------------------------------------
// compact_all_crash

/// `compact_all_crash`: `compact_all` that drops covered versions and
/// floors (§2.1 to §2.3: everything goes to one level, the bottom), cuts
/// aimed inside it. Snapshots come and go; before half the `compact_all`
/// calls every snapshot is dropped. After each `compact_all` that returned
/// `Ok` with no snapshot held: no fragment remains (`range_del_stats`),
/// and the tables' entries (`shape().entries`) equal the live view's
/// keys, one version each (no covered version, no shadowed one, no point
/// tombstone). Each such `compact_all` follows a [`MARKER`] put, so it
/// rewrites every table (round 1 ruling 1). After each reopen the harness checks that no covered
/// version is visible and every answer equals the model.
pub fn compact_all_gc() {
    let mut o = small(Background::Inline);
    o.table_bytes = 4096;
    o.l0_compaction_trigger = 8;
    let case = Case {
        name: "compact_all_crash: compact_all with GC",
        opts: o,
        cycles: 4,
        steps: 30,
        cut_window: 200,
        aimed_pct: 60,
    };
    let seen = Cell::new((0u64, 0u64, 0u64));
    let spaces = Cell::new(0u64);
    let step = |db: &Db, fs: &SimFs, t: &mut Track, rng: &mut SimRng, i: u64| {
        match rng.below(10) {
            0 | 1 => {
                if rng.chance(1, 2) {
                    t.snaps.clear();
                }
                let none = t.snaps.is_empty();
                if none {
                    // Round 1 ruling 1: a marker put, which `compact_all`
                    // seals and flushes to L0 under its floor, so its first
                    // step takes every table of the level below (and so on
                    // down): with the store already in one level, a
                    // `compact_all` with nothing in L0 runs no job and the
                    // GC a dropped snapshot allows waits (out of scope,
                    // §9). No `flush()` first: its triggered compactions
                    // could move the marker's table out of L0 alone. The
                    // marker is a live key of the model like any other.
                    t.write(db, &[Op::Put(MARKER.to_vec(), b"m".to_vec())], false)?;
                }
                counted(db, &seen, || aimed(fs, t, rng, 80, |t| t.compact_all(db)))?;
                if none && !fs.is_powered_off() {
                    let ctx = format!("step {i}: after compact_all with no snapshot");
                    let rd = db.range_del_stats();
                    assert!(
                        rd.tables.is_empty() && rd.memtables.iter().all(|&b| b == 0),
                        "{ctx}: fragments remain: {} tables, memtable lists {:?}",
                        rd.tables.len(),
                        rd.memtables
                    );
                    let entries: u64 = db.shape().entries.iter().sum();
                    let live = t.states.last().map_or(0, |v| v.len()) as u64;
                    assert_eq!(
                        entries, live,
                        "{ctx}: the tables' entries against the live keys (one version each)"
                    );
                    spaces.set(spaces.get() + 1);
                }
            }
            2 => t.flush(db)?,
            3 => t.snapshot(db, 2),
            _ => write_some(db, t, rng, 30, i)?,
        }
        if i % 10 == 9 {
            t.check(db, rng, &format!("step {i}"));
        }
        Ok(())
    };
    let s = run_seeds(&case, &seeds(DEFAULT_SEEDS), &step, &no_after);
    let (v, f, _) = seen.get();
    eprintln!(
        "{}: {s:?}; {v} versions and {f} floors dropped; {} space checks",
        case.name,
        spaces.get()
    );
    assert!(s.landed > 0, "{}: no aimed cut landed: {s:?}", case.name);
    assert!(spaces.get() > 0, "{}: no space check ran", case.name);
    assert!(
        v > 0 && f > 0,
        "{}: compact_all dropped {v} versions and {f} floors over every seed (§2.1, §2.2)",
        case.name
    );
}

// ---------------------------------------------------------------------------
// bg_crash

/// `bg_crash`: cuts aimed inside flushes and the triggered compactions
/// they run (`Manual`: on this thread) that drop versions and floors at a non-bottom
/// level, with data beneath part of the range: each cycle first puts
/// `k000..k099` and moves them to the bottom (`compact_all`), then writes
/// range deletes and puts over `k000..k199` with small levels, so the
/// triggered picks into the upper levels have data beneath `k000..k099`
/// and none beneath `k100..k199`.
pub fn cut_inside_gc_compaction() {
    let mut o = small(Background::Manual);
    o.memtable_bytes = 16 << 10;
    o.table_bytes = 4096;
    o.l0_compaction_trigger = 2;
    o.level_base_bytes = 16 << 10;
    o.level_multiplier = 4;
    let case = Case {
        name: "bg_crash: cuts inside GC compactions at non-bottom levels",
        opts: o,
        cycles: 4,
        steps: 40,
        cut_window: 300,
        aimed_pct: 60,
    };
    let seen = Cell::new((0u64, 0u64, 0u64));
    let step = |db: &Db, fs: &SimFs, t: &mut Track, rng: &mut SimRng, i: u64| {
        if i == 0 {
            // The data beneath, at the bottom.
            for n in 0..100u64 {
                let k = format!("k{n:03}").into_bytes();
                t.write(db, &[Op::Put(k, value(rng, n))], false)?;
            }
            t.compact_all(db)?;
            return Ok(());
        }
        while db.shape().imms >= 2 {
            if !db.run_background_once()? {
                break;
            }
        }
        match rng.below(8) {
            // A flush, then the compactions its triggers ask for (in
            // `Manual` a flush runs them on this thread).
            0..=2 => {
                counted(db, &seen, || aimed(fs, t, rng, 60, |t| t.flush(db)))?;
            }
            _ => write_some(db, t, rng, 30, i)?,
        }
        if i % 10 == 9 {
            t.check(db, rng, &format!("step {i}"));
        }
        Ok(())
    };
    let s = run_seeds(&case, &seeds(DEFAULT_SEEDS), &step, &no_after);
    let (v, f, _) = seen.get();
    eprintln!("{}: {s:?}; {v} versions and {f} floors dropped", case.name);
    assert!(s.landed > 0, "{}: no aimed cut landed: {s:?}", case.name);
    assert!(
        v > 0 && f > 0,
        "{}: the triggered compactions dropped {v} versions and {f} floors over every seed",
        case.name
    );
}

// ---------------------------------------------------------------------------
// flush_drop_crash

/// `flush_drop_crash`: a snapshot live across a range delete; GC at
/// compaction keeps what it reads (checked in-cycle at the snapshot, after
/// a `compact_all` with it held). The snapshot is then released, and a cut
/// is aimed inside the `compact_all` that drops what it kept.
pub fn snapshot_then_release_gc() {
    let mut o = small(Background::Inline);
    o.l0_compaction_trigger = 2;
    let case = Case {
        name: "flush_drop_crash: GC keeps a snapshot's versions, then drops them",
        opts: o,
        cycles: 4,
        steps: 24,
        cut_window: 150,
        aimed_pct: 60,
    };
    let held = Cell::new((0u64, 0u64, 0u64));
    let released = Cell::new((0u64, 0u64, 0u64));
    let step = |db: &Db, fs: &SimFs, t: &mut Track, rng: &mut SimRng, i: u64| {
        match i % 6 {
            0 => {
                for _ in 0..4 {
                    write_some(db, t, rng, 0, i)?;
                }
                t.snaps.clear();
                t.snapshot(db, 1);
            }
            1 | 2 => {
                let r = range_op(rng);
                t.write(db, &[r], false)?;
                write_some(db, t, rng, 0, i)?;
            }
            3 => {
                counted(db, &held, || t.compact_all(db))?;
                t.check(
                    db,
                    rng,
                    &format!("step {i}: compact_all with the snapshot held"),
                );
            }
            4 => {
                t.snaps.clear();
                // Work for the `compact_all` (one already ran at step 3).
                write_some(db, t, rng, 0, i)?;
                counted(db, &released, || {
                    aimed(fs, t, rng, 40, |t| t.compact_all(db))
                })?;
            }
            _ => t.check(db, rng, &format!("step {i}: after the release")),
        }
        Ok(())
    };
    let s = run_seeds(&case, &seeds(DEFAULT_SEEDS), &step, &no_after);
    let (hv, _, _) = held.get();
    let (rv, _, _) = released.get();
    eprintln!(
        "{}: {s:?}; versions dropped: {hv} with the snapshot held, {rv} after its release",
        case.name
    );
    assert!(s.landed > 0, "{}: no aimed cut landed: {s:?}", case.name);
    assert!(
        rv > 0,
        "{}: no version dropped after the snapshot's release (§2.1)",
        case.name
    );
}

// ---------------------------------------------------------------------------
// iter_crash

/// `iter_crash`: iterators held across compactions that skip inputs
/// (§2.4): each step puts `k100..k119` (300-byte values, so they fill
/// their own 4 KiB L1 tables; no other key lies near them) and moves them
/// to L1 (`compact`), then writes a range delete over `[k090, k130)` and a
/// flush, opens an
/// iterator (it registers no snapshot), runs `compact()` (L1's tables
/// inside the delete are skipped: deferred while the iterator holds them),
/// walks the iterator against the model at its sequence, drops it, and
/// writes a key `z…` and flushes (the purge). Cuts land anywhere: between the edit's
/// sync and the purge too.
pub fn iterators_across_skipping_compactions() {
    let mut o = small(Background::Inline);
    o.table_bytes = 4096;
    o.l0_compaction_trigger = 8;
    o.level_base_bytes = 1 << 30;
    let case = Case {
        name: "iter_crash: iterators across skipping compactions",
        opts: o,
        cycles: 3,
        steps: 12,
        cut_window: 400,
        aimed_pct: 0,
    };
    let seen = Cell::new((0u64, 0u64, 0u64));
    let step = |db: &Db, _fs: &SimFs, t: &mut Track, rng: &mut SimRng, i: u64| {
        t.snaps.clear();
        for n in 100..120u64 {
            let k = format!("k{n:03}").into_bytes();
            let mut v = value(rng, i * 100 + n);
            v.resize(300, b'.');
            t.write(db, &[Op::Put(k, v)], false)?;
        }
        t.flush(db)?;
        db.compact()?;
        t.write(
            db,
            &[Op::Range(b"k090".to_vec(), Some(b"k130".to_vec()))],
            false,
        )?;
        t.flush(db)?;
        let m = t.model.clone();
        let s = db.snapshot().seq();
        let mut it = db.iter(IterOptions::default())?;
        counted(db, &seen, || db.compact())?;
        walk_whole(&mut it, &m, s, &format!("step {i}: iterator at {s}"));
        drop(it);
        // The purge: a write outside the delete's range, then a flush.
        t.write(
            db,
            &[Op::Put(format!("z{i:03}").into_bytes(), value(rng, i))],
            false,
        )?;
        t.flush(db)?;
        if i % 4 == 3 {
            t.check(db, rng, &format!("step {i}"));
        }
        Ok(())
    };
    let s = run_seeds(&case, &seeds(DEFAULT_SEEDS), &step, &no_after);
    let (_, _, k) = seen.get();
    eprintln!("{}: {s:?}; {k} inputs skipped", case.name);
    assert!(s.cycles > 0, "{}: {s:?}", case.name);
    assert!(
        k > 0,
        "{}: no input skipped over every seed (§2.4)",
        case.name
    );
}

// ---------------------------------------------------------------------------
// manifest_roll_crash

/// `manifest_roll_crash`: rolls (a 64 KiB manifest limit, the least) while jobs wait
/// to delete their inputs: each step puts some keys, flushes, holds an
/// iterator (deferring the next job's input deletion), deletes everything
/// (`[k, l)`, no snapshot) and runs `compact_all`, whose outputs are all
/// empty (everything dropped); then more flushes (each an edit, so rolls
/// happen while the deletion waits), and the iterator drops. Cuts are
/// aimed at those flushes and at `compact_all`. After each reopen every
/// table the manifest lists exists.
pub fn roll_while_gc_job_waits() {
    let mut o = small(Background::Inline);
    o.max_manifest_bytes = 64 << 10;
    o.memtable_bytes = 16 << 10;
    o.table_bytes = 4096;
    o.l0_compaction_trigger = 8;
    let case = Case {
        name: "manifest_roll_crash: rolls while GC jobs wait to delete inputs",
        opts: o,
        cycles: 3,
        steps: 16,
        cut_window: 400,
        aimed_pct: 50,
    };
    let seen = Cell::new((0u64, 0u64, 0u64));
    let step = |db: &Db, fs: &SimFs, t: &mut Track, rng: &mut SimRng, i: u64| {
        t.snaps.clear();
        for _ in 0..6 {
            write_some(db, t, rng, 0, i)?;
        }
        t.flush(db)?;
        let it = db.iter(IterOptions::default())?;
        t.write(db, &[Op::Range(b"k".to_vec(), Some(b"l".to_vec()))], false)?;
        counted(db, &seen, || aimed(fs, t, rng, 120, |t| t.compact_all(db)))?;
        for _ in 0..4 {
            write_some(db, t, rng, 30, i)?;
            aimed(fs, t, rng, 60, |t| t.flush(db))?;
        }
        drop(it);
        if i % 4 == 3 {
            t.check(db, rng, &format!("step {i}"));
        }
        Ok(())
    };
    let after = |_: &Db, fs: &SimFs, _: &View, ctx: &str| {
        for (_, m) in disk::tables(fs) {
            assert!(
                fs.exists(&disk::table_path(m.number)),
                "{ctx}: the manifest lists table {}, whose file is gone",
                m.number
            );
        }
    };
    let s = run_seeds(&case, &seeds(DEFAULT_SEEDS), &step, &after);
    let (v, _, _) = seen.get();
    eprintln!("{}: {s:?}; {v} versions dropped", case.name);
    assert!(s.cycles > 0, "{}: {s:?}", case.name);
    assert!(
        v > 0,
        "{}: compact_all dropped no version over every seed (§2.1)",
        case.name
    );
}
