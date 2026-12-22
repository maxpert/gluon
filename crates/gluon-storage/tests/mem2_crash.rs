//! Slice MEM-2: power cuts while `finish` copies large values
//! (`the design notes`, acceptance 4). Green before
//! the slice; parts A (compaction) and B (flush) both keep it green.
//!
//! `tests/g3c_crash.rs` cuts flushes and compactions of a few large values
//! anywhere. Here the cut falls on an **append to the table being
//! written**: with large values almost all of these are `finish`'s, and once
//! it copies in pieces they fall between two pieces.
//!
//! - `a_cut_at_every_append_of_finish`: one fixed flush and one fixed
//!   compaction, cut before each of their appends in turn, `PowerLoss` and
//!   `Process`.
//! - `random_cuts_while_finish_copies`: several crash and recover cycles on
//!   one timeline, puts, overwrites and deletes. Seeds: `GLUON_CRASH_SEEDS`
//!   (default 8), `GLUON_CRASH_SEED=n` replays one.
//!
//! After each crash: the store opens, every key reads as the model has it
//! (every write is synced), no `build-` file is left, `Db::verify` finds
//! nothing, and the interrupted step then runs to its end.

mod bg_util;
mod mem2_util;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bg_util::{Ev, HookFs};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::{Db, Options};
use mem2_util::*;

const KEYS: u64 = 14;

fn opts() -> Options {
    let mut o = mem2_util::opts();
    o.background = Background::Inline;
    o.sync_writes = true;
    o.memtable_bytes = 32 << 20;
    o.table_bytes = 1 << 20;
    // Only the tests' own flushes and compactions run.
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    Flush,
    Compact,
}

impl Target {
    fn run(self, db: &Db) -> gluon_storage::Result<()> {
        match self {
            Target::Flush => db.flush(),
            Target::Compact => db.compact(),
        }
    }
}

fn open_sim(fs: &SimFs, ctx: &str) -> Db {
    Db::open(Arc::new(fs.clone()), Path::new(bg_util::DIR), opts())
        .unwrap_or_else(|e| panic!("{ctx}: open: {e}"))
}

/// Runs `target` on `sim`, whose power is cut before append number `cut` to
/// a `build-` file (`None`: never). Returns the count of those appends and
/// the longest.
fn run(sim: &SimFs, target: Target, cut: Option<u64>, ctx: &str) -> (u64, u64) {
    let fs = HookFs::over(sim);
    let inner: Arc<dyn Fs> = fs.clone();
    let db = Db::open(inner, Path::new(bg_util::DIR), opts())
        .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let (count, longest) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    let (c, l, s) = (Arc::clone(&count), Arc::clone(&longest), sim.clone());
    fs.set_hook(move |ev| {
        if let Ev::Append { path, len } = ev
            && is_build(path)
        {
            l.fetch_max(*len as u64, Ordering::SeqCst);
            if cut == Some(c.fetch_add(1, Ordering::SeqCst)) {
                s.cut_power();
            }
        }
        Ok(())
    });
    let r = target.run(&db);
    fs.clear_hook();
    match cut {
        None => r.unwrap_or_else(|e| panic!("{ctx}: {target:?}: {e}")),
        Some(_) => assert!(
            r.is_err() && sim.is_powered_off(),
            "{ctx}: test bug: the cut never came"
        ),
    }
    drop(db);
    (count.load(Ordering::SeqCst), longest.load(Ordering::SeqCst))
}

/// A crash of `sim`, recovered and checked; `target` then runs whole on a
/// copy. Returns the recovered image, its store closed.
fn recover(
    sim: &SimFs,
    kind: CrashKind,
    rng: &mut SimRng,
    target: Target,
    m: &Model,
    ctx: &str,
) -> SimFs {
    let img = sim.crash(kind, rng);
    let check = |db: &Db, img: &SimFs, ctx: &str| {
        check_gets(db, m, ctx);
        for i in (0..KEYS).filter(|i| !m.contains_key(i)) {
            let got = db.get(&key(i));
            let got = got.unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}"));
            assert!(got.is_none(), "{ctx}: key {i} was deleted or never written");
        }
        let left = build_files(img, Path::new(bg_util::DIR));
        assert!(left.is_empty(), "{ctx}: {left:?} remain");
        let r = db.verify().unwrap_or_else(|e| panic!("{ctx}: verify: {e}"));
        assert!(r.is_clean(), "{ctx}: {:?}", r.problems);
    };
    let db = open_sim(&img, ctx);
    check(&db, &img, ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    let again = img.fork();
    let ctx = format!("{ctx}, run again");
    let db = open_sim(&again, &ctx);
    target.run(&db).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    check(&db, &again, &ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    img
}

fn put(db: &Db, m: &mut Model, i: u64, tag: u64, len: usize) {
    db.put(&key(i), &noise(tag, len)).expect("put");
    m.insert(i, (tag, len));
}

/// L1 (several tables), one L0 table over it, and a memtable, each only
/// large values.
fn base() -> (SimFs, Model) {
    let fs = SimFs::new();
    let db = open_sim(&fs, "fixture");
    let mut m = Model::new();
    let len = |n: u64| SEGMENT + 1 + (n * 37_123 % 230_000) as usize;
    for i in 0..KEYS {
        put(&db, &mut m, i, i, len(i));
    }
    db.flush().expect("flush");
    db.compact().expect("compact");
    for i in (0..KEYS).step_by(2) {
        put(&db, &mut m, i, 100 + i, len(100 + i));
    }
    db.flush().expect("flush");
    for i in (0..KEYS).step_by(3) {
        put(&db, &mut m, i, 200 + i, len(200 + i));
    }
    db.delete(&key(1)).expect("delete");
    m.remove(&1);
    let s = db.shape();
    assert!(s.tables[0] == 1 && s.tables[1] >= 2, "test bug: {s:?}");
    db.close().expect("close");
    (fs, m)
}

#[test]
fn a_cut_at_every_append_of_finish() {
    let (fs, m) = base();
    for target in [Target::Flush, Target::Compact] {
        let (n, longest) = run(&fs.fork(), target, None, "dry run");
        println!("{target:?}: {n} appends to its tables, the longest {longest} B");
        assert!(
            n >= 4 && longest >= SEGMENT as u64,
            "test bug: {target:?} copies no large value: {n} appends, the longest {longest} B"
        );
        for cut in 0..n {
            for kind in [CrashKind::PowerLoss, CrashKind::Process] {
                let ctx = format!("{target:?} cut at append {cut} of {n}, {kind:?}");
                let sim = fs.fork();
                run(&sim, target, Some(cut), &ctx);
                recover(&sim, kind, &mut SimRng::new(cut), target, &m, &ctx);
            }
        }
    }
}

#[test]
fn random_cuts_while_finish_copies() {
    const CYCLES: u64 = 4;
    for seed in bg_util::seeds("GLUON_CRASH_SEEDS", "GLUON_CRASH_SEED", 8) {
        let mut rng = SimRng::new(seed ^ 0x4D32_C8A5);
        let mut img = SimFs::new();
        let mut m = Model::new();
        for cycle in 0..CYCLES {
            let mut ctx =
                format!("seed {seed} (replay with GLUON_CRASH_SEED={seed}), cycle {cycle}");
            let target = if rng.chance(1, 2) {
                Target::Flush
            } else {
                Target::Compact
            };
            // One memtable, or two L0 tables to compact.
            let db = open_sim(&img, &ctx);
            for round in 0..2 {
                for n in 0..3 + rng.below(5) {
                    let i = rng.below(KEYS);
                    // The first is a put, so that a flush has a value.
                    if n > 0 && rng.chance(1, 5) {
                        db.delete(&key(i)).expect("delete");
                        m.remove(&i);
                    } else {
                        let len = SEGMENT + 1 + rng.below(1 << 20) as usize;
                        put(&db, &mut m, i, rng.next_u64(), len);
                    }
                }
                if target == Target::Compact || round == 0 {
                    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
                }
            }
            db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));

            let (n, _) = run(&img.fork(), target, None, &ctx);
            assert!(n > 0, "{ctx}: test bug: {target:?} wrote no table");
            let cut = rng.below(n);
            let kind = if rng.chance(1, 2) {
                CrashKind::PowerLoss
            } else {
                CrashKind::Process
            };
            ctx = format!("{ctx}, {target:?} cut at append {cut} of {n}, {kind:?}");
            run(&img, target, Some(cut), &ctx);
            img = recover(&img, kind, &mut rng, target, &m, &ctx);
        }
    }
}
