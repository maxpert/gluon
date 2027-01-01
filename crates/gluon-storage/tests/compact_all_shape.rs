//! The shape `Db::compact_all` leaves.
//!
//! Fixed stores, built with small `table_bytes`, `level_base_bytes` and
//! multipliers so that `compact()` (trigger-only) spreads them over several
//! levels, then fully compacted:
//!
//! - L0, L1 and L2 hold data (and the memtable): everything ends in L2;
//! - L0 to L3 hold data: everything ends in L3;
//! - only L0 (and the memtable), or only a memtable: everything ends in L1;
//! - an empty store, and stores already in one level (L1, L2), with an
//!   empty memtable: a no-op that writes nothing and creates no table
//!   number;
//! - every key deleted: nothing remains;
//! - a live snapshot: the bottom level keeps exactly what it needs.
//!
//! After each, level D holds exactly the model's surviving versions
//! (`compact_all_util::surviving`), sorted and non-overlapping; every other
//! level is empty; every table that existed at the start is gone (each was
//! an input); no stray table file is left; reads match the
//! model, again after a reopen.
//!
//! Also here: a failed merge or step poisons the store, and the store reopens with every write.
//!
//! Every case runs in `Inline`, `Manual` and `Threads` unless noted. Stores
//! that end in a level small enough for its target, so that a `Threads`
//! worker has nothing to do afterwards.

mod bg_util;
mod compact_all_util;
mod flush_drop_util;

use std::collections::BTreeSet;
use std::io;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bg_util::HookFs;
use compact_all_util::*;
use flush_drop_util::{History, check_reads_at, show};
use gluon_storage::db::{Background, LsmShape};
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, Error, Options};

const MODES: [Background; 3] = [Background::Inline, Background::Manual, Background::Threads];

/// L1's target. A table is at least four 4 KiB pages, so the 1 KiB `table_bytes` outputs are 16 KiB
/// files; the target holds 16 of them.
const BASE: u64 = 256 << 10;
/// L1's target for the multiplier-3 fixtures (L2 192 KiB, L3 576 KiB):
/// small enough that the first compaction reaches L3, large enough that L3
/// holds the merged data.
const DEEP_BASE: u64 = 64 << 10;

fn options(mode: Background, base: u64, mult: u64) -> Options {
    {
        let mut o = Options::plain();
        o.memtable_bytes = 1 << 20;
        o.wal_segment_bytes = 64 << 20;
        o.table_bytes = 1024;
        o.l0_compaction_trigger = 1000;
        o.l0_stop_trigger = 1000;
        // A merge of that many tables has a large reserve.
        o.memory_budget = 512 << 20;
        o.level_base_bytes = base;
        o.level_multiplier = mult;
        o.sync_writes = false;
        o.block_cache_bytes = 0;
        o.background = mode;
        o.max_imms = 8;
        o
    }
}

/// A store over `SimFs` and the history of every version written to it.
struct Store {
    sim: SimFs,
    fs: Arc<dyn Fs>,
    opts: Options,
    db: Option<Db>,
    h: History,
    rng: SimRng,
    u: Vec<Vec<u8>>,
    ctx: String,
}

impl Store {
    fn new(opts: Options, seed: u64, ctx: &str) -> Store {
        Store::over(SimFs::new(), None, opts, seed, ctx)
    }

    fn over(sim: SimFs, hook: Option<Arc<HookFs>>, opts: Options, seed: u64, ctx: &str) -> Store {
        let fs: Arc<dyn Fs> = match hook {
            Some(h) => h,
            None => Arc::new(sim.clone()),
        };
        let db = Db::open(Arc::clone(&fs), dir(), opts.clone())
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        Store {
            sim,
            fs,
            opts,
            db: Some(db),
            h: History::default(),
            rng: SimRng::new(seed),
            u: keys(300),
            ctx: ctx.to_string(),
        }
    }

    fn db(&self) -> &Db {
        self.db.as_ref().expect("open")
    }

    fn raw(&self) -> Arc<dyn Fs> {
        Arc::new(self.sim.clone())
    }

    fn value(&mut self, round: u32) -> Vec<u8> {
        let n = 24 + self.rng.below(40) as usize;
        let mut v = format!("r{round}-").into_bytes();
        v.extend((0..n).map(|_| b'a' + self.rng.below(26) as u8));
        v
    }

    fn put(&mut self, k: &[u8], round: u32) {
        let v = self.value(round);
        let s = self
            .db()
            .put(k, &v)
            .unwrap_or_else(|e| panic!("{}: put {}: {e}", self.ctx, show(k)));
        self.h.record(k, s, Some(&v));
    }

    fn del(&mut self, k: &[u8]) {
        let s = self
            .db()
            .delete(k)
            .unwrap_or_else(|e| panic!("{}: delete {}: {e}", self.ctx, show(k)));
        self.h.record(k, s, None);
    }

    /// Puts every key whose index is `0 mod every`, deletes those `0 mod
    /// del` (when `del > 0`).
    fn round(&mut self, round: u32, every: usize, del: usize) {
        let u = self.u.clone();
        for (i, k) in u.iter().enumerate() {
            if del > 0 && i % del == 0 {
                self.del(k);
            } else if i % every == 0 {
                self.put(k, round);
            }
        }
    }

    fn flush(&self) {
        self.db()
            .flush()
            .unwrap_or_else(|e| panic!("{}: flush: {e}", self.ctx));
    }

    fn compact(&self) {
        self.db()
            .compact()
            .unwrap_or_else(|e| panic!("{}: compact: {e}", self.ctx));
    }

    fn compact_all(&self) {
        self.db()
            .compact_all()
            .unwrap_or_else(|e| panic!("{}: compact_all: {e}", self.ctx));
    }

    fn shape(&self) -> LsmShape {
        self.db().shape()
    }

    fn check_reads(&self, what: &str) {
        check_reads_at(
            self.db(),
            None,
            self.h.last,
            &self.h,
            &self.u,
            &format!("{}: {what}", self.ctx),
        );
    }

    fn reopen(&mut self) {
        let db = self.db.take().expect("open");
        db.close()
            .unwrap_or_else(|e| panic!("{}: close: {e}", self.ctx));
        self.db = Some(
            Db::open(Arc::clone(&self.fs), dir(), self.opts.clone())
                .unwrap_or_else(|e| panic!("{}: reopen: {e}", self.ctx)),
        );
    }
}

/// Fixture precondition: the given levels hold tables, the others none.
fn assert_levels(s: &LsmShape, want: &[usize], ctx: &str) {
    assert_eq!(
        non_empty(s),
        want,
        "{ctx}: fixture: the store before compact_all is not shaped as the test needs: {s:?}"
    );
}

/// Full compaction of a store built by `build`, whose non-empty levels
/// before the call must be `levels`, ending in `d`. Checks the post
/// condition, that no table of the start is left, and the reopen.
fn full_compaction(
    mode: Background,
    opts: Options,
    levels: &[usize],
    d: usize,
    build: fn(&mut Store),
) {
    let ctx = format!("{mode:?}, levels {levels:?} into L{d}");
    let mut st = Store::new(opts, 0x23_0001 ^ d as u64, &ctx);
    build(&mut st);
    st.check_reads("before compact_all");
    let before = st.shape();
    assert_levels(&before, levels, &ctx);
    let start_tables = all_numbers(&st.raw());

    st.compact_all();

    let after = st.shape();
    let raw = st.raw();
    check_one_level(&after, &raw, &*raw, d, &st.h, st.h.last, &ctx);
    let left: BTreeSet<u64> = all_numbers(&raw)
        .intersection(&start_tables)
        .copied()
        .collect();
    assert!(
        left.is_empty(),
        "{ctx}: tables {left:?} of the start survive compact_all; every table is an input: \
         {after:?}"
    );
    assert!(
        after.tables[d] > 1,
        "{ctx}: L{d} is one table; outputs are cut at table_bytes: {after:?}"
    );
    st.check_reads("after compact_all");

    let numbers = numbers_by_level(&raw);
    st.reopen();
    assert_eq!(
        numbers_by_level(&raw),
        numbers,
        "{ctx}: the tables changed across a reopen"
    );
    let reopened = st.shape();
    assert_eq!(reopened.tables, after.tables, "{ctx}: shape after reopen");
    assert_eq!(
        reopened.entries, after.entries,
        "{ctx}: entries after reopen"
    );
    st.check_reads("after reopen");
}

/// L0, L1 and L2 hold tables and the memtable holds writes.
fn three_levels(st: &mut Store) {
    st.round(0, 1, 0);
    st.flush();
    st.compact();
    st.round(1, 3, 7);
    st.flush();
    st.round(2, 5, 11);
}

#[test]
fn l0_l1_l2_end_in_l2() {
    for mode in MODES {
        full_compaction(mode, options(mode, BASE, 16), &[0, 1, 2], 2, three_levels);
    }
}

/// L0 to L3 hold tables, a memtable writes; multiplier 2.
fn four_levels(st: &mut Store) {
    st.round(0, 1, 0);
    st.flush();
    st.compact();
    st.round(1, 2, 9);
    st.flush();
    st.round(2, 4, 13);
}

#[test]
fn l0_to_l3_end_in_l3() {
    // The deterministic modes only: in `Threads` a worker may move tables on once `compact_all`
    // returned.
    for mode in [Background::Inline, Background::Manual] {
        full_compaction(
            mode,
            options(mode, DEEP_BASE, 3),
            &[0, 1, 2, 3],
            3,
            four_levels,
        );
    }
}

/// Three L0 tables, then a memtable.
fn only_l0(st: &mut Store) {
    st.round(0, 1, 0);
    st.flush();
    st.round(1, 2, 5);
    st.flush();
    st.round(2, 3, 0);
    st.flush();
    st.round(3, 7, 4);
}

#[test]
fn only_l0_ends_in_l1() {
    for mode in MODES {
        full_compaction(mode, options(mode, 1 << 30, 10), &[0], 1, only_l0);
    }
}

fn only_memtable(st: &mut Store) {
    st.round(0, 1, 0);
    st.round(1, 3, 5);
}

#[test]
fn only_a_memtable_ends_in_l1() {
    for mode in MODES {
        full_compaction(mode, options(mode, 1 << 30, 10), &[], 1, only_memtable);
    }
}

/// Every file of the store with its bytes, before and after a call that
/// must be a no-op.
fn assert_no_op(st: &Store, what: &str) {
    let raw = st.raw();
    let shape = st.shape();
    let files = all_files(&raw);
    let numbers = numbers_by_level(&raw);
    st.compact_all();
    let ctx = format!("{}: {what}", st.ctx);
    assert_eq!(st.shape(), shape, "{ctx}: shape changed");
    assert_eq!(
        numbers_by_level(&raw),
        numbers,
        "{ctx}: the tables per level changed: a one-level store must not be rewritten"
    );
    let after = all_files(&raw);
    let names = |f: &[(std::path::PathBuf, Vec<u8>)]| -> Vec<String> {
        f.iter().map(|(p, _)| p.display().to_string()).collect()
    };
    assert_eq!(
        names(&after),
        names(&files),
        "{ctx}: files were created or removed (a new table number?)"
    );
    for ((p, a), (_, b)) in after.iter().zip(&files) {
        assert!(
            a == b,
            "{ctx}: {} changed ({} bytes, was {}): a no-op writes nothing",
            p.display(),
            a.len(),
            b.len()
        );
    }
    st.check_reads(what);
}

#[test]
fn empty_store_is_a_no_op() {
    for mode in MODES {
        let st = Store::new(options(mode, BASE, 16), 1, &format!("{mode:?}, empty"));
        assert_no_op(&st, "compact_all of an empty store");
        assert!(
            st.shape().tables.iter().all(|n| *n == 0),
            "{mode:?}: {:?}",
            st.shape()
        );
        assert!(
            table_file_numbers(&*st.raw()).is_empty(),
            "{mode:?}: table files in an empty store"
        );
    }
}

#[test]
fn store_already_in_l1_is_a_no_op() {
    for mode in MODES {
        let ctx = format!("{mode:?}, only L1");
        let mut st = Store::new(options(mode, 1 << 30, 10), 2, &ctx);
        st.round(0, 1, 0);
        st.flush();
        st.round(1, 3, 4);
        st.flush();
        st.compact();
        assert_levels(&st.shape(), &[1], &ctx);
        assert!(st.shape().tables[1] > 1, "{ctx}: fixture: {:?}", st.shape());
        assert_no_op(&st, "compact_all of a store in L1");
        assert_no_op(&st, "a second compact_all");
    }
}

#[test]
fn store_already_in_l2_is_a_no_op() {
    for mode in MODES {
        let ctx = format!("{mode:?}, only L2");
        // L1's target is 1 byte, so `compact()` empties L1 into L2, whose
        // target is huge.
        let mut st = Store::new(options(mode, 1, 1 << 40), 3, &ctx);
        st.round(0, 1, 0);
        st.flush();
        st.round(1, 2, 6);
        st.flush();
        st.compact();
        assert_levels(&st.shape(), &[2], &ctx);
        assert_no_op(&st, "compact_all of a store in L2");
    }
}

#[test]
fn a_second_compact_all_is_a_no_op() {
    for mode in [Background::Inline, Background::Manual] {
        let ctx = format!("{mode:?}, twice");
        let mut st = Store::new(options(mode, DEEP_BASE, 3), 4, &ctx);
        four_levels(&mut st);
        st.compact_all();
        assert_levels(&st.shape(), &[3], &ctx);
        assert_no_op(&st, "a second compact_all");
    }
}

#[test]
fn every_key_deleted_leaves_no_table() {
    for mode in MODES {
        let ctx = format!("{mode:?}, all deleted");
        let mut st = Store::new(options(mode, BASE, 16), 5, &ctx);
        st.round(0, 1, 0);
        st.flush();
        st.compact();
        st.round(1, 2, 0);
        st.flush();
        assert_levels(&st.shape(), &[0, 1, 2], &ctx);
        let u = st.u.clone();
        for k in &u {
            st.del(k);
        }
        st.compact_all();
        let s = st.shape();
        let raw = st.raw();
        check_one_level(&s, &raw, &*raw, 2, &st.h, st.h.last, &ctx);
        assert!(s.tables.iter().all(|n| *n == 0), "{ctx}: {s:?}");
        assert!(
            table_file_numbers(&*raw).is_empty(),
            "{ctx}: table files remain"
        );
        st.check_reads("after compact_all");
        st.reopen();
        assert!(st.shape().tables.iter().all(|n| *n == 0), "{ctx}: reopen");
        st.check_reads("after reopen");
    }
}

#[test]
fn a_live_snapshot_keeps_what_it_reads_in_the_bottom_level() {
    for mode in MODES {
        let ctx = format!("{mode:?}, snapshot");
        let mut st = Store::new(options(mode, BASE, 16), 6, &ctx);
        st.round(0, 1, 0);
        st.flush();
        st.compact();
        st.round(1, 3, 7);
        st.flush();
        let snap = st.db().snapshot();
        let at = snap.seq();
        st.round(2, 2, 5);
        st.flush();
        st.round(3, 9, 4);
        assert_levels(&st.shape(), &[0, 1, 2], &ctx);
        let u = st.u.clone();
        check_reads_at(
            st.db(),
            Some(&snap),
            at,
            &st.h,
            &u,
            &format!("{ctx}: before"),
        );

        st.compact_all();
        let s = st.shape();
        let raw = st.raw();
        // Versions above the snapshot are kept, tombstones too; at or below
        // it the newest is kept, unless a tombstone.
        check_one_level(&s, &raw, &*raw, 2, &st.h, at, &ctx);
        let live = st.h.latest().len() as u64;
        assert!(
            s.entries[2] > live,
            "{ctx}: the snapshot holds versions beyond the {live} live keys: {s:?}"
        );
        check_reads_at(
            st.db(),
            Some(&snap),
            at,
            &st.h,
            &u,
            &format!("{ctx}: after"),
        );
        st.check_reads("after compact_all");

        // Released: the next full compaction drops what only it needed.
        drop(snap);
        st.put(b"k0001", 9);
        st.compact_all();
        let s = st.shape();
        check_one_level(&s, &raw, &*raw, 2, &st.h, st.h.last, &ctx);
        assert_eq!(s.entries[2], st.h.latest().len() as u64, "{ctx}: {s:?}");
        st.check_reads("after the second compact_all");
    }
}

// ---------------------------------------------------------------------------
// A failed step poisons the store

/// How a `compact_all` runs. Phase 0 is its flush in both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum How {
    /// Phase 1 merges L0, L1 and L2.
    AtOnce,
    /// Phase 1 is the L0→L1 step, phase 2 L1→L2, phase 3 L2→L3: the merge
    /// has a source more than the compaction's reserve holds.
    LevelByLevel,
}

/// Fails the `point` of phase `edit` of a `compact_all` with an I/O error,
/// power on.
fn failed_step(mode: Background, how: How, edit: u64, point: Point) {
    let ctx = format!("{mode:?}, {how:?}, {point:?} of phase {edit} fails");
    let (base, mult, build, levels): (_, _, fn(&mut Store), &[usize]) = match how {
        How::AtOnce => (BASE, 16, three_levels, &[0, 1, 2]),
        How::LevelByLevel => (DEEP_BASE, 3, four_levels, &[0, 1, 2, 3]),
    };
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let mut st = Store::over(
        sim,
        Some(Arc::clone(&hook)),
        options(mode, base, mult),
        7,
        &ctx,
    );
    build(&mut st);
    assert_levels(&st.shape(), levels, &ctx);
    // No level reaches its target from here on, so no background
    // compaction adds an edit between the steps (the slot is claimed per
    // step) and shifts the phase the hook aims at.
    st.opts.level_base_bytes = 1 << 30;
    if how == How::LevelByLevel {
        // Five sources, L0's table, the flush's and a level each, and room for
        // 2 + 1 + 1. L0 is below its trigger until the call flushes.
        assert_eq!(st.shape().tables[0], 1, "{ctx}: fixture");
        (st.opts.l0_compaction_trigger, st.opts.l0_stop_trigger) = (2, 2);
        st.opts.max_imms = 1;
    }
    st.reopen();

    let phases = Arc::new(Mutex::new(Phases::default()));
    let fired = Arc::new(AtomicBool::new(false));
    {
        let (phases, fired) = (Arc::clone(&phases), Arc::clone(&fired));
        hook.set_hook(move |ev| {
            if fired.load(Ordering::SeqCst) {
                return Ok(());
            }
            let hit = phases
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .on(ev, Some((edit, point)));
            if hit {
                fired.store(true, Ordering::SeqCst);
                return Err(io::Error::other("injected by the test"));
            }
            Ok(())
        });
    }
    let r = st.db().compact_all();
    hook.clear_hook();
    assert!(
        fired.load(Ordering::SeqCst),
        "{ctx}: the point was never reached: {}",
        show_log(&phases.lock().unwrap().log)
    );
    assert!(
        r.is_err(),
        "{ctx}: compact_all returned Ok after a failed step"
    );
    assert!(
        matches!(st.db().put(b"after", b"x"), Err(Error::Poisoned)),
        "{ctx}: a write after the failed step is not Poisoned"
    );
    assert!(
        matches!(st.db().compact_all(), Err(Error::Poisoned)),
        "{ctx}: compact_all on a poisoned store is not Poisoned"
    );
    // Reopen in the same boot: every write is there (the flush, phase 0,
    // finished before any step).
    drop(st.db.take());
    st.db = Some(
        Db::open(Arc::clone(&st.fs), dir(), st.opts.clone())
            .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}")),
    );
    st.check_reads("after reopen");
    // (A `Threads` worker may now be compacting the reopened store's L1,
    // which is over its target: the files are checked once the full
    // compaction below has waited for it.)
    st.compact_all();
    assert_levels(&st.shape(), &levels[levels.len() - 1..], &ctx);
    st.check_reads("after a full compaction on the reopened store");
    let raw = st.raw();
    assert_eq!(
        table_file_numbers(&*raw),
        all_numbers(&raw),
        "{ctx}: stray table files after the reopened store's full compaction"
    );
}

#[test]
fn a_failed_step_poisons_the_store() {
    for mode in MODES {
        failed_step(mode, How::AtOnce, 1, Point::OutputAppend(0));
        failed_step(mode, How::AtOnce, 1, Point::EditAppend);
        failed_step(mode, How::AtOnce, 1, Point::FirstRemove);
        // A step after one that committed.
        failed_step(mode, How::LevelByLevel, 2, Point::EditAppend);
        failed_step(mode, How::LevelByLevel, 2, Point::FirstRemove);
    }
}

#[test]
fn compact_all_keeps_edge_keys() {
    // `FF` runs and the empty key sort to both ends of every level; the
    // fixtures above hold them. This checks them by name.
    let mode = Background::Inline;
    let ctx = "edge keys";
    let mut st = Store::new(options(mode, BASE, 16), 8, ctx);
    three_levels(&mut st);
    st.compact_all();
    for k in [
        b"".to_vec(),
        b"\x00".to_vec(),
        b"\xff".to_vec(),
        vec![0xFF; 8],
        vec![0xFF; 300],
    ] {
        assert_eq!(
            st.db().get(&k).unwrap().as_ref(),
            st.h.get_at(&k, st.h.last),
            "{ctx}: get {}",
            show(&k)
        );
    }
}
