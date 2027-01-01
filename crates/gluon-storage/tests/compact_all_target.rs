//! `Db::compact_all` targets the level that holds all the data.
//!
//! If `compact_all` merged everything into the deepest non-empty level D, that level could end over
//! its target, and in `Threads` mode the worker would then push a table one level down: a fresh
//! load could settle at `[0, 19, 1]` tables per level. So D is the deeper of the deepest non-empty
//! level and the shallowest level whose `level_target` holds all the data, capped at `MAX_LEVELS -
//! 1`. "All the data" is measured as merged: once the steps have merged everything into a level
//! over its target, the next step moves it one level down.
//!
//! Each case runs with small level targets (L1 32 KiB, multiplier 4: L2 128 KiB, L3 512 KiB) on a
//! store whose merged data is 128 to 512 KiB of tables (a table is at least four 4 KiB pages, so
//! the 1 KiB `table_bytes` outputs are 16 KiB files), so that moving the data into the deepest
//! non-empty level would overflow it:
//!
//! - only L0 holds tables, as after a fresh load;
//! - L0 and L1 hold tables, with L1 already over its target;
//! - one level, L1, over its target: it is not a no-op, the data moves;
//! - every level target 1 byte: D is capped at the deepest level;
//! - and the converse: data that fits L1 but sits in L3 stays in L3.
//!
//! Each must end in one level, the shallowest whose target holds the merged
//! data, holding exactly the model's surviving versions, and stay there: in
//! `Threads` the test waits for the background work to go idle (`compact()`
//! waits for a running compaction, then runs whatever the triggers still
//! ask for) and checks the shape again. A reopen keeps the shape. Every
//! case runs in `Inline`, `Manual` and `Threads`.

mod bg_util;
mod compact_all_util;
mod flush_drop_util;

use std::sync::Arc;

use compact_all_util::*;
use flush_drop_util::{History, check_reads_at};
use gluon_storage::db::{Background, LsmShape};
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, Options};

/// The deepest level (`compaction::MAX_LEVELS - 1`).
const LAST_LEVEL: usize = 31;

const BASE: u64 = 32 << 10;
const MULT: u64 = 4;

const MODES: [Background; 3] = [Background::Inline, Background::Manual, Background::Threads];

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

/// `base × mult^(level - 1)`, saturating (as the engine's
/// `compaction::level_target`).
fn target(base: u64, mult: u64, level: usize) -> u64 {
    let mut t = base;
    for _ in 1..level {
        t = t.saturating_mul(mult);
    }
    t
}

/// The shallowest level ≥ 1 whose target holds `bytes`, capped at the
/// deepest level.
fn level_for(base: u64, mult: u64, bytes: u64) -> usize {
    (1..=LAST_LEVEL)
        .find(|&l| target(base, mult, l) >= bytes)
        .unwrap_or(LAST_LEVEL)
}

fn total_bytes(s: &LsmShape) -> u64 {
    s.bytes.iter().sum()
}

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
        let sim = SimFs::new();
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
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

    /// Puts every `every`-th key of the universe with a value of 24 to 63
    /// bytes, and deletes every `del`-th (0: none).
    fn round(&mut self, round: u32, every: usize, del: usize) {
        let u = self.u.clone();
        for (i, k) in u.iter().enumerate() {
            if del != 0 && i % del == 0 {
                let s = self
                    .db()
                    .delete(k)
                    .unwrap_or_else(|e| panic!("{}: delete: {e}", self.ctx));
                self.h.record(k, s, None);
            } else if i % every == 0 {
                let n = 24 + self.rng.below(40) as usize;
                let mut v = format!("r{round}-").into_bytes();
                v.extend((0..n).map(|_| b'a' + self.rng.below(26) as u8));
                let s = self
                    .db()
                    .put(k, &v)
                    .unwrap_or_else(|e| panic!("{}: put: {e}", self.ctx));
                self.h.record(k, s, Some(&v));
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

    /// Closes and reopens with `opts`.
    fn reopen_with(&mut self, opts: Options) {
        let db = self.db.take().expect("open");
        db.close()
            .unwrap_or_else(|e| panic!("{}: close: {e}", self.ctx));
        self.opts = opts;
        self.db = Some(
            Db::open(Arc::clone(&self.fs), dir(), self.opts.clone())
                .unwrap_or_else(|e| panic!("{}: reopen: {e}", self.ctx)),
        );
    }
}

/// Runs `compact_all` on a store whose memtable is empty and checks it
/// ends in level `want` alone, below the deepest non-empty level of `built`,
/// and stays there. `want` is the level the merged data needs: its bytes fit
/// `want`'s target and not the target of the level above.
///
/// `built` is the shape the fixture was built with, before a worker with
/// something to do could run. In `Threads` that worker may have moved tables as
/// deep as `want` before this looks (a move is one manifest edit); in the other
/// modes the shape before the call must still be `built`.
fn compact_all_into(st: &mut Store, built: &LsmShape, want: usize) {
    let ctx = st.ctx.clone();
    let before = st.shape();
    assert_eq!(before.imms, 0, "{ctx}: fixture: {before:?}");
    if st.opts.background != Background::Threads {
        assert_eq!(
            &before, built,
            "{ctx}: fixture: tables moved before the call"
        );
    }
    let deepest = target_level(built, false).expect("fixture: no table");
    assert!(
        want > deepest,
        "{ctx}: fixture: L{want} is not below L{deepest}: {built:?}"
    );
    let (base, mult) = (st.opts.level_base_bytes, st.opts.level_multiplier);
    st.check_reads("before compact_all");

    st.db()
        .compact_all()
        .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));

    let after = st.shape();
    let raw = st.raw();
    check_one_level(&after, &raw, &*raw, want, &st.h, st.h.last, &ctx);
    assert!(
        after.bytes[want] <= target(base, mult, want),
        "{ctx}: L{want} is over its target ({} bytes): {after:?}",
        target(base, mult, want)
    );
    // Minimal: the level above could not hold the merged data, so neither
    // could the deepest non-empty level before the call.
    assert!(
        after.bytes[want] > target(base, mult, want - 1),
        "{ctx}: L{} ({} bytes) holds the merged data, yet it went to L{want}: {after:?}",
        want - 1,
        target(base, mult, want - 1)
    );
    st.check_reads("after compact_all");

    // Background idle: `compact()` waits for a running compaction, then
    // runs whatever the triggers still ask for. Nothing may move.
    st.compact();
    let idle = st.shape();
    assert_eq!(
        non_empty(&idle),
        vec![want],
        "{ctx}: no longer one level once the background work is idle: {idle:?}"
    );
    assert_eq!(
        idle.tables, after.tables,
        "{ctx}: tables moved after compact_all: {idle:?}"
    );

    let numbers = numbers_by_level(&raw);
    let opts = st.opts.clone();
    st.reopen_with(opts);
    st.compact();
    assert_eq!(
        numbers_by_level(&raw),
        numbers,
        "{ctx}: the tables changed across a reopen"
    );
    assert_eq!(st.shape().tables, after.tables, "{ctx}: shape after reopen");
    st.check_reads("after reopen");
}

/// Three L0 tables, the first a full round: no level below L0 holds a
/// table, so the deepest non-empty level rule picks L1 (32 KiB), but the
/// data needs L3 (128 to 512 KiB).
#[test]
fn only_l0_over_l1_ends_where_it_fits() {
    for mode in MODES {
        let ctx = format!("{mode:?}, only L0");
        let mut st = Store::new(options(mode, BASE, MULT), 0x23_1001, &ctx);
        st.round(0, 1, 0);
        st.flush();
        st.round(1, 2, 7);
        st.flush();
        st.round(2, 3, 0);
        st.flush();
        let s = st.shape();
        assert_eq!(non_empty(&s), vec![0], "{ctx}: fixture");
        compact_all_into(&mut st, &s, 3);
    }
}

/// L0 and L1 hold tables, L1 already over its target: the 10M case.
/// Built with huge targets, then reopened with the small ones.
#[test]
fn l0_and_l1_over_its_target_end_where_it_fits() {
    for mode in MODES {
        let ctx = format!("{mode:?}, L0 and L1");
        let mut st = Store::new(options(Background::Inline, 1 << 30, 10), 0x23_1002, &ctx);
        st.round(0, 1, 0);
        st.flush();
        st.compact();
        st.round(1, 2, 7);
        st.flush();
        st.round(2, 3, 11);
        st.flush();
        let s = st.shape();
        assert_eq!(non_empty(&s), vec![0, 1], "{ctx}: fixture: {s:?}");
        assert!(s.bytes[1] > BASE, "{ctx}: fixture: L1 fits: {s:?}");
        // In `Threads` the worker starts on L1 at once; `compact_all`
        // waits for it and still ends in L3.
        st.reopen_with(options(mode, BASE, MULT));
        compact_all_into(&mut st, &s, 3);
    }
}

/// A store in one level, L1, over its target: not a no-op, everything
/// moves to the level that holds it.
#[test]
fn one_level_over_its_target_moves_down() {
    for mode in MODES {
        let ctx = format!("{mode:?}, only L1");
        let mut st = Store::new(options(Background::Inline, 1 << 30, 10), 0x23_1003, &ctx);
        st.round(0, 1, 0);
        st.flush();
        st.round(1, 2, 5);
        st.flush();
        st.compact();
        let s = st.shape();
        assert_eq!(non_empty(&s), vec![1], "{ctx}: fixture: {s:?}");
        assert!(s.bytes[1] > BASE, "{ctx}: fixture: L1 fits: {s:?}");
        st.reopen_with(options(mode, BASE, MULT));
        compact_all_into(&mut st, &s, 3);
    }
}

/// Every target is 1 byte, so no level holds the data: D is capped at the
/// deepest level, which is never compacted further.
#[test]
fn no_level_holds_it_ends_in_the_deepest() {
    for mode in MODES {
        let ctx = format!("{mode:?}, 1-byte targets");
        let mut st = Store::new(options(mode, 1, 1), 0x23_1004, &ctx);
        st.round(0, 1, 0);
        st.flush();
        st.round(1, 4, 9);
        st.flush();
        assert_eq!(non_empty(&st.shape()), vec![0], "{ctx}: fixture");
        st.db()
            .compact_all()
            .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        let after = st.shape();
        let raw = st.raw();
        check_one_level(&after, &raw, &*raw, LAST_LEVEL, &st.h, st.h.last, &ctx);
        st.compact();
        assert_eq!(st.shape().tables, after.tables, "{ctx}: moved once idle");
        st.check_reads("after compact_all");
    }
}

/// The data fits the deepest non-empty level: that level is D (the deeper of the two levels that
/// decide it).
#[test]
fn deepest_level_still_wins_when_deeper() {
    for mode in MODES {
        let ctx = format!("{mode:?}, deepest L3");
        // L1's target is 1 byte, L2's 4 KiB and L3's 16 MiB, so
        // `compact()` settles the data in L3.
        let mut st = Store::new(options(Background::Inline, 1, 1 << 12), 0x23_1005, &ctx);
        st.round(0, 1, 0);
        st.flush();
        st.compact();
        st.round(1, 3, 8);
        st.flush();
        let s = st.shape();
        assert_eq!(non_empty(&s), vec![0, 3], "{ctx}: fixture: {s:?}");
        // Reopened with L1 1 MiB: the data needs only L1, but L3 is the
        // deepest non-empty level.
        st.reopen_with(options(mode, 1 << 20, 4));
        let s = st.shape();
        assert_eq!(
            level_for(1 << 20, 4, total_bytes(&s)),
            1,
            "{ctx}: fixture: {s:?}"
        );
        st.db()
            .compact_all()
            .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        let after = st.shape();
        let raw = st.raw();
        check_one_level(&after, &raw, &*raw, 3, &st.h, st.h.last, &ctx);
        st.compact();
        assert_eq!(st.shape().tables, after.tables, "{ctx}: moved once idle");
    }
}

/// A store in one level whose bytes equal that level's target exactly: it is within its target (the
/// triggers fire only above it), so `compact_all` is a no-op that writes nothing, in every mode.
#[test]
fn one_level_exactly_at_its_target_is_a_no_op() {
    for mode in MODES {
        let ctx = format!("{mode:?}, L1 at its target");
        let mut st = Store::new(options(Background::Inline, 1 << 30, 10), 0x23_1006, &ctx);
        st.round(0, 1, 0);
        st.flush();
        st.round(1, 2, 5);
        st.flush();
        st.compact();
        let s = st.shape();
        assert_eq!(non_empty(&s), vec![1], "{ctx}: fixture: {s:?}");
        assert!(s.tables[1] > 1, "{ctx}: fixture: {s:?}");
        // L1's target is exactly its bytes.
        st.reopen_with(options(mode, s.bytes[1], 10));
        assert_eq!(st.shape(), s, "{ctx}: the reopen changed the shape");

        let raw = st.raw();
        let files = all_files(&raw);
        let numbers = numbers_by_level(&raw);
        st.db()
            .compact_all()
            .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        assert_eq!(st.shape(), s, "{ctx}: shape changed");
        assert_eq!(
            numbers_by_level(&raw),
            numbers,
            "{ctx}: the tables changed: a level at its target is not over it"
        );
        assert!(
            all_files(&raw) == files,
            "{ctx}: files were created, removed or changed: a no-op writes nothing"
        );
        // Background idle: nothing is due either.
        st.compact();
        assert_eq!(st.shape(), s, "{ctx}: moved once idle");
        st.check_reads("after compact_all");
    }
}
