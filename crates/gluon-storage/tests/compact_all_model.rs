//! Slice 023, acceptance 2: a model differential of `Db::compact_all` in
//! every mode.
//!
//! Random puts, deletes and batches over a key universe with edge keys
//! (empty, `00`, `FF` runs), snapshots taken and released, flushes (by size
//! and by `flush()`), triggered compactions (`compact()`, and the L0
//! trigger), `compact_all()` calls, and reopens. Small `table_bytes`,
//! `level_base_bytes` and multipliers spread the store over several levels
//! between full compactions.
//!
//! Around every `compact_all`:
//!
//! - before and after it, every live snapshot reads exactly the model at
//!   its seq (`get_at` of every key, a full `scan_at`), and the latest view
//!   is the model's newest;
//! - after it, every table is in one level D, at least the deepest level
//!   that held a table before the call (L1 if only L0 did), and D holds
//!   exactly the model's surviving versions (`compact_all_util::surviving`
//!   at the oldest live snapshot, or the last seq): in particular no
//!   tombstone is left when no snapshot is live, since D is the bottom.
//!   (`compact_all`'s flush may run the triggers, as `flush()` does in
//!   `Inline` and `Manual`, which can make D deeper than before the call;
//!   the spec computes D after the flush.)
//! - In `Threads`, the compaction worker may move D on once the call
//!   returns, if D is over its target: the test then calls `compact()`,
//!   which waits for it, and checks that the levels above D are empty and
//!   that the levels from D down hold exactly the surviving versions.
//!
//! Some calls are followed at once by a reopen (snapshots are released
//! first; they do not survive one): the tables are unchanged, the latest
//! view is the model's, and a snapshot taken after the reopen reads it.
//!
//! Over each mode's seeds, at least one call must have run with no
//! snapshot live (the tombstone case) and one with a snapshot live.
//!
//! Seeds: `GLUON_COMPACT_ALL_SEEDS` (default 16 per mode), or
//! `GLUON_COMPACT_ALL_SEED=n` to replay one. A failure names its seed and
//! mode.

mod bg_util;
mod compact_all_util;
mod flush_drop_util;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use compact_all_util::*;
use flush_drop_util::{History, check_reads_at, panic_text, rand_batch, seeds};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Options, Snapshot};

const OPS: u64 = 360;
const MAX_SNAPS: usize = 4;

fn options(mode: Background, rng: &mut SimRng) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 2048 + rng.below(4096) as usize;
        o.wal_segment_bytes = 4096 + rng.below(1 << 16);
        o.block_bytes = 128 + rng.below(512) as usize;
        o.table_bytes = 1024 + rng.below(2048);
        o.l0_compaction_trigger = 2 + rng.below(3) as usize;
        o.l0_stop_trigger = 64;
        o.level_base_bytes = (8 << 10) + rng.below(8 << 10);
        o.level_multiplier = 2 + rng.below(8);
        o.sync_writes = false;
        o.block_cache_bytes = if rng.chance(1, 2) { 0 } else { 64 << 10 };
        o.background = mode;
        o.max_imms = 8;
        o
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct Stats {
    calls: u64,
    with_snapshot: u64,
    without_snapshot: u64,
    multi_step: u64,
    reopens: u64,
    versions_dropped: u64,
}

impl Stats {
    fn add(&mut self, o: &Stats) {
        self.calls += o.calls;
        self.with_snapshot += o.with_snapshot;
        self.without_snapshot += o.without_snapshot;
        self.multi_step += o.multi_step;
        self.reopens += o.reopens;
        self.versions_dropped += o.versions_dropped;
    }
}

struct Run {
    mode: Background,
    seed: u64,
    rng: SimRng,
    opts: Options,
    sim: SimFs,
    db: Option<Db>,
    u: Vec<Vec<u8>>,
    h: History,
    snaps: Vec<Snapshot>,
    op: u64,
    stats: Stats,
}

impl Run {
    fn new(mode: Background, seed: u64) -> Run {
        let mut rng = SimRng::new(seed.wrapping_mul(0xA24B_AED4_963E_E407) ^ 0x0023_0002);
        let opts = options(mode, &mut rng);
        let sim = SimFs::new();
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        let db = Db::open(fs, dir(), opts.clone()).expect("open");
        Run {
            mode,
            seed,
            rng,
            opts,
            sim,
            db: Some(db),
            u: keys(120),
            h: History::default(),
            snaps: Vec::new(),
            op: 0,
            stats: Stats::default(),
        }
    }

    fn ctx(&self) -> String {
        format!(
            "{:?} seed {} (GLUON_COMPACT_ALL_SEED={}), op {}",
            self.mode, self.seed, self.seed, self.op
        )
    }

    fn db(&self) -> &Db {
        self.db.as_ref().expect("open")
    }

    fn raw(&self) -> Arc<dyn Fs> {
        Arc::new(self.sim.clone())
    }

    fn oldest(&self) -> Seq {
        self.snaps
            .iter()
            .map(Snapshot::seq)
            .min()
            .map_or(self.h.last, |s| s.min(self.h.last))
    }

    /// In `Manual`, runs the pending background steps, so that no write
    /// waits for a flush or an L0 stall only another thread could end.
    fn relieve(&self) {
        if self.mode == Background::Manual {
            bg_util::drain(self.db(), 10_000, &self.ctx());
        }
    }

    fn check_all(&self, what: &str) {
        let ctx = format!("{}: {what}", self.ctx());
        check_reads_at(self.db(), None, self.h.last, &self.h, &self.u, &ctx);
        for s in &self.snaps {
            check_reads_at(self.db(), Some(s), s.seq(), &self.h, &self.u, &ctx);
        }
    }

    fn write(&mut self) {
        let (ops, batch) = rand_batch(&mut self.rng, &self.u, 3);
        let s = self
            .db()
            .write(&batch, false)
            .unwrap_or_else(|e| panic!("{}: write: {e}", self.ctx()));
        self.h.record_batch(&ops, s);
    }

    fn compact_all(&mut self) {
        // A write first, so the memtable is never empty: the call then runs
        // every step down to D, and D's content is fully determined. (A
        // store already in one level with an empty memtable is a no-op that
        // keeps whatever versions D holds; `compact_all_shape` covers it.)
        self.write();
        self.relieve();
        self.check_all("before compact_all");
        let before = self.db().shape();
        let min_d = target_level(&before, true).unwrap_or(1);
        let oldest = self.oldest();
        if self.snaps.is_empty() {
            self.stats.without_snapshot += 1;
        } else {
            self.stats.with_snapshot += 1;
        }
        if min_d >= 2 {
            self.stats.multi_step += 1;
        }
        self.stats.calls += 1;

        self.db()
            .compact_all()
            .unwrap_or_else(|e| panic!("{}: compact_all: {e}", self.ctx()));

        let ctx = format!(
            "{}: after compact_all (before: {:?})",
            self.ctx(),
            before.tables
        );
        let raw = self.raw();
        let want = surviving(&self.h, oldest);
        let all_versions: usize = self.h.keys.values().map(Vec::len).sum();
        let tombstones_live = want.iter().filter(|v| v.value.is_none()).count();
        if self.snaps.is_empty() {
            assert_eq!(
                tombstones_live, 0,
                "{ctx}: model: no snapshot, so no tombstone survives a bottom merge"
            );
        }
        self.stats.versions_dropped += (all_versions - want.len()) as u64;
        if self.mode == Background::Threads {
            // Wait for a worker that moves D on (see the module docs).
            self.db()
                .compact()
                .unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
            let s = self.db().shape();
            let levels = non_empty(&s);
            if let Some(&top) = levels.first() {
                assert!(
                    top >= min_d,
                    "{ctx}: tables in L{top}, above L{min_d}, the deepest level before: {s:?}"
                );
            }
            let mut got = Vec::new();
            for l in levels.iter().copied() {
                let (e, metas) = level_entries(&raw, l);
                check_sorted_disjoint(&metas, &ctx);
                got.extend(e);
            }
            got.sort_by(|a, b| a.key.cmp(&b.key).then(b.seq.cmp(&a.seq)));
            check_entries(&got, &want, &ctx);
        } else {
            let s = self.db().shape();
            let levels = non_empty(&s);
            assert!(
                levels.len() <= 1,
                "{ctx}: tables in more than one level: {s:?}"
            );
            let d = levels.first().copied().unwrap_or(min_d);
            assert!(
                d >= min_d,
                "{ctx}: everything in L{d}, above L{min_d}, the deepest level before: {s:?}"
            );
            check_one_level(&s, &raw, &*raw, d, &self.h, oldest, &ctx);
        }
        self.check_all("after compact_all");

        if self.rng.chance(1, 3) {
            self.reopen_after_compact_all();
        }
    }

    fn reopen(&mut self) {
        self.snaps.clear();
        let db = self.db.take().expect("open");
        db.close()
            .unwrap_or_else(|e| panic!("{}: close: {e}", self.ctx()));
        let fs: Arc<dyn Fs> = Arc::new(self.sim.clone());
        self.db = Some(
            Db::open(fs, dir(), self.opts.clone())
                .unwrap_or_else(|e| panic!("{}: reopen: {e}", self.ctx())),
        );
        self.stats.reopens += 1;
    }

    fn reopen_after_compact_all(&mut self) {
        let raw = self.raw();
        if self.mode == Background::Threads {
            // A worker may still move tables: compare the data only.
            self.reopen();
        } else {
            let tables = numbers_by_level(&raw);
            let s = self.db().shape();
            self.reopen();
            assert_eq!(
                numbers_by_level(&raw),
                tables,
                "{}: the tables changed across a reopen after compact_all",
                self.ctx()
            );
            assert_eq!(self.db().shape().tables, s.tables, "{}: shape", self.ctx());
        }
        self.check_all("after reopen");
        let snap = self.db().snapshot();
        check_reads_at(
            self.db(),
            Some(&snap),
            snap.seq(),
            &self.h,
            &self.u,
            &format!("{}: a snapshot after reopen", self.ctx()),
        );
        self.snaps.push(snap);
    }

    fn step(&mut self) {
        self.relieve();
        match self.rng.below(100) {
            0..=69 => self.write(),
            70..=76 => {
                if self.snaps.len() < MAX_SNAPS {
                    let s = self.db().snapshot();
                    self.snaps.push(s);
                }
            }
            77..=82 => {
                if !self.snaps.is_empty() {
                    let i = self.rng.below(self.snaps.len() as u64) as usize;
                    self.snaps.remove(i);
                }
            }
            83..=86 => self
                .db()
                .flush()
                .unwrap_or_else(|e| panic!("{}: flush: {e}", self.ctx())),
            87..=89 => self
                .db()
                .compact()
                .unwrap_or_else(|e| panic!("{}: compact: {e}", self.ctx())),
            90..=91 => {
                if self.rng.chance(1, 2) {
                    // The no-snapshot case, so tombstones must go.
                    self.snaps.clear();
                }
                self.compact_all();
            }
            92..=93 => self.compact_all(),
            94 => {
                self.reopen();
                self.check_all("after reopen");
            }
            _ => self.check_all("check"),
        }
    }

    fn run(mut self) -> Stats {
        for i in 0..OPS {
            self.op = i;
            self.step();
        }
        self.snaps.clear();
        self.compact_all();
        self.stats
    }
}

fn run_mode(mode: Background) {
    let mut total = Stats::default();
    let list = seeds("GLUON_COMPACT_ALL_SEEDS", "GLUON_COMPACT_ALL_SEED", 16);
    for &seed in &list {
        match catch_unwind(AssertUnwindSafe(|| Run::new(mode, seed).run())) {
            Ok(s) => total.add(&s),
            Err(p) => panic!(
                "{mode:?} seed {seed} failed (replay with GLUON_COMPACT_ALL_SEED={seed}): {}",
                panic_text(&*p)
            ),
        }
    }
    eprintln!("{mode:?}, {} seeds: {total:?}", list.len());
    assert!(total.calls > 0, "{mode:?}: no compact_all ran: {total:?}");
    if list.len() >= 3 {
        assert!(
            total.without_snapshot > 0 && total.with_snapshot > 0,
            "{mode:?}: calls must run with and without a snapshot: {total:?}"
        );
        assert!(
            total.multi_step > 0,
            "{mode:?}: no call had two steps: {total:?}"
        );
        assert!(total.reopens > 0, "{mode:?}: no reopen: {total:?}");
    }
}

#[test]
fn model_differential_inline() {
    run_mode(Background::Inline);
}

#[test]
fn model_differential_manual() {
    run_mode(Background::Manual);
}

#[test]
fn model_differential_threads() {
    run_mode(Background::Threads);
}
