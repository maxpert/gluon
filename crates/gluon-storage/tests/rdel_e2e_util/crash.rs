//! A crash-cycle harness for the crash suites' range-delete cases (slice
//! 049d §4.8, design 05 §7), over `SimFs`.
//!
//! **The model.** Each cycle keeps the store's live view after every
//! write it attempts: `states[0]` is what the store held when the cycle
//! began, `states[i]` the view after the i-th attempted write (a batch is
//! one write; a range op removes `[start, end)` from the view). After a
//! crash and a reopen the store must equal `states[k]` for some `k` with
//! `floor <= k <= hi`: `hi` is the last attempted write; `floor` is the
//! last durable point (a synced write, a `flush`, a `sync_wal` or a
//! `compact_all` that returned `Ok`) after a `PowerLoss`, and the last
//! acknowledged write after a `Process` crash alone.
//!
//! **Reads.** Within a cycle, while power is on, the step function may
//! call [`Track::check`]: every read path against the multi-version model
//! at the latest sequence and at every live snapshot (`get`, `get_at`,
//! `multi_get`, `scan`, `scan_at`, forward and reverse walks, a random
//! `DbIter` walk). After each reopen the harness checks the recovered
//! store by `get` of every key and range edge, `multi_get`, the whole scan
//! and both whole walks, then takes a snapshot and checks `get_at` and
//! `scan_at` through it.
//!
//! **Cuts.** A cycle's plan is one of: a power cut after a random number
//! of mutating fs operations; an *aimed* cut, armed by the step function
//! just before the operation it targets (a flush with fragments, a
//! compaction, ...: [`Track::aim`]); or none. The cycle ends with a
//! `PowerLoss`, a `Process` crash, or a `Process` crash whose image then
//! loses power. Every failure message names the suite's case, the seed,
//! the cycle and the step.

use std::collections::BTreeMap;
use std::ops::Bound;

use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Options, Snapshot};

use super::check::{self, At};
use super::model::{Model, Op, Pairs, show};
use super::{batch, open};

/// The live pairs of a state.
pub type View = BTreeMap<Vec<u8>, Vec<u8>>;

/// `ops` applied to a view.
pub fn apply_view(v: &mut View, ops: &[Op]) {
    for op in ops {
        match op {
            Op::Put(k, x) => {
                v.insert(k.clone(), x.clone());
            }
            Op::Del(k) => {
                v.remove(k);
            }
            Op::Range(s, e) => {
                if e.as_ref().is_some_and(|e| s >= e) {
                    continue;
                }
                let hi = match e {
                    Some(e) => Bound::Excluded(e.clone()),
                    None => Bound::Unbounded,
                };
                let dead: Vec<Vec<u8>> = v
                    .range((Bound::Included(s.clone()), hi))
                    .map(|(k, _)| k.clone())
                    .collect();
                for k in dead {
                    v.remove(&k);
                }
            }
        }
    }
}

/// A model whose latest state is `v`: its pairs put at sequences
/// `1..=v.len()` (each live key took at least one sequence, so these are
/// at or below the recovered last sequence).
pub fn model_of(v: &View) -> Model {
    let mut m = Model::default();
    for (i, (k, x)) in v.iter().enumerate() {
        m.apply(&Op::Put(k.clone(), x.clone()), i as Seq + 1);
    }
    m
}

/// One cycle's bookkeeping.
pub struct Track {
    /// The multi-version model of what the store holds (acknowledged
    /// writes only), for reads within the cycle.
    pub model: Model,
    pub states: Vec<View>,
    pub lo: usize,
    pub acked: usize,
    pub snaps: Vec<Snapshot>,
    /// Keys and range edges to probe.
    pub pool: Vec<Vec<u8>>,
    /// Set by the harness when this cycle's plan is an aimed cut; the
    /// step function arms it once with [`Track::aim`].
    pub aim_pending: bool,
    /// Aimed cuts armed this cycle, and those whose target op then failed
    /// with power off (the cut landed inside it).
    pub aimed: u64,
    pub landed: u64,
}

impl Track {
    fn new(view: View, pool: Vec<Vec<u8>>) -> Track {
        Track {
            model: model_of(&view),
            states: vec![view],
            lo: 0,
            acked: 0,
            snaps: Vec::new(),
            pool,
            aim_pending: false,
            aimed: 0,
            landed: 0,
        }
    }

    /// Writes `ops` as one batch: the attempted state is recorded first.
    pub fn write(&mut self, db: &Db, ops: &[Op], sync: bool) -> gluon_storage::Result<Seq> {
        let mut v = self.states.last().unwrap().clone();
        apply_view(&mut v, ops);
        self.states.push(v);
        for op in ops {
            match op {
                Op::Put(k, _) | Op::Del(k) => self.pool.push(k.clone()),
                Op::Range(s, e) => {
                    self.pool.push(s.clone());
                    if let Some(e) = e {
                        self.pool.push(e.clone());
                    }
                }
            }
        }
        let r = db.write(&batch(ops), sync);
        if let Ok(last) = r {
            self.model.apply_batch(ops, last);
            self.acked = self.states.len() - 1;
            if sync {
                self.lo = self.acked;
            }
        }
        r
    }

    /// Everything acknowledged so far is durable (a `flush`, `sync_wal` or
    /// `compact_all` returned `Ok`).
    pub fn durable(&mut self) {
        self.lo = self.acked;
    }

    pub fn flush(&mut self, db: &Db) -> gluon_storage::Result<()> {
        let r = db.flush();
        if r.is_ok() {
            self.durable();
        }
        r
    }

    pub fn sync_wal(&mut self, db: &Db) -> gluon_storage::Result<()> {
        let r = db.sync_wal();
        if r.is_ok() {
            self.durable();
        }
        r
    }

    pub fn compact_all(&mut self, db: &Db) -> gluon_storage::Result<()> {
        let r = db.compact_all();
        if r.is_ok() {
            self.durable();
        }
        r
    }

    /// Takes a snapshot (at most `max` live; the oldest goes first).
    pub fn snapshot(&mut self, db: &Db, max: usize) {
        if self.snaps.len() >= max {
            self.snaps.remove(0);
        }
        self.snaps.push(db.snapshot());
    }

    /// Arms an aimed cut after `rng.below(window)` more mutating ops, if
    /// this cycle's plan is one and it is not armed yet. Returns whether
    /// it armed.
    pub fn aim(&mut self, fs: &SimFs, rng: &mut SimRng, window: u64) -> bool {
        if !self.aim_pending {
            return false;
        }
        self.aim_pending = false;
        self.aimed += 1;
        fs.cut_power_after(rng.below(window.max(1)));
        true
    }

    /// Notes the result of an aimed op: whether the cut landed in it.
    pub fn note_aimed<T>(&mut self, fs: &SimFs, r: &gluon_storage::Result<T>) {
        if r.is_err() && fs.is_powered_off() {
            self.landed += 1;
        }
    }

    /// Every read path against the model, at the latest state and at
    /// every live snapshot. Call only while power is on.
    #[track_caller]
    pub fn check(&mut self, db: &Db, rng: &mut SimRng, ctx: &str) {
        self.pool.sort();
        self.pool.dedup();
        check::all(
            db,
            &self.model,
            At::latest(db),
            &self.pool,
            rng,
            &format!("{ctx}: latest"),
        );
        for s in &self.snaps {
            check::all(
                db,
                &self.model,
                At::snap(s),
                &self.pool,
                rng,
                &format!("{ctx}: snapshot"),
            );
        }
    }
}

/// A case of a crash suite.
pub struct Case<'a> {
    pub name: &'a str,
    pub opts: Options,
    pub cycles: u32,
    /// Steps per cycle (the step function may end a cycle early by
    /// returning `Err`).
    pub steps: u64,
    /// A random cut lands after `below(cut_window)` mutating ops.
    pub cut_window: u64,
    /// The share of cycles, in percent, whose plan is an aimed cut.
    pub aimed_pct: u64,
}

/// What one seed saw.
#[derive(Debug, Default, Clone, Copy)]
pub struct Seen {
    pub cycles: u64,
    pub cut_inside: u64,
    pub aimed: u64,
    pub landed: u64,
    pub power_losses: u64,
    pub process: u64,
    pub recovered_below_hi: u64,
}

/// The step function: one operation on `db` (whose file system is `fs`),
/// recorded in `t`; `Err` ends the cycle.
pub type Step<'a> =
    dyn Fn(&Db, &SimFs, &mut Track, &mut SimRng, u64) -> gluon_storage::Result<()> + 'a;

/// After each reopen and its checks: the case's own assertions on the
/// recovered store.
pub type After<'a> = dyn Fn(&Db, &SimFs, &View, &str) + 'a;

fn live(db: &Db, ctx: &str) -> View {
    db.scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan of the recovered store: {e}"))
        .into_iter()
        .collect()
}

fn first_diff(got: &View, want: &View) -> String {
    let g: Pairs = got.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let w: Pairs = want.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    check::diff(&g, &w)
}

/// Runs `case` for one seed: cycles of steps, each ending in a crash, a
/// reopen and the checks of the module docs.
pub fn run(case: &Case<'_>, seed: u64, step: &Step<'_>, after: &After<'_>) -> Seen {
    let mut rng = SimRng::new(seed ^ 0x0049_d0c7_a5e0_0000);
    let mut seen = Seen::default();
    let mut fs = SimFs::new();
    let mut db = open(&fs, &case.opts)
        .unwrap_or_else(|e| panic!("{}: seed {seed}: first open: {e}", case.name));
    let mut track = Track::new(View::new(), Vec::new());
    for cycle in 0..case.cycles {
        let ctx = format!("{}: seed {seed} cycle {cycle}", case.name);
        let plan = rng.below(100);
        let aimed = plan < case.aimed_pct;
        let random_cut = !aimed && plan < case.aimed_pct + (100 - case.aimed_pct) * 3 / 4;
        track.aim_pending = aimed;
        if random_cut {
            fs.cut_power_after(rng.below(case.cut_window.max(1)));
        }
        for i in 0..case.steps {
            if fs.is_powered_off() {
                break;
            }
            if let Err(e) = step(&db, &fs, &mut track, &mut rng, i) {
                assert!(
                    fs.is_powered_off(),
                    "{ctx}: step {i} failed with power on: {e}"
                );
                break;
            }
        }
        if fs.is_powered_off() {
            seen.cut_inside += 1;
        }
        seen.aimed += track.aimed;
        seen.landed += track.landed;
        fs.take_cut();
        // The end: a power loss, a process crash, or both.
        let end = rng.below(3);
        let image = match end {
            0 => {
                seen.power_losses += 1;
                fs.crash(CrashKind::PowerLoss, &mut rng)
            }
            1 => {
                seen.process += 1;
                fs.crash(CrashKind::Process, &mut rng)
            }
            _ => {
                seen.process += 1;
                seen.power_losses += 1;
                fs.crash(CrashKind::Process, &mut rng)
                    .crash(CrashKind::PowerLoss, &mut rng)
            }
        };
        let floor = if end == 1 { track.acked } else { track.lo };
        let hi = track.states.len() - 1;
        track.snaps.clear();
        drop(db);
        fs = image;
        db = open(&fs, &case.opts).unwrap_or_else(|e| panic!("{ctx}: reopen after the crash: {e}"));
        let got = live(&db, &ctx);
        let k = (floor..=hi)
            .rev()
            .find(|&k| track.states[k] == got)
            .unwrap_or_else(|| {
                panic!(
                    "{ctx}: the recovered store is no state in {floor}..={hi} (end {end}); vs the \
                 floor: {}; vs the last attempted: {}",
                    first_diff(&got, &track.states[floor]),
                    first_diff(&got, &track.states[hi])
                )
            });
        if k < hi {
            seen.recovered_below_hi += 1;
        }
        let pool = std::mem::take(&mut track.pool);
        track = Track::new(got.clone(), pool);
        let rctx = format!("{ctx}: recovered state {k} of {floor}..={hi}");
        check::full(&db, &track.model, At::latest(&db), &rctx);
        let s = db.snapshot();
        check::gets(&db, &track.model, At::snap(&s), &track.pool, &rctx);
        check::scan(
            &db,
            &track.model,
            At::snap(&s),
            b"",
            None,
            usize::MAX,
            &rctx,
        );
        drop(s);
        after(&db, &fs, &got, &rctx);
        seen.cycles += 1;
    }
    db.close()
        .unwrap_or_else(|e| panic!("{}: seed {seed}: close: {e}", case.name));
    seen
}

/// Every seed of `seeds`, each failure naming the seed (replay with
/// `GLUON_CRASH_SEED`). Returns the sum of what the seeds saw.
pub fn run_seeds(case: &Case<'_>, seeds: &[u64], step: &Step<'_>, after: &After<'_>) -> Seen {
    let mut total = Seen::default();
    for &seed in seeds {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run(case, seed, step, after)
        }));
        match r {
            Ok(s) => {
                total.cycles += s.cycles;
                total.cut_inside += s.cut_inside;
                total.aimed += s.aimed;
                total.landed += s.landed;
                total.power_losses += s.power_losses;
                total.process += s.process;
                total.recovered_below_hi += s.recovered_below_hi;
            }
            Err(e) => panic!(
                "{}: seed {seed} failed (replay: GLUON_CRASH_SEED={seed}): {}",
                case.name,
                super::panic_text(&*e)
            ),
        }
    }
    eprintln!("{}: {} seeds: {total:?}", case.name, seeds.len());
    total
}

/// The crash seeds: `GLUON_CRASH_SEED=n` alone, else
/// `0..GLUON_CRASH_SEEDS` (default `default`).
pub fn seeds(default: u64) -> Vec<u64> {
    super::env_seeds("GLUON_CRASH_SEEDS", "GLUON_CRASH_SEED", default)
}

/// A range op's edges, for the probe pool.
pub fn edges(op: &Op) -> Vec<Vec<u8>> {
    match op {
        Op::Range(s, e) => std::iter::once(s.clone()).chain(e.clone()).collect(),
        Op::Put(k, _) | Op::Del(k) => vec![k.clone()],
    }
}

pub fn show_view(v: &View) -> String {
    v.keys()
        .take(8)
        .map(|k| show(k))
        .collect::<Vec<_>>()
        .join(", ")
}
