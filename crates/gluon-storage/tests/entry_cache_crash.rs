//! Slice 025, acceptance 4 (design 04 §4.1, §4.8 "Crash"): crash cycles
//! with the entry cache on, in the styles of `crash.rs` (writes,
//! flushes and compactions on the caller's thread, `Inline`) and of
//! `bg_crash.rs` (`Manual`, with power cut inside background steps).
//! Reads run throughout, so the cache is full of entries, hit and killed,
//! when power goes.
//!
//! # The model
//!
//! As in `crash.rs`: `states[0]` is the store when a cycle begins and
//! `states[i]` the state after the i-th attempted write. After a crash and
//! reopen the store must equal `states[k]` for some `lo <= k <= hi`: `hi`
//! is the last attempted write, `lo` the last durable point (a synced
//! write, a `flush`, or a `sync_wal` that returned `Ok`). When every crash
//! of the cycle is a `Process` crash, every acknowledged write survives:
//! `k >= acked`.
//!
//! During a cycle, until the first error, every `get` (asked twice, so
//! the second can hit) equals the newest state, and every `get_at` the
//! state of its snapshot.
//!
//! After every reopen: the cache is empty and nothing was filled or
//! stamped by recovery (§4.1: it starts empty at open and replay does not
//! touch it); every key of the universe reads back as `states[k]`, twice.
//!
//! # Faults
//!
//! Each cycle has one plan: a power cut after a random number of
//! mutating fs operations from a random op on; in `Manual` mode also a
//! cut aimed at a background step (`cut_power_after` with a small count
//! just before `run_background_once` while work is pending); or nothing.
//! The cycle ends in a `PowerLoss`, a `Process` crash, or a `Process`
//! crash then a `PowerLoss` of its image. One reopen in four is cut too,
//! and then power-lost and reopened again. With 20 or more seeds every
//! fault class must occur.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 20, the Small limit of
//! `the guidelines`; acceptance 4 runs 200), `GLUON_CRASH_SEED=n` replays one.
//! A failure names its seed and mode.

mod entry_cache_util;
mod rdel_e2e_util;

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use entry_cache_util::{Ops, batch_of, dir, panic_text, rand_bytes, seeds, show};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::{Db, Options, Snapshot};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

const CYCLES: u32 = 4;
const MAX_OPS: u64 = 150;
const SEEDS_FOR_COUNTERS: usize = 20;

fn universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"\x00".to_vec(),
        b"\xff".to_vec(),
        vec![0xFF; 8],
        vec![b'm'; 300],
    ];
    for i in 0..45 {
        u.push(format!("key{i:03}").into_bytes());
    }
    u
}

fn rand_key(rng: &mut SimRng, u: &[Vec<u8>]) -> Vec<u8> {
    let n = if rng.chance(1, 2) { 10 } else { u.len() };
    u[rng.below(n as u64) as usize].clone()
}

fn rand_value(rng: &mut SimRng) -> Vec<u8> {
    let n = match rng.below(16) {
        0 => 0,
        1 => 900 + rng.below(400),
        _ => 1 + rng.below(80),
    };
    rand_bytes(rng, n)
}

fn options(seed: u64, mode: Background) -> Options {
    let mut r = SimRng::new(seed ^ 0x0025_C4A5);
    let (block, share) = match r.below(3) {
        0 => (8 << 20, 50),
        1 => (20 << 20, 20),
        _ => (16 << 20, 25 + r.below(26) as u8),
    };
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1024 + r.below(3072) as usize;
    o.wal_segment_bytes = if r.chance(1, 2) {
        1024 + r.below(4096)
    } else {
        64 << 20
    };
    // The v1 port drew `block_bytes` here; table v2 ignores it, so the
    // draw picks the inline cutoff, which lays values out inline or in
    // run pages (values here reach 1,299 bytes).
    o.inline_value_max = [0, 64, 512, 2048][r.below(4) as usize];
    o.table_bytes = 1024 + r.below(3072);
    o.l0_compaction_trigger = 2 + r.below(3) as usize;
    o.level_base_bytes = 4096 + r.below(8192);
    o.level_multiplier = 2 + r.below(3);
    o.sync_writes = r.chance(1, 2);
    o.block_cache_bytes = block;
    o.entry_cache_share = share;
    o.background = mode;
    o.max_imms = 8;
    o.l0_stop_trigger = 64;
    o
}

fn open_on(fs: &SimFs, opts: &Options) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), dir(), opts.clone())
}

#[derive(Debug, Default, Clone, Copy)]
struct Counters {
    cut_in_write: u64,
    cut_in_flush_or_compact: u64,
    cut_in_step: u64,
    cut_elsewhere: u64,
    cut_reopen: u64,
    end_power_loss: u64,
    end_process: u64,
    end_process_then_power_loss: u64,
    process_only_cycles: u64,
    entries_at_crash: u64,
}

impl Counters {
    fn add(&mut self, o: &Counters) {
        self.cut_in_write += o.cut_in_write;
        self.cut_in_flush_or_compact += o.cut_in_flush_or_compact;
        self.cut_in_step += o.cut_in_step;
        self.cut_elsewhere += o.cut_elsewhere;
        self.cut_reopen += o.cut_reopen;
        self.end_power_loss += o.end_power_loss;
        self.end_process += o.end_process;
        self.end_process_then_power_loss += o.end_process_then_power_loss;
        self.process_only_cycles += o.process_only_cycles;
        self.entries_at_crash += o.entries_at_crash;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plan {
    None,
    Cut { at: u64, n: u64 },
    StepCut { at: u64 },
}

struct Cycle<'a> {
    ctx: String,
    rng: &'a mut SimRng,
    u: &'a [Vec<u8>],
    db: &'a Db,
    fs: &'a SimFs,
    states: Vec<Model>,
    lo: usize,
    acked: usize,
    snaps: Vec<(Snapshot, Model)>,
    c: Counters,
}

impl Cycle<'_> {
    fn newest(&self) -> &Model {
        self.states.last().unwrap()
    }

    /// Runs ops until an error (returns `true`) or `MAX_OPS`.
    fn run(&mut self, mode: Background, plan: Plan) -> bool {
        for op in 0..MAX_OPS {
            match plan {
                Plan::Cut { at, n } if at == op => self.fs.cut_power_after(n),
                _ => {}
            }
            let step_cut = matches!(plan, Plan::StepCut { at } if at <= op);
            if self.one(op, mode, step_cut) {
                return true;
            }
        }
        false
    }

    /// One op; returns whether it failed.
    fn one(&mut self, op: u64, mode: Background, step_cut: bool) -> bool {
        let ctx = format!("{} op {op}", self.ctx);
        let db = self.db;
        match self.rng.below(100) {
            0..=39 => {
                // `Manual`: no write may wait for a step nobody runs.
                if mode == Background::Manual {
                    loop {
                        let sh = db.shape();
                        let l0 = sh.tables.first().copied().unwrap_or(0);
                        if sh.imms < 3 && l0 < 24 {
                            break;
                        }
                        match db.run_background_once() {
                            Ok(true) => {}
                            Ok(false) => break,
                            Err(_) => {
                                self.c.cut_in_step += 1;
                                return true;
                            }
                        }
                    }
                }
                let (b, after) = {
                    let mut m = self.newest().clone();
                    let n = 1 + self.rng.below(4);
                    let ops: Ops = (0..n)
                        .map(|_| {
                            let k = rand_key(self.rng, self.u);
                            let v = self.rng.chance(4, 5).then(|| rand_value(self.rng));
                            (k, v)
                        })
                        .collect();
                    for (k, v) in &ops {
                        match v {
                            Some(v) => m.insert(k.clone(), v.clone()),
                            None => m.remove(k),
                        };
                    }
                    (batch_of(&ops), m)
                };
                let sync = self.rng.chance(1, 4);
                self.states.push(after);
                match db.write(&b, sync) {
                    Ok(_) => {
                        self.acked = self.states.len() - 1;
                        if sync {
                            self.lo = self.acked;
                        }
                        false
                    }
                    Err(_) => {
                        self.c.cut_in_write += 1;
                        true
                    }
                }
            }
            40..=69 => {
                let k = rand_key(self.rng, self.u);
                let want = self.newest().get(&k).cloned();
                for i in 0..2 {
                    let got = db.get(&k).unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
                    assert_eq!(got, want, "{ctx}: get {} (#{i})", show(&k));
                }
                false
            }
            70..=76 => {
                if self.snaps.len() < 3 {
                    let s = db.snapshot();
                    self.snaps.push((s, self.newest().clone()));
                } else if let Some((s, m)) = self.snaps.first() {
                    for k in self.u.iter().take(12) {
                        let got = db
                            .get_at(s, k)
                            .unwrap_or_else(|e| panic!("{ctx}: get_at: {e}"));
                        assert_eq!(got.as_ref(), m.get(k), "{ctx}: get_at {}", show(k));
                    }
                    self.snaps.remove(0);
                }
                false
            }
            77..=81 => match db.flush() {
                Ok(()) => {
                    self.lo = self.states.len() - 1;
                    false
                }
                Err(_) => {
                    self.c.cut_in_flush_or_compact += 1;
                    true
                }
            },
            82..=84 => match db.compact() {
                Ok(()) => false,
                Err(_) => {
                    self.c.cut_in_flush_or_compact += 1;
                    true
                }
            },
            85..=87 => match db.sync_wal() {
                Ok(()) => {
                    self.lo = self.states.len() - 1;
                    false
                }
                Err(_) => {
                    self.c.cut_elsewhere += 1;
                    true
                }
            },
            _ if mode == Background::Manual => {
                let pending = db.shape().imms > 0;
                if step_cut && pending && !self.fs.is_powered_off() {
                    self.fs.cut_power_after(self.rng.below(12));
                }
                match db.run_background_once() {
                    Ok(_) => false,
                    Err(_) => {
                        self.c.cut_in_step += 1;
                        true
                    }
                }
            }
            _ => false,
        }
    }
}

/// Finds the state the reopened store holds, checks it key by key (each
/// read twice), and returns it.
fn check_recovered(db: &Db, states: &[Model], lo: usize, u: &[Vec<u8>], ctx: &str) -> Model {
    let st = db.entry_cache_stats().expect("cache on");
    assert_eq!(st.entries, 0, "{ctx}: the cache is empty at open: {st:?}");
    assert_eq!(
        (st.fills, st.stamp_stores),
        (0, 0),
        "{ctx}: recovery touched the cache: {st:?}"
    );
    let got: Model = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"))
        .into_iter()
        .collect();
    let k = (lo..states.len())
        .rev()
        .find(|&k| states[k] == got)
        .unwrap_or_else(|| {
            panic!(
                "{ctx}: recovered {} keys, matching no state in {lo}..={} (newest has {})",
                got.len(),
                states.len() - 1,
                states.last().unwrap().len()
            )
        });
    for key in u {
        for i in 0..2 {
            let g = db.get(key).unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
            assert_eq!(
                g.as_ref(),
                states[k].get(key),
                "{ctx}: get {} (#{i}) after reopen",
                show(key)
            );
        }
    }
    states[k].clone()
}

fn crash_cycles(seed: u64, mode: Background) -> Counters {
    let mut rng = SimRng::new(seed ^ 0x0025_C2A5);
    let u = universe();
    let opts = options(seed, mode);
    let mut fs = SimFs::new();
    let mut model = Model::new();
    let mut c = Counters::default();
    let mut db = open_on(&fs, &opts).unwrap();
    for cycle in 0..CYCLES {
        let ctx = format!("{mode:?} seed {seed} cycle {cycle}");
        let plan = match rng.below(if mode == Background::Manual { 4 } else { 3 }) {
            0 => Plan::None,
            3 => Plan::StepCut {
                at: rng.below(MAX_OPS / 2),
            },
            _ => Plan::Cut {
                at: rng.below(MAX_OPS),
                n: rng.below(40),
            },
        };
        let (states, lo, acked, cc) = {
            let mut cy = Cycle {
                ctx: ctx.clone(),
                rng: &mut rng,
                u: &u,
                db: &db,
                fs: &fs,
                states: vec![model.clone()],
                lo: 0,
                acked: 0,
                snaps: Vec::new(),
                c: Counters::default(),
            };
            let failed = cy.run(mode, plan);
            if !failed && fs.is_powered_off() {
                cy.c.cut_elsewhere += 1;
            }
            cy.c.entries_at_crash += db.entry_cache_stats().map_or(0, |s| s.entries);
            cy.snaps.clear();
            (cy.states, cy.lo, cy.acked, cy.c)
        };
        c.add(&cc);
        let end = rng.below(3);
        let mut process_only = true;
        fs = match end {
            0 => {
                c.end_power_loss += 1;
                process_only = false;
                fs.crash(CrashKind::PowerLoss, &mut rng)
            }
            1 => {
                c.end_process += 1;
                fs.crash(CrashKind::Process, &mut rng)
            }
            _ => {
                c.end_process_then_power_loss += 1;
                process_only = false;
                fs.crash(CrashKind::Process, &mut rng)
                    .crash(CrashKind::PowerLoss, &mut rng)
            }
        };
        drop(db);
        // A reopen cut in one cycle of four.
        if rng.chance(1, 4) {
            fs.cut_power_after(rng.below(30));
            match open_on(&fs, &opts) {
                Ok(d) => drop(d),
                Err(_) => c.cut_reopen += 1,
            }
            let kind = if rng.chance(1, 2) {
                CrashKind::Process
            } else {
                process_only = false;
                CrashKind::PowerLoss
            };
            fs = fs.crash(kind, &mut rng);
        }
        if process_only {
            c.process_only_cycles += 1;
        }
        db = open_on(&fs, &opts).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
        let lo = if process_only { lo.max(acked) } else { lo };
        model = check_recovered(&db, &states, lo, &u, &ctx);
    }
    c
}

fn run_mode(mode: Background) {
    let mut total = Counters::default();
    let all = seeds("GLUON_CRASH_SEEDS", "GLUON_CRASH_SEED", 20);
    let n = all.len();
    for seed in all {
        match catch_unwind(AssertUnwindSafe(|| crash_cycles(seed, mode))) {
            Ok(c) => total.add(&c),
            Err(p) => panic!(
                "{mode:?}: seed {seed} failed (replay with GLUON_CRASH_SEED={seed}): {}",
                panic_text(&*p)
            ),
        }
    }
    eprintln!("{mode:?}: {total:?}");
    if n >= SEEDS_FOR_COUNTERS {
        assert!(total.cut_in_write > 0, "{mode:?}: {total:?}");
        assert!(total.cut_in_flush_or_compact > 0, "{mode:?}: {total:?}");
        assert!(total.cut_reopen > 0, "{mode:?}: {total:?}");
        assert!(total.end_power_loss > 0, "{mode:?}: {total:?}");
        assert!(total.end_process > 0, "{mode:?}: {total:?}");
        assert!(total.end_process_then_power_loss > 0, "{mode:?}: {total:?}");
        assert!(total.process_only_cycles > 0, "{mode:?}: {total:?}");
        assert!(
            total.entries_at_crash > 0,
            "{mode:?}: the cache was never in use at a crash"
        );
        if mode == Background::Manual {
            assert!(total.cut_in_step > 0, "{mode:?}: {total:?}");
        }
    }
}

#[test]
fn crash_cycles_with_the_entry_cache_on() {
    run_mode(Background::Inline);
}

#[test]
fn background_crash_cycles_with_the_entry_cache_on() {
    run_mode(Background::Manual);
}

// ---------------------------------------------------------------------------
// Slice 049d §4.8: range deletes (new functions only; the cases live in
// `rdel_e2e_util::crash_cases`). Seeds: `GLUON_CRASH_SEEDS` (default 20),
// `GLUON_CRASH_SEED=n`.

/// Slice 049d §4.8 `entry_cache_crash`: the cache full and hot when a range delete commits, then a crash.
#[test]
fn range_deletes_hot_cache_then_range_delete() {
    rdel_e2e_util::crash_cases::hot_cache_then_range_delete();
}
