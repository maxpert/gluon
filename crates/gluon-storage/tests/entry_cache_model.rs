//! Slice 025, acceptance 1 (design 04 §4.8 "Model"): a map from key to
//! its version history, against seeded interleavings of puts, deletes and
//! batches, `get`s at the latest seq, `get_at`s at random snapshots,
//! `multi_get`s, scans, flushes, compactions, reopens, and fills delayed
//! by a random number of steps, with the cache at 4 MiB so eviction
//! churns. Every answer must equal the model's at its seq.
//!
//! # Delayed fills
//!
//! A delayed reader is a `get` on its own thread, parked by the hook at
//! `FillResolved` (between its get and its insert, where it holds no
//! lock) while the main thread runs 1 to 30 more ops, writes to the same
//! key among them. Then it is let go and joined. Its answer must be the
//! model's at its `S`, the last seq when it started (the main thread was
//! idle, so `S` is known), and every later read must still be right: a
//! late fill that went live with a stale answer fails them. Up to three
//! are parked at once.
//!
//! A reader is never held at `FillInserted` here: M0 may hold the
//! stripe's write lock there (§4.4), and the main thread's next write to
//! that stripe would wait for it. `entry_cache_race.rs` covers that gap.
//!
//! # Churn
//!
//! A reopen empties the cache, and the random ops reopen about every 100
//! ops, too few fills between reopens to fill the rings. Since slice 051
//! (§4.5 amendment) ring S evicts nothing while ring M has free bytes (a
//! fill S cannot place borrows M), so the rings must fill whole, about
//! 3.1 MB at the 4 MiB share, before S wraps. So once per seed, halfway, a
//! phase with no reopen (`Run::churn`) writes values near
//! `entry_cache_max_entry_bytes` to [`CHURN_KEYS`] keys of its own
//! (`churn…`, about 1.4 times the ring bytes) and reads each once, with a
//! hot subset of them read again between those reads: both rings fill, S
//! wraps, the cold entries are evicted and the hot ones promoted to M. The
//! phase asserts both counters rose, and checks every read like any
//! other.
//!
//! All three background modes run. In `Manual` the main thread runs the
//! background steps; in `Threads` the workers do, and the checks still
//! hold because every check reads at a seq the main thread knows.
//!
//! Seeds: `GLUON_EC_MODEL_SEEDS` (default 3 per mode),
//! `GLUON_EC_MODEL_SEED=n` replays one; `GLUON_EC_MODEL_OPS` (default
//! 2,500) ops per seed. A failure names its seed and mode; a wrong answer
//! says "stale read".
//!
//! # Canaries
//!
//! Built with `RUSTFLAGS='--cfg gluon_canary'` (in a target directory of
//! its own), `canaries_are_caught_by_the_model` plants two of §4.8's
//! canaries in the engine (`entry_cache::canary`), runs the same seeds,
//! and requires a stale read in every mode:
//!
//! - `FillFromSnapshot`, planted on the main thread: its `get_at`s fill
//!   with the latest seq as `as_of`, and a later `get` of the key reads
//!   the snapshot's answer;
//! - `ProbeBeforeLoad`, planted on the delayed readers: such a reader
//!   parks first at `CanaryProbed`, which the hook documents as after the
//!   probe and before the load of `S`, so its `S` is the last seq when it
//!   is let go, not when it started; the probe's copy of an entry a write
//!   killed meanwhile is then stale at that `S`.
//!
//! The plain tests in the same build run the same seeds with nothing
//! planted. `LiveInsert`, `SkipStampWhenEmpty` and `PublishBeforeKill`
//! need a reader at a point this workload does not reach (at
//! `FillInserted`, on an empty cache, or inside a write);
//! `entry_cache_race.rs` catches them.

mod entry_cache_util;
mod rdel_e2e_util;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use entry_cache_util::{
    History, OpenOnDrop, Ops, Pos, Sched, batch_of, env_u64, on, open, panic_text, rand_bytes,
    seeds, show, show_v,
};
use gluon_storage::db::Background;
#[cfg(gluon_canary)]
use gluon_storage::entry_cache::canary::{Canary, plant};
use gluon_storage::entry_cache::{Point, Stats};
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Options, Snapshot};

const MAX_SNAPS: usize = 4;
const MAX_DELAYED: usize = 3;

/// The churn phase's cold keys, and how many of them are read again
/// between the others (see the module docs). 5,000 entries of about 870
/// bytes are about 1.4 times the ring bytes of the 4 MiB share, so every
/// stripe's rings fill and S wraps (slice 051).
const CHURN_KEYS: usize = 5_000;
const CHURN_HOT: usize = 32;

/// Without `--cfg gluon_canary` no bug can be planted: an empty type.
#[cfg(not(gluon_canary))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Canary {}

#[cfg(not(gluon_canary))]
fn plant(_: Option<Canary>) {}

/// The bugs planted on the main thread and on the delayed readers (none
/// outside the canary runs).
#[derive(Debug, Clone, Copy, Default)]
struct Plant {
    main: Option<Canary>,
    readers: Option<Canary>,
}

/// Clears the main thread's bug when a run ends, panicking or not.
struct Unplant;

impl Drop for Unplant {
    fn drop(&mut self) {
        plant(None);
    }
}

/// Whether a reader parked at `p` has not loaded its `S` yet: only at
/// `CanaryProbed` (canary builds), documented as before the load.
fn before_s(p: Point) -> bool {
    #[cfg(gluon_canary)]
    if p == Point::CanaryProbed {
        return true;
    }
    let _ = p;
    false
}

fn universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"\x00".to_vec(),
        b"\xff".to_vec(),
        vec![0xFF; 8],
        vec![0xFF; 300],
    ];
    // Hot keys first: most ops pick from the first 16.
    for i in 0..11 {
        u.push(format!("hot{i:02}").into_bytes());
    }
    for i in 0..1200 {
        u.push(format!("cold{i:05}").into_bytes());
    }
    u
}

fn rand_key(rng: &mut SimRng, u: &[Vec<u8>]) -> Vec<u8> {
    let n = if rng.chance(3, 5) { 16 } else { u.len() };
    u[rng.below(n as u64) as usize].clone()
}

fn rand_value(rng: &mut SimRng, key: &[u8]) -> Vec<u8> {
    let n = match rng.below(20) {
        0 => 0,
        1 => 1100 + rng.below(400),
        2..=9 if key.starts_with(b"cold") => 500 + rng.below(500),
        _ => 1 + rng.below(80),
    };
    rand_bytes(rng, n)
}

/// The v1 port drew `block_bytes` per seed; table v2 ignores it, so the
/// seed draws the inline cutoff instead, which decides how values are laid
/// out (inline, run pages) as block sizes did in v1. Values over 65,536
/// bytes would be large values; none is written here (the largest is
/// 1,499 bytes), so `entry_cache_engine.rs` covers them.
fn options(mode: Background, rng: &mut SimRng) -> Options {
    let mut o = on(mode);
    o.memtable_bytes = 32 << 10;
    o.table_bytes = 32 << 10;
    o.inline_value_max = [0, 64, 512, 2048][rng.below(4) as usize];
    o.l0_compaction_trigger = 3 + rng.below(3) as usize;
    o.max_imms = 8;
    o.l0_stop_trigger = 64;
    o
}

struct Delayed {
    name: String,
    key: Vec<u8>,
    /// Its `S`: `None` while it is parked before loading it.
    s: Option<Seq>,
    /// Ops left before it is let go.
    left: u64,
    handle: JoinHandle<Option<Vec<u8>>>,
}

struct Run {
    mode: Background,
    seed: u64,
    rng: SimRng,
    fs: SimFs,
    opts: Options,
    db: Option<Arc<Db>>,
    sched: Arc<Sched>,
    h: History,
    u: Vec<Vec<u8>>,
    snaps: Vec<Snapshot>,
    delayed: Vec<Delayed>,
    next_reader: u64,
    op: u64,
    totals: Stats,
    parked_total: u64,
    plant: Plant,
}

impl Run {
    fn ctx(&self) -> String {
        format!("{:?} seed {} op {}", self.mode, self.seed, self.op)
    }

    /// The context of a wrong answer.
    fn stale(&self) -> String {
        format!("stale read: {}", self.ctx())
    }

    fn db(&self) -> &Arc<Db> {
        self.db.as_ref().unwrap()
    }

    fn relieve(&self) {
        if self.mode != Background::Manual {
            return;
        }
        let db = self.db();
        loop {
            let s = db.shape();
            let l0 = s.tables.first().copied().unwrap_or(0);
            if s.imms < 3 && l0 < 16 {
                return;
            }
            if !db.run_background_once().unwrap() {
                return;
            }
        }
    }

    fn write(&mut self) {
        self.relieve();
        let r = self.rng.below(10);
        let db = Arc::clone(self.db());
        if r < 6 {
            let k = rand_key(&mut self.rng, &self.u);
            let v = rand_value(&mut self.rng, &k);
            let s = db.put(&k, &v).unwrap();
            self.h.record(&k, s, Some(&v));
        } else if r < 8 {
            let k = rand_key(&mut self.rng, &self.u);
            let s = db.delete(&k).unwrap();
            self.h.record(&k, s, None);
        } else {
            let n = 1 + self.rng.below(6);
            let ops: Ops = (0..n)
                .map(|_| {
                    let k = rand_key(&mut self.rng, &self.u);
                    let v = (!self.rng.chance(1, 4)).then(|| rand_value(&mut self.rng, &k));
                    (k, v)
                })
                .collect();
            let s = db.write(&batch_of(&ops), self.rng.chance(1, 8)).unwrap();
            self.h.record_batch(&ops, s);
        }
    }

    fn check_get(&mut self) {
        let k = rand_key(&mut self.rng, &self.u);
        let want = self.h.get_at(&k, self.h.last).cloned();
        let times = 1 + self.rng.below(3);
        for i in 0..times {
            let got = self.db().get(&k).unwrap();
            assert_eq!(
                got,
                want,
                "{}: get {} (#{i}): got {} want {}",
                self.stale(),
                show(&k),
                show_v(&got),
                show_v(&want)
            );
        }
    }

    fn check_get_at(&mut self) {
        if self.snaps.is_empty() {
            return;
        }
        let i = self.rng.below(self.snaps.len() as u64) as usize;
        let s = self.snaps[i].seq();
        for _ in 0..4 {
            let k = rand_key(&mut self.rng, &self.u);
            let got = self.db().get_at(&self.snaps[i], &k).unwrap();
            let want = self.h.get_at(&k, s).cloned();
            assert_eq!(got, want, "{}: get_at {s} {}", self.stale(), show(&k));
        }
    }

    fn check_multi_get(&mut self) {
        let keys: Vec<Vec<u8>> = (0..1 + self.rng.below(12))
            .map(|_| rand_key(&mut self.rng, &self.u))
            .collect();
        let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
        let got = self.db().multi_get(&refs).unwrap();
        for (k, g) in keys.iter().zip(&got) {
            assert_eq!(
                g.as_ref(),
                self.h.get_at(k, self.h.last),
                "{}: multi_get {}",
                self.stale(),
                show(k)
            );
        }
    }

    fn check_scan(&mut self) {
        let start = rand_key(&mut self.rng, &self.u);
        let got = self.db().scan(&start, None, 20).unwrap();
        let want: Vec<(Vec<u8>, Vec<u8>)> = self
            .h
            .latest()
            .range(start.clone()..)
            .take(20)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert!(got == want, "{}: scan from {}", self.stale(), show(&start));
    }

    fn start_delayed(&mut self) {
        if self.delayed.len() >= MAX_DELAYED {
            return;
        }
        let key = rand_key(&mut self.rng, &self.u);
        let name = format!("delayed{}", self.next_reader);
        self.next_reader += 1;
        self.sched.track(&name);
        let s = self.h.last;
        let db = Arc::clone(self.db());
        let sched = Arc::clone(&self.sched);
        let (k2, n2) = (key.clone(), name.clone());
        let bug = self.plant.readers;
        let handle = thread::Builder::new()
            .name(name.clone())
            .spawn(move || {
                plant(bug);
                let r = db.get(&k2).expect("delayed get");
                sched.done(&n2);
                r
            })
            .unwrap();
        // It parks at FillResolved, or finishes on a hit; with
        // `ProbeBeforeLoad` planted it parks first at CanaryProbed, before
        // it loads S.
        let s = match self.sched.wait_pos(&name, |p| p != Pos::Running) {
            Pos::At(Point::FillResolved) => Some(s),
            Pos::At(p) if before_s(p) => None,
            Pos::Done => {
                let got = handle.join().unwrap();
                let want = self.h.get_at(&key, s).cloned();
                assert_eq!(
                    got,
                    want,
                    "{}: {name} (a hit) on {}",
                    self.stale(),
                    show(&key)
                );
                return;
            }
            Pos::At(p) => panic!("{}: {name} parked at {p:?} first", self.ctx()),
            Pos::Running => unreachable!(),
        };
        self.parked_total += 1;
        let left = 1 + self.rng.below(30);
        self.delayed.push(Delayed {
            name,
            key,
            s,
            left,
            handle,
        });
    }

    /// Lets `d` run to its end, then checks its answer.
    fn finish(&mut self, d: Delayed) {
        let mut s = d.s;
        loop {
            match self.sched.wait_pos(&d.name, |p| p != Pos::Running) {
                Pos::Done => break,
                Pos::At(p) => {
                    if before_s(p) {
                        // It loads S now, with the main thread idle.
                        s = Some(self.h.last);
                    }
                    self.sched.step(&d.name);
                }
                Pos::Running => unreachable!(),
            }
        }
        let s = s.expect("the reader loaded S before it finished");
        let got = d.handle.join().unwrap();
        let want = self.h.get_at(&d.key, s).cloned();
        assert_eq!(
            got,
            want,
            "{}: {} at {} on {}: got {} want {}",
            self.stale(),
            d.name,
            s,
            show(&d.key),
            show_v(&got),
            show_v(&want)
        );
        // The very next read of its key must be the newest.
        let now = self.db().get(&d.key).unwrap();
        let newest = self.h.get_at(&d.key, self.h.last).cloned();
        assert_eq!(
            now,
            newest,
            "{}: get {} after {}'s late fill",
            self.stale(),
            show(&d.key),
            d.name
        );
    }

    fn tick_delayed(&mut self) {
        let mut i = 0;
        while i < self.delayed.len() {
            self.delayed[i].left -= 1;
            if self.delayed[i].left == 0 {
                let d = self.delayed.swap_remove(i);
                self.finish(d);
            } else {
                i += 1;
            }
        }
    }

    fn finish_all(&mut self) {
        while let Some(d) = self.delayed.pop() {
            self.finish(d);
        }
    }

    fn add_stats(&mut self) {
        let s = self.db().entry_cache_stats().expect("cache on");
        let t = &mut self.totals;
        t.fills += s.fills;
        t.killed_fills += s.killed_fills;
        t.kills += s.kills;
        t.evictions += s.evictions;
        t.promotions += s.promotions;
        t.ghost_hits += s.ghost_hits;
        t.dropped_fills += s.dropped_fills;
        assert!(s.allocated_bytes <= s.share_bytes, "{}: {s:?}", self.ctx());
    }

    fn reopen(&mut self) {
        self.finish_all();
        self.add_stats();
        self.snaps.clear();
        let db = self.db.take().unwrap();
        db.set_entry_cache_hook(None);
        Arc::try_unwrap(db)
            .expect("no other handle")
            .close()
            .unwrap();
        let db = open(Arc::new(self.fs.clone()), self.opts.clone()).unwrap();
        let st = db.entry_cache_stats().unwrap();
        assert_eq!(
            (st.entries, st.fills),
            (0, 0),
            "{}: empty at open",
            self.ctx()
        );
        db.set_entry_cache_hook(Some(self.sched.hook()));
        self.db = Some(Arc::new(db));
    }

    /// Reads `k` and checks it against the model at the last seq.
    fn read_check(&self, k: &[u8], what: &str) {
        let got = self.db().get(k).unwrap();
        assert_eq!(
            got.as_ref(),
            self.h.get_at(k, self.h.last),
            "{}: {what} {}",
            self.stale(),
            show(k)
        );
    }

    /// The churn phase (module docs): no reopen; [`CHURN_KEYS`] keys of
    /// the phase's own get values near the entry limit, the first
    /// [`CHURN_HOT`] are read twice (a fill, then a hit), and every other
    /// is read once with one of the hot ones read again after it. Both
    /// rings fill and ring S wraps: cold entries are evicted, hot ones
    /// promoted.
    fn churn(&mut self) {
        let max = self.opts.entry_cache_max_entry_bytes as u64;
        let keys: Vec<Vec<u8>> = (0..CHURN_KEYS)
            .map(|i| format!("churn{i:05}").into_bytes())
            .collect();
        for k in &keys {
            self.relieve();
            // An entry of 32 + key + value bytes stays within the limit.
            let n = max - 32 - k.len() as u64 - self.rng.below(300);
            let v = rand_bytes(&mut self.rng, n);
            let s = self.db().put(k, &v).unwrap();
            self.h.record(k, s, Some(&v));
        }
        let before = self.db().entry_cache_stats().unwrap();
        for k in &keys[..CHURN_HOT] {
            self.read_check(k, "churn hot");
            self.read_check(k, "churn hot again");
        }
        for (i, k) in keys.iter().enumerate().skip(CHURN_HOT) {
            self.read_check(k, "churn cold");
            self.read_check(&keys[i % CHURN_HOT], "churn hot");
        }
        let after = self.db().entry_cache_stats().unwrap();
        assert!(
            after.evictions > before.evictions && after.promotions > before.promotions,
            "{}: the churn phase evicted {} and promoted {}: {after:?}",
            self.ctx(),
            after.evictions - before.evictions,
            after.promotions - before.promotions
        );
    }

    fn step(&mut self) {
        match self.rng.below(100) {
            0..=34 => self.write(),
            35..=59 => self.check_get(),
            60..=66 => self.check_get_at(),
            67..=70 => self.check_multi_get(),
            71..=72 => self.check_scan(),
            73..=82 => self.start_delayed(),
            83..=86 => {
                if self.snaps.len() < MAX_SNAPS {
                    let s = self.db().snapshot();
                    self.snaps.push(s);
                } else {
                    let i = self.rng.below(self.snaps.len() as u64) as usize;
                    self.snaps.swap_remove(i);
                }
            }
            87..=89 => {
                self.relieve();
                self.db().flush().unwrap();
            }
            90..=91 => {
                self.db().compact().unwrap();
            }
            92..=94 => {
                if self.mode == Background::Manual {
                    let _ = self.db().run_background_once().unwrap();
                }
            }
            95 => self.reopen(),
            _ => {
                // A burst of reads over cold keys: churns ring S.
                for _ in 0..20 {
                    let i = 16 + self.rng.below(self.u.len() as u64 - 16) as usize;
                    let k = self.u[i].clone();
                    let got = self.db().get(&k).unwrap();
                    assert_eq!(
                        got.as_ref(),
                        self.h.get_at(&k, self.h.last),
                        "{}: cold {}",
                        self.stale(),
                        show(&k)
                    );
                }
            }
        }
    }
}

fn run(mode: Background, seed: u64, bugs: Plant) -> Stats {
    plant(bugs.main);
    let _unplant = Unplant;
    let mut rng = SimRng::new(seed ^ 0x0025_3D11);
    let fs = SimFs::new();
    let opts = options(mode, &mut rng);
    let db = open(Arc::new(fs.clone()), opts.clone()).unwrap();
    let sched = Sched::new();
    db.set_entry_cache_hook(Some(sched.hook()));
    let _g = OpenOnDrop(Arc::clone(&sched));
    let mut r = Run {
        mode,
        seed,
        rng,
        fs,
        opts,
        db: Some(Arc::new(db)),
        sched,
        h: History::default(),
        u: universe(),
        snaps: Vec::new(),
        delayed: Vec::new(),
        next_reader: 0,
        op: 0,
        totals: Stats::default(),
        parked_total: 0,
        plant: bugs,
    };
    let ops = env_u64("GLUON_EC_MODEL_OPS", 2_500);
    for op in 0..ops {
        r.op = op;
        if op == ops / 2 {
            r.churn();
        }
        r.step();
        r.tick_delayed();
    }
    r.finish_all();
    // Every key, twice: the second read is served by the cache where it
    // can be.
    for k in r.u.clone() {
        for _ in 0..2 {
            let got = r.db().get(&k).unwrap();
            assert_eq!(
                got.as_ref(),
                r.h.get_at(&k, r.h.last),
                "{}: final {}",
                r.stale(),
                show(&k)
            );
        }
    }
    r.add_stats();
    assert!(r.parked_total > 0, "{}: no fill was delayed", r.ctx());
    r.totals
}

fn run_mode(mode: Background) {
    let mut t = Stats::default();
    for seed in seeds("GLUON_EC_MODEL_SEEDS", "GLUON_EC_MODEL_SEED", 3) {
        match catch_unwind(AssertUnwindSafe(|| run(mode, seed, Plant::default()))) {
            Ok(s) => {
                t.fills += s.fills;
                t.killed_fills += s.killed_fills;
                t.kills += s.kills;
                t.evictions += s.evictions;
                t.promotions += s.promotions;
                t.ghost_hits += s.ghost_hits;
            }
            Err(p) => panic!(
                "{mode:?}: seed {seed} failed (replay with GLUON_EC_MODEL_SEED={seed}): {}",
                panic_text(&*p)
            ),
        }
    }
    eprintln!("{mode:?}: {t:?}");
    assert!(t.fills > 0, "{mode:?}: nothing filled: {t:?}");
    assert!(t.kills > 0, "{mode:?}: no write killed an entry: {t:?}");
    assert!(
        t.killed_fills > 0,
        "{mode:?}: no late fill was killed by its stamp: {t:?}"
    );
    assert!(
        t.evictions > 0,
        "{mode:?}: no eviction: the cache did not churn: {t:?}"
    );
    assert!(
        t.promotions > 0,
        "{mode:?}: nothing was promoted, so nothing was hit: {t:?}"
    );
}

#[test]
fn model_with_delayed_fills_inline() {
    run_mode(Background::Inline);
}

#[test]
fn model_with_delayed_fills_manual() {
    run_mode(Background::Manual);
}

#[test]
fn model_with_delayed_fills_threads() {
    run_mode(Background::Threads);
}

/// Ruling 1, §4.8 "Canaries": `FillFromSnapshot` and `ProbeBeforeLoad`,
/// planted in the engine (module docs), each fail this model with a stale
/// read in every mode, within the seeds the plain tests pass with. The
/// first failure of each is printed.
#[cfg(gluon_canary)]
#[test]
fn canaries_are_caught_by_the_model() {
    let cases = [
        Plant {
            main: Some(Canary::FillFromSnapshot),
            readers: None,
        },
        Plant {
            main: None,
            readers: Some(Canary::ProbeBeforeLoad),
        },
    ];
    for bugs in cases {
        let c = bugs.main.or(bugs.readers).unwrap();
        for mode in [Background::Inline, Background::Manual, Background::Threads] {
            let seeds = seeds("GLUON_EC_MODEL_SEEDS", "GLUON_EC_MODEL_SEED", 3);
            let caught = seeds.iter().find_map(|&seed| {
                let p = catch_unwind(AssertUnwindSafe(|| run(mode, seed, bugs))).err()?;
                let text = panic_text(&*p);
                assert!(
                    text.contains("stale read"),
                    "canary {c:?}: {mode:?} seed {seed} failed, not with a stale read: {text}"
                );
                Some(text)
            });
            let Some(text) = caught else {
                panic!("canary {c:?}: {mode:?}: no stale read in seeds {seeds:?}");
            };
            eprintln!("canary {c:?} caught: {text}");
        }
    }
}

// ---------------------------------------------------------------------------
// Slice 049d §4.3: range deletes (design 05 §4.2). New functions only.

/// §4.3: the op mix with range deletes (and delayed fills across them),
/// the cache on and off; every answer equals the model, so the two runs'
/// answers are equal. Seeds: `GLUON_EC_MODEL_SEEDS` (default 3),
/// `GLUON_EC_MODEL_SEED=n`; `GLUON_EC_MODEL_OPS` ops (default 1,500).
#[test]
fn range_deletes_cache_on_equals_off() {
    let n = std::env::var("GLUON_EC_MODEL_OPS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(1_500);
    for seed in seeds("GLUON_EC_MODEL_SEEDS", "GLUON_EC_MODEL_SEED", 3) {
        let run = |on: bool| {
            catch_unwind(AssertUnwindSafe(|| {
                rdel_e2e_util::ec::model_mix(seed, on, n)
            }))
            .unwrap_or_else(|p| {
                panic!(
                    "range deletes, cache on {on}: seed {seed} failed (replay with \
                     GLUON_EC_MODEL_SEED={seed}): {}",
                    panic_text(&*p)
                )
            })
        };
        let on = run(true);
        let off = run(false);
        assert_eq!(
            on, off,
            "seed {seed}: the answers with the cache on and off differ"
        );
    }
}

/// §4.3 probe: an entry filled before a range delete is refused at every
/// `S >= r`; at `S < r` it may hit.
#[test]
fn range_delete_probe_refuses_older_entries() {
    rdel_e2e_util::ec::probe_refuses_entries_filled_before();
}

/// §4.3 `vseq`: each row of design 05 §4.2's table, through the entry a
/// fill leaves.
#[test]
fn range_delete_vseq_rows() {
    rdel_e2e_util::ec::vseq_rows();
}
