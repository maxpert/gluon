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
//! All three background modes run. In `Manual` the main thread runs the
//! background steps; in `Threads` the workers do, and the checks still
//! hold because every check reads at a seq the main thread knows.
//!
//! Seeds: `GLUON_EC_MODEL_SEEDS` (default 3 per mode),
//! `GLUON_EC_MODEL_SEED=n` replays one; `GLUON_EC_MODEL_OPS` (default
//! 2,500) ops per seed. A failure names its seed and mode.

mod entry_cache_util;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use entry_cache_util::{
    History, OpenOnDrop, Ops, Pos, Sched, batch_of, env_u64, on, open, panic_text, rand_bytes,
    seeds, show, show_v,
};
use gluon_storage::db::Background;
use gluon_storage::entry_cache::{Point, Stats};
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Options, Snapshot};

const MAX_SNAPS: usize = 4;
const MAX_DELAYED: usize = 3;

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
    s: Seq,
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
}

impl Run {
    fn ctx(&self) -> String {
        format!("{:?} seed {} op {}", self.mode, self.seed, self.op)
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
                self.ctx(),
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
            assert_eq!(got, want, "{}: get_at {s} {}", self.ctx(), show(&k));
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
                self.ctx(),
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
        assert!(got == want, "{}: scan from {}", self.ctx(), show(&start));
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
        let handle = thread::Builder::new()
            .name(name.clone())
            .spawn(move || {
                let r = db.get(&k2).expect("delayed get");
                sched.done(&n2);
                r
            })
            .unwrap();
        // It parks at FillResolved, or finishes on a hit.
        match self.sched.wait_pos(&name, |p| p != Pos::Running) {
            Pos::At(Point::FillResolved) => {}
            Pos::Done => {
                let got = handle.join().unwrap();
                let want = self.h.get_at(&key, s).cloned();
                assert_eq!(
                    got,
                    want,
                    "{}: {name} (a hit) on {}",
                    self.ctx(),
                    show(&key)
                );
                return;
            }
            Pos::At(p) => panic!("{}: {name} parked at {p:?} first", self.ctx()),
            Pos::Running => unreachable!(),
        }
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
        loop {
            match self.sched.wait_pos(&d.name, |p| p != Pos::Running) {
                Pos::Done => break,
                Pos::At(_) => {
                    self.sched.step(&d.name);
                }
                Pos::Running => unreachable!(),
            }
        }
        let got = d.handle.join().unwrap();
        let want = self.h.get_at(&d.key, d.s).cloned();
        assert_eq!(
            got,
            want,
            "{}: {} at {} on {}: got {} want {}",
            self.ctx(),
            d.name,
            d.s,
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
            self.ctx(),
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
                        self.ctx(),
                        show(&k)
                    );
                }
            }
        }
    }
}

fn run(mode: Background, seed: u64) -> Stats {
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
    };
    let ops = env_u64("GLUON_EC_MODEL_OPS", 2_500);
    for op in 0..ops {
        r.op = op;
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
                r.ctx(),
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
        match catch_unwind(AssertUnwindSafe(|| run(mode, seed))) {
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
