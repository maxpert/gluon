//! Slice 025, acceptance 3: a model differential with concurrent writers
//! and readers at random snapshots, in all three background modes, with
//! the entry cache at a 20% share (of 20 MiB: 4 MiB). No stale read, ever.
//!
//! - **Writers** (2 threads) put, delete and write batches over a small
//!   hot set they share and a cold set each owns, recording every version
//!   in a shared [`History`] after the write returns.
//! - **Readers** (3 threads) run until the writers finish:
//!   - a `get` at the latest seq, bracketed by `s1` (visible before) and
//!     `s2` (visible after): its answer must be the model's at some seq
//!     in `s1..=s2` (it loaded `S` in that range). A stale entry, served
//!     after a write the reader could see, is outside the window;
//!   - a snapshot, then `get_at`s at it: exactly the model at its seq;
//!   - a `multi_get`, checked as `get`.
//!
//!   A check waits until every seq up to its upper bound is recorded.
//! - In `Manual` mode a thread runs `run_background_once` in a loop.
//!
//! Scheduling is the OS's, so runs differ; the ops each thread runs come
//! from its seed. Seeds: `GLUON_EC_CONC_SEEDS` (default 2 per mode),
//! `GLUON_EC_CONC_SEED=n`; `GLUON_EC_CONC_OPS` (default 1,500) writes per
//! writer. A failure names its seed and mode.

mod entry_cache_util;

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use entry_cache_util::{
    History, Ops, batch_of, env_u64, on, open, panic_text, rand_bytes, seeds, show, show_v, visible,
};
use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Options};

const WRITERS: u64 = 2;
const READERS: u64 = 3;
const HOT: u64 = 8;
const LONG: Duration = Duration::from_secs(120);

fn options(mode: Background) -> Options {
    let mut o = on(mode);
    o.block_cache_bytes = 20 << 20;
    o.entry_cache_share = 20;
    o.memtable_bytes = 32 << 10;
    o.table_bytes = 32 << 10;
    o.max_imms = 4;
    o.l0_stop_trigger = 24;
    o
}

#[derive(Default)]
struct Recorder {
    h: History,
    /// Recorded ranges not yet joined to `complete`: first → last.
    pending: BTreeMap<Seq, Seq>,
    /// Every seq up to this is recorded.
    complete: Seq,
}

struct Shared {
    rec: Mutex<Recorder>,
    cv: Condvar,
    stop: AtomicBool,
    reads: AtomicU64,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Recorder> {
        self.rec.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn record(&self, ops: &Ops, last: Seq) {
        let mut r = self.lock();
        r.h.record_batch(ops, last);
        let first = last + 1 - ops.len() as u64;
        r.pending.insert(first, last);
        loop {
            let next = r.complete + 1;
            match r.pending.remove(&next) {
                Some(l) => r.complete = l,
                None => break,
            }
        }
        self.cv.notify_all();
    }

    /// Waits until every seq up to `s` is recorded; returns the lock.
    fn upto(&self, s: Seq) -> MutexGuard<'_, Recorder> {
        let deadline = Instant::now() + LONG;
        let mut r = self.lock();
        while r.complete < s {
            let now = Instant::now();
            assert!(
                now < deadline,
                "seq {s} never recorded (complete {})",
                r.complete
            );
            r = self
                .cv
                .wait_timeout(r, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        r
    }
}

fn hot(i: u64) -> Vec<u8> {
    format!("hot{i}").into_bytes()
}

fn key_for(rng: &mut SimRng, owner: Option<u64>) -> Vec<u8> {
    if rng.chance(2, 3) {
        return hot(rng.below(HOT));
    }
    let w = owner.unwrap_or_else(|| rng.below(WRITERS));
    let i = rng.below(300);
    if i == 0 {
        return vec![0xFF; 1 + w as usize];
    }
    format!("cold{w}-{i:03}").into_bytes()
}

fn rand_value(rng: &mut SimRng) -> Vec<u8> {
    let n = match rng.below(16) {
        0 => 0,
        1 => 1100 + rng.below(300),
        _ => 1 + rng.below(120),
    };
    rand_bytes(rng, n)
}

fn writer(db: &Db, sh: &Shared, seed: u64, w: u64, ops: u64) {
    let mut rng = SimRng::new(seed ^ (0x0025_C0C0 + w));
    for _ in 0..ops {
        let n = if rng.chance(1, 6) {
            2 + rng.below(4)
        } else {
            1
        };
        let batch: Ops = (0..n)
            .map(|_| {
                let k = key_for(&mut rng, Some(w));
                let v = (!rng.chance(1, 5)).then(|| rand_value(&mut rng));
                (k, v)
            })
            .collect();
        let last = db.write(&batch_of(&batch), false).unwrap();
        sh.record(&batch, last);
    }
}

fn reader(db: &Db, sh: &Shared, seed: u64, r: u64) {
    let mut rng = SimRng::new(seed ^ (0x0025_EEAD + 17 * r));
    while !sh.stop.load(Ordering::SeqCst) {
        match rng.below(10) {
            0..=5 => {
                let k = key_for(&mut rng, None);
                for _ in 0..1 + rng.below(2) {
                    let s1 = visible(db);
                    let got = db.get(&k).unwrap();
                    let s2 = visible(db);
                    let rec = sh.upto(s2);
                    let ok = rec.h.answers_in(&k, s1, s2);
                    assert!(
                        ok.contains(&got),
                        "reader {r}: get {} in {s1}..={s2} got {}, want one of {:?}",
                        show(&k),
                        show_v(&got),
                        ok.iter().map(show_v).collect::<Vec<_>>()
                    );
                }
            }
            6..=8 => {
                let snap = db.snapshot();
                let s = snap.seq();
                for _ in 0..3 {
                    let k = key_for(&mut rng, None);
                    let got = db.get_at(&snap, &k).unwrap();
                    let rec = sh.upto(s);
                    let want = rec.h.get_at(&k, s).cloned();
                    assert_eq!(got, want, "reader {r}: get_at {s} {}", show(&k));
                }
            }
            _ => {
                let keys: Vec<Vec<u8>> = (0..1 + rng.below(6))
                    .map(|_| key_for(&mut rng, None))
                    .collect();
                let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
                let s1 = visible(db);
                let got = db.multi_get(&refs).unwrap();
                let s2 = visible(db);
                let rec = sh.upto(s2);
                for (k, g) in keys.iter().zip(got) {
                    let ok = rec.h.answers_in(k, s1, s2);
                    assert!(
                        ok.contains(&g),
                        "reader {r}: multi_get {} in {s1}..={s2}",
                        show(k)
                    );
                }
            }
        }
        sh.reads.fetch_add(1, Ordering::Relaxed);
    }
}

fn run(mode: Background, seed: u64) -> (u64, u64) {
    let db = Arc::new(open(Arc::new(SimFs::new()), options(mode)).unwrap());
    let sh = Arc::new(Shared {
        rec: Mutex::new(Recorder::default()),
        cv: Condvar::new(),
        stop: AtomicBool::new(false),
        reads: AtomicU64::new(0),
    });
    let ops = env_u64("GLUON_EC_CONC_OPS", 1_500);
    let mut writers = Vec::new();
    for w in 0..WRITERS {
        let (db, sh) = (Arc::clone(&db), Arc::clone(&sh));
        writers.push(thread::spawn(move || writer(&db, &sh, seed, w, ops)));
    }
    let mut others = Vec::new();
    for r in 0..READERS {
        let (db, sh) = (Arc::clone(&db), Arc::clone(&sh));
        others.push(thread::spawn(move || reader(&db, &sh, seed, r)));
    }
    if mode == Background::Manual {
        let (db, sh) = (Arc::clone(&db), Arc::clone(&sh));
        others.push(thread::spawn(move || {
            while !sh.stop.load(Ordering::SeqCst) {
                if !db.run_background_once().unwrap() {
                    thread::yield_now();
                }
            }
        }));
    }
    let mut failure = None;
    for w in writers {
        if let Err(p) = w.join() {
            failure.get_or_insert(panic_text(&*p));
        }
    }
    sh.stop.store(true, Ordering::SeqCst);
    // Unblock readers waiting on seqs a failed writer never recorded.
    if failure.is_some() {
        let mut r = sh.lock();
        r.complete = Seq::MAX;
        sh.cv.notify_all();
    }
    for t in others {
        if let Err(p) = t.join() {
            failure.get_or_insert(panic_text(&*p));
        }
    }
    if let Some(f) = failure {
        panic!("{f}");
    }
    // Quiet: every key twice.
    let rec = sh.lock();
    let mut keys: Vec<Vec<u8>> = (0..HOT).map(hot).collect();
    keys.extend(rec.h.keys.keys().cloned());
    for k in &keys {
        for _ in 0..2 {
            assert_eq!(
                db.get(k).unwrap().as_ref(),
                rec.h.get_at(k, rec.h.last),
                "final {}",
                show(k)
            );
        }
    }
    let st = db.entry_cache_stats().expect("cache on");
    assert_eq!(st.share_bytes, 4 << 20);
    assert!(st.allocated_bytes <= st.share_bytes, "{st:?}");
    (st.fills, st.kills)
}

fn run_mode(mode: Background) {
    let (mut fills, mut kills) = (0, 0);
    for seed in seeds("GLUON_EC_CONC_SEEDS", "GLUON_EC_CONC_SEED", 2) {
        match catch_unwind(AssertUnwindSafe(|| run(mode, seed))) {
            Ok((f, k)) => {
                fills += f;
                kills += k;
            }
            Err(p) => panic!(
                "{mode:?}: seed {seed} failed (replay with GLUON_EC_CONC_SEED={seed}): {}",
                panic_text(&*p)
            ),
        }
    }
    assert!(
        fills > 0 && kills > 0,
        "{mode:?}: fills {fills}, kills {kills}"
    );
}

#[test]
fn concurrent_readers_and_writers_inline() {
    run_mode(Background::Inline);
}

#[test]
fn concurrent_readers_and_writers_manual() {
    run_mode(Background::Manual);
}

#[test]
fn concurrent_readers_and_writers_threads() {
    run_mode(Background::Threads);
}
