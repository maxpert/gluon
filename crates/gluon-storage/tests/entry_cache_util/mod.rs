//! Shared helpers for the slice 025 tests (`tests/entry_cache_*.rs`): the
//! entry (hot-key) cache of design 04 §4.
//!
//! - [`History`]: every version ever written, so a read at any seq has
//!   one right answer (§4.8, "a map from key to its version history").
//! - [`Sched`]: parks named threads at the entry cache's hook points
//!   ([`Point`]) and lets them run one segment at a time, for the
//!   deterministic insert-race schedules of §4.8.
//! - Options with the cache on, seeds, and small helpers.
//! - [`base`]: what names no slice 025 API (see its docs).

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use gluon_storage::db::Background;
use gluon_storage::entry_cache::{Hook, Point};
use gluon_storage::fs::SimRng;
use gluon_storage::key::Seq;
use gluon_storage::{Db, Options};

pub mod base;

#[allow(unused_imports)]
pub use base::{DIR, Ops, base, batch_of, digest, dir, files, open, value, workload};

/// [`base`] with the entry cache on: 8 MiB of cache with half of it,
/// 4 MiB (the smallest share), for the entry cache, so eviction churns
/// (§4.8).
pub fn on(mode: Background) -> Options {
    let mut o = base(mode);
    o.entry_cache_share = 50;
    o.entry_cache_max_entry_bytes = 1024;
    o
}

/// As [`on`], with the cache off.
pub fn off(mode: Background) -> Options {
    let mut o = on(mode);
    o.entry_cache_share = 0;
    o
}

/// `o` with a budget large enough for any block cache a test sets: the
/// entry cache's share is carved out of `block_cache_bytes` (§4.6), so the
/// budget is about the block cache, not the entry cache.
pub fn roomy(mut o: Options) -> Options {
    o.memory_budget = 1 << 40;
    o
}

// ---------------------------------------------------------------------------
// History

/// One key's versions, oldest first: (seq, value or `None` for a
/// tombstone).
pub type KeyVersions = Vec<(Seq, Option<Vec<u8>>)>;

/// Every version written, per key.
#[derive(Debug, Clone, Default)]
pub struct History {
    pub keys: BTreeMap<Vec<u8>, KeyVersions>,
    /// The largest seq recorded.
    pub last: Seq,
}

impl History {
    pub fn record(&mut self, key: &[u8], seq: Seq, value: Option<&[u8]>) {
        let v = self.keys.entry(key.to_vec()).or_default();
        let at = v.partition_point(|(s, _)| *s < seq);
        v.insert(at, (seq, value.map(<[u8]>::to_vec)));
        self.last = self.last.max(seq);
    }

    /// A batch of `ops` whose last op got `last`: op `i` of `n` got
    /// `last - n + 1 + i`.
    pub fn record_batch(&mut self, ops: &[(Vec<u8>, Option<Vec<u8>>)], last: Seq) {
        let first = last + 1 - ops.len() as u64;
        for (i, (k, v)) in ops.iter().enumerate() {
            self.record(k, first + i as u64, v.as_deref());
        }
    }

    /// The newest version of `key` at or below `seq`: the answer of a read
    /// at `seq`.
    pub fn get_at(&self, key: &[u8], seq: Seq) -> Option<&Vec<u8>> {
        self.keys
            .get(key)?
            .iter()
            .rev()
            .find(|(s, _)| *s <= seq)
            .and_then(|(_, v)| v.as_ref())
    }

    /// The seq of the newest version of `key` at or below `seq`, 0 if none.
    pub fn vseq_at(&self, key: &[u8], seq: Seq) -> Seq {
        self.keys
            .get(key)
            .and_then(|v| v.iter().rev().find(|(s, _)| *s <= seq))
            .map_or(0, |(s, _)| *s)
    }

    /// Every answer a read of `key` may give if its seq is anywhere in
    /// `lo..=hi`.
    pub fn answers_in(&self, key: &[u8], lo: Seq, hi: Seq) -> Vec<Option<Vec<u8>>> {
        let mut out = vec![self.get_at(key, lo).cloned()];
        if let Some(v) = self.keys.get(key) {
            for (s, val) in v {
                if *s > lo && *s <= hi {
                    out.push(val.clone());
                }
            }
        }
        out
    }

    /// The newest state of every key.
    pub fn latest(&self) -> BTreeMap<Vec<u8>, Vec<u8>> {
        self.view_at(self.last)
    }

    pub fn view_at(&self, seq: Seq) -> BTreeMap<Vec<u8>, Vec<u8>> {
        self.keys
            .keys()
            .filter_map(|k| self.get_at(k, seq).map(|v| (k.clone(), v.clone())))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Seeds and text

/// Seeds from `one` (replay one) or `count` (how many, default `default`).
pub fn seeds(count: &str, one: &str, default: u64) -> Vec<u64> {
    if let Ok(s) = env::var(one) {
        return vec![s.trim().parse().expect("seed must be a u64")];
    }
    let n = env::var(count)
        .ok()
        .map(|s| s.trim().parse::<u64>().expect("seed count must be a u64"))
        .unwrap_or(default);
    (0..n).collect()
}

pub fn env_u64(name: &str, default: u64) -> u64 {
    env::var(name)
        .ok()
        .map(|s| {
            s.trim()
                .parse()
                .unwrap_or_else(|_| panic!("{name} must be a u64"))
        })
        .unwrap_or(default)
}

pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

pub fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{}..({} B)", k[..24].escape_ascii(), k.len())
    } else {
        format!("\"{}\"", k.escape_ascii())
    }
}

pub fn show_v(v: &Option<Vec<u8>>) -> String {
    match v {
        None => "None".into(),
        Some(v) => format!("Some({})", show(v)),
    }
}

pub fn rand_bytes(rng: &mut SimRng, n: u64) -> Vec<u8> {
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

/// The current visible seq, through a snapshot taken and dropped.
pub fn visible(db: &Db) -> Seq {
    db.snapshot().seq()
}

// ---------------------------------------------------------------------------
// Sched: hook-driven schedules

thread_local! {
    static STOP_AT_GET_SEQ: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Makes [`Sched`] park this thread at `Point::GetSeqLoaded` (slice 060,
/// reached by every cached `get`). Off by default, so the schedules
/// written before slice 060 see the points they were written for; opt in
/// as `entry_cache::canary::stop_at_pin` opts in to `CanaryPinned`.
pub fn stop_at_get_seq(on: bool) {
    STOP_AT_GET_SEQ.with(|c| c.set(on));
}

/// Whether this thread opted in with [`stop_at_get_seq`].
pub fn stops_at_get_seq() -> bool {
    STOP_AT_GET_SEQ.with(|c| c.get())
}

/// Where a scheduled thread is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pos {
    /// Not started, or running between points (possibly blocked on a lock
    /// a parked thread holds).
    Running,
    /// Parked at a point, waiting for a step.
    At(Point),
    Done,
}

#[derive(Debug, Default)]
struct SchedState {
    pos: HashMap<String, Pos>,
    /// Steps granted and not yet taken, per thread.
    tickets: HashMap<String, u32>,
    /// Arrivals at points (and completions), per thread.
    moves: HashMap<String, u64>,
    /// Every arrival, in order: (thread, point).
    log: Vec<(String, Point)>,
    /// Release everything: every later arrival passes through.
    open: bool,
}

/// Parks threads whose names it was told about at every hook point
/// (`Point::GetSeqLoaded` only on a thread that opted in with
/// [`stop_at_get_seq`]), and runs them one segment at a time. Threads it does not know pass
/// through. See the module docs.
#[derive(Debug, Default)]
pub struct Sched {
    st: Mutex<SchedState>,
    cv: Condvar,
}

/// How long a step waits for its thread to reach its next point before it
/// counts the thread as blocked (on a lock a parked thread holds, which
/// the M0 design allows: §4.4, "a filling reader holds the write lock from
/// its insert to the end of step 3"). Only which order ran depends on it;
/// what the test asserts does not.
pub fn step_wait() -> Duration {
    Duration::from_millis(env_u64("GLUON_EC_STEP_MS", 150))
}

/// Hang guard for whole schedules.
pub const LONG: Duration = Duration::from_secs(60);

impl Sched {
    pub fn new() -> Arc<Sched> {
        Arc::new(Sched::default())
    }

    fn lock(&self) -> MutexGuard<'_, SchedState> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Registers a thread name to park.
    pub fn track(&self, name: &str) {
        let mut st = self.lock();
        st.pos.insert(name.to_owned(), Pos::Running);
        st.tickets.insert(name.to_owned(), 0);
        st.moves.insert(name.to_owned(), 0);
    }

    /// The hook to install with `Db::set_entry_cache_hook`.
    pub fn hook(self: &Arc<Self>) -> Hook {
        let me = Arc::clone(self);
        Arc::new(move |p: Point| me.arrive(p))
    }

    fn arrive(&self, p: Point) {
        if p == Point::GetSeqLoaded && !stops_at_get_seq() {
            return;
        }
        let Some(name) = thread::current().name().map(str::to_owned) else {
            return;
        };
        let mut st = self.lock();
        if st.open || !st.pos.contains_key(&name) {
            return;
        }
        st.pos.insert(name.clone(), Pos::At(p));
        *st.moves.get_mut(&name).unwrap() += 1;
        st.log.push((name.clone(), p));
        self.cv.notify_all();
        let deadline = Instant::now() + LONG;
        loop {
            if st.open {
                break;
            }
            let t = st.tickets.get_mut(&name).unwrap();
            if *t > 0 {
                *t -= 1;
                break;
            }
            let now = Instant::now();
            assert!(now < deadline, "thread {name} parked at {p:?} for {LONG:?}");
            st = self
                .cv
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        st.pos.insert(name, Pos::Running);
        self.cv.notify_all();
    }

    /// The thread finished its operation.
    pub fn done(&self, name: &str) {
        let mut st = self.lock();
        st.pos.insert(name.to_owned(), Pos::Done);
        *st.moves.get_mut(name).unwrap() += 1;
        self.cv.notify_all();
    }

    pub fn pos(&self, name: &str) -> Pos {
        self.lock().pos[name]
    }

    /// Waits, up to [`LONG`], until `name`'s position satisfies `pred`, and
    /// returns it. A condition wait: no sleep, no polling.
    pub fn wait_pos(&self, name: &str, pred: impl Fn(Pos) -> bool) -> Pos {
        let deadline = Instant::now() + LONG;
        let mut st = self.lock();
        loop {
            let p = st.pos[name];
            if pred(p) {
                return p;
            }
            let now = Instant::now();
            assert!(now < deadline, "thread {name} stayed at {p:?} for {LONG:?}");
            st = self
                .cv
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    pub fn log(&self) -> Vec<(String, Point)> {
        self.lock().log.clone()
    }

    /// Waits up to `t` for `name` to move past `moves` (arrive somewhere
    /// or finish). Returns whether it did.
    fn wait_move(&self, name: &str, moves: u64, t: Duration) -> bool {
        let deadline = Instant::now() + t;
        let mut st = self.lock();
        loop {
            if st.moves[name] > moves {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            st = self
                .cv
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    /// Waits up to [`step_wait`] for a just-started thread to park or
    /// finish. Returns whether it did.
    pub fn started(&self, name: &str) -> bool {
        self.wait_move(name, 0, step_wait())
    }

    /// Lets `name` run from the point it is parked at to its next point or
    /// its end. Returns `false`, and grants nothing, if it is not parked
    /// (still running or blocked); returns `false` too if it was granted
    /// but did not move within [`step_wait`] (it is blocked).
    pub fn step(&self, name: &str) -> bool {
        let moves = {
            let mut st = self.lock();
            match st.pos[name] {
                Pos::At(_) => {}
                Pos::Running | Pos::Done => return false,
            }
            *st.tickets.get_mut(name).unwrap() += 1;
            self.cv.notify_all();
            st.moves[name]
        };
        self.wait_move(name, moves, step_wait())
    }

    /// Releases every parked thread now and every later arrival.
    pub fn open(&self) {
        self.lock().open = true;
        self.cv.notify_all();
    }

    /// Waits for `name` to be done, up to [`LONG`].
    pub fn wait_done(&self, name: &str) {
        let deadline = Instant::now() + LONG;
        let mut st = self.lock();
        while st.pos[name] != Pos::Done {
            let now = Instant::now();
            assert!(now < deadline, "thread {name} did not finish in {LONG:?}");
            st = self
                .cv
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

/// Opens the scheduler when dropped, so a failing test never leaves a
/// thread parked (which would hang the `Db`'s drop).
pub struct OpenOnDrop(pub Arc<Sched>);

impl Drop for OpenOnDrop {
    fn drop(&mut self) {
        self.0.open();
    }
}
