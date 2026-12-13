//! Slice 025, acceptance 1 (design 04 §4.4, §4.8 "The insert race,
//! deterministic" and "Canaries"): the write-time kill, the stamp, and
//! the `PENDING` state, under every order of a filling reader, a writer
//! and a new reader.
//!
//! # The engine, under hooks
//!
//! Three threads on one key `k`, over a fresh store per schedule:
//!
//! - **A**, a `get(k)` that misses and fills, in three segments: `r` (load
//!   `S`, probe, resolve; parks at `FillResolved`), `i` (insert `PENDING`;
//!   parks at `FillInserted`), `f` (load the stamp, go `LIVE` or `DEAD`).
//! - **W**, a write of `k`, in three segments: `t` (WAL append, stamp;
//!   parks at `WriteStamped`), `k` (kill; parks at `WriteKilled`), `p`
//!   (publish, return).
//! - **B**, a new `get(k)`, started only once W has returned.
//!
//! Every interleaving of A's and W's segments is run, with B at every
//! position after W's last (`Sched`, in `entry_cache_util`). The M0 design
//! lets A hold its stripe's write lock while parked at `FillInserted`, so a
//! step that needs that lock blocks; the scheduler notes it and moves on,
//! and the thread finishes once A does. Schedules that step nothing but A
//! while A is parked there must run exactly as planned.
//!
//! Each schedule asserts: A's answer is right at its `S`; B sees the write
//! (no stale read, ever); later `get`s see it, a snapshot from before the
//! write does not, and any linked entry is right at its own `as_of`.
//!
//! Variants: `k` held a value (in the memtable, or in a table) or never
//! existed, and W is a put or a delete.
//!
//! # The canaries
//!
//! §4.8's five canaries are planted in a protocol model in
//! `entry_cache_canary.rs`, which builds on `main`. The engine-level
//! schedules here cannot plant them; they show that the engine survives
//! every order its locks allow, including the canary orders.

mod entry_cache_util;

use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};

use entry_cache_util::{History, OpenOnDrop, Pos, Sched, on, open, show_v, step_wait};
use gluon_storage::Snapshot;
use gluon_storage::db::Background;
use gluon_storage::entry_cache::{Point, State};
use gluon_storage::fs::SimFs;
use gluon_storage::key::Seq;

// ---------------------------------------------------------------------------
// Schedules

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Actor {
    A,
    W,
    B,
}

/// Every interleaving of `a` A-steps and `w` W-steps.
fn merges(a: usize, w: usize) -> Vec<Vec<Actor>> {
    if a == 0 {
        return vec![vec![Actor::W; w]];
    }
    if w == 0 {
        return vec![vec![Actor::A; a]];
    }
    let mut out = Vec::new();
    for mut m in merges(a - 1, w) {
        m.insert(0, Actor::A);
        out.push(m);
    }
    for mut m in merges(a, w - 1) {
        m.insert(0, Actor::W);
        out.push(m);
    }
    out
}

/// The engine schedules: A's three segments and W's three, interleaved,
/// with B at every position after W's last.
fn engine_schedules() -> Vec<Vec<Actor>> {
    let mut out = Vec::new();
    for m in merges(3, 3) {
        let last_w = m.iter().rposition(|&x| x == Actor::W).unwrap();
        for at in last_w + 1..=m.len() {
            let mut s = m.clone();
            s.insert(at, Actor::B);
            out.push(s);
        }
    }
    out
}

fn show_schedule(s: &[Actor]) -> String {
    let (mut a, mut w) = (0, 0);
    let mut out = Vec::new();
    for x in s {
        out.push(match x {
            Actor::A => {
                a += 1;
                ["A.r", "A.i", "A.f"][a - 1]
            }
            Actor::W => {
                w += 1;
                ["W.t", "W.k", "W.p"][w - 1]
            }
            Actor::B => "B",
        });
    }
    out.join(" ")
}

/// Whether the plan steps W or B while A is parked at `FillInserted`
/// (after A's second step, before its third): only then may a step block.
fn may_block(s: &[Actor]) -> bool {
    let mut a = 0;
    for x in s {
        match x {
            Actor::A => a += 1,
            _ if a == 2 => return true,
            _ => {}
        }
    }
    false
}

// ---------------------------------------------------------------------------
// The engine under hooks

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Init {
    /// `k` holds `v0` in the memtable.
    Value,
    /// `k` holds `v0` in a table.
    ValueInTable,
    /// `k` was never written.
    Absent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WOp {
    Put,
    Delete,
}

const K: &[u8] = b"race-key";
const V0: &[u8] = b"v0-old";
const V1: &[u8] = b"v1-new";

struct Run {
    planned: bool,
    a_blocked_w: bool,
}

fn spawn<T: Send + 'static>(name: &str, f: impl FnOnce() -> T + Send + 'static) -> JoinHandle<T> {
    thread::Builder::new()
        .name(name.into())
        .spawn(f)
        .expect("spawn")
}

fn run_schedule(init: Init, wop: WOp, plan: &[Actor]) -> Run {
    let ctx = format!("{init:?}/{wop:?}: {}", show_schedule(plan));
    let fs = SimFs::new();
    let db = Arc::new(open(Arc::new(fs), on(Background::Inline)).unwrap());
    let mut h = History::default();
    match init {
        Init::Value | Init::ValueInTable => {
            let s = db.put(K, V0).unwrap();
            h.record(K, s, Some(V0));
            if init == Init::ValueInTable {
                db.flush().unwrap();
                db.compact().unwrap();
            }
        }
        Init::Absent => {
            db.put(b"other", b"x").unwrap();
        }
    }
    let snap0: Snapshot = db.snapshot();
    let s0 = snap0.seq();
    assert!(
        db.entry_cache_peek(K).is_none(),
        "{ctx}: the cache starts without k"
    );

    let sched = Sched::new();
    sched.track("A");
    sched.track("W");
    db.set_entry_cache_hook(Some(sched.hook()));
    let guard = OpenOnDrop(Arc::clone(&sched));

    let mut a: Option<JoinHandle<Option<Vec<u8>>>> = None;
    let mut w: Option<JoinHandle<Seq>> = None;
    let mut b: Option<JoinHandle<Option<Vec<u8>>>> = None;
    let mut b_deferred = false;
    let mut b_ran = false;
    let mut planned = true;
    // What W had done when A loaded its S: `Some(true)` published,
    // `Some(false)` not, `None` unknown (W was running).
    let mut a_saw_w: Option<bool> = None;
    let mut a_blocked_w = false;

    for &x in plan {
        match x {
            Actor::A if a.is_none() => {
                a_saw_w = match (w.is_some(), sched.pos("W")) {
                    (false, _) => Some(false),
                    (true, Pos::Done) => Some(true),
                    (true, Pos::At(_)) => Some(false),
                    (true, Pos::Running) => None,
                };
                let d = Arc::clone(&db);
                let s = Arc::clone(&sched);
                a = Some(spawn("A", move || {
                    let r = d.get(K).expect("A's get");
                    s.done("A");
                    r
                }));
                if !sched.started("A") {
                    planned = false;
                }
                // Only B's own fill can make A hit instead of filling.
                assert!(
                    b_ran || sched.pos("A") != Pos::Done,
                    "{ctx}: A's get did not fill (the cache had no entry for k)"
                );
            }
            Actor::A => {
                if !sched.step("A") {
                    planned = false;
                }
            }
            Actor::W if w.is_none() => {
                let d = Arc::clone(&db);
                let s = Arc::clone(&sched);
                w = Some(spawn("W", move || {
                    let seq = match wop {
                        WOp::Put => d.put(K, V1),
                        WOp::Delete => d.delete(K),
                    }
                    .expect("W's write");
                    s.done("W");
                    seq
                }));
                if !sched.started("W") {
                    planned = false;
                    if sched.pos("A") == Pos::At(Point::FillInserted) {
                        a_blocked_w = true;
                    }
                }
            }
            Actor::W => {
                if !sched.step("W") {
                    planned = false;
                    if sched.pos("A") == Pos::At(Point::FillInserted) {
                        a_blocked_w = true;
                    }
                }
            }
            Actor::B => {
                if sched.pos("W") != Pos::Done {
                    // W is blocked behind A: B starts once W returns.
                    planned = false;
                    b_deferred = true;
                    continue;
                }
                let d = Arc::clone(&db);
                let (tx, rx) = mpsc::channel();
                let hb = spawn("B", move || {
                    let r = d.get(K).expect("B's get");
                    let _ = tx.send(());
                    r
                });
                // B is not parked; it may block on A's stripe lock. A
                // condition wait, bounded by `step_wait`: no sleep.
                if rx.recv_timeout(step_wait()).is_err() {
                    planned = false;
                }
                b_ran = true;
                b = Some(hb);
            }
        }
    }
    // Release everything and finish.
    sched.open();
    let a_ans = a.expect("A ran").join().expect("A panicked");
    let s1 = w.expect("W ran").join().expect("W panicked");
    let b_ans = match b {
        Some(hb) => hb.join().expect("B panicked"),
        None => {
            assert!(b_deferred);
            db.get(K).expect("B's get")
        }
    };
    drop(guard);
    db.set_entry_cache_hook(None);
    h.record(K, s1, if wop == WOp::Put { Some(V1) } else { None });

    // A answered at its S.
    let want_a: Vec<Option<Vec<u8>>> = match a_saw_w {
        Some(false) => vec![h.get_at(K, s0).cloned()],
        Some(true) => vec![h.get_at(K, s1).cloned()],
        None => vec![h.get_at(K, s0).cloned(), h.get_at(K, s1).cloned()],
    };
    assert!(
        want_a.contains(&a_ans),
        "{ctx}: A answered {}, want one of {:?}",
        show_v(&a_ans),
        want_a.iter().map(show_v).collect::<Vec<_>>()
    );
    // B started after W returned: it must see W's write.
    let want = h.get_at(K, s1).cloned();
    assert_eq!(
        b_ans,
        want,
        "{ctx}: B read stale: {} want {}",
        show_v(&b_ans),
        show_v(&want)
    );
    for i in 0..3 {
        assert_eq!(db.get(K).unwrap(), want, "{ctx}: get {i} after everything");
    }
    assert_eq!(
        db.get_at(&snap0, K).unwrap(),
        h.get_at(K, s0).cloned(),
        "{ctx}: snapshot"
    );
    if let Some(e) = db.entry_cache_peek(K) {
        assert_eq!(e.state, State::Live, "{ctx}");
        assert_eq!(
            e.value,
            h.get_at(K, e.as_of).cloned(),
            "{ctx}: entry wrong at its as_of"
        );
        assert_eq!(e.vseq, h.vseq_at(K, e.as_of), "{ctx}: entry's vseq");
    }
    let log: Vec<String> = sched
        .log()
        .iter()
        .map(|(n, p)| format!("{n}@{p:?}"))
        .collect();
    assert!(
        log.iter().any(|l| l == "A@FillResolved") && log.iter().any(|l| l == "W@WriteStamped"),
        "{ctx}: hooks reached: {log:?}"
    );
    Run {
        planned,
        a_blocked_w,
    }
}

fn run_variant(init: Init, wop: WOp) {
    let schedules = engine_schedules();
    assert_eq!(
        schedules.len(),
        35,
        "20 interleavings, B at each spot after W"
    );
    let mut planned = 0;
    let mut blocked = 0;
    for s in &schedules {
        let r = run_schedule(init, wop, s);
        if r.planned {
            planned += 1;
        } else {
            assert!(
                may_block(s),
                "{init:?}/{wop:?}: {}: did not run as planned, but nothing was stepped \
                 while A was at FillInserted (the only point that may hold a lock)",
                show_schedule(s)
            );
        }
        if r.a_blocked_w {
            blocked += 1;
        }
    }
    eprintln!(
        "{init:?}/{wop:?}: {} schedules, {planned} as planned, {blocked} with W blocked behind A",
        schedules.len()
    );
}

#[test]
fn race_value_in_memtable_then_put() {
    run_variant(Init::Value, WOp::Put);
}

#[test]
fn race_value_in_table_then_put() {
    run_variant(Init::ValueInTable, WOp::Put);
}

#[test]
fn race_absent_then_put() {
    run_variant(Init::Absent, WOp::Put);
}

#[test]
fn race_value_then_delete() {
    run_variant(Init::Value, WOp::Delete);
}

/// The two gaps of §4.8 named directly: a write run to completion while A
/// is parked between its get and its insert; then a new reader. With the
/// write done, A's fill must die (its stamp check sees the write).
#[test]
fn a_write_in_the_gap_before_the_insert_kills_the_late_fill() {
    let db = Arc::new(open(Arc::new(SimFs::new()), on(Background::Inline)).unwrap());
    db.put(K, V0).unwrap();
    let sched = Sched::new();
    sched.track("A");
    db.set_entry_cache_hook(Some(sched.hook()));
    let _g = OpenOnDrop(Arc::clone(&sched));
    let d = Arc::clone(&db);
    let s = Arc::clone(&sched);
    let a = spawn("A", move || {
        let r = d.get(K).unwrap();
        s.done("A");
        r
    });
    assert!(sched.started("A"));
    assert_eq!(sched.pos("A"), Pos::At(Point::FillResolved));
    let before = db.entry_cache_stats().unwrap();
    db.put(K, V1).unwrap();
    assert_eq!(
        db.get(K).unwrap(),
        Some(V1.to_vec()),
        "a new reader sees the write"
    );
    sched.open();
    assert_eq!(a.join().unwrap(), Some(V0.to_vec()), "A answers at its S");
    let after = db.entry_cache_stats().unwrap();
    assert_eq!(db.get(K).unwrap(), Some(V1.to_vec()));
    if let Some(e) = db.entry_cache_peek(K) {
        assert_eq!(
            e.value.as_deref(),
            Some(V1),
            "the late fill must not be live"
        );
    }
    assert!(
        after.killed_fills > before.killed_fills,
        "A's fill was killed: {after:?}"
    );
}
