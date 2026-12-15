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
//! - **B**, a new `get(k)`, started only once W's write is visible (in the
//!   engine, W publishes as it returns).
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
//! When B runs before A's first step (only `W.t W.k W.p B A.r A.i A.f`), B
//! fills a `LIVE` entry at the latest seq (§4.5) and A may hit it instead
//! of filling: then A reaches no hook point and its steps are no-ops, and
//! only A's answer is checked (it must be W's write).
//!
//! Variants: `k` held a value (in the memtable, or in a table) or never
//! existed, and W is a put or a delete.
//!
//! # Absent fills since slice 051 (§4.5 amendment, B2)
//!
//! An absent answer's first miss records only the key's ghost fingerprint
//! and fills nothing (`Fill::Ghosted`); a later absent miss that finds the
//! fingerprint fills (into M) and consumes it. So that A's absent answers
//! are fills, the "never existed" variant and the delete variant miss `k`
//! once before the schedule (the delete variant before `k` is written).
//!
//! One fingerprint serves one fill. When B runs between A's `r` and `i`
//! (after W's write) and fills, B's fill takes it: B's absent answer is a
//! ghost hit, and B's value fill (W's put) a ghost hit into M. A's absent
//! fill then finds no fingerprint and is `Ghosted`: it reaches no
//! `FillInserted` and has no segment left, like a hit. B2 leaves it no
//! other outcome, so these schedules accept it, and only these: A's answer
//! must be absent and B must have run between A's `r` and `i`. Every other
//! schedule must see A at `FillInserted` (or hit B's entry), and
//! `race_absent_fill_pending_while_a_put_lands` runs the ghosted schedule
//! of the absent/put variant with B moved after A's fill, which reaches
//! `FillInserted`.
//!
//! # The canaries
//!
//! §4.8's five canaries are planted in a protocol model in
//! `entry_cache_canary.rs`. Built with `RUSTFLAGS='--cfg gluon_canary'`
//! (in a target directory of its own), this file also plants three of them
//! in the engine (`entry_cache::canary`) and requires these schedules to
//! catch each with a stale read (`canaries_are_caught_by_the_race`):
//!
//! - `LiveInsert`, planted on A: A's entry goes in `LIVE` and A holds no
//!   lock at `FillInserted`, so B can run there (HC §3.3's variant, §4.4);
//! - `SkipStampWhenEmpty`, planted on W: the cache is empty when W writes;
//! - `PublishBeforeKill`, planted on W: W then has four segments, `t`
//!   (stamp), `p` (publish; parks at `CanaryPublished`), `k` (kill) and
//!   `r` (return), and B may run once W's write is visible, between `p`
//!   and `k`.
//!
//! In the canary runs B is placed at every position, not only after W's
//! last segment; a B whose turn comes before W's write is visible waits
//! for it, as in the plain runs. `ProbeBeforeLoad` and `FillFromSnapshot`
//! need a reader these schedules do not have (one parked before it loads
//! `S`, and a snapshot read); `entry_cache_model.rs` catches them.
//! Without the cfg, nothing is planted and the canary test is not built.

mod entry_cache_util;
mod rdel_e2e_util;

use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};

use entry_cache_util::{History, OpenOnDrop, Pos, Sched, on, open, show_v, step_wait, visible};
use gluon_storage::db::Background;
#[cfg(gluon_canary)]
use gluon_storage::entry_cache::canary::{Canary, plant};
use gluon_storage::entry_cache::{Point, State};
use gluon_storage::fs::SimFs;
use gluon_storage::key::Seq;
use gluon_storage::{Db, Snapshot};

/// Without `--cfg gluon_canary` no bug can be planted: an empty type.
#[cfg(not(gluon_canary))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Canary {}

#[cfg(not(gluon_canary))]
fn plant(_: Option<Canary>) {}

/// The bugs planted on A's and W's threads (none outside the canary runs).
#[derive(Debug, Clone, Copy, Default)]
struct Plant {
    a: Option<Canary>,
    w: Option<Canary>,
}

/// W's segments: three, or four with `PublishBeforeKill` planted (it
/// parks at `CanaryPublished` between its publish and its kill).
fn w_names(p: Plant) -> &'static [&'static str] {
    #[cfg(gluon_canary)]
    if p.w == Some(Canary::PublishBeforeKill) {
        return &["W.t", "W.p", "W.k", "W.r"];
    }
    let _ = p;
    &["W.t", "W.k", "W.p"]
}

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

fn show_schedule(s: &[Actor], p: Plant) -> String {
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
                // A canary schedule rerun with nothing planted may step W
                // once more than W has segments: a no-op.
                w_names(p).get(w - 1).copied().unwrap_or("W.none")
            }
            Actor::B => "B",
        });
    }
    out.join(" ")
}

/// The canary runs' schedules: every interleaving of A's three segments
/// and W's `w` segments, with B at every position.
#[cfg(gluon_canary)]
fn canary_schedules(w: usize) -> Vec<Vec<Actor>> {
    let mut out = Vec::new();
    for m in merges(3, w) {
        for at in 0..=m.len() {
            let mut s = m.clone();
            s.insert(at, Actor::B);
            out.push(s);
        }
    }
    out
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
    /// `k` was never written, and was read once (its first miss, which
    /// fills nothing since slice 051), so an absent miss of A fills.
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
    /// A's fill reached `FillInserted` (inserted `PENDING`).
    a_inserted: bool,
    /// A's absent fill was `Ghosted` because B's fill took the key's
    /// ghost fingerprint first (module docs).
    a_ghosted: bool,
}

fn spawn<T: Send + 'static>(name: &str, f: impl FnOnce() -> T + Send + 'static) -> JoinHandle<T> {
    thread::Builder::new()
        .name(name.into())
        .spawn(f)
        .expect("spawn")
}

/// Runs one schedule with `p`'s bugs planted. `Err` is a stale read (its
/// text names the schedule); any other failure panics.
fn run_schedule(init: Init, wop: WOp, plan: &[Actor], p: Plant) -> Result<Run, String> {
    let ctx = format!("{init:?}/{wop:?}: {}", show_schedule(plan, p));
    let fs = SimFs::new();
    let db = Arc::new(open(Arc::new(fs), on(Background::Inline)).unwrap());
    let mut h = History::default();
    if wop == WOp::Delete {
        // A's answer may be W's tombstone, an absent miss: the key's ghost
        // fingerprint makes it a fill (slice 051, B2; module docs).
        assert_eq!(db.get(K).unwrap(), None, "{ctx}: k is not written yet");
    }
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
            assert_eq!(db.get(K).unwrap(), None, "{ctx}: k was never written");
        }
    }
    let snap0: Snapshot = db.snapshot();
    let s0 = snap0.seq();
    assert!(
        db.entry_cache_peek(K).is_none(),
        "{ctx}: the cache starts without k"
    );
    // W is the only writer from here: its write is visible once the
    // visible seq passes `s0`.
    let published = |db: &Db| visible(db) > s0;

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
    // A hit B's entry instead of filling: it reached no hook point.
    let mut a_hit = false;
    // A's steps taken, its first included.
    let mut a_steps = 0;
    // A's absent fill was ghosted at its `i` step; whether B had run then.
    let mut a_ghosted = false;
    let mut b_before_ai = false;
    let mut a_blocked_w = false;

    for &x in plan {
        match x {
            Actor::A if a.is_none() => {
                a_saw_w = if published(&db) {
                    Some(true)
                } else {
                    match (w.is_some(), sched.pos("W")) {
                        (false, _) => Some(false),
                        (true, Pos::Running) => None,
                        (true, _) => Some(false),
                    }
                };
                let d = Arc::clone(&db);
                let s = Arc::clone(&sched);
                let pa = p.a;
                a = Some(spawn("A", move || {
                    plant(pa);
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
                a_hit = sched.pos("A") == Pos::Done;
                a_steps = 1;
            }
            Actor::A => {
                // A hit, or its fill was ghosted, and it returned: it has
                // no segment left.
                if a_hit || a_ghosted {
                    continue;
                }
                a_steps += 1;
                if !sched.step("A") {
                    planned = false;
                } else if a_steps == 2 && sched.pos("A") == Pos::Done {
                    // From `FillResolved` straight to its end: no insert.
                    a_ghosted = true;
                    b_before_ai = b_ran;
                }
            }
            Actor::W if w.is_none() => {
                let d = Arc::clone(&db);
                let s = Arc::clone(&sched);
                let pw = p.w;
                w = Some(spawn("W", move || {
                    plant(pw);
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
                if !published(&db) {
                    // W is blocked behind A, or (canary runs) not yet at
                    // its publish: B starts once W's write is visible.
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
    if !want_a.contains(&a_ans) {
        return Err(format!(
            "{ctx}: A answered {}, want one of {:?}",
            show_v(&a_ans),
            want_a.iter().map(show_v).collect::<Vec<_>>()
        ));
    }
    // B started after W's write was visible: it must see it.
    let want = h.get_at(K, s1).cloned();
    if b_ans != want {
        return Err(format!(
            "{ctx}: B read stale: {} want {}",
            show_v(&b_ans),
            show_v(&want)
        ));
    }
    for i in 0..3 {
        let got = db.get(K).unwrap();
        if got != want {
            return Err(format!(
                "{ctx}: get {i} after everything: {} want {}",
                show_v(&got),
                show_v(&want)
            ));
        }
    }
    let got = db.get_at(&snap0, K).unwrap();
    if got != h.get_at(K, s0).cloned() {
        return Err(format!("{ctx}: snapshot read {}", show_v(&got)));
    }
    if let Some(e) = db.entry_cache_peek(K) {
        assert_eq!(e.state, State::Live, "{ctx}");
        if e.value != h.get_at(K, e.as_of).cloned() {
            return Err(format!(
                "{ctx}: entry wrong at its as_of {}: {}",
                e.as_of,
                show_v(&e.value)
            ));
        }
        if e.vseq != h.vseq_at(K, e.as_of) {
            return Err(format!("{ctx}: entry's vseq {} at {}", e.vseq, e.as_of));
        }
    }
    let log: Vec<String> = sched
        .log()
        .iter()
        .map(|(n, p)| format!("{n}@{p:?}"))
        .collect();
    assert!(
        (a_hit || log.iter().any(|l| l == "A@FillResolved"))
            && log.iter().any(|l| l == "W@WriteStamped"),
        "{ctx}: hooks reached: {log:?}"
    );
    let a_inserted = log.iter().any(|l| l == "A@FillInserted");
    if a_ghosted {
        // Only where B2 leaves no other outcome (module docs).
        assert!(
            a_ans.is_none() && b_before_ai && !a_inserted,
            "{ctx}: A's fill went from FillResolved to its end without an insert, but its \
             answer was {} and B {} between A's r and i: hooks {log:?}",
            show_v(&a_ans),
            if b_before_ai { "ran" } else { "did not run" }
        );
    } else if !a_hit && plan.iter().filter(|&&x| x == Actor::A).count() >= 2 {
        assert!(
            a_inserted || !planned,
            "{ctx}: A's fill never reached FillInserted: hooks {log:?}"
        );
    }
    Ok(Run {
        planned,
        a_blocked_w,
        a_inserted,
        a_ghosted,
    })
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
    let mut ghosted = 0;
    for s in &schedules {
        let r = run_schedule(init, wop, s, Plant::default()).unwrap_or_else(|why| panic!("{why}"));
        if r.planned {
            planned += 1;
        } else {
            assert!(
                may_block(s),
                "{init:?}/{wop:?}: {}: did not run as planned, but nothing was stepped \
                 while A was at FillInserted (the only point that may hold a lock)",
                show_schedule(s, Plant::default())
            );
        }
        if r.a_blocked_w {
            blocked += 1;
        }
        if r.a_ghosted {
            ghosted += 1;
        }
    }
    eprintln!(
        "{init:?}/{wop:?}: {} schedules, {planned} as planned, {blocked} with W blocked behind A, \
         {ghosted} with A's absent fill ghosted after B's fill",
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

/// The sibling of the absent/put schedule `A.r W.t W.k W.p B A.i A.f`, in
/// which B's value fill takes the key's ghost fingerprint and A's absent
/// fill is ghosted (module docs): with B after A's fill, A's absent fill
/// inserts `PENDING` after W's whole write and must die by its stamp.
#[test]
fn race_absent_fill_pending_while_a_put_lands() {
    use Actor::{A, B, W};
    let plan = [A, W, W, W, A, A, B];
    let r = run_schedule(Init::Absent, WOp::Put, &plan, Plant::default())
        .unwrap_or_else(|why| panic!("{why}"));
    assert!(
        r.planned && r.a_inserted && !r.a_ghosted,
        "{}: A's absent fill must reach FillInserted and run as planned (planned {}, \
         inserted {}, ghosted {})",
        show_schedule(&plan, Plant::default()),
        r.planned,
        r.a_inserted,
        r.a_ghosted
    );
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

/// Ruling 1, §4.8 "Canaries": each bug these schedules can reach, planted
/// in the engine, serves a stale read under some schedule of every variant,
/// and the same schedule with nothing planted does not. The first stale
/// schedule of each variant is printed.
#[cfg(gluon_canary)]
#[test]
fn canaries_are_caught_by_the_race() {
    let on_a = |c| Plant {
        a: Some(c),
        w: None,
    };
    let on_w = |c| Plant {
        a: None,
        w: Some(c),
    };
    let cases = [
        on_a(Canary::LiveInsert),
        on_w(Canary::SkipStampWhenEmpty),
        on_w(Canary::PublishBeforeKill),
    ];
    let variants = [
        (Init::Value, WOp::Put),
        (Init::ValueInTable, WOp::Put),
        (Init::Absent, WOp::Put),
        (Init::Value, WOp::Delete),
    ];
    for p in cases {
        let c = p.a.or(p.w).unwrap();
        let schedules = canary_schedules(w_names(p).len());
        for (init, wop) in variants {
            let caught = schedules
                .iter()
                .find_map(|s| run_schedule(init, wop, s, p).err().map(|why| (s, why)));
            let Some((s, why)) = caught else {
                panic!(
                    "canary {c:?}: {init:?}/{wop:?}: no stale read in {} schedules",
                    schedules.len()
                );
            };
            if let Err(e) = run_schedule(init, wop, s, Plant::default()) {
                panic!("canary {c:?}: stale with nothing planted: {e}");
            }
            eprintln!("canary {c:?} caught: {why}");
        }
    }
}

// ---------------------------------------------------------------------------
// Slice 049d §4.3: range deletes (design 05 §4.2). New functions only; the
// schedules live in `rdel_e2e_util::ec`, shared with `rdel_e2e_canary.rs`.

/// §4.3 `filler_parked_across_range_delete`: a reader parked at
/// `FillResolved` across a range delete covering its key; its fill goes
/// `DEAD`, never `LIVE`, and every later probe at `S >= r` misses. A
/// second schedule steps the writer point by point (`EpochAfterPublish`'s
/// window).
#[test]
fn filler_parked_across_range_delete() {
    rdel_e2e_util::ec::filler_parked_across_range_delete();
}
