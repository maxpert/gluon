//! Slice 025, acceptance 1 (design 04 §4.4, §4.8 "Canaries"): the
//! write-time kill, the stamp and the `PENDING` state on a protocol model,
//! with the five broken designs §4.8 lists planted in it. This file names
//! no slice 025 API, so it builds and passes on `main`.
//!
//! §4.8 lists five broken designs that must fail the model test. They are
//! bugs in the engine's code, so they are planted in a test-side model of
//! the protocol (one key, the stamp, the entry's state, `visible`), run
//! under every interleaving of three actors at a fine grain:
//!
//! - **A**, a filling reader: `r` (load `S`, resolve), `i` (insert),
//!   `f` (load the stamp, then `LIVE` or `DEAD`);
//! - **W**, a writer: `t` (stamp), `k` (kill), `p` (publish);
//! - **B**, a new reader in two steps: load `S`, probe.
//!
//! The correct protocol never serves a stale answer; each mutant does under
//! at least one schedule, which is printed:
//!
//! - an insert that starts `LIVE` (HC §3.3's protocol; the variant §4.4
//!   describes: the writer probes and misses, publishes, the old reader
//!   inserts, and a new reader probes before the old reader checks the
//!   stamp);
//! - a writer that skips the stamp when the cache is empty;
//! - a writer that publishes before it kills;
//! - a `get` that probes before it loads `S`;
//! - a fill from a snapshot read. Reading: a snapshot fill that recorded
//!   its own seq as `as_of` would be killed by the stamp of any later
//!   write, so it is safe; the canary is a snapshot read that fills with
//!   the latest seq as `as_of`, which is what a shared fill path does if
//!   it does not know the read was a snapshot's.
//!
//! The engine cannot have these bugs planted from a test (see the slice
//! report's open questions); `entry_cache_race.rs` runs the engine under
//! every order of the same actors its locks allow, the canary orders
//! included, and `entry_cache_model.rs` is the model test they would fail.

use gluon_storage::key::Seq;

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

// ---------------------------------------------------------------------------
// The protocol model and its canaries

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mutant {
    None,
    LiveInsert,
    SkipStampWhenEmpty,
    PublishBeforeKill,
    ProbeBeforeLoad,
    FillFromSnapshot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum St {
    Pending,
    Live,
    Dead,
}

#[derive(Debug, Clone, Copy)]
struct E {
    st: St,
    as_of: Seq,
    vseq: Seq,
    ans: Option<u8>,
}

/// One key's protocol: its versions, `visible`, the stamp of its slot,
/// and its entry.
#[derive(Debug, Clone)]
struct Proto {
    versions: Vec<(Seq, Option<u8>)>,
    visible: Seq,
    stamp: Seq,
    entry: Option<E>,
}

impl Proto {
    fn at(&self, s: Seq) -> (Seq, Option<u8>) {
        self.versions
            .iter()
            .rev()
            .find(|(q, _)| *q <= s)
            .map_or((0, None), |&(q, v)| (q, v))
    }

    fn usable(e: &E, s: Seq) -> bool {
        e.st == St::Live && (s >= e.as_of || (e.vseq <= s && s < e.as_of))
    }
}

/// Runs one fine-grained schedule (A: r i f; W: t k p, or t p k; B: two
/// steps) and returns a description of the first stale read, if any.
fn proto_run(m: Mutant, absent: bool, wdel: bool, plan: &[Actor]) -> Option<String> {
    let mut p = Proto {
        versions: if absent { vec![] } else { vec![(1, Some(0))] },
        visible: 1,
        stamp: 0,
        entry: None,
    };
    let snap = 1;
    let s1 = 2;
    let (mut a, mut w, mut b) = (0, 0, 0);
    // A's state.
    let (mut a_asof, mut a_vseq, mut a_ans) = (0, 0, None);
    // B's state.
    let mut b_s: Option<Seq> = None;
    let mut b_probe: Option<Option<E>> = None;
    let mut stale = None;
    let w_steps: [&str; 3] = if m == Mutant::PublishBeforeKill {
        ["t", "p", "k"]
    } else {
        ["t", "k", "p"]
    };
    for &x in plan {
        match x {
            Actor::A => {
                a += 1;
                match a {
                    1 => {
                        let read_at = if m == Mutant::FillFromSnapshot {
                            snap
                        } else {
                            p.visible
                        };
                        let (vseq, ans) = p.at(read_at);
                        a_asof = p.visible;
                        a_vseq = vseq;
                        a_ans = ans;
                    }
                    2 => {
                        let st = if m == Mutant::LiveInsert {
                            St::Live
                        } else {
                            St::Pending
                        };
                        p.entry = Some(E {
                            st,
                            as_of: a_asof,
                            vseq: a_vseq,
                            ans: a_ans,
                        });
                    }
                    _ => {
                        if let Some(e) = p.entry.as_mut() {
                            if p.stamp > e.as_of {
                                e.st = St::Dead;
                            } else if e.st == St::Pending {
                                e.st = St::Live;
                            }
                        }
                    }
                }
            }
            Actor::W => {
                w += 1;
                match w_steps[w - 1] {
                    "t" => {
                        let empty = p.entry.is_none_or(|e| e.st == St::Dead);
                        if !(m == Mutant::SkipStampWhenEmpty && empty) {
                            p.stamp = s1;
                        }
                    }
                    "k" => {
                        if let Some(e) = p.entry.as_mut()
                            && e.st != St::Dead
                        {
                            e.st = St::Dead;
                        }
                    }
                    _ => {
                        p.versions.push((s1, if wdel { None } else { Some(1) }));
                        p.visible = s1;
                    }
                }
            }
            Actor::B => {
                b += 1;
                let probe_first = m == Mutant::ProbeBeforeLoad;
                let load = (b == 1) != probe_first;
                if load {
                    b_s = Some(p.visible);
                } else {
                    b_probe = Some(p.entry);
                }
                if b == 2 {
                    let s = b_s.unwrap();
                    let e = b_probe.unwrap();
                    let got = match e {
                        Some(e) if Proto::usable(&e, s) => e.ans,
                        _ => p.at(s).1,
                    };
                    let want = p.at(s).1;
                    if got != want && stale.is_none() {
                        stale = Some(format!("B at {s} got {got:?}, want {want:?}"));
                    }
                }
            }
        }
    }
    // A reader after everything.
    let s = p.visible;
    if let Some(e) = p.entry
        && Proto::usable(&e, s)
        && e.ans != p.at(s).1
        && stale.is_none()
    {
        stale = Some(format!(
            "a later reader at {s} got {:?}, want {:?}",
            e.ans,
            p.at(s).1
        ));
    }
    stale
}

/// Every interleaving of A (3), W (3) and B (2).
fn proto_schedules() -> Vec<Vec<Actor>> {
    let mut out = Vec::new();
    for m in merges(3, 3) {
        // Insert B's two steps at every pair of positions.
        let n = m.len();
        for i in 0..=n {
            for j in i..=n {
                let mut s = m.clone();
                s.insert(j, Actor::B);
                s.insert(i, Actor::B);
                out.push(s);
            }
        }
    }
    out
}

fn stale_schedules(m: Mutant) -> Vec<String> {
    let mut out = Vec::new();
    for absent in [false, true] {
        for wdel in [false, true] {
            if absent && wdel {
                continue;
            }
            for s in proto_schedules() {
                if let Some(why) = proto_run(m, absent, wdel, &s) {
                    out.push(format!("absent {absent}, delete {wdel}: {s:?}: {why}"));
                }
            }
        }
    }
    out
}

/// The model alone.
#[test]
fn the_protocol_with_pending_never_serves_a_stale_answer() {
    assert_eq!(proto_schedules().len(), 20 * 28);
    let bad = stale_schedules(Mutant::None);
    assert!(
        bad.is_empty(),
        "stale under the correct protocol: {:#?}",
        &bad[..bad.len().min(5)]
    );
}

/// Each canary must fail the model test.
#[test]
fn canaries_each_serve_a_stale_answer_under_some_schedule() {
    for m in [
        Mutant::LiveInsert,
        Mutant::SkipStampWhenEmpty,
        Mutant::PublishBeforeKill,
        Mutant::ProbeBeforeLoad,
        Mutant::FillFromSnapshot,
    ] {
        let bad = stale_schedules(m);
        assert!(!bad.is_empty(), "canary {m:?} was never caught");
        eprintln!(
            "canary {m:?}: {} stale schedules, e.g. {}",
            bad.len(),
            bad[0]
        );
    }
}

/// The exact HC §3.3 variant §4.4 names, on the model: the
/// writer probes and misses, publishes, the old reader inserts, and a new
/// reader probes before the old reader checks the stamp.
#[test]
fn the_hc_variant_is_stale_only_without_pending() {
    use Actor::{A, B, W};
    // A.r W.t W.k W.p A.i B(load) B(probe) A.f
    let plan = [A, W, W, W, A, B, B, A];
    assert!(proto_run(Mutant::LiveInsert, false, false, &plan).is_some());
    assert!(proto_run(Mutant::None, false, false, &plan).is_none());
    assert!(
        proto_run(Mutant::LiveInsert, true, false, &plan).is_some(),
        "absent too"
    );
}
