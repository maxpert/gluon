//! Slice 046 §15: `g` by a measured hill climb.
//!
//! In Steady the controller probes `g` as BBR's ProbeBW probes bandwidth:
//! one round each at `g/2`, `g` and `2g` (clamped to `0..=63`), measuring
//! foreground ops completed per clock ns over the round; it moves to the
//! best of the three only when that one wins by at least 2%, and repeats
//! every 8 rounds. The latency model gives only the starting `g`. Results
//! and bytes do not depend on `g` (ruling 2).
//!
//! - Scripted (exact margins, `aio_util::gclimb::scripted`): the probe
//!   pattern and its clamps, the 2% margin both ways, the best of three.
//! - Discrete-event (`aio_util::gclimb::Sim`, a device whose long reads
//!   cost more under load): at depth 1 the climb holds a latency-best `g`,
//!   at saturation (8 clients) a throughput-best `g`, and on a flat curve
//!   it does not oscillate (the `GNoMargin` canary's target).
//! - Engine: tables are byte-identical whatever `g` is.
//!
//! "Best" is judged against a brute-force sweep of fixed `g` on the same
//! device: the held `g` must be within 3% of the best (the 2% margin, plus
//! 1% of measurement noise), so a neighbour of the best that the margin
//! keeps is accepted. Readings the spec left open are in
//! `aio_util/gclimb.rs`.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test aio_gclimb`.

mod aio_util;

use std::collections::BTreeMap;

use gluon_storage::fs::SimDevice;
use gluon_storage::fs::control::IoMode;

use aio_util::gclimb::{
    Bus, Perf, Sim, Work, climber, flat_curve_holds_g, held_at_end, moves, probe_set, scripted,
    sweep,
};
use aio_util::named::{BytesRun, diff_tables};

const TOLERANCE: f64 = 0.97;
const ROUNDS: u64 = 400;

fn best_rate(s: &BTreeMap<u8, Perf>) -> Perf {
    *s.values()
        .max_by(|a, b| a.ops_per_s.total_cmp(&b.ops_per_s))
        .unwrap()
}

fn best_latency(s: &BTreeMap<u8, Perf>) -> Perf {
    *s.values()
        .min_by(|a, b| a.op_latency_ns.total_cmp(&b.op_latency_ns))
        .unwrap()
}

fn table(s: &BTreeMap<u8, Perf>) -> String {
    s.values()
        .map(|p| {
            format!(
                "g {:2}: {:7.0} ops/s, {:6.0} ns/op",
                p.g, p.ops_per_s, p.op_latency_ns
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

const GROUPS: Work = Work::Groups;

// ---------------------------------------------------------------------------
// Fixture checks (green without the climb): the device makes the two
// optima differ, and a wrong `g` costs well over the tolerance.

#[test]
fn fixture_depth_1_and_saturation_want_different_g() {
    let d1 = sweep(Bus::mac(), GROUPS, 1);
    let sat = sweep(Bus::mac(), GROUPS, 8);
    let (l, t) = (best_latency(&d1), best_rate(&sat));
    let ok_d1: Vec<u8> = d1
        .values()
        .filter(|p| p.op_latency_ns * TOLERANCE <= l.op_latency_ns)
        .map(|p| p.g)
        .collect();
    let ok_sat: Vec<u8> = sat
        .values()
        .filter(|p| p.ops_per_s >= TOLERANCE * t.ops_per_s)
        .map(|p| p.g)
        .collect();
    assert!(
        ok_d1.iter().all(|g| !ok_sat.contains(g)),
        "the depth-1 optimum {ok_d1:?} and the saturation optimum {ok_sat:?} overlap\n\
         depth 1:\n{}\nsaturation:\n{}",
        table(&d1),
        table(&sat)
    );
    // At saturation the largest g costs well over the tolerance.
    assert!(
        sat[&63].ops_per_s < 0.85 * t.ops_per_s,
        "saturation: g 63 is not much worse than the best:\n{}",
        table(&sat)
    );
    // At depth 1 the smallest g does.
    assert!(
        d1[&0].op_latency_ns > l.op_latency_ns / 0.85,
        "depth 1: g 0 is not much worse than the best:\n{}",
        table(&d1)
    );
}

// ---------------------------------------------------------------------------
// Discrete-event

fn climb(
    clients: usize,
    prior: u8,
    ctx: &str,
) -> (u8, Sim<gluon_storage::fs::control::Controller>) {
    let mut s = Sim::new(climber(prior), Bus::mac(), GROUPS, clients);
    s.run_rounds(ROUNDS);
    assert_eq!(s.c.mode(), IoMode::Steady, "{ctx}: not Steady at the end");
    let g = held_at_end(&s, ctx);
    (g, s)
}

/// At depth 1 the climb holds a latency-best `g`, from a prior of 1 or 63.
#[test]
fn at_depth_1_the_climb_holds_a_latency_best_g() {
    let d1 = sweep(Bus::mac(), GROUPS, 1);
    let best = best_latency(&d1);
    for prior in [1u8, 63] {
        let ctx = format!("depth 1, prior {prior}");
        let (g, s) = climb(1, prior, &ctx);
        let p = aio_util::gclimb::perf(Bus::mac(), GROUPS, 1, g);
        assert!(
            p.op_latency_ns * TOLERANCE <= best.op_latency_ns,
            "{ctx}: held g {g} ({:.0} ns/op), the best is g {} ({:.0} ns/op); held after \
             each round: {:?}\n{}",
            p.op_latency_ns,
            best.g,
            best.op_latency_ns,
            s.held,
            table(&d1)
        );
    }
}

/// At saturation (8 clients) the climb holds a throughput-best `g`, from a
/// prior of 1 or 63. The latency model asks for a large `g` here.
#[test]
fn at_saturation_the_climb_holds_a_throughput_best_g() {
    let sat = sweep(Bus::mac(), GROUPS, 8);
    let best = best_rate(&sat);
    for prior in [1u8, 63] {
        let ctx = format!("8 clients, prior {prior}");
        let (g, s) = climb(8, prior, &ctx);
        let p = aio_util::gclimb::perf(Bus::mac(), GROUPS, 8, g);
        assert!(
            p.ops_per_s >= TOLERANCE * best.ops_per_s,
            "{ctx}: held g {g} ({:.0} ops/s), the best is g {} ({:.0} ops/s); held after \
             each round: {:?}\n{}",
            p.ops_per_s,
            best.g,
            best.ops_per_s,
            s.held,
            table(&sat)
        );
    }
}

/// On a flat curve the held `g` moves at most twice in 256 Steady rounds
/// (the bound is justified in `flat_curve_holds_g`).
#[test]
fn on_a_flat_curve_the_climb_does_not_oscillate() {
    flat_curve_holds_g();
}

// ---------------------------------------------------------------------------
// Scripted

const BASE: u64 = 10_000;
/// 1.52% more ops per ns than `BASE`: inside the margin.
const SMALL_WIN: u64 = 9_850;
/// 2.56% more: past it.
const WIN: u64 = 9_750;

/// Steady rounds of the trace, oldest first.
fn steady_gaps(c: &gluon_storage::fs::control::Controller) -> Vec<u8> {
    c.trace()
        .iter()
        .filter(|r| r.mode == IoMode::Steady)
        .map(|r| r.gap)
        .collect()
}

/// The probe pattern on a flat curve: Steady rounds run at `g/2`, `g` and
/// `2g` only, one round at `g/2` and one at `2g` per 8 (one or two in any
/// 8 Steady rounds in a row, 6 to 9 of each in 64), the rest at `g`; and
/// the held `g` does not move.
fn pattern(prior: u8) {
    let ctx = format!("flat, prior {prior}");
    let (c, held) = scripted(prior, 200, &|_| BASE);
    let gaps = steady_gaps(&c);
    assert!(
        gaps.len() >= 48,
        "{ctx}: only {} Steady rounds traced",
        gaps.len()
    );
    let [lo, mid, hi] = probe_set(prior);
    assert!(
        gaps.iter().all(|g| [lo, mid, hi].contains(g)),
        "{ctx}: rounds outside g/2, g, 2g = {lo}, {mid}, {hi}: {gaps:?}"
    );
    for probe in [lo, hi] {
        if probe == mid {
            continue;
        }
        let n = gaps.iter().filter(|&&g| g == probe).count();
        let want = gaps.len() as f64 / 8.0;
        assert!(
            (n as f64) >= want - 2.0 && (n as f64) <= want + 2.0,
            "{ctx}: {n} rounds at {probe} in {} Steady rounds: {gaps:?}",
            gaps.len()
        );
        for w in gaps.windows(8) {
            let k = w.iter().filter(|&&g| g == probe).count();
            assert!(
                (1..=2).contains(&k),
                "{ctx}: {k} rounds at {probe} in 8 Steady rounds in a row: {gaps:?}"
            );
        }
    }
    assert_eq!(moves(&held), 0, "{ctx}: the held g moved: {held:?}");
    assert_eq!(c.stats().gap, prior, "{ctx}");
}

#[test]
fn probes_are_half_g_g_and_double_g_every_8_rounds() {
    pattern(8);
    pattern(5);
}

/// `2g` is clamped to 63 (63 probes 31 and 63; 40 probes 20 and 63);
/// `g/2` rounds down (1 probes 0); the up probe is at least 1, so 0
/// probes 0 and 1.
#[test]
fn probes_are_clamped_to_0_and_63() {
    pattern(63);
    pattern(40);
    pattern(1);
    pattern(0);
}

/// From `g` = 0 the climb leaves 0 when `g` = 1 wins past the margin.
#[test]
fn the_climb_leaves_0() {
    let (c, held) = scripted(0, 360, &|g| if g >= 1 { WIN } else { BASE });
    assert_eq!(c.stats().gap, 1, "held after each round: {held:?}");
    assert_eq!(moves(&held), 1, "{held:?}");
}

/// `2g` faster by 1.5%: no move in 40 cycles.
#[test]
fn a_win_inside_the_margin_does_not_move_g() {
    let (c, held) = scripted(8, 360, &|g| if g >= 16 { SMALL_WIN } else { BASE });
    assert_eq!(moves(&held), 0, "a 1.5% win moved g: {held:?}");
    assert_eq!(c.stats().gap, 8);
    let (c, held) = scripted(8, 360, &|g| if g <= 4 { SMALL_WIN } else { BASE });
    assert_eq!(moves(&held), 0, "a 1.5% win moved g down: {held:?}");
    assert_eq!(c.stats().gap, 8);
}

/// `2g` faster by 2.5% (and nothing beyond): one move up, within the
/// first 48 rounds (Startup and 4 cycles), then the climb holds.
#[test]
fn a_win_past_the_margin_moves_g_up() {
    let (c, held) = scripted(8, 360, &|g| if g >= 16 { WIN } else { BASE });
    assert_eq!(c.stats().gap, 16, "held after each round: {held:?}");
    assert_eq!(moves(&held), 1, "{held:?}");
    let at = held.iter().position(|&g| g != 8).unwrap();
    assert!(at < 48, "moved only after round {at}: {held:?}");
    assert_eq!(c.stats().gap_changes, 1, "{:?}", c.stats());
}

/// `g/2` faster by 2.5%: one move down.
#[test]
fn a_win_past_the_margin_moves_g_down() {
    let (c, held) = scripted(8, 360, &|g| if g <= 4 { WIN } else { BASE });
    assert_eq!(c.stats().gap, 4, "held after each round: {held:?}");
    assert_eq!(moves(&held), 1, "{held:?}");
}

/// Both probes win past the margin: the climb takes the better one.
#[test]
fn the_climb_moves_to_the_best_of_three() {
    let cost = |g: u8| {
        if g >= 16 {
            9_500
        } else if g <= 4 {
            9_700
        } else {
            BASE
        }
    };
    let (c, held) = scripted(8, 360, &cost);
    assert_eq!(c.stats().gap, 16, "held after each round: {held:?}");
    assert_eq!(moves(&held), 1, "{held:?}");
}

/// A curve that keeps rewarding `2g` (each doubling 3% or more faster)
/// takes the climb up one step per move, to 63 and no further.
#[test]
fn the_climb_climbs_step_by_step_to_63() {
    let steps = |g: u8| {
        if g >= 63 {
            7
        } else {
            u64::from(8 - g.leading_zeros() as u8)
        }
    };
    let (c, held) = scripted(1, 600, &|g| BASE - 300 * steps(g));
    assert_eq!(c.stats().gap, 63, "held after each round: {held:?}");
    let mut seen: Vec<u8> = held.clone();
    seen.dedup();
    assert_eq!(seen, vec![1, 2, 4, 8, 16, 32, 63], "one step per move");
}

// ---------------------------------------------------------------------------
// Bytes

/// Tables are byte-identical whatever `g` the climb holds: at forced live
/// gaps 0, 3 and 63, against a static run at the option's `g` = 1.
#[test]
fn tables_are_identical_whatever_g() {
    let base = BytesRun {
        device: None,
        adaptive: false,
        read_gap_pages: 1,
        forced_gap: None,
    };
    let (want, _) = base.run(false);
    for g in [0u8, 3, 63] {
        let run = BytesRun {
            device: Some(SimDevice::mac()),
            adaptive: true,
            read_gap_pages: 1,
            forced_gap: Some(g),
        };
        let (got, _) = run.run(false);
        assert!(
            got == want,
            "live g {g}: the tables differ from static g 1: {}",
            diff_tables(&want, &got)
        );
    }
}
