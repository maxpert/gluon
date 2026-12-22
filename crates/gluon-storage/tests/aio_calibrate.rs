//! Calibration of `g` (the largest gap, in pages, that a read bridges) and `P_c` from the
//! controller's latency model. The model gives only the starting `g`; the hill climb tested in
//! `aio_gclimb.rs` moves it afterwards. The tests run in the discrete-event simulation
//! (`aio_util::des`): one closed-loop client of reads cycling through 1, 2, 8 and 64 pages, on
//! curves with no cap (`a + b·p` exactly, no jitter), so the occupancy fit is exact.
//!
//! - **Fit:** on curves with `a/b` = 0.5, 1, 4, 32 and 100, the fit
//!   (`floor(fit_a_ns / fit_b_ns_per_page)` in the stats) equals
//!   `floor(a/b)` within one page after at most 4 Steady rounds.
//! - **Starting `g`:** the model sets the held `g` (`IoStats::gap`) only in
//!   the first 8 Steady rounds, by steps of at most ×2 or ÷2 (0 may go to
//!   1); from a prior a few steps away it reaches `floor(a/b)` (clamped to
//!   0..=63) within one page by then. After that the model no longer moves
//!   it: this simulation reports no finished ops (`on_op`), so the climb
//!   has nothing to measure, and the held `g` stays put through round 24.
//! - **Too little data:** with a single bucket, or a second one under 64
//!   samples a round, the held `g` stays at its prior.
//! - **Smoothing:** a single outlier round inside the first 8 Steady rounds
//!   does not move the held `g`.
//! - **`P_c`** is the smallest power of two `p` with
//!   `b·p / (a + b·p) ≥ 0.95` (`p ≥ 19 a/b`), clamped to [16, 64].
//!
//! The held `g` is read from `IoStats::gap` (after each round, through the
//! simulation's round records), never from `Controller::gap()`, which is
//! the `g` in force and so includes the climb's probes.
//!
//! # Choices these tests make
//!
//! - The priors: each curve starts at most 3 ×2 / ÷2 steps from its
//!   `floor(a/b)` (1 for `a/b` = 0.5, 1 and 4; 8 for 32 and 100), since the
//!   two-round rule allows at most 4 steps in 8 Steady rounds.
//! - "×2 or ÷2 per change" from 0 is read as allowing 0 to 1.
//! - The outlier round is one Steady round at `a/b` = 12.4 between rounds at `a/b` = 4: the
//!   controller's EWMA (weight 1/8) moves `a/b` to about 5.05 for that round and 4.9 the next, so
//!   only the two-round rule keeps `g` at 4.
//!
//! Run: `cargo test -p gluon-storage --release --test aio_calibrate`.

mod aio_util;

use gluon_storage::fs::control::{Controller, IoMode};

use aio_util::des::{ClientSpec, Curve, Des, RoundRec, adaptive_with_prior};
use aio_util::named::tail;

const MIX: [u32; 4] = [1, 2, 8, 64];
const B_NS: u64 = 1_000;

fn client(pages: &[u32]) -> Vec<ClientSpec> {
    vec![ClientSpec::fg_mix(pages)]
}

fn steady_rounds(des: &Des<Controller>) -> usize {
    des.rounds()
        .iter()
        .filter(|r| r.round.mode == IoMode::Steady)
        .count()
}

/// Runs until `n` Steady rounds have ended (at most 200 rounds in all).
fn run_steady(des: &mut Des<Controller>, n: usize, ctx: &str) {
    while steady_rounds(des) < n {
        des.run_rounds(1);
        assert!(
            des.rounds().len() <= 200,
            "{ctx}: only {} Steady rounds in 200\n{}",
            steady_rounds(des),
            tail(des, 20)
        );
    }
}

/// The held `g` after each round.
fn held(des: &Des<Controller>) -> Vec<u8> {
    des.rounds().iter().map(|r| r.stats.gap).collect()
}

/// The held `g` after the `n`th Steady round.
fn held_after_steady(des: &Des<Controller>, n: usize) -> u8 {
    des.rounds()
        .iter()
        .filter(|r| r.round.mode == IoMode::Steady)
        .nth(n - 1)
        .map(|r| r.stats.gap)
        .expect("that many Steady rounds")
}

/// Every change of the held `g` along the rounds is at most ×2 up (0 may
/// go to 1) and at most ÷2 down.
fn check_steps(rounds: &[RoundRec], prior: u8, ctx: &str) {
    let mut prev = prior;
    for r in rounds {
        let g = r.stats.gap;
        if g != prev {
            let up_ok = u32::from(g) <= (2 * u32::from(prev)).max(1);
            let down_ok = u32::from(g) >= u32::from(prev) / 2;
            assert!(
                up_ok && down_ok,
                "{ctx}: round {}: g went from {prev} to {g}, more than ×2 or ÷2",
                r.round.round
            );
        }
        prev = g;
    }
}

/// `P_c` by the formula in the header: the smallest power of two that spends at least 95% of an
/// op's time moving pages.
fn pc_formula(a_over_b: f64) -> u32 {
    let mut p = 1u32;
    while f64::from(p) < 19.0 * a_over_b {
        p *= 2;
    }
    p.clamp(16, 64)
}

fn fits(a_ns: u64, prior: u8) {
    let want = (a_ns / B_NS).min(63) as i64;
    let ctx = format!("a/b = {}, prior {prior}", a_ns as f64 / B_NS as f64);
    let mut des = Des::new(
        Curve::ab(a_ns, B_NS),
        adaptive_with_prior(prior),
        client(&MIX),
    );
    run_steady(&mut des, 4, &ctx);
    let s = des.policy.stats();
    assert!(
        s.fit_b_ns_per_page > 0.0,
        "{ctx}: no fit after 4 Steady rounds: {s:?}"
    );
    let ratio = s.fit_a_ns / s.fit_b_ns_per_page;
    let fitted = (ratio.floor() as i64).clamp(0, 63);
    assert!(
        (fitted - want).abs() <= 1,
        "{ctx}: fitted g {fitted} (a {} ns, b {} ns/page) after 4 Steady rounds, want \
         {want} ± 1",
        s.fit_a_ns,
        s.fit_b_ns_per_page
    );
    // The starting g: set by the model in the first 8 Steady rounds.
    run_steady(&mut des, 24, &ctx);
    let start = held_after_steady(&des, 8);
    assert!(
        (i64::from(start) - want).abs() <= 1,
        "{ctx}: held g {start} after 8 Steady rounds, want {want} ± 1; held after each \
         round: {:?}\n{}",
        held(&des),
        tail(&des, 24)
    );
    // After that the model no longer moves it.
    for n in 9..=24 {
        assert_eq!(
            held_after_steady(&des, n),
            start,
            "{ctx}: the held g moved after Steady round 8 (round {n}); held after each round: \
             {:?}",
            held(&des)
        );
    }
    let s = des.policy.stats();
    assert_eq!(s.gap, start, "{ctx}: {s:?}");
    assert_eq!(s.gap_prior, prior, "{ctx}");
    if i64::from(prior) != want {
        assert!(
            s.gap_changes >= 1,
            "{ctx}: g moved but no change counted: {s:?}"
        );
    }
    check_steps(des.rounds(), prior, &ctx);
    let pc = des.policy.compaction_read_pages();
    let want_pc = pc_formula(a_ns as f64 / B_NS as f64);
    assert_eq!(pc, want_pc, "{ctx}: P_c");
    assert_eq!(s.compaction_read_pages, pc, "{ctx}: stats P_c");
}

#[test]
fn fits_g_at_a_over_b_1() {
    fits(1_000, 1);
}

#[test]
fn fits_g_at_a_over_b_4() {
    fits(4_000, 1);
}

#[test]
fn fits_g_at_a_over_b_32() {
    fits(32_000, 8);
}

/// `g` = 0: the lower clamp; `P_c` = 16.
#[test]
fn fits_g_at_a_over_b_one_half() {
    fits(500, 1);
}

/// `g` clamped to 63.
#[test]
fn fits_g_at_a_over_b_100() {
    fits(100_000, 8);
}

/// One bucket only (1-page reads): `g` stays at the prior.
#[test]
fn a_single_bucket_keeps_the_prior() {
    let mut des = Des::new(
        Curve::ab(32_000, B_NS),
        adaptive_with_prior(5),
        client(&[1]),
    );
    run_steady(&mut des, 24, "1-page reads only");
    let s = des.policy.stats();
    assert_eq!(s.gap, 5, "{s:?}");
    assert_eq!(s.gap_changes, 0, "{s:?}");
    assert!(
        held(&des).iter().all(|&g| g == 5),
        "the held g moved: {:?}",
        held(&des)
    );
}

/// A second bucket of about 41 samples a round (one read in 100), under
/// 64: `g` holds. One read in 50 (about 82 a round) is enough to fit.
#[test]
fn a_bucket_needs_64_samples_a_round() {
    let mut sparse = vec![1u32; 99];
    sparse.push(8);
    let mut des = Des::new(
        Curve::ab(32_000, B_NS),
        adaptive_with_prior(5),
        client(&sparse),
    );
    run_steady(&mut des, 24, "8-page reads 1 in 100");
    assert!(
        held(&des).iter().all(|&g| g == 5),
        "the held g moved on a bucket of about 41 samples a round: {:?}",
        held(&des)
    );
    let mut dense = vec![1u32; 49];
    dense.push(8);
    let mut des = Des::new(
        Curve::ab(32_000, B_NS),
        adaptive_with_prior(5),
        client(&dense),
    );
    run_steady(&mut des, 24, "8-page reads 1 in 50");
    assert_ne!(
        held_after_steady(&des, 8),
        5,
        "the held g stayed at the prior on a bucket of about 82 samples a round: {:?}",
        held(&des)
    );
}

/// One Steady round at `a/b` = 12.4 between rounds at 4, inside the
/// model's first 8 Steady rounds, does not move the held `g`.
#[test]
fn a_single_outlier_round_does_not_move_g() {
    let base = Curve::ab(4_000, B_NS);
    let mut des = Des::new(base, adaptive_with_prior(1), client(&MIX));
    // From the prior 1, two steps of two agreeing rounds: 4 by Steady
    // round 4.
    run_steady(&mut des, 5, "a/b = 4");
    assert_eq!(
        des.policy.stats().gap,
        4,
        "fixture: held g at a/b = 4 after 5 Steady rounds: {:?}",
        held(&des)
    );
    let changes = des.policy.stats().gap_changes;
    // Wait for a Steady round to start, so the outlier fills one.
    while des.policy.mode() != IoMode::Steady {
        des.run_rounds(1);
    }
    let before = steady_rounds(&des);
    assert!(
        before <= 6,
        "fixture: the outlier comes after Steady round {before}"
    );
    des.set_curve(Curve::ab(12_400, B_NS));
    des.run_rounds(1);
    des.set_curve(base);
    let start = des.rounds().len();
    run_steady(&mut des, 24, "after the outlier");
    let moved: Vec<_> = des.rounds()[start - 1..]
        .iter()
        .filter(|r| r.stats.gap != 4)
        .map(|r| (r.round.round, r.stats.gap))
        .collect();
    assert!(
        moved.is_empty(),
        "one outlier round moved the held g: {moved:?}\n{}",
        tail(&des, 20)
    );
    assert_eq!(des.policy.stats().gap_changes, changes, "gap_changes");
}

/// `P_c` is within [16, 64] from the start, before any fit.
#[test]
fn compaction_read_pages_before_a_fit() {
    let des = Des::new(Curve::ab(1_000, B_NS), adaptive_with_prior(1), client(&MIX));
    let pc = des.policy.compaction_read_pages();
    assert!((16..=64).contains(&pc), "P_c {pc} before any round");
}

/// The formula itself, at its boundaries.
#[test]
fn pc_formula_examples() {
    assert_eq!(pc_formula(0.5), 16);
    assert_eq!(pc_formula(1.0), 32);
    assert_eq!(pc_formula(4.0), 64);
    assert_eq!(pc_formula(32.0), 64);
    assert_eq!(pc_formula(0.0), 16);
}
