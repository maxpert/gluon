//! Slice 046, acceptance 8.3 (calibration of `g` and `P_c`), in the
//! discrete-event simulation (`aio_util::des`): one closed-loop client of
//! reads cycling through 1, 2, 8 and 64 pages, on curves with no cap
//! (`a + b·p` exactly, no jitter), so the occupancy fit is exact.
//!
//! - **Fit:** on curves with `a/b` = 1, 4 and 32 (and 0.5 and 100 for the
//!   clamps), the fitted `g`, `floor(fit_a / fit_b)` from the stats, equals
//!   `floor(a/b)` within one page after at most 4 Steady rounds. The live
//!   `g` then reaches it within one page, by steps of at most ×2 or ÷2.
//! - **Too little data:** with a single bucket, or a second one under 64
//!   samples a round, `g` stays at its prior.
//! - **Smoothing:** a single outlier round does not move `g`.
//! - **`P_c`** is the smallest power of two `p` with
//!   `b·p / (a + b·p) ≥ 0.95` (`p ≥ 19 a/b`), clamped to [16, 64].
//!
//! # Readings the spec left open (see the red-commit report)
//!
//! - "The fitted `g` … after at most 4 Steady rounds" is read as the fit
//!   (`floor(fit_a_ns / fit_b_ns_per_page)`), not the live `g`: from the
//!   prior 1, the live `g` needs five ×2 steps of two agreeing rounds each
//!   to reach 32, which no rule of §3 does in 4 rounds. The live `g` is
//!   held to the fit within 24 Steady rounds.
//! - "×2 or ÷2 per change" from 0 is read as allowing 0 to 1.
//! - The outlier round is one Steady round at `a/b` = 12.4 between rounds
//!   at `a/b` = 4: §3's EWMA (weight 1/8) moves `a/b` to about 5.05 for
//!   that round and 4.9 the next, so only the two-round rule keeps `g` at
//!   4.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test aio_calibrate`.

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

/// Every change of `g` along the rounds is at most ×2 up (0 may go to 1)
/// and at most ÷2 down.
fn check_steps(rounds: &[RoundRec], prior: u8, ctx: &str) {
    let mut prev = prior;
    for r in rounds {
        let g = r.round.gap;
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

/// `P_c` by §3's formula.
fn pc_formula(a_over_b: f64) -> u32 {
    let mut p = 1u32;
    while f64::from(p) < 19.0 * a_over_b {
        p *= 2;
    }
    p.clamp(16, 64)
}

fn fits(a_ns: u64) {
    let want = (a_ns / B_NS).min(63) as i64;
    let ctx = format!("a/b = {}", a_ns as f64 / B_NS as f64);
    let mut des = Des::new(Curve::ab(a_ns, B_NS), adaptive_with_prior(1), client(&MIX));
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
    run_steady(&mut des, 24, &ctx);
    let g = i64::from(des.policy.gap());
    assert!(
        (g - want).abs() <= 1,
        "{ctx}: live g {g} after 24 Steady rounds, want {want} ± 1\n{}",
        tail(&des, 24)
    );
    let s = des.policy.stats();
    assert_eq!(s.gap, des.policy.gap());
    assert_eq!(s.gap_prior, 1);
    if (want - 1).abs() > 1 {
        assert!(
            s.gap_changes >= 1,
            "{ctx}: g moved but no change counted: {s:?}"
        );
    }
    check_steps(des.rounds(), 1, &ctx);
    let pc = des.policy.compaction_read_pages();
    let want_pc = pc_formula(a_ns as f64 / B_NS as f64);
    assert_eq!(pc, want_pc, "{ctx}: P_c");
    assert_eq!(s.compaction_read_pages, pc, "{ctx}: stats P_c");
}

#[test]
fn fits_g_at_a_over_b_1() {
    fits(1_000);
}

#[test]
fn fits_g_at_a_over_b_4() {
    fits(4_000);
}

#[test]
fn fits_g_at_a_over_b_32() {
    fits(32_000);
}

/// `g` = 0: the lower clamp; `P_c` = 16.
#[test]
fn fits_g_at_a_over_b_one_half() {
    fits(500);
}

/// `g` clamped to 63.
#[test]
fn fits_g_at_a_over_b_100() {
    fits(100_000);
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
    assert_eq!(des.policy.gap(), 5, "{s:?}");
    assert_eq!(s.gap_changes, 0, "{s:?}");
    assert!(
        des.rounds().iter().all(|r| r.round.gap == 5),
        "g moved\n{}",
        tail(&des, 24)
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
    assert_eq!(
        des.policy.gap(),
        5,
        "g moved on a bucket of about 41 samples a round\n{}",
        tail(&des, 24)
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
        des.policy.gap(),
        5,
        "g held on a bucket of about 82 samples a round\n{}",
        tail(&des, 24)
    );
}

/// One Steady round at `a/b` = 12.4 between rounds at 4 does not move `g`.
#[test]
fn a_single_outlier_round_does_not_move_g() {
    let base = Curve::ab(4_000, B_NS);
    let mut des = Des::new(base, adaptive_with_prior(1), client(&MIX));
    run_steady(&mut des, 32, "a/b = 4");
    assert_eq!(
        des.policy.gap(),
        4,
        "fixture: g at a/b = 4\n{}",
        tail(&des, 32)
    );
    let changes = des.policy.stats().gap_changes;
    // Wait for a Steady round to start, so the outlier fills one.
    while des.policy.mode() != IoMode::Steady {
        des.run_rounds(1);
    }
    des.set_curve(Curve::ab(12_400, B_NS));
    des.run_rounds(1);
    des.set_curve(base);
    let start = des.rounds().len();
    des.run_rounds(16);
    let moved: Vec<_> = des.rounds()[start - 1..]
        .iter()
        .filter(|r| r.round.gap != 4)
        .map(|r| (r.round.round, r.round.gap))
        .collect();
    assert!(
        moved.is_empty(),
        "one outlier round moved g: {moved:?}\n{}",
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
