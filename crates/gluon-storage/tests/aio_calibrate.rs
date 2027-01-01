//! Calibration of the compaction read size `P_c` from the controller's latency model. The tests run
//! in the discrete-event simulation (`aio_util::des`): one closed-loop client of reads cycling
//! through 1, 2, 8 and 64 pages, on curves with no cap (`a + b·p` exactly, no jitter), so the
//! occupancy fit is exact.
//!
//! - **Fit:** on curves with `a/b` = 0.5, 1, 4, 32 and 100, the fit
//!   (`fit_a_ns / fit_b_ns_per_page` in the stats) equals `a/b` within one
//!   page after at most 4 Steady rounds, and still after 24.
//! - **Too little data:** with a single bucket, or a second one under 64
//!   samples a round, there is no fit and `P_c` stays at its start.
//! - **Smoothing:** a single outlier round moves the fit by an eighth, not
//!   enough to move `P_c`.
//! - **`P_c`** is the smallest power of two `p` with
//!   `b·p / (a + b·p) ≥ 0.95` (`p ≥ 19 a/b`), clamped to [16, 64].
//!
//! Run: `cargo test -p gluon-storage --release --test aio_calibrate`.

mod aio_util;

use gluon_storage::fs::control::{Controller, IoMode};

use aio_util::des::{ClientSpec, Curve, Des, adaptive};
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

/// `P_c` by the formula in the header: the smallest power of two that spends at least 95% of an
/// op's time moving pages.
fn pc_formula(a_over_b: f64) -> u32 {
    let mut p = 1u32;
    while f64::from(p) < 19.0 * a_over_b {
        p *= 2;
    }
    p.clamp(16, 64)
}

/// The fit and `P_c` after 4 Steady rounds, and unchanged after 24.
fn fits(a_ns: u64) {
    let want = a_ns as f64 / B_NS as f64;
    let mut des = Des::new(Curve::ab(a_ns, B_NS), adaptive(), client(&MIX));
    for rounds in [4, 24] {
        let ctx = format!("a/b = {want}, {rounds} Steady rounds");
        run_steady(&mut des, rounds, &ctx);
        let s = des.policy.stats();
        assert!(s.fit_b_ns_per_page > 0.0, "{ctx}: no fit: {s:?}");
        let fitted = s.fit_a_ns / s.fit_b_ns_per_page;
        assert!(
            (fitted - want).abs() <= 1.0,
            "{ctx}: fitted a/b {fitted} (a {} ns, b {} ns/page)\n{}",
            s.fit_a_ns,
            s.fit_b_ns_per_page,
            tail(&des, 24)
        );
        let pc = des.policy.compaction_read_pages();
        assert_eq!(pc, pc_formula(want), "{ctx}: P_c");
        assert_eq!(s.compaction_read_pages, pc, "{ctx}: stats P_c");
    }
}

/// `P_c` = 16, its lower bound.
#[test]
fn fits_a_over_b_one_half() {
    fits(500);
}

#[test]
fn fits_a_over_b_1() {
    fits(1_000);
}

#[test]
fn fits_a_over_b_4() {
    fits(4_000);
}

#[test]
fn fits_a_over_b_32() {
    fits(32_000);
}

/// `P_c` = 64, its upper bound.
#[test]
fn fits_a_over_b_100() {
    fits(100_000);
}

/// 24 Steady rounds of reads of `pages` at `a/b` = 0.5, where a fit gives
/// `P_c` = 16: whether there was a fit, and `P_c`.
fn fit_of(pages: &[u32], ctx: &str) -> (bool, u32) {
    let mut des = Des::new(Curve::ab(500, B_NS), adaptive(), client(pages));
    run_steady(&mut des, 24, ctx);
    let s = des.policy.stats();
    (s.fit_b_ns_per_page > 0.0, s.compaction_read_pages)
}

/// One bucket only (1-page reads): no fit, and `P_c` stays at its start.
#[test]
fn a_single_bucket_gives_no_fit() {
    assert_eq!(fit_of(&[1], "1-page reads only"), (false, 64));
}

/// A second bucket of about 41 samples a round (one read in 100), under
/// 64: no fit. One read in 50 (about 82 a round) is enough.
#[test]
fn a_bucket_needs_64_samples_a_round() {
    let mut sparse = vec![1u32; 99];
    sparse.push(8);
    assert_eq!(fit_of(&sparse, "8-page reads 1 in 100"), (false, 64));
    let mut dense = vec![1u32; 49];
    dense.push(8);
    assert_eq!(fit_of(&dense, "8-page reads 1 in 50"), (true, 16));
}

/// One Steady round at `a/b` = 4 (alone: `P_c` = 64) between rounds at 1
/// moves the fitted `a/b` to about 1.4, and `P_c` stays 32.
#[test]
fn a_single_outlier_round_does_not_move_the_read_size() {
    let base = Curve::ab(1_000, B_NS);
    let mut des = Des::new(base, adaptive(), client(&MIX));
    run_steady(&mut des, 5, "a/b = 1");
    // Wait for a Steady round to start, so the outlier fills one.
    while des.policy.mode() != IoMode::Steady {
        des.run_rounds(1);
    }
    des.set_curve(Curve::ab(4_000, B_NS));
    des.run_rounds(1);
    des.set_curve(base);
    let start = des.rounds().len();
    let s = des.policy.stats();
    let fitted = s.fit_a_ns / s.fit_b_ns_per_page;
    assert!(
        (1.2..=1.6).contains(&fitted),
        "the outlier moved a/b from 1 to {fitted}: {s:?}"
    );
    run_steady(&mut des, 24, "after the outlier");
    let moved: Vec<_> = des.rounds()[start - 1..]
        .iter()
        .filter(|r| r.stats.compaction_read_pages != 32)
        .map(|r| (r.round.round, r.stats.compaction_read_pages))
        .collect();
    assert!(
        moved.is_empty(),
        "one outlier round moved P_c: {moved:?}\n{}",
        tail(&des, 20)
    );
}

/// `P_c` is within [16, 64] from the start, before any fit.
#[test]
fn compaction_read_pages_before_a_fit() {
    let des = Des::new(Curve::ab(1_000, B_NS), adaptive(), client(&MIX));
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
