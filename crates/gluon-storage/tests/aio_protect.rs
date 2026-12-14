//! Slice 046, acceptance 8.2 (foreground protection), in the
//! discrete-event simulation (`aio_util::des`): the Mac fit, 8 foreground
//! clients of 1-page reads and 2 background clients of 64-page reads, all
//! closed-loop.
//!
//! - **Foreground:** under the controller with background load, foreground
//!   p99 is at most 1.5 × and foreground throughput at least 0.85 × those
//!   of foreground alone under the controller.
//! - **Background:** at least 1 op in flight whenever it has demand, and
//!   completions in every round.
//! - **Static mode** (`adaptive_io = false`) fails the foreground p99 bound
//!   in the same setup, which keeps the test meaningful.
//! - **Stall promotion:** with the stall flag raised, background
//!   throughput is at least its share at equal rank.
//!
//! Each run warms up for 120,000 completions, then measures 262,144.
//!
//! # Readings the spec left open (see the red-commit report)
//!
//! - **p99** is of the device latency the gate measures (issue to done).
//!   The client's latency includes the gate wait, which Little's law fixes
//!   at clients ÷ throughput, so it cannot tell a gate that protects
//!   foreground from one that does not; and static mode passes the bound
//!   on it.
//! - **"Foreground alone"** is the same 8 clients with no background
//!   clients, under the controller. Static mode is held to the same
//!   baseline.
//! - **"Its share at equal rank"** is the throughput of the same 2
//!   64-page clients run as foreground clients (one class, one rank); the
//!   promoted background must reach at least 95% of it (the controller's
//!   own estimates differ between the two runs, as the classes do).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test aio_protect`.

mod aio_util;

use aio_util::des::{Curve, Des, adaptive, static_mode};
use aio_util::named::{
    background_progress, foreground_alone, foreground_protection, measure, protection_clients, tail,
};

#[test]
fn foreground_keeps_its_latency_and_throughput_under_background_load() {
    foreground_protection();
}

#[test]
fn background_always_progresses() {
    background_progress();
}

/// Static mode admits all 10 clients: the background's 64-page reads
/// queue every foreground read behind them.
#[test]
fn static_mode_fails_the_foreground_p99_bound() {
    let alone = foreground_alone();
    let mut des = Des::new(Curve::mac(), static_mode(), protection_clients(true, false));
    let with = measure(&mut des);
    assert!(
        with.fg_p99 as f64 > 1.5 * alone.fg_p99 as f64,
        "static mode kept foreground p99 at {} ns, within 1.5 × alone ({} ns): the bound \
         of 8.2 does not tell a gate that protects foreground from one that does not",
        with.fg_p99,
        alone.fg_p99
    );
}

/// With the stall flag raised for the whole run, the background clients
/// get at least 95% of what they get as foreground clients.
#[test]
fn stall_promotion_gives_background_at_least_its_equal_rank_share() {
    let mut eq = Des::new(Curve::mac(), adaptive(), protection_clients(true, true));
    let equal = measure(&mut eq);
    let mut des = Des::new(Curve::mac(), adaptive(), protection_clients(true, false));
    des.set_stalled(true);
    let promoted = measure(&mut des);
    assert!(
        promoted.bg_throughput >= 0.95 * equal.big_throughput,
        "stalled: background {:.0}/s below 95% of its equal-rank share {:.0}/s (equal \
         rank {equal:?}, promoted {promoted:?})\n{}",
        promoted.bg_throughput,
        equal.big_throughput,
        tail(&des, 16)
    );
}

/// The foreground-alone baseline is itself sane: no background, so the
/// controller keeps the device near its 235K/s.
#[test]
fn foreground_alone_reaches_the_device_rate() {
    let alone = foreground_alone();
    assert!(
        alone.fg_throughput >= 0.95 * 235_000.0,
        "foreground alone: {alone:?}"
    );
    assert_eq!(alone.bg_throughput, 0.0);
}
