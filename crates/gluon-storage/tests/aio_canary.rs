//! Slice 046, §8 "Canaries": **each planted bug must fail a named test.**
//! Compiled only with the cfg `gluon_canary`
//! (`fs::control::canary::{Canary, plant}`, as `page::canary`; a planted
//! bug applies to the planting thread only, so each named test below runs
//! the planted code on the test thread: the discrete-event simulation is
//! single-threaded, the failing gated op runs on the test thread, and
//! `Manual` background builds tables on it):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> GLUON_AIO_HANG_SECS=10 \
//!   scripts/heavy cargo test -p gluon-storage --release --test aio_canary
//! ```
//!
//! For each canary each named test runs twice on this thread: with nothing
//! planted it must pass, and with the bug planted it must fail (panic).
//! `LeakPermitOnErr` fails by the hang guard, after `GLUON_AIO_HANG_SECS`.
//!
//! | Planted bug | Named tests (`aio_util::named`) |
//! |---|---|
//! | `GateFifo`: one FIFO queue, no priority | `foreground_protection` (8.2) |
//! | `NoBackgroundFloor`: no floor of 1 for background | `background_progress` (8.2) |
//! | `LeakPermitOnErr`: a failed op keeps its permit | `gated_err_releases_permit`, `db_get_err_releases_permit` (8.4) |
//! | `LminMean`: `lmin` is a mean | `converges_and_holds_mac_with_jitter` (8.1, holds) |
//! | `RFollowsGap`: the writer's `R` follows the live `g` | `forced_gap_writes_identical_tables` (8.5) |
//! | `GNoMargin`: the `g` climb moves on any win | `gclimb::flat_curve_holds_g` (§15) |
//!
//! `adaptive_and_static_write_identical_tables` would fail too, but only
//! if the adaptive run's live `g` moved before the tables were written,
//! which depends on the controller's fit of that workload
//! (`aio_engine::the_adaptive_bytes_run_moves_the_live_gap` checks it), so
//! it is not a canary target.

#![cfg(gluon_canary)]

mod aio_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::fs::control::canary::{Canary, plant};

use aio_util::{gclimb, named, panic_text};

fn passes(f: &dyn Fn()) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(()) => Ok(()),
        Err(e) => Err(panic_text(e.as_ref())),
    }
}

#[track_caller]
fn canary(c: Canary, name: &str, f: &dyn Fn()) {
    plant(None);
    if let Err(e) = passes(f) {
        panic!("{name}: must pass with nothing planted, failed: {e}");
    }
    plant(Some(c));
    let got = passes(f);
    plant(None);
    assert!(
        got.is_err(),
        "canary {c:?}: the planted bug must fail {name}, but it passed"
    );
}

#[test]
fn canary_fifo_gate_fails_foreground_protection() {
    canary(
        Canary::GateFifo,
        "foreground_protection",
        &named::foreground_protection,
    );
}

#[test]
fn canary_no_background_floor_fails_background_progress() {
    canary(
        Canary::NoBackgroundFloor,
        "background_progress",
        &named::background_progress,
    );
}

#[test]
fn canary_permit_kept_on_err_fails_the_gate_err_test() {
    canary(
        Canary::LeakPermitOnErr,
        "gated_err_releases_permit",
        &named::gated_err_releases_permit,
    );
}

#[test]
fn canary_permit_kept_on_err_fails_the_db_err_test() {
    canary(
        Canary::LeakPermitOnErr,
        "db_get_err_releases_permit",
        &named::db_get_err_releases_permit,
    );
}

#[test]
fn canary_lmin_mean_fails_holds() {
    canary(
        Canary::LminMean,
        "converges_and_holds_mac_with_jitter",
        &named::converges_and_holds_mac_with_jitter,
    );
}

#[test]
fn canary_r_following_the_gap_fails_the_forced_gap_bytes_test() {
    canary(
        Canary::RFollowsGap,
        "forced_gap_writes_identical_tables",
        &named::forced_gap_writes_identical_tables,
    );
}

#[test]
fn canary_g_without_margin_fails_the_flat_curve_test() {
    canary(
        Canary::GNoMargin,
        "flat_curve_holds_g",
        &gclimb::flat_curve_holds_g,
    );
}
