//! Slice 047, acceptance 6 and 7 (canaries): **each planted bug must fail
//! a named test.** Compiled only with the cfg `gluon_canary`; a planted
//! bug applies to the planting thread only, and the named tests carry it
//! to the threads they spawn (`getpath_util::Planted`):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test getpath_canary
//! ```
//!
//! For each canary each named test runs twice on this thread: with nothing
//! planted it must pass, and with the bug planted it must fail (panic).
//!
//! | Planted bug | Named tests |
//! |---|---|
//! | `page::StitchDropsLastByte16`: the full check's key stitch drops byte 16 of a 16-byte key | `db_matches_the_model` |
//! | `control::GNeverSamples`: G never samples (the gate never leaves Startup) | `sampling_follows_the_mode`; `engine_leaves_startup_with_exact_counts` |
//! | `control::GCountsSampledOnly`: G counts `ops` and `bytes` of sampled reads only | `counts_equal_the_file_system_1_thread`; `engine_leaves_startup_with_exact_counts` |
//! | `page::CacheInsertSkipsExisting`: C's insert skips the existing-key check | `a_key_inserted_twice_is_charged_once`; `concurrent_cold_gets_keep_the_charge_exact` |
//! | `page::VerifiedRecordedAtK1`: V records a page at K1, before the full check | `forged_pages_fail_every_time` |
//! | `page::VerifiedTrustsTrailer`: V trusts a recorded trailer without computing K1 | `a_flip_after_a_good_read_is_corruption` |

#![cfg(gluon_canary)]

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;
mod getpath_util;

#[path = "getpath_util/gate.rs"]
mod getpath_gate_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::fs::control::canary as control;
use gluon_storage::page::canary as page;

use getpath_util::{named, panic_text};

#[derive(Debug, Clone, Copy)]
enum Bug {
    Page(page::Canary),
    Control(control::Canary),
}

fn plant(b: Option<Bug>) {
    page::plant(None);
    control::plant(None);
    match b {
        Some(Bug::Page(c)) => page::plant(Some(c)),
        Some(Bug::Control(c)) => control::plant(Some(c)),
        None => {}
    }
}

fn passes(f: &dyn Fn()) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(()) => Ok(()),
        Err(e) => Err(panic_text(e.as_ref())),
    }
}

#[track_caller]
fn canary(b: Bug, name: &str, f: &dyn Fn()) {
    plant(None);
    if let Err(e) = passes(f) {
        panic!("{name}: must pass with nothing planted, failed: {e}");
    }
    plant(Some(b));
    let got = passes(f);
    plant(None);
    assert!(
        got.is_err(),
        "canary {b:?}: the planted bug must fail {name}, but it passed"
    );
}

const MODEL: &str = "db_matches_the_model";

fn model() {
    named::db_matches_the_model(0);
}

#[test]
fn canary_stitch_dropping_byte_16() {
    canary(
        Bug::Page(page::Canary::StitchDropsLastByte16),
        MODEL,
        &model,
    );
}

#[test]
fn canary_gate_never_sampling() {
    let b = Bug::Control(control::Canary::GNeverSamples);
    canary(
        b,
        "sampling_follows_the_mode",
        &getpath_gate_util::sampling_follows_the_mode,
    );
    canary(
        b,
        "engine_leaves_startup_with_exact_counts",
        &getpath_gate_util::engine_leaves_startup_with_exact_counts,
    );
}

#[test]
fn canary_gate_counting_sampled_ops_only() {
    let b = Bug::Control(control::Canary::GCountsSampledOnly);
    canary(
        b,
        "counts_equal_the_file_system_1_thread",
        &getpath_gate_util::counts_equal_the_file_system_1_thread,
    );
    canary(
        b,
        "engine_leaves_startup_with_exact_counts",
        &getpath_gate_util::engine_leaves_startup_with_exact_counts,
    );
}

#[test]
fn canary_cache_insert_skipping_the_existing_key_check() {
    let b = Bug::Page(page::Canary::CacheInsertSkipsExisting);
    canary(
        b,
        "a_key_inserted_twice_is_charged_once",
        &named::a_key_inserted_twice_is_charged_once,
    );
    canary(
        b,
        "concurrent_cold_gets_keep_the_charge_exact",
        &named::concurrent_cold_gets_keep_the_charge_exact,
    );
}

#[test]
fn canary_verified_recorded_at_k1() {
    canary(
        Bug::Page(page::Canary::VerifiedRecordedAtK1),
        "forged_pages_fail_every_time",
        &named::forged_pages_fail_every_time,
    );
}

#[test]
fn canary_verified_trusting_the_trailer() {
    canary(
        Bug::Page(page::Canary::VerifiedTrustsTrailer),
        "a_flip_after_a_good_read_is_corruption",
        &named::a_flip_after_a_good_read_is_corruption,
    );
}
