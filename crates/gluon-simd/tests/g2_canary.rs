//! Slice 035 (G2), acceptance 5: one planted bug per kernel, each caught
//! by a named test. These are the kernels of `gluon_simd::page`; the K2
//! and K3 canaries are page-level and live in
//! `gluon-storage/tests/g2_canary.rs`.
//!
//! Compiled only with the cfg `gluon_canary` (as G1's canaries), which the
//! implementer wires into `gluon_simd::page::canary::{Canary, plant}`; a
//! planted bug applies to the planting thread only:
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-simd --release --test g2_canary
//! ```
//!
//! For each canary the named test runs twice on this thread: with nothing
//! planted it must pass (so a red build fails here too), and with the bug
//! planted it must fail.
//!
//! | Planted bug | Named test |
//! |---|---|
//! | K1 differs at one level only (the last input byte read as zero) | `k1_every_level_equals_scalar` |
//! | K4 skips the hint check | `k4_matches_oracle` |
//! | K10 writes a wrong lane (lane 15 gets lane 14's head) | `k10_matches_oracle` |
//! | K11's `rend` prefix sum is off by one (exclusive) | `k11_prefix_sums_match_oracle` |
//! | K12 leaves the last seq unrebased | `k12_matches_oracle` |
//! | K13 drops the last byte of a long copy | `k13_matches_oracle` |
//! | K15 drops a stretch (the last) | `k15_matches_oracle` |

#![cfg(gluon_canary)]

mod g2_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use g2_util::named;
use gluon_simd::SimdLevel;
use gluon_simd::page::canary::{Canary, plant};

fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    e.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| e.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic".into())
}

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
fn canary_k1_wrong_at_one_level_fails_the_k1_differential() {
    // The most capable level this CPU has besides scalar. On a CPU with
    // scalar only the cross-level differential has nothing to compare, so
    // the canary does not apply (reported, not failed).
    let Some(level) = SimdLevel::available()
        .into_iter()
        .rev()
        .find(|&l| l != SimdLevel::Scalar)
    else {
        eprintln!("canary K1LastByteAt: no SIMD level on this CPU; not applicable");
        return;
    };
    canary(
        Canary::K1LastByteAt(level),
        "k1_every_level_equals_scalar",
        &named::k1_every_level_equals_scalar,
    );
}

#[test]
fn canary_k1_wrong_at_every_non_scalar_level_is_caught() {
    // Each SIMD level alone.
    for level in SimdLevel::available() {
        if level == SimdLevel::Scalar {
            continue;
        }
        canary(
            Canary::K1LastByteAt(level),
            "k1_every_level_equals_scalar",
            &named::k1_every_level_equals_scalar,
        );
    }
}

#[test]
fn canary_k4_skip_hints_fails_the_k4_differential() {
    canary(
        Canary::K4SkipHints,
        "k4_matches_oracle",
        &named::k4_matches_oracle,
    );
}

#[test]
fn canary_k10_wrong_lane_fails_the_k10_differential() {
    canary(
        Canary::K10WrongLane,
        "k10_matches_oracle",
        &named::k10_matches_oracle,
    );
}

#[test]
fn canary_k11_rend_off_by_one_fails_the_k11_differential() {
    canary(
        Canary::K11RendOffByOne,
        "k11_prefix_sums_match_oracle",
        &named::k11_prefix_sums_match_oracle,
    );
}

#[test]
fn canary_k12_last_not_rebased_fails_the_k12_differential() {
    canary(
        Canary::K12LastNotRebased,
        "k12_matches_oracle",
        &named::k12_matches_oracle,
    );
}

#[test]
fn canary_k13_short_long_copy_fails_the_k13_differential() {
    canary(
        Canary::K13ShortLongCopy,
        "k13_matches_oracle",
        &named::k13_matches_oracle,
    );
}

#[test]
fn canary_k15_drop_stretch_fails_the_k15_differential() {
    canary(
        Canary::K15DropStretch,
        "k15_matches_oracle",
        &named::k15_matches_oracle,
    );
}
