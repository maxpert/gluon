//! Slice 034 (G1), acceptance 5: the page-level canaries of design 04
//! §1.9. Each planted bug must make its named test fail.
//!
//! Compiled only with the cfg `gluon_canary`, which the implementer wires
//! into `page.rs` (`page::canary::{Canary, plant}`; a planted bug applies to
//! the planting thread only):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test g1_canary
//! ```
//!
//! For each canary the named test runs twice on this thread: with nothing
//! planted it must pass (so a red build fails here too), and with the bug
//! planted it must fail (panic).
//!
//! | Planted bug | Named test |
//! |---|---|
//! | A builder that pads each run value to a page | `g1_space::space_v1_bound` |
//! | A reader that skips `rhash` | `g1_hostile::run_page_flipped_value_byte` |
//! | A reader that takes `run_pages` from the index and not the header | `g1_hostile::ref_run_and_front_must_match_the_header` |
//! | A builder that leaves an old version inline with `O = 0` | `g1_differential::kinds_agree_with_lengths` |
//! | A builder whose `tie_min_fill` never gates, or always gates | `g1_close::tie_min_fill_partitions` |
//! | A builder that drops one of the three fill shares | `g1_close::fill_share_{payload,run,n}_alone_decides` |
//! | A builder that applies rule 5 to a mixed group, or ignores it | `g1_close::run_cap_partitions` |
//!
//! Not page-level, so not here: "a reader that does not check the frame
//! class" (the forged-page test at the cache level is G4's; at page level
//! the walk's frame class is test code, see `g1_hostile`'s
//! `a_run_page_is_never_parsed_as_a_key_page`), and "a passthrough that
//! copies a group with `HAS_LARGE`" (G7).

#![allow(unexpected_cfgs)]
#![cfg(gluon_canary)]

mod g1_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use g1_util::named;
use gluon_storage::page::canary::{Canary, plant};

fn passes(f: &dyn Fn()) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(()) => Ok(()),
        Err(e) => Err(g1_util::panic_text(e.as_ref())),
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
fn canary_pad_run_values_fails_the_space_test() {
    canary(
        Canary::PadRunValues,
        "space_v1_bound",
        &named::space_v1_bound,
    );
}

#[test]
fn canary_skip_rhash_fails_the_flipped_byte_test() {
    canary(
        Canary::SkipRhash,
        "run_page_flipped_value_byte",
        &named::run_page_flipped_value_byte,
    );
}

#[test]
fn canary_trust_ref_run_fails_the_disagreement_test() {
    canary(
        Canary::TrustRefRun,
        "ref_run_and_front_must_match_the_header",
        &named::ref_run_and_front_must_match_the_header,
    );
}

#[test]
fn canary_old_version_inline_fails_the_kinds_agree_test() {
    canary(
        Canary::OldVersionInline,
        "kinds_agree_with_lengths",
        &named::kinds_agree_with_lengths,
    );
}

#[test]
fn canary_tie_never_or_always_gates_fails_the_partition_tests() {
    canary(
        Canary::TieNeverGates,
        "tie_min_fill_partitions",
        &named::tie_min_fill_partitions,
    );
    canary(
        Canary::TieAlwaysGates,
        "tie_min_fill_partitions",
        &named::tie_min_fill_partitions,
    );
}

#[test]
fn canary_dropped_fill_share_fails_the_share_alone_test() {
    for (c, share, name) in [
        (
            Canary::DropFillPayload,
            0usize,
            "fill_share_payload_alone_decides",
        ),
        (Canary::DropFillRun, 1, "fill_share_run_alone_decides"),
        (Canary::DropFillCount, 2, "fill_share_n_alone_decides"),
    ] {
        canary(c, name, &|| named::fill_share_alone(share));
    }
}

#[test]
fn canary_run_cap_on_mixed_or_ignored_fails_the_run_cap_tests() {
    canary(
        Canary::RunCapOnMixed,
        "run_cap_partitions",
        &named::run_cap_partitions,
    );
    canary(
        Canary::RunCapIgnored,
        "run_cap_partitions",
        &named::run_cap_partitions,
    );
}
