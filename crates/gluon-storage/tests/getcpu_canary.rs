//! Slice 045, acceptance 3 (canaries): **each planted bug must fail a
//! named test.** Compiled only with the cfg `gluon_canary`
//! (`page::canary::{Canary, plant}`; a planted bug applies to the planting
//! thread only):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test getcpu_canary
//! ```
//!
//! For each canary each named test runs twice on this thread: with nothing
//! planted it must pass, and with the bug planted it must fail (panic).
//! Named tests that read on a fresh thread (`getcpu_util::on_fresh_thread`)
//! plant the caller's bug on it.
//!
//! | Planted bug | Named tests (`getcpu_util::named`) |
//! |---|---|
//! | `AdmitBeforeVerify`: a frame read on the point path is admitted before it is verified | `a_bad_key_page_read_alone_is_never_resident` |
//! | `SpareSkipsUniqueness`: a spare frame is reused without the uniqueness check, simulated by admitting the spare's old bytes | `cold_gets_through_recycled_frames_match_the_model`; `engine_gets_through_evicted_frames_match_the_model` |
//! | `TagPassSkipsLastLane`: the batched tag pass skips its last lane | `tag_pass_matches_tag_of_key_hash`; `a_flipped_tag_of_any_entry_is_corruption` |

#![cfg(gluon_canary)]

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary::{Canary, plant};

use g5_util::panic_text;
use getcpu_util::named;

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
fn canary_admitting_before_verifying_fails_the_bad_key_page_test() {
    canary(
        Canary::AdmitBeforeVerify,
        "a_bad_key_page_read_alone_is_never_resident",
        &named::a_bad_key_page_read_alone_is_never_resident,
    );
}

#[test]
fn canary_reusing_a_spare_without_the_uniqueness_check_fails_the_table_recycling_test() {
    canary(
        Canary::SpareSkipsUniqueness,
        "cold_gets_through_recycled_frames_match_the_model",
        &named::cold_gets_through_recycled_frames_match_the_model,
    );
}

#[test]
fn canary_reusing_a_spare_without_the_uniqueness_check_fails_the_engine_recycling_test() {
    canary(
        Canary::SpareSkipsUniqueness,
        "engine_gets_through_evicted_frames_match_the_model",
        &named::engine_gets_through_evicted_frames_match_the_model,
    );
}

#[test]
fn canary_a_tag_pass_skipping_its_last_lane_fails_the_tag_differential() {
    canary(
        Canary::TagPassSkipsLastLane,
        "tag_pass_matches_tag_of_key_hash",
        &named::tag_pass_matches_tag_of_key_hash,
    );
}

#[test]
fn canary_a_tag_pass_skipping_its_last_lane_fails_the_flipped_tag_test() {
    canary(
        Canary::TagPassSkipsLastLane,
        "a_flipped_tag_of_any_entry_is_corruption",
        &named::a_flipped_tag_of_any_entry_is_corruption,
    );
}
