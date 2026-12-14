//! Slice 044a, acceptance 2 (canaries): **each planted bug must fail a
//! named test.** Compiled only with the cfg `gluon_canary`
//! (`page::canary::{Canary, plant}`, as slice 038's; a planted bug applies
//! to the planting thread only):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test g5_canary
//! ```
//!
//! For each canary each named test runs twice on this thread: with nothing
//! planted it must pass, and with the bug planted it must fail (panic).
//!
//! | Planted bug | Named tests (`g5_util::named`) |
//! |---|---|
//! | `VerifyReadThrough`: a whole-group read verifies its read-through pages (`rhash`, counted in `page_checks`) | `cold_inline_group_read_verifies_and_admits_only_the_key_page`; `a_bad_read_through_page_does_not_fail_a_get_that_does_not_need_it` |
//! | `AdmitReadThrough`: a whole-group read admits its read-through pages | `cold_inline_group_read_verifies_and_admits_only_the_key_page`; `cold_run_group_read_admits_the_key_page_and_the_needed_run_pages`; `a_bad_read_through_page_does_not_fail_a_get_that_does_not_need_it` |

#![cfg(gluon_canary)]

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary::{Canary, plant};

use g5_util::{named, panic_text};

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
fn canary_verifying_read_through_pages_fails_the_verification_count() {
    canary(
        Canary::VerifyReadThrough,
        "cold_inline_group_read_verifies_and_admits_only_the_key_page",
        &named::cold_inline_group_read_verifies_and_admits_only_the_key_page,
    );
}

#[test]
fn canary_verifying_read_through_pages_fails_the_bad_read_through_page_test() {
    canary(
        Canary::VerifyReadThrough,
        "a_bad_read_through_page_does_not_fail_a_get_that_does_not_need_it",
        &named::a_bad_read_through_page_does_not_fail_a_get_that_does_not_need_it,
    );
}

#[test]
fn canary_admitting_read_through_pages_fails_the_inline_admission_test() {
    canary(
        Canary::AdmitReadThrough,
        "cold_inline_group_read_verifies_and_admits_only_the_key_page",
        &named::cold_inline_group_read_verifies_and_admits_only_the_key_page,
    );
}

#[test]
fn canary_admitting_read_through_pages_fails_the_run_admission_test() {
    canary(
        Canary::AdmitReadThrough,
        "cold_run_group_read_admits_the_key_page_and_the_needed_run_pages",
        &named::cold_run_group_read_admits_the_key_page_and_the_needed_run_pages,
    );
}

#[test]
fn canary_admitting_read_through_pages_fails_the_bad_read_through_page_test() {
    canary(
        Canary::AdmitReadThrough,
        "a_bad_read_through_page_does_not_fail_a_get_that_does_not_need_it",
        &named::a_bad_read_through_page_does_not_fail_a_get_that_does_not_need_it,
    );
}
