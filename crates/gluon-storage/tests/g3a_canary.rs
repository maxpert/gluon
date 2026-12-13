//! Slice 038 (G3a), acceptance 6: the table-level canaries (design 03
//! §1.8, design 04 §1.9). Each planted bug must make its named test fail.
//!
//! Compiled only with the cfg `gluon_canary` (`page::canary::{Canary,
//! plant}`; a planted bug applies to the planting thread only):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test g3a_canary
//! ```
//!
//! For each canary the named test runs twice on this thread: with nothing
//! planted it must pass (so a red build fails here too), and with the bug
//! planted it must fail (panic).
//!
//! | Planted bug | Named test |
//! |---|---|
//! | `MissingContNext`: a builder that forgets `CONT_NEXT` | `g3a_versions::many_versions_iterator_differential` |
//! | `DescentNoLevelCheck`: descent without the child-level check | `g3a_hostile::descent_rejects_a_self_naming_index_page` |
//! | `RunFromIndex`: `run` taken from the index instead of the page | `g3a_hostile::index_run_must_match_the_header` |

#![cfg(gluon_canary)]

mod g1_util;
mod g2_util;
mod g3a_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use g3a_util::named;
use gluon_storage::page::canary::{Canary, plant};

fn passes(f: &dyn Fn()) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(()) => Ok(()),
        Err(e) => Err(g3a_util::panic_text(e.as_ref())),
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
fn canary_missing_cont_next_fails_the_many_versions_differential() {
    canary(
        Canary::MissingContNext,
        "many_versions_iterator_differential",
        &named::many_versions_iterator_differential,
    );
}

#[test]
fn canary_descent_without_the_level_check_fails_the_self_naming_test() {
    canary(
        Canary::DescentNoLevelCheck,
        "descent_rejects_a_self_naming_index_page",
        &named::descent_rejects_a_self_naming_index_page,
    );
}

#[test]
fn canary_run_from_the_index_fails_the_header_test() {
    canary(
        Canary::RunFromIndex,
        "index_run_must_match_the_header",
        &named::index_run_must_match_the_header,
    );
}
