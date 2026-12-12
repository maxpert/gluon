//! Slice 035 (G2), acceptance 5, page-level half: the K2 and K3 canaries.
//! The kernel canaries (K1, K4, K10 to K13, K15) are in
//! `gluon-simd/tests/g2_canary.rs`.
//!
//! Compiled only with the cfg `gluon_canary`, as G1's `g1_canary.rs`; the
//! implementer wires the two variants into `page::canary::Canary` (a
//! planted bug applies to the planting thread only):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test g2_canary
//! ```
//!
//! | Planted bug | Named test |
//! |---|---|
//! | K2's seek skips the binary search by full key in the tie run | `g2_search::k2_seek_equals_lower_bound` |
//! | K3 stops at the end of the group its tie run starts in | `g2_search::k3_find_and_get_equal_linear_scan` |

#![cfg(gluon_canary)]

mod g1_util;
mod g2_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use g2_util::named;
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
fn canary_k2_no_tie_search_fails_the_seek_test() {
    canary(
        Canary::K2NoTieSearch,
        "k2_seek_equals_lower_bound",
        &named::k2_seek_equals_lower_bound,
    );
}

#[test]
fn canary_k3_stop_at_group_end_fails_the_point_search_test() {
    canary(
        Canary::K3StopAtGroupEnd,
        "k3_find_and_get_equal_linear_scan",
        &named::k3_find_and_get_equal_linear_scan,
    );
}
