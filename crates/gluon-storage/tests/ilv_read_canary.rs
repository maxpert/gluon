//! Slices IL5-IL7 (design 06 revision 7, §I.8): the planted-bug canaries
//! of the ILV read paths. Each planted bug must make its named test fail;
//! with nothing planted the named test must pass (so a red build fails
//! here too). A planted bug applies to the planting thread only; every
//! named body reads on the test's thread.
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test ilv_read_canary
//! ```
//!
//! | Planted bug | Named test (`tests/ilv_path_util/named.rs`) |
//! |---|---|
//! | A read-through page admitted (`AdmitReadThrough`) | `read_through` |
//! | A read-through page verified (`VerifyReadThrough`) | `read_through` |
//! | A record's range trusted for answers, not only for reads (`IlvMapRangeTrusted`) | `wrong_map` |
//! | A memo kept across a buffer replacement (`IlvStaleMemo`) | `uncached_rehash` |
//! | The same, in reverse (`IlvStaleMemo`; IL5-IL8 review round 1) | `uncached_rehash_rev` |
//! | A memo hit that skips the `rhash[j]` comparison (`IlvMemoSkipsCompare`) | `disagreement` |
//! | A hole lent without its one-page read and check (`IlvLendFromHole`) | `holes_past_hint` |

#![cfg(gluon_canary)]

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_path_util;
mod ilv_read_util;
mod ilv_util;
mod verify_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary::{Canary, plant};
use ilv_path_util::named;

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
fn admit_read_through() {
    canary(
        Canary::AdmitReadThrough,
        "read_through",
        &named::read_through,
    );
}

#[test]
fn verify_read_through() {
    canary(
        Canary::VerifyReadThrough,
        "read_through",
        &named::read_through,
    );
}

#[test]
fn map_range_trusted() {
    canary(Canary::IlvMapRangeTrusted, "wrong_map", &named::wrong_map);
}

#[test]
fn stale_memo() {
    canary(
        Canary::IlvStaleMemo,
        "uncached_rehash",
        &named::uncached_rehash,
    );
}

#[test]
fn stale_memo_reverse() {
    canary(
        Canary::IlvStaleMemo,
        "uncached_rehash_rev",
        &named::uncached_rehash_rev,
    );
}

#[test]
fn memo_skips_compare() {
    canary(
        Canary::IlvMemoSkipsCompare,
        "disagreement",
        &named::disagreement,
    );
}

#[test]
fn lend_from_hole() {
    canary(
        Canary::IlvLendFromHole,
        "holes_past_hint",
        &named::holes_past_hint,
    );
}
