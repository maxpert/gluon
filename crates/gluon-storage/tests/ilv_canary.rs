//! Slices IL3 and IL4 (design 06 revision 7, §I.8): the planted-bug
//! canaries. Each planted bug must make its named test fail; with nothing
//! planted the named test must pass (so a red build fails here too).
//!
//! Compiled only with the cfg `gluon_canary` (`page::canary::{Canary,
//! plant}`; a planted bug applies to the planting thread only):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test ilv_canary
//! ```
//!
//! | Planted bug | Named test |
//! |---|---|
//! | A table-end pad left non-zero (`IlvPadNonZero`) | `named::one_entry` |
//! | A key page sealed before its last hash (`IlvSealBeforeLastHash`) | `named::shared_by_max_back_plus_one` |
//! | A record with a wrong `d` (`IlvWrongD`) | `named::max_back_close(4)` |
//! | No `max_back` close (`IlvNoMaxBackClose`) | `named::max_back_close(4)` |
//! | A lazy `max_back` close (`IlvLazyClose`) | `named::adversarial_memory` at 1, 4 and 16 |
//! | A page buffer that grows (`IlvBufferGrows`) | `named::capacity(4)` |
//! | A read that lends an unverified value page (`IlvLendUnverified`) | `ilv_read_util::flipped_own_value_page` |
//!
//! The goldens are frozen in `tests/ilv_builder_bytes.rs`; the named bodies
//! here take `ilv_util::SKIP_GOLDEN`, so a canary fails only through the
//! engine comparison or the rules it breaks.

#![cfg(gluon_canary)]

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_read_util;
mod ilv_util;
mod verify_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary::{Canary, plant};
use ilv_util::named;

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

/// Golden value the named bodies get here: the golden check is skipped
/// (`ilv_util::check_golden` with `SKIP`).
const SKIP: u64 = ilv_util::SKIP_GOLDEN;

#[test]
fn pad_left_nonzero() {
    canary(Canary::IlvPadNonZero, "one_entry", &|| {
        named::one_entry(SKIP)
    });
}

#[test]
fn sealed_before_last_hash() {
    canary(
        Canary::IlvSealBeforeLastHash,
        "shared_by_max_back_plus_one",
        &|| named::shared_by_max_back_plus_one(SKIP),
    );
}

#[test]
fn record_with_a_wrong_d() {
    canary(Canary::IlvWrongD, "max_back_close(4)", &|| {
        named::max_back_close(4, SKIP)
    });
}

#[test]
fn missing_max_back_close() {
    canary(Canary::IlvNoMaxBackClose, "max_back_close(4)", &|| {
        named::max_back_close(4, SKIP)
    });
}

#[test]
fn lazy_max_back_close() {
    for m in [1, 4, 16] {
        canary(Canary::IlvLazyClose, "adversarial_memory", &|| {
            named::adversarial_memory(m)
        });
    }
}

#[test]
fn page_buffer_grows() {
    canary(Canary::IlvBufferGrows, "capacity(4)", &|| {
        named::capacity(4)
    });
}

#[test]
fn lends_an_unverified_value_page() {
    canary(Canary::IlvLendUnverified, "flipped_own_value_page", &|| {
        ilv_read_util::flipped_own_value_page()
    });
}
