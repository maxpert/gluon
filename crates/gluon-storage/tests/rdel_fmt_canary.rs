//! **Canaries** for the range-tombstone format. Each planted bug
//! (`page::canary::Canary`) must fail its named test, and each named test must
//! pass with nothing planted. Compiled only with the cfg `gluon_canary`; a
//! planted bug applies to the planting thread, and every named test runs on it
//! (the engine stores use `Background::Inline`):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   cargo test -p gluon-storage --release --test rdel_fmt_canary
//! ```
//!
//! | Canary | Planted bug | Named test |
//! |---|---|---|
//! | `RdSkipsManifestMatch` | the load skips the check of the record's bounds and `rd_*` fields against the table | `manifest_bounds_disagree` (`rdel_fmt_util::named`) |
//! | `RdAcceptsEqualTouching` | the decode skips `is_canonical` | `stream_touching_equal_lists` (`named`) |
//! | `RdLastSeqPointOnly` | recovery's last sequence ignores `rd_max_seq` | `tombstone_only_table_holds_last_seq` (`named`) |
//! | `RdChargeAfterDecode` | the section is decoded before its charge is taken | `charge_before_section_allocation` (`rdel_fmt_util/alloc.rs`) |

#![cfg(gluon_canary)]

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_fmt_util;
mod rdel_util;

#[path = "rdel_fmt_util/alloc.rs"]
mod alloc;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary::{self, Canary};

use rdel_fmt_util::named;

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

fn passes(f: &dyn Fn()) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(()) => Ok(()),
        Err(e) => Err(panic_text(e.as_ref())),
    }
}

#[track_caller]
fn canary(c: Canary, name: &str, f: &dyn Fn()) {
    canary::plant(None);
    if let Err(e) = passes(f) {
        panic!("{name}: must pass with nothing planted, failed: {e}");
    }
    canary::plant(Some(c));
    let r = passes(f);
    canary::plant(None);
    match r {
        Err(e) => eprintln!("{c:?} caught by {name}: {e}"),
        Ok(()) => panic!("{c:?}: {name} passed with the bug planted"),
    }
}

#[test]
fn rd_skips_manifest_match() {
    canary(
        Canary::RdSkipsManifestMatch,
        "manifest_bounds_disagree",
        &named::manifest_bounds_disagree,
    );
}

#[test]
fn rd_accepts_equal_touching() {
    canary(
        Canary::RdAcceptsEqualTouching,
        "stream_touching_equal_lists",
        &named::stream_touching_equal_lists,
    );
}

#[test]
fn rd_last_seq_point_only() {
    canary(
        Canary::RdLastSeqPointOnly,
        "tombstone_only_table_holds_last_seq",
        &named::tombstone_only_table_holds_last_seq,
    );
}

#[test]
fn rd_charge_after_decode() {
    canary(
        Canary::RdChargeAfterDecode,
        "charge_before_section_allocation",
        &alloc::charge_before_section_allocation,
    );
}
