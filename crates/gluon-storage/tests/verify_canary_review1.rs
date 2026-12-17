//! Slice 059 review 1, L2 (`the design notes` §8):
//! **planted-bug canaries** for the I/O class and the charges, in the
//! pattern of `tests/verify_canary.rs`. Each planted bug
//! (`gluon_storage::verify::canary::Canary`) must fail its named test
//! (`verify_mem_util/named.rs`), and each named test must pass with
//! nothing planted. Compiled only with the cfg `gluon_canary`; a planted
//! bug applies to the planting thread, which is the thread that calls
//! `Db::verify` (the fixture uses `Background::Inline`):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test verify_canary_review1
//! ```
//!
//! | Canary | Planted bug | Named test |
//! |---|---|---|
//! | `ReadsForeground` | the checker reads in the foreground class | `reads_are_background` |
//! | `ChargesNothing` | the checker charges nothing to the background share | `charge_observed` |

#![cfg(gluon_canary)]

mod audit_util;
#[path = "verify_mem_util/named.rs"]
mod review1_named;
mod verify_mem_util;
mod verify_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::verify::canary::{self, Canary};

use review1_named as named;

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
fn reads_foreground() {
    canary(
        Canary::ReadsForeground,
        "reads_are_background",
        &named::reads_are_background,
    );
}

#[test]
fn charges_nothing() {
    canary(
        Canary::ChargesNothing,
        "charge_observed",
        &named::charge_observed,
    );
}
