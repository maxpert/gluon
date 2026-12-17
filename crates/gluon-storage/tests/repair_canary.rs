//! Slice 059c §4 test 11 (`the design notes`):
//! **planted-bug canaries**. Each planted bug
//! (`gluon_storage::page::canary::Canary`) must fail its named test
//! (`repair_util::named`), and each named test must pass with nothing
//! planted. Compiled only with the cfg `gluon_canary`:
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test repair_canary
//! ```
//!
//! | Canary | Planted bug | Named test |
//! |---|---|---|
//! | `RepairTrustsIndex` | salvage finds key pages through the index | `damage_index_root` (test 1, index root) |
//! | `RepairSkipsTombstone` | a lost value with a known key is dropped, not made a tombstone (its older L2 version reads) | `damage_run_page` (test 1, run page) |
//! | `RepairMovesBeforeCommit` | inputs move to `lost/` before `CURRENT` switches (a crash between leaves the old manifest naming moved tables) | `crash_at_each_install_step` (test 6) |
//!
//! A planted bug applies to the planting thread: `repair` runs on the
//! caller's thread (if it ever uses threads of its own, they must take the
//! caller's canary, as 059b's workers do).

#![cfg(gluon_canary)]

mod audit_util;
mod bg_util;
mod repair_util;
mod verify_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary::{self, Canary};

use repair_util::{named, panic_text};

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
fn repair_trusts_index() {
    canary(
        Canary::RepairTrustsIndex,
        "damage_index_root",
        &named::damage_index_root,
    );
}

#[test]
fn repair_skips_tombstone() {
    canary(
        Canary::RepairSkipsTombstone,
        "damage_run_page",
        &named::damage_run_page,
    );
}

#[test]
fn repair_moves_before_commit() {
    canary(
        Canary::RepairMovesBeforeCommit,
        "crash_at_each_install_step",
        &named::crash_at_each_install_step,
    );
}
