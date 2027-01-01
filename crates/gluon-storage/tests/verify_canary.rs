//! **Planted-bug canaries** for `Db::verify`. Each planted bug
//! (`gluon_storage::verify::canary::Canary`) must fail its named test
//! (`verify_util::named`), and each named test must pass with nothing planted.
//! Compiled only with the cfg `gluon_canary`; a planted bug applies to the
//! planting thread, which is the thread that calls `Db::verify` (the fixture
//! uses `Background::Inline`):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   cargo test -p gluon-storage --release --test verify_canary
//! ```
//!
//! | Canary | Planted bug | Named test |
//! |---|---|---|
//! | `SkipsWal` | the checker skips the WAL | `wal_flip` |
//! | `StopsAtFirst` | the checker stops at the first problem | `every_table_flip_reported` |
//!
//! `SkipsDictCheck` is planted in `frame_verify`, beside the test that finds it.
//!
//! That no part of a table is left out needs no planted bug: `frame_verify` flips every
//! byte that it says is covered (`no_byte_is_left_out`).

#![cfg(gluon_canary)]

mod audit_util;
mod verify_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::verify::canary::{self, Canary};

use verify_util::named;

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
fn skips_wal() {
    canary(Canary::SkipsWal, "wal_flip", &named::wal_flip);
}

#[test]
fn stops_at_first() {
    canary(
        Canary::StopsAtFirst,
        "every_table_flip_reported",
        &named::every_table_flip_reported,
    );
}
