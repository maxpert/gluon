//! Slice 059 §3 test 10 (`the design notes`):
//! **planted-bug canaries**. Each planted bug
//! (`gluon_storage::verify::canary::Canary`) must fail its named test
//! (`verify_util::named`), and each named test must pass with nothing
//! planted. Compiled only with the cfg `gluon_canary`; a planted bug
//! applies to the planting thread, which is the thread that calls
//! `Db::verify` (the fixture uses `Background::Inline`):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test verify_canary
//! ```
//!
//! | Canary | Planted bug | Named test |
//! |---|---|---|
//! | `SkipsRunPages` | the checker skips every run page | `run_page_flip` |
//! | `SkipsValuePages` | the checker skips the large region | `value_page_flip` |
//! | `SkipsFilterPages` | the checker skips the filter pages | `filter_flip` |
//! | `SkipsIndexPages` | the checker skips index pages above level 0 | `index_flip` |
//! | `SkipsRangeDelPages` | the checker skips the range-delete section | `range_del_flip` |
//! | `SkipsWal` | the checker skips the WAL | `wal_flip` |
//! | `StopsAtFirst` | the checker stops at the first problem | `every_table_flip_reported` |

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
fn skips_run_pages() {
    canary(
        Canary::SkipsRunPages,
        "run_page_flip",
        &named::run_page_flip,
    );
}

#[test]
fn skips_value_pages() {
    canary(
        Canary::SkipsValuePages,
        "value_page_flip",
        &named::value_page_flip,
    );
}

#[test]
fn skips_filter_pages() {
    canary(Canary::SkipsFilterPages, "filter_flip", &named::filter_flip);
}

#[test]
fn skips_index_pages() {
    canary(Canary::SkipsIndexPages, "index_flip", &named::index_flip);
}

#[test]
fn skips_range_del_pages() {
    canary(
        Canary::SkipsRangeDelPages,
        "range_del_flip",
        &named::range_del_flip,
    );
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
