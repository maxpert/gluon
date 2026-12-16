//! Slice 054, acceptance 6 (canary), engine side: **each planted bug must
//! fail a named test.** Compiled only with the cfg `gluon_canary`; a
//! planted bug applies to the planting thread only, and the named tests
//! carry it to the threads they spawn (`wired_util::on_threads`):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test wired_frames_canary
//! ```
//!
//! | Planted bug | Named tests |
//! |---|---|
//! | `page::ArenaDoubleHandout`: a frame given back to the arena goes onto its free list twice | `reads_through_recycled_arena_frames_match_the_model`; `concurrent_reads_through_arena_frames_match_the_model` |
//!
//! `gluon-sys` has no canary enum, so the canary is `page::Canary`'s; the
//! engine plants it on its arena through the `gluon_canary`-only hook
//! `gluon_sys::WiredFrames::plant_double_handout`, which `gluon-sys`'s own
//! `tests/wired_frames_canary.rs` plants directly on acceptance 1's
//! concurrency case.

#![cfg(gluon_canary)]

mod g3c_util;
mod g3d_util;
mod g4_util;
mod wired_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary::{Canary, plant};

use g3c_util::panic_text;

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
fn canary_arena_double_handout() {
    canary(
        Canary::ArenaDoubleHandout,
        "reads_through_recycled_arena_frames_match_the_model",
        &|| wired_util::recycled_reads_case(0),
    );
    canary(
        Canary::ArenaDoubleHandout,
        "concurrent_reads_through_arena_frames_match_the_model",
        &|| wired_util::concurrent_reads_case(0),
    );
}
