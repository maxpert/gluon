//! Slice 054, acceptance 6 (canary): **`ArenaDoubleHandout` (a slot is
//! returned twice) must fail acceptance 1's concurrency case.** Compiled
//! only with the cfg `gluon_canary`:
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-sys --release --test wired_frames_canary
//! ```
//!
//! `gluon-sys` has no canary enum; the bug is planted per arena through
//! `WiredFrames::plant_double_handout` (a `gluon_canary`-only hook). The
//! engine's canary of the same name (`page::Canary::ArenaDoubleHandout`)
//! plants it on the engine's arena (`gluon-storage`'s
//! `tests/wired_frames_canary.rs`).
//!
//! The named test runs twice: with nothing planted it must pass, with the
//! bug planted it must fail (panic).

#![cfg(gluon_canary)]

mod wired_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use wired_util::{panic_text, seeds};

fn case(seed: u64, plant: bool) {
    wired_util::concurrency_case(seed, 48, true, 8, 8, 10_000, &|a| {
        if plant {
            a.plant_double_handout(true);
        }
    });
}

#[test]
fn arena_double_handout_fails_the_concurrency_case() {
    for seed in seeds(4) {
        if let Err(e) = catch_unwind(AssertUnwindSafe(|| case(seed, false))) {
            panic!(
                "seed {seed}: the concurrency case must pass with nothing planted, failed: {}",
                panic_text(e.as_ref())
            );
        }
        let r = catch_unwind(AssertUnwindSafe(|| case(seed, true)));
        assert!(
            r.is_err(),
            "seed {seed}: the concurrency case passed with ArenaDoubleHandout planted"
        );
    }
}
