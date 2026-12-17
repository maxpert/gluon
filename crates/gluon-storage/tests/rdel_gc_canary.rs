//! Slice 049e §5.8 (`the design notes`; ruling
//! 6): **canaries**. Each planted bug (`page::canary::Canary`) must fail
//! its named test, and each named test must pass with nothing planted.
//! Compiled only with the cfg `gluon_canary`. A planted bug applies to the
//! planting thread: every named test runs its store on this thread
//! (`Background::Inline` or `Manual`).
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test rdel_gc_canary
//! ```
//!
//! | Canary | Planted bug | Named test |
//! |---|---|---|
//! | `DropWithDataBeneath` | §2.2 drops `gc` although a deeper table meets the range | `floor_kept_with_data_beneath_L2` (`rdel_gc_util/cases`) |
//! | `GcIgnoresOldest` | §2.1 drops versions covered by a sequence above `oldest` | `gc_keeps_versions_for_a_snapshot` (`cases`) |
//! | `SkipIgnoresSnapshot` | §2.4 uses the run's newest sequences, not `gc` | `skip_disabled_under_snapshot` (`cases`) |
//! | `ClipDropsPiece` (049d's) | a fragment spanning a cut goes only to the first output | `clip_keeps_both_pieces_over_data_beneath` (`cases`) and 049d's `compaction_carries_fragments` (`carry_cases`) |
//! | `GcAfterFloorDrop` | the version drop reads the post-drop list | `gc_point_tombstones_and_values` (`cases`) |
//! | `SkipIgnoresRdSeq` | §2.4 compares only `L.max_seq` | `skip_conditions` (`cases`) |

#![cfg(gluon_canary)]

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_e2e_util;
mod rdel_fmt_util;
mod rdel_gc_util;
mod rdel_util;

#[path = "rdel_e2e_util/built.rs"]
mod built;
#[path = "rdel_e2e_util/carry_cases.rs"]
mod carry_cases;
#[path = "rdel_gc_util/cases.rs"]
mod cases;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary::{self, Canary};
use rdel_e2e_util::panic_text;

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
fn drop_with_data_beneath() {
    canary(
        Canary::DropWithDataBeneath,
        "floor_kept_with_data_beneath_L2",
        &|| cases::floor_kept_with_data_beneath(2),
    );
}

#[test]
fn gc_ignores_oldest() {
    canary(
        Canary::GcIgnoresOldest,
        "gc_keeps_versions_for_a_snapshot",
        &cases::gc_keeps_versions_for_a_snapshot,
    );
}

#[test]
fn skip_ignores_snapshot() {
    canary(
        Canary::SkipIgnoresSnapshot,
        "skip_disabled_under_snapshot",
        &cases::skip_disabled_under_snapshot,
    );
}

#[test]
fn clip_drops_piece() {
    canary(
        Canary::ClipDropsPiece,
        "clip_keeps_both_pieces_over_data_beneath",
        &cases::clip_keeps_both_pieces_over_data_beneath,
    );
    canary(
        Canary::ClipDropsPiece,
        "compaction_carries_fragments",
        &carry_cases::compaction_carries_fragments,
    );
}

#[test]
fn gc_after_floor_drop() {
    canary(
        Canary::GcAfterFloorDrop,
        "gc_point_tombstones_and_values",
        &cases::gc_point_tombstones_and_values,
    );
}

#[test]
fn skip_ignores_rd_seq() {
    canary(
        Canary::SkipIgnoresRdSeq,
        "skip_conditions",
        &cases::skip_conditions,
    );
}
