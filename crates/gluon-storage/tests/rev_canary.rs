//! Slice 048b, acceptance §4.8: **canaries**. Each planted bug must fail a
//! named test. Compiled only with the cfg `gluon_canary`; a planted bug
//! applies to the planting thread (every scenario here runs its engine
//! work on that thread: `Background::Inline`, or the table level
//! directly):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test rev_canary
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --lib memtable::rev_tests::canary
//! ```
//!
//! For each canary the named scenario runs twice on this thread: with
//! nothing planted it must pass, with the bug planted it must fail.
//!
//! | Planted bug (`page::canary::Canary`) | Named scenario |
//! |---|---|
//! | `RevKeepsOldest`: the resolver keeps the oldest visible version | `rev_util::named::newest_visible_version_wins` |
//! | `RevIgnoresContPrev`: a key is decided at a key-page boundary without the previous page | `rev_util/pages.rs::versions_cross_key_pages` |
//! | `RevMergeIgnoresSeq`: the reverse merge orders equal keys by source alone | `rev_util::named::versions_in_three_sources` |
//! | `RevSwitchNoSkip`: a direction switch does not skip the current key | `rev_util::named::switch_moves_one_key` |
//! | `RevSpanStartsAtGroup`: the reverse span read starts at the needed group | `rev_util/table.rs::reverse_reads_end_at_the_needed_group` |
//! | `RevSkipsContCheck`: the reverse walk skips the `CONT_NEXT` = `CONT_PREV` check | `rev_util/table.rs::reverse_cont_next_cleared_is_corruption` |
//!
//! `MemRevInclusive` (the reverse memtable refill restarts at its position
//! inclusive, so the cursor yields the boundary entry twice) has no case
//! here: `DbIter`'s saved-entry resolver collapses the duplicate, so no
//! correct `DbIter` shows it. It is caught at the cursor by the lib test
//! `memtable::rev_tests::canary_mem_rev_inclusive`;
//! `rev_util::named::memtable_reverse_walk_across_refills` stays as a plain
//! correctness test of the walk.

#![cfg(gluon_canary)]

mod bg_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod g3c_util;
mod g3d_util;
mod iter_util;
#[path = "rev_util/pages.rs"]
mod rev_pages_util;
#[path = "rev_util/table.rs"]
mod rev_table_util;
mod rev_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary::{self, Canary};

use bg_util::panic_text;
use rev_util::named;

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
fn rev_keeps_oldest() {
    canary(
        Canary::RevKeepsOldest,
        "newest_visible_version_wins",
        &named::newest_visible_version_wins,
    );
}

#[test]
fn rev_ignores_cont_prev() {
    canary(
        Canary::RevIgnoresContPrev,
        "versions_cross_key_pages",
        &rev_pages_util::versions_cross_key_pages,
    );
}

#[test]
fn rev_merge_ignores_seq() {
    canary(
        Canary::RevMergeIgnoresSeq,
        "versions_in_three_sources",
        &named::versions_in_three_sources,
    );
}

#[test]
fn rev_switch_no_skip() {
    canary(
        Canary::RevSwitchNoSkip,
        "switch_moves_one_key",
        &named::switch_moves_one_key,
    );
}

#[test]
fn rev_span_starts_at_group() {
    canary(
        Canary::RevSpanStartsAtGroup,
        "reverse_reads_end_at_the_needed_group",
        &rev_table_util::reverse_reads_end_at_the_needed_group,
    );
}

#[test]
fn rev_skips_cont_check() {
    canary(
        Canary::RevSkipsContCheck,
        "reverse_cont_next_cleared_is_corruption",
        &rev_table_util::reverse_cont_next_cleared_is_corruption,
    );
}
