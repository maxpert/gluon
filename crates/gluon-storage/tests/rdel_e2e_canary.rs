//! Slice 049d §4.9 (`the design notes`):
//! **canaries**. Each planted bug (`page::canary::Canary`) must fail its
//! named test, and each named test must pass with nothing planted.
//! Compiled only with the cfg `gluon_canary`. A planted bug applies to the
//! planting thread: every named test runs its store on this thread
//! (`Background::Inline` or `Manual`), and the threads a test spawns (the
//! entry cache's parked reader and writer, the watchdog) carry the
//! planted bug with them (`rdel_e2e_util::ec::spawn`).
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test rdel_e2e_canary
//! ```
//!
//! | Canary | Planted bug | Named test |
//! |---|---|---|
//! | `EpochAfterPublish` | the epoch is stored after `visible` | `filler_parked_across_range_delete` (`rdel_e2e_util::ec`) |
//! | `ProbeIgnoresEpoch` | the probe skips the epoch test | `probe_refuses_entries_filled_before` (`ec`) |
//! | `CoverAfterFilter` | a source's tombstones are skipped when its filter rejects the key | `cover_before_the_filter` (`get_cases`) |
//! | `NoEarlyStopCompare` | a point version is returned without its own source's cover | `same_source` (`get_cases`) |
//! | `LevelFragsFromCursor` | a level's fragments come from its point cursor's table | `trap_cases_both_ways` (`scan_cases`) |
//! | `BoundsIgnoreFragments` | tag 8 records carry point bounds | `extended_bounds_engine` (`get_cases`) and `outputs_are_tag8_with_extended_bounds` (`carry_cases`) |
//! | `ClipDropsPiece` | a fragment spanning a cut goes only to the first output | `compaction_carries_fragments` (`carry_cases`) |
//! | `CarryDropsFragments` | `Output::record` writes `rd: None` and no section | `compaction_carries_fragments` (`carry_cases`) |
//! | `FlushPruneIgnoresSnapshot` | flush prunes every list to its newest sequence | `snapshots_keep_lists` (`carry_cases`) |
//! | `RdEngineChargeAfterDecode` | `LoadedTable::load` decodes before charging on every path | `engine_charges_before_section_decode` (`charge_cases`) |

#![cfg(gluon_canary)]

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_e2e_util;
mod rdel_fmt_util;
mod rdel_util;

#[path = "rdel_fmt_util/alloc.rs"]
mod alloc;
#[path = "rdel_e2e_util/built.rs"]
mod built;
#[path = "rdel_e2e_util/carry_cases.rs"]
mod carry_cases;
#[path = "rdel_e2e_util/charge_cases.rs"]
mod charge_cases;
#[path = "rdel_e2e_util/get_cases.rs"]
mod get_cases;
#[path = "rdel_e2e_util/scan_cases.rs"]
mod scan_cases;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary::{self, Canary};

use rdel_e2e_util::{ec, panic_text};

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
fn epoch_after_publish() {
    canary(
        Canary::EpochAfterPublish,
        "filler_parked_across_range_delete",
        &ec::filler_parked_across_range_delete,
    );
}

#[test]
fn probe_ignores_epoch() {
    canary(
        Canary::ProbeIgnoresEpoch,
        "probe_refuses_entries_filled_before",
        &ec::probe_refuses_entries_filled_before,
    );
}

#[test]
fn cover_after_filter() {
    canary(
        Canary::CoverAfterFilter,
        "cover_before_the_filter",
        &get_cases::cover_before_the_filter,
    );
}

#[test]
fn no_early_stop_compare() {
    canary(
        Canary::NoEarlyStopCompare,
        "same_source",
        &get_cases::same_source,
    );
}

#[test]
fn level_frags_from_cursor() {
    canary(
        Canary::LevelFragsFromCursor,
        "trap_cases_both_ways",
        &scan_cases::trap_cases_both_ways,
    );
}

#[test]
fn bounds_ignore_fragments() {
    canary(
        Canary::BoundsIgnoreFragments,
        "extended_bounds_engine",
        &get_cases::extended_bounds_engine,
    );
    canary(
        Canary::BoundsIgnoreFragments,
        "outputs_are_tag8_with_extended_bounds",
        &carry_cases::outputs_are_tag8_with_extended_bounds,
    );
}

#[test]
fn clip_drops_piece() {
    canary(
        Canary::ClipDropsPiece,
        "compaction_carries_fragments",
        &carry_cases::compaction_carries_fragments,
    );
}

#[test]
fn carry_drops_fragments() {
    canary(
        Canary::CarryDropsFragments,
        "compaction_carries_fragments",
        &carry_cases::compaction_carries_fragments,
    );
}

#[test]
fn flush_prune_ignores_snapshot() {
    canary(
        Canary::FlushPruneIgnoresSnapshot,
        "snapshots_keep_lists",
        &carry_cases::snapshots_keep_lists,
    );
}

#[test]
fn rd_engine_charge_after_decode() {
    canary(
        Canary::RdEngineChargeAfterDecode,
        "engine_charges_before_section_decode",
        &charge_cases::engine_charges_before_section_decode,
    );
}
