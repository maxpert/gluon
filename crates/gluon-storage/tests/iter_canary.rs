//! Slice 048a, acceptance §6.7: **canaries**. Each planted bug must fail a
//! named test. Compiled only with the cfg `gluon_canary`; a planted bug
//! applies to the planting thread, and `iter_util::within` carries it to
//! the thread it spawns (the scenarios run in `Inline` or `Manual`, so the
//! engine's work runs on that thread):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test iter_canary
//! ```
//!
//! For each canary the named scenario runs twice on this thread: with
//! nothing planted it must pass, with the bug planted it must fail
//! (panic, a hang guard's included).
//!
//! | Planted bug | Named scenario (`iter_util::named`) |
//! |---|---|
//! | `IterIgnoresSnapshot`: resolution takes the newest version | `snapshot_iterator_sees_old_values` |
//! | `IterTombstoneAdvances`: a visible tombstone advances (an older version reappears) | `tombstones_are_hidden` |
//! | `IterUpperInclusive`: `upper_bound` is inclusive | `upper_bound_is_exclusive` |
//! | `PurgeIgnoresWeak`: the purge deletes a held input | `purge_keeps_inputs_a_live_holder_pins` (`Manual`, an iterator) |
//! | `DeferBeforeEditSynced`: deferral starts before the edit is synced | `every_cut_point_of_a_deferred_purge` (an iterator) |
//! | `RetireSkipped`: a flush does not retire the memtable | `writer_never_waits_on_a_held_memtable` (`Inline`, an iterator: the hang guard) |
//! | `RetireKeepsMemtableCharge`: `retire` does not release the memtables counter | `flush_moves_the_held_memtable_charge` (`Inline`, an iterator) |

#![cfg(gluon_canary)]

mod bg_util;
mod iter_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::db::Background;
use gluon_storage::page::canary::{self, Canary};

use bg_util::panic_text;
use iter_util::{PinKind, named};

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
fn iter_ignores_snapshot() {
    canary(
        Canary::IterIgnoresSnapshot,
        "snapshot_iterator_sees_old_values",
        &named::snapshot_iterator_sees_old_values,
    );
}

#[test]
fn iter_tombstone_advances() {
    canary(
        Canary::IterTombstoneAdvances,
        "tombstones_are_hidden",
        &named::tombstones_are_hidden,
    );
}

#[test]
fn iter_upper_inclusive() {
    canary(
        Canary::IterUpperInclusive,
        "upper_bound_is_exclusive",
        &named::upper_bound_is_exclusive,
    );
}

#[test]
fn purge_ignores_weak() {
    canary(
        Canary::PurgeIgnoresWeak,
        "purge_keeps_inputs_a_live_holder_pins",
        &|| named::purge_keeps_inputs_a_live_holder_pins(Background::Manual, PinKind::Iter),
    );
}

#[test]
fn defer_before_edit_synced() {
    canary(
        Canary::DeferBeforeEditSynced,
        "every_cut_point_of_a_deferred_purge",
        &|| named::every_cut_point_of_a_deferred_purge(PinKind::Iter),
    );
}

#[test]
fn retire_skipped() {
    canary(
        Canary::RetireSkipped,
        "writer_never_waits_on_a_held_memtable",
        &|| named::writer_never_waits_on_a_held_memtable(Background::Inline, PinKind::Iter),
    );
}

#[test]
fn retire_keeps_memtable_charge() {
    canary(
        Canary::RetireKeepsMemtableCharge,
        "flush_moves_the_held_memtable_charge",
        &|| named::flush_moves_the_held_memtable_charge(Background::Inline, PinKind::Iter),
    );
}
