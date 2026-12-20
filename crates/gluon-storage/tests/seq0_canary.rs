//! Slice 060 §4.5 (`the design notes`):
//! **canaries**. Each planted bug must fail its named test, and each named
//! test must pass with nothing planted. Compiled only with the cfg
//! `gluon_canary`. A planted bug applies to the planting thread: every
//! named test runs its store (`Background::Inline`), its fill and its
//! kernels on this thread.
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test seq0_canary
//! ```
//!
//! | Canary | Planted bug | Named test |
//! |---|---|---|
//! | `page::Seq0AboveOldest` | zeroes a version above `oldest` | 4.1.2 (`seq0_util/cases::one_snapshot_held`) |
//! | `page::Seq0NotBottom` | zeroes when `bottom` is false | 4.1.3 (`cases::not_the_bottom`) |
//! | `page::Seq0Tombstone` | zeroes a kept tombstone | 4.1.5 (`cases::kept_tombstone_keeps_its_seq`) |
//! | `page::Seq0KeepsFloor` | keeps the fragment floor at the bottom while zeroing (PA bug 1) | 4.1.6 (`cases::range_i` .. `range_iv`) |
//! | `entry_cache::Seq0FillsZero` | the fill keeps `vseq` = 0 | 4.2.3 (`seq0_util/race::stalled_reader`) and 4.1.7 (`cases::fill_of_a_zeroed_version`) |
//! | `page::Seq0IgnoresOption` | zeroes at the bottom although `lean_pages` is false (drops Z0) | `lean_off_identity`'s engine case (`seq0_util/identity`) |
//! | `gluon_simd::page::NoVendKernelReadsHeader` | K17 scalar reads `page[0..2n]` when `vend_off` = 0 | `novend_kernels` (`gluon-simd/tests/novend_util`) |
//! | `page::NoVendIgnoresHeap` | the parser accepts `NO_VEND` with `vheap_len` > 0 | `novend_page`'s `hostile_no_vend_with_a_value_heap` (`novend_page_util`) |
//!
//! Red at the red commit: every named test fails with nothing planted
//! (the slice is not implemented), which each canary reports as "must pass
//! with nothing planted".

#![cfg(gluon_canary)]

mod bg_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod novend_page_util;
mod seq0_util;

#[path = "../../gluon-simd/tests/novend_util/mod.rs"]
mod novend_util;
#[path = "seq0_util/race.rs"]
mod race;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::entry_cache::canary as ec;
use gluon_storage::page::canary as pc;
use seq0_util::{cases, identity};

fn passes(f: &dyn Fn()) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(()) => Ok(()),
        Err(e) => Err(bg_util::panic_text(e.as_ref())),
    }
}

/// `f` passes with nothing planted (`plant(false)`) and fails with the
/// bug planted (`plant(true)`).
#[track_caller]
fn canary(what: &str, name: &str, plant: &dyn Fn(bool), f: &dyn Fn()) {
    plant(false);
    if let Err(e) = passes(f) {
        panic!("{name}: must pass with nothing planted, failed: {e}");
    }
    plant(true);
    let r = passes(f);
    plant(false);
    match r {
        Err(e) => eprintln!("{what} caught by {name}: {e}"),
        Ok(()) => panic!("{what}: {name} passed with the bug planted"),
    }
}

fn page(c: pc::Canary) -> impl Fn(bool) {
    move |on| pc::plant(on.then_some(c))
}

#[test]
fn seq0_above_oldest() {
    canary(
        "Seq0AboveOldest",
        "4.1.2 one_snapshot_held",
        &page(pc::Canary::Seq0AboveOldest),
        &cases::one_snapshot_held,
    );
}

#[test]
fn seq0_not_bottom() {
    canary(
        "Seq0NotBottom",
        "4.1.3 not_the_bottom",
        &page(pc::Canary::Seq0NotBottom),
        &cases::not_the_bottom,
    );
}

#[test]
fn seq0_tombstone() {
    canary(
        "Seq0Tombstone",
        "4.1.5 kept_tombstone_keeps_its_seq",
        &page(pc::Canary::Seq0Tombstone),
        &cases::kept_tombstone_keeps_its_seq,
    );
}

#[test]
fn seq0_keeps_floor() {
    canary(
        "Seq0KeepsFloor",
        "4.1.6 (i)-(iv)",
        &page(pc::Canary::Seq0KeepsFloor),
        &|| {
            cases::range_i();
            cases::range_ii();
            cases::range_iii();
            cases::range_iv();
        },
    );
}

fn fills_zero(on: bool) {
    ec::plant(on.then_some(ec::Canary::Seq0FillsZero));
}

#[test]
fn seq0_fills_zero_fails_the_stalled_reader() {
    canary(
        "Seq0FillsZero",
        "4.2.3 stalled_reader",
        &fills_zero,
        &race::stalled_reader,
    );
}

#[test]
fn seq0_fills_zero_fails_the_fill_check() {
    canary(
        "Seq0FillsZero",
        "4.1.7 fill_of_a_zeroed_version",
        &fills_zero,
        &cases::fill_of_a_zeroed_version,
    );
}

#[test]
fn seq0_ignores_option() {
    canary(
        "Seq0IgnoresOption",
        "lean_off_identity engine_tables_equal_main_with_lean_off",
        &page(pc::Canary::Seq0IgnoresOption),
        &identity::engine_identity_with_lean_off,
    );
}

#[test]
fn no_vend_kernel_reads_header() {
    use gluon_simd::page::canary as sc;
    canary(
        "NoVendKernelReadsHeader",
        "novend_kernels",
        &|on| sc::plant(on.then_some(sc::Canary::NoVendKernelReadsHeader)),
        &|| {
            novend_util::k17_without_a_column_matches_the_spec();
            novend_util::absent_column_equals_a_zero_column();
        },
    );
}

#[test]
fn no_vend_ignores_heap() {
    canary(
        "NoVendIgnoresHeap",
        "novend_page hostile_no_vend_with_a_value_heap",
        &page(pc::Canary::NoVendIgnoresHeap),
        &novend_page_util::hostile_no_vend_with_a_value_heap,
    );
}
