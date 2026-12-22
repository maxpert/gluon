//! Canaries of paged metadata: **each planted bug must fail a named test.** Compiled only with
//! the cfg `gluon_canary`; a planted bug applies to the planting thread only
//! (`meta_util::Planted` carries it to the threads a test spawns):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   cargo test -p gluon-storage --release --test meta_canary
//! ```
//!
//! For each canary each named test runs twice on this thread: with nothing
//! planted it must pass, and with the bug planted it must fail (panic).
//!
//! | Planted bug (`page::Canary`) | Named tests |
//! |---|---|
//! | `ShellReloadsRegion`: a shell get loads the whole region | `two_x_warm_reads_no_region` |
//! | `PromotionEvicts`: a promotion may evict | `a_promotion_never_evicts` |
//! | `FilterMissIsAbsent`: a filter page not cached counts as absent | `two_x_cache_off_matches_the_model` |
//! | `DescentSkipsSeparator`: the descent does not check that a separator is its child's last entry | `forged_separators_through_a_shell` |
//! | `DescentSkipsLowerBound`: the descent does not check that a page's first entry is after the separator before it | `forged_lower_bounds_through_a_shell` |
//! | `SuccessorSkipsOrder`: the step to the next index page skips `order_across` | `forged_successor_through_a_shell` |
//! | `MetaAdmittedNormal`: metadata pages admitted `Normal` | `shell_pages_are_cached_as_meta` (see below) |
//! | `ShellChargeOmitsRoot`: the shell charge omits the root frame | `charges_are_exact` |
//!
//! `MetaAdmittedNormal`: a test of the reads per get would not do. On these fixtures the metadata
//! pages are hit so often that `Normal` pages may well survive, so it may pass with the bug. The
//! named test observes the admission itself: the `Meta` charge is the pages read.
//!
//! `SuccessorSkipsOrder`: the forged seq on the successor's first entry may be caught first by
//! the check of the key page against its level 0 separator (that entry is one), so the named test
//! also clears the successor's `CONT_PREV`, which only `order_across` checks, on the step to the
//! next index page.

#![cfg(gluon_canary)]

mod g1_util;
mod g2_util;
mod g3a_util;
mod meta_util;

#[path = "meta_util/forge.rs"]
mod forge;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary::{self as page, Canary};

use meta_util::{named, panic_text};

fn passes(f: &dyn Fn()) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(()) => Ok(()),
        Err(e) => Err(panic_text(e.as_ref())),
    }
}

#[track_caller]
fn canary(b: Canary, name: &str, f: &dyn Fn()) {
    page::plant(None);
    if let Err(e) = passes(f) {
        panic!("{name}: must pass with nothing planted, failed: {e}");
    }
    page::plant(Some(b));
    let got = passes(f);
    page::plant(None);
    assert!(
        got.is_err(),
        "canary {b:?}: the planted bug must fail {name}, but it passed"
    );
}

#[test]
fn canary_shell_reloads_region() {
    canary(
        Canary::ShellReloadsRegion,
        "two_x_warm_reads_no_region",
        &named::reads_2x_warm,
    );
}

#[test]
fn canary_promotion_evicts() {
    canary(
        Canary::PromotionEvicts,
        "a_promotion_never_evicts",
        &named::promotion_never_evicts,
    );
}

#[test]
fn canary_filter_miss_is_absent() {
    canary(
        Canary::FilterMissIsAbsent,
        "two_x_cache_off_matches_the_model",
        &named::differential_2x_cache_off,
    );
}

#[test]
fn canary_descent_skips_separator() {
    canary(
        Canary::DescentSkipsSeparator,
        "forged_separators_through_a_shell",
        &|| forge::judge(forge::forged_separators(), forge::check_paged),
    );
}

#[test]
fn canary_descent_skips_lower_bound() {
    canary(
        Canary::DescentSkipsLowerBound,
        "forged_lower_bounds_through_a_shell",
        &|| forge::judge(forge::forged_lower_bounds(), forge::check_paged),
    );
}

#[test]
fn canary_successor_skips_order() {
    canary(
        Canary::SuccessorSkipsOrder,
        "forged_successor_through_a_shell",
        &|| forge::judge(forge::forged_successor(), forge::check_paged),
    );
}

#[test]
fn canary_meta_admitted_normal() {
    canary(
        Canary::MetaAdmittedNormal,
        "shell_pages_are_cached_as_meta",
        &named::shell_pages_are_cached_as_meta,
    );
}

#[test]
fn canary_shell_charge_omits_root() {
    canary(
        Canary::ShellChargeOmitsRoot,
        "charges_are_exact",
        &named::charges_exact_2x,
    );
}
