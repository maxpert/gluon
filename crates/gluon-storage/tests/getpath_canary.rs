//! Canaries of the get path: **each planted bug must fail a named test.**
//! Compiled only with the cfg `gluon_canary`; a planted bug applies to the
//! planting thread only, and the named tests carry it to the threads they spawn
//! (`getpath_util::Planted`):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   cargo test -p gluon-storage --release --test getpath_canary
//! ```
//!
//! For each canary each named test runs twice on this thread: with nothing
//! planted it must pass, and with the bug planted it must fail (panic).
//!
//! | Planted bug | Named tests |
//! |---|---|
//! | `page::StitchDropsLastByte16`: the full check's key stitch drops byte 16 of a 16-byte key | `db_matches_the_model` |
//! | `control::GNeverSamples`: the I/O gate never samples (it never leaves Startup) | `sampling_follows_the_mode`; `engine_leaves_startup_with_exact_counts` |
//! | `control::GCountsSampledOnly`: the gate counts `ops` and `bytes` of sampled reads only | `counts_equal_the_file_system_1_thread`; `engine_leaves_startup_with_exact_counts` |
//! | `page::CacheInsertSkipsExisting`: the cache's insert skips the existing-key check | `a_key_inserted_twice_is_charged_once`; `concurrent_cold_gets_keep_the_charge_exact` |
//! | `page::VerifiedRecordedAtK1`: a page is recorded as verified after its checksum, before the full check | `forged_pages_fail_every_time` |
//! | `page::VerifiedTrustsTrailer`: a recorded trailer is trusted without computing the checksum | `a_flip_after_a_good_read_is_corruption` |
//!
//! [`a_k1_zero_key_page_is_never_trusted_on_a_fresh_table`] uses the test hook
//! `page::KeyPageK1Zero` (not a bug): on the planting thread the checksum
//! computed for a key page on the get path stands as 0, since no real page with
//! a checksum of 0 can be built. A key page whose trailer is 0 then passes the
//! checksum, and on a fresh table (nothing recorded, the column all 0) only the
//! `recorded != 0` check keeps it from the identity check.

#![cfg(gluon_canary)]

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;
mod getpath_util;

#[path = "getpath_util/gate.rs"]
mod getpath_gate_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::fs::control::canary as control;
use gluon_storage::page::canary as page;

use gluon_storage::table2::key_page_checks;

use getpath_util::named::{cache_off, expect_corruption, expect_value, key_in, v_store};
use getpath_util::{Forge, forge_somewhere, named, panic_text};

#[derive(Debug, Clone, Copy)]
enum Bug {
    Page(page::Canary),
    Control(control::Canary),
}

fn plant(b: Option<Bug>) {
    page::plant(None);
    control::plant(None);
    match b {
        Some(Bug::Page(c)) => page::plant(Some(c)),
        Some(Bug::Control(c)) => control::plant(Some(c)),
        None => {}
    }
}

fn passes(f: &dyn Fn()) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(()) => Ok(()),
        Err(e) => Err(panic_text(e.as_ref())),
    }
}

#[track_caller]
fn canary(b: Bug, name: &str, f: &dyn Fn()) {
    plant(None);
    if let Err(e) = passes(f) {
        panic!("{name}: must pass with nothing planted, failed: {e}");
    }
    plant(Some(b));
    let got = passes(f);
    plant(None);
    assert!(
        got.is_err(),
        "canary {b:?}: the planted bug must fail {name}, but it passed"
    );
}

const MODEL: &str = "db_matches_the_model";

fn model() {
    named::db_matches_the_model(0);
}

#[test]
fn canary_stitch_dropping_byte_16() {
    canary(
        Bug::Page(page::Canary::StitchDropsLastByte16),
        MODEL,
        &model,
    );
}

#[test]
fn canary_gate_never_sampling() {
    let b = Bug::Control(control::Canary::GNeverSamples);
    canary(
        b,
        "sampling_follows_the_mode",
        &getpath_gate_util::sampling_follows_the_mode,
    );
    canary(
        b,
        "engine_leaves_startup_with_exact_counts",
        &getpath_gate_util::engine_leaves_startup_with_exact_counts,
    );
}

#[test]
fn canary_gate_counting_sampled_ops_only() {
    let b = Bug::Control(control::Canary::GCountsSampledOnly);
    canary(
        b,
        "counts_equal_the_file_system_1_thread",
        &getpath_gate_util::counts_equal_the_file_system_1_thread,
    );
    canary(
        b,
        "engine_leaves_startup_with_exact_counts",
        &getpath_gate_util::engine_leaves_startup_with_exact_counts,
    );
}

#[test]
fn canary_cache_insert_skipping_the_existing_key_check() {
    let b = Bug::Page(page::Canary::CacheInsertSkipsExisting);
    canary(
        b,
        "a_key_inserted_twice_is_charged_once",
        &named::a_key_inserted_twice_is_charged_once,
    );
    canary(
        b,
        "concurrent_cold_gets_keep_the_charge_exact",
        &named::concurrent_cold_gets_keep_the_charge_exact,
    );
}

#[test]
fn canary_verified_recorded_at_k1() {
    canary(
        Bug::Page(page::Canary::VerifiedRecordedAtK1),
        "forged_pages_fail_every_time",
        &named::forged_pages_fail_every_time,
    );
}

#[test]
fn canary_verified_trusting_the_trailer() {
    canary(
        Bug::Page(page::Canary::VerifiedTrustsTrailer),
        "a_flip_after_a_good_read_is_corruption",
        &named::a_flip_after_a_good_read_is_corruption,
    );
}

/// The checksum at the end of a 4 KiB page: its last 8 bytes.
const TRAILER: std::ops::Range<usize> = 4_088..4_096;

/// `(full, identity)` key-page checks `f` runs on this thread, with the
/// hook `KeyPageK1Zero` planted for it alone.
fn with_k1_zero<R>(f: impl FnOnce() -> R) -> (u64, u64, R) {
    let a = key_page_checks();
    page::plant(Some(page::Canary::KeyPageK1Zero));
    let r = f();
    page::plant(None);
    let b = key_page_checks();
    (b.full - a.full, b.identity - a.identity, r)
}

/// **The `recorded != 0` check.** On a fresh table (the verified column all 0),
/// a key page whose computed checksum is 0 (the hook) and whose trailer is 0 is
/// never trusted, cache off:
///
/// - the page's own bytes with the trailer zeroed: each of three `get`s of
///   a key on it runs the full check (never identity), with the model's
///   answer;
/// - a checksum-valid separator forgery (`Forge::LastKey`) with the
///   trailer zeroed: each of three `get`s is `Corruption`, by the full
///   check.
#[test]
fn a_k1_zero_key_page_is_never_trusted_on_a_fresh_table() {
    plant(None);
    let s = v_store();
    let o = s.geo.groups() / 3;
    let p = s.key_page(o);
    let k = key_in(&s, o);
    let mut zero = s.page(p);
    zero[TRAILER].fill(0);
    let ctx = format!(
        "{}: key page {p} (group {o}), trailer 0, its checksum standing as 0",
        s.name
    );
    let (db, swap) = s.open(cache_off(), &ctx);
    swap.set_page(&s.path, p, &zero);
    for pass in 0..3 {
        let ctx = format!("{ctx}, get {pass}");
        let (full, identity, ()) = with_k1_zero(|| expect_value(&s, &db, &k, &ctx));
        assert_eq!(
            (full, identity),
            (1, 0),
            "{ctx}: (full, identity) key-page checks: a page with checksum 0 is never trusted"
        );
    }
    db.close().unwrap();

    let (o, mut bad) = forge_somewhere(&s, 5, Forge::LastKey);
    bad[TRAILER].fill(0);
    let p = s.key_page(o);
    let k = key_in(&s, o);
    let ctx = format!(
        "{}: a LastKey forgery on key page {p} (group {o}), trailer 0, its checksum standing as 0",
        s.name
    );
    let (db, swap) = s.open(cache_off(), &ctx);
    swap.set_page(&s.path, p, &bad);
    for pass in 0..3 {
        let ctx = format!("{ctx}, get {pass}");
        let (full, identity, ()) = with_k1_zero(|| expect_corruption(&db, &k, &ctx));
        assert_eq!(
            (full, identity),
            (1, 0),
            "{ctx}: (full, identity) key-page checks"
        );
    }
    db.close().unwrap();
}
