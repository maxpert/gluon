//! Slice 055, acceptance 6 (canary): **the planted bug must fail test 1.**
//! Compiled only with the cfg `gluon_canary`; a planted bug applies to the
//! planting thread only, and the cases below run on it (the replay is
//! single-threaded):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test s3fifo_canary
//! ```
//!
//! | Planted bug | Named tests |
//! |---|---|
//! | `page::S3fifoNeverPromotes`: small never moves an entry to main | `s3fifo_replay::a_hot_set_survives_a_one_hit_stream_replay` (test 1 (b)); `s3fifo_policy::a_hit_entry_moves_from_small_to_main` |
//!
//! Not named: `s3fifo_replay::ycsb_c_replay_meets_the_s3fifo_model` (test
//! 1 (a)). On the YCSB C trace the model without promotion misses 267,843,
//! within 0.1% of the `s3fifo` model's 267,601 and inside its gate, so the
//! bug may pass it (`s3fifo_replay.rs` explains why; that is why test 1
//! has case (b)).

#![cfg(gluon_canary)]

mod s3fifo_util;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use gluon_storage::cache::{BlockCache, ENTRY_OVERHEAD, PAGE_CHARGE, Priority, S3Queue};
use gluon_storage::page::canary::{Canary, plant};

use s3fifo_util::panic_text;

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

/// `s3fifo_policy::a_hit_entry_moves_from_small_to_main`, as a case.
fn promotion_case() {
    const C: u64 = PAGE_CHARGE + ENTRY_OVERHEAD;
    let c: BlockCache<u64> = BlockCache::with_shares(20 * C + C / 2, 1, 100, 50);
    c.insert_with(1, 0, Arc::new(0), PAGE_CHARGE, Priority::Normal);
    assert!(c.get(1, 0).is_some());
    for k in 0..200 {
        c.insert_with(2, k, Arc::new(k), PAGE_CHARGE, Priority::Normal);
        match c.s3fifo_place(1, 0) {
            Some((S3Queue::Main, _)) => return,
            Some((S3Queue::Small, _)) => {}
            None => panic!("the entry hit on small was evicted after fresh key {k}"),
        }
    }
    panic!("the entry hit on small never moved to main");
}

#[test]
fn canary_s3fifo_never_promotes() {
    canary(
        Canary::S3fifoNeverPromotes,
        "a_hot_set_survives_a_one_hit_stream_replay",
        &s3fifo_util::hot_set_case,
    );
    canary(
        Canary::S3fifoNeverPromotes,
        "a_hit_entry_moves_from_small_to_main",
        &promotion_case,
    );
}
