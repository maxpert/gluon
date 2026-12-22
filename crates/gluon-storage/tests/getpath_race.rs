//! **The memtable under a race of puts and gets**, and the cache charge under
//! concurrent admission.
//!
//! - [`memtable_race`]: 1 writer with a memtable switch every 100 puts (so
//!   the empty-memtable path is hit at each boundary) and 8 readers; every
//!   get started after a put's acknowledgement sees it, the writer's own
//!   read-back included, and every snapshot get sees exactly the keys its
//!   seq covers. Seeds: `GLUON_GETPATH_SEEDS` (default 2), replay one with
//!   `GLUON_GETPATH_SEED`; puts per seed `GLUON_GETPATH_PUTS` (default
//!   20,000).
//! - [`a_key_inserted_twice_is_charged_once`],
//!   [`concurrent_cold_gets_keep_the_charge_exact`]: the single
//!   `Arc::get_mut` on admission keeps the existing-key check: a key
//!   inserted twice is charged once, and 8 threads missing on the same
//!   pages keep the charge exact.
//!
//! The canary `CacheInsertSkipsExisting` must fail the two cache tests.
//!
//! Run: `cargo test -p gluon-storage --release --test getpath_race`.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;
mod getpath_util;

use getpath_util::{knob, named, seeds};

#[test]
fn memtable_race() {
    let puts = knob("GLUON_GETPATH_PUTS", 20_000);
    for seed in seeds(2) {
        named::memtable_race(seed, puts);
    }
}

#[test]
fn a_key_inserted_twice_is_charged_once() {
    named::a_key_inserted_twice_is_charged_once();
}

#[test]
fn concurrent_cold_gets_keep_the_charge_exact() {
    named::concurrent_cold_gets_keep_the_charge_exact();
}
