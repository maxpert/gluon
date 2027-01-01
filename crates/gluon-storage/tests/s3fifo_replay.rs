//! **The replay of the real cache.** The real `BlockCache` driven with a trace
//! as the engine drives it: get each page, and on a miss insert it `Normal` at
//! `PAGE_CHARGE`. Its timed misses must be at most the S3-FIFO model's + 1% and
//! at most 0.90 x those of CLOCK, a simpler policy.
//!
//! - **(a) YCSB C**, generated with a fixed seed: 1M keys, 600,000 Zipf 0.99
//!   gets after a pass over all pages, through an 8 MiB cache of 16 shards of
//!   121 pages.
//! - **(b) A hot set through a one-hit stream** (no randomness): one shard of
//!   121 pages; 48 hot pages warmed by 3 gets each, then 50 rounds of one get of
//!   each hot page followed by 5 pages never seen again. This case exists for
//!   the planted bug `S3fifoNeverPromotes`: on YCSB C hot pages reach main
//!   through the ghost anyway. Here a hot page's reuse distance (288 gets) is
//!   beyond the ghost's memory (about 109 keys), so only promotion keeps the
//!   hot set: the model without it misses 13,350.
//!
//! After each replay, the shards' S3-FIFO state is checked: every entry on
//! a queue, the queues' charge equal to `usage()`, and each shard's
//! entries and ghost within its capacity.
//!
//! Run: `cargo test -p gluon-storage --release --test s3fifo_replay`.

mod s3fifo_util;

use s3fifo_util::*;

/// The pinned counts are those of the models on these requests.
#[test]
fn the_models_give_the_pinned_counts() {
    let (ycsb, hot) = (ycsb_c(), hot_set_trace());
    let (c, one) = (h2h_cache(), ReplayCache::with_shards(HOT_CAPACITY, 1));
    let clock = || Clock::new(SHARD_PAGES);
    let s3 = |threshold| move || S3Fifo::new(SHARD_PAGES, threshold);
    assert_eq!(ycsb.keys.len() - ycsb.timed_from, YCSB_GETS);
    assert_eq!(model_misses(&c, &ycsb, clock), C_OLD_MISSES);
    assert_eq!(model_misses(&c, &ycsb, s3(1)), C_S3FIFO_MODEL);
    assert_eq!(model_misses(&c, &ycsb, s3(0)), C_S3FIFO_1_MODEL);
    assert_eq!(model_misses(&one, &hot, clock), HOT_OLD_MISSES);
    assert_eq!(model_misses(&one, &hot, s3(1)), HOT_S3FIFO_MODEL);
    assert_eq!(model_misses(&one, &hot, s3(0)), HOT_S3FIFO_MODEL);
}

/// The real cache on YCSB C.
#[test]
fn ycsb_c_replay_meets_the_s3fifo_model() {
    ycsb_c_case();
}

/// Case (b): a hot set kept through a stream of one-hit pages.
#[test]
fn a_hot_set_survives_a_one_hit_stream_replay() {
    hot_set_case();
}

/// The limits themselves: CLOCK's number fails both, the model's passes.
#[test]
fn the_gates_separate_today_from_the_model() {
    assert!(check_c_gate(C_OLD_MISSES).is_err());
    assert!(check_c_gate(C_S3FIFO_MODEL).is_ok());
    assert!(check_c_gate(C_S3FIFO_1_MODEL).is_ok());
    assert!(check_c_gate(C_S3FIFO_MODEL * 101 / 100 + 1).is_err());
    assert!(check_hot_gate(HOT_OLD_MISSES).is_err());
    assert!(check_hot_gate(HOT_S3FIFO_MODEL).is_ok());
    assert!(check_hot_gate(13_350).is_err(), "the canary's model");
    assert_eq!(HOT_S3FIFO_MODEL, HOT_COMPULSORY);
}
