//! Slice 055, acceptance 1: **the replay of the real cache.** The real
//! `BlockCache` (the new policy) driven with a trace as the engine drives
//! it: get each page, and on a miss insert it `Normal` at `PAGE_CHARGE`.
//!
//! - **(a) The recorded YCSB C trace** (`s3fifo_util/ycsb-c-1m-8m.gets`,
//!   1.26 MB): the h2h YCSB C cell's own trace at full scale, 1M keys,
//!   600,000 gets after a warm-up scan, through the h2h cache (8 MiB, 16
//!   shards of 121 pages). Gates (slice §4.1): timed misses at most the
//!   `cache_replay` `s3fifo` model's 267,601 + 1% (270,277), and at most
//!   0.90 × today's 306,312 (275,680). The model gap here is -12.64%, the
//!   slice's own number; no smaller-scale stand-in was needed (2 bytes a
//!   get fit the full trace under 2 MB).
//! - **(b) A hot set through a one-hit stream** (generated, no
//!   randomness): one shard of 121 pages; 48 hot pages warmed by 3 gets
//!   each, then 50 rounds of one get of each hot page followed by 5 pages
//!   never seen again. Gates: at most the model's 12,000 (the one-hit
//!   pages alone, compulsory) + 1% (12,120), and at most 0.90 × today's
//!   14,365 (12,928). This case
//!   exists for the canary: on the YCSB C trace, removing promotion out of
//!   the small FIFO (`S3fifoNeverPromotes`) costs nothing measurable (the
//!   ported model gives 267,843 misses, within 0.1% of `s3fifo` and below
//!   `s3fifo-1`; on the 300,000-op B and D traces +0.2% and +0.8%), because
//!   hot pages reach main through the ghost anyway. Here a hot page's
//!   reuse distance (288 gets) is beyond the ghost's memory (about 109
//!   keys), so only promotion keeps the hot set: the model without it
//!   misses 13,350.
//!
//! The ghost's charge shrinks each shard's data room (slice §2.3); the
//! model does not charge it. At 120 pages a shard (one page less) the
//! `s3fifo` model misses 268,060 on (a), +0.17%, inside the 1% allowance.
//!
//! After each replay, the shards' S3-FIFO state is checked: every entry on
//! a queue, the queues' charge equal to `usage()`, and each shard's
//! entries and ghost within its capacity.
//!
//! Red on `main`: (a) and (b) fail their gates (CLOCK's misses); the state
//! checks after them are `todo!` stubs.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test s3fifo_replay`.

mod s3fifo_util;

use s3fifo_util::*;

/// The fixture is the trace the constants were calibrated on.
#[test]
fn the_ycsb_c_fixture_is_the_calibrated_trace() {
    let h = xxhash_rust::xxh3::xxh3_64(YCSB_C);
    assert_eq!(
        h, YCSB_C_XXH3,
        "the fixture changed (xxh3 {h:#018x}): recalibrate the constants with cache_replay"
    );
    let t = ycsb_c();
    assert_eq!(t.timed_from, 31_495, "warm-up gets (the scan)");
    assert_eq!(t.keys.len() - t.timed_from, 600_000, "timed gets");
}

/// Test 1 (a): the real cache on the recorded YCSB C trace.
#[test]
fn ycsb_c_replay_meets_the_s3fifo_model() {
    ycsb_c_case();
}

/// Test 1 (b): a hot set kept through a stream of one-hit pages.
#[test]
fn a_hot_set_survives_a_one_hit_stream_replay() {
    hot_set_case();
}

/// The gates themselves: today's number fails both, the model's passes.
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
