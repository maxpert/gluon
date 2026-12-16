//! Slice 055, acceptance 5 (memory budget): **the ghost is charged.**
//! "The ghost's memory is charged to the cache (it is keys only, about
//! 16 B each), so data capacity shrinks by the ghost's bytes" (§2.3).
//!
//! Read through `BlockCache::s3fifo_stats(shard)`: its `ghost_bytes` is
//! what the ghost is charged against the shard. Asserted at every step:
//!
//! - each shard's entries' charge plus `ghost_bytes` is at most the
//!   shard's capacity (the data room shrinks by the ghost's bytes);
//! - `ghost_bytes` is at least 16 B a key held, and at most 64 B a key
//!   (keys only: the ghost's own structure, not pages), plus a fixed
//!   part of at most 1% of the shard if the implementation reserves room
//!   up front;
//! - `usage()` stays the entries' charge (`entries() × charge`, as every
//!   existing cache test reads it), and the queues' charges add up to it;
//! - the ghost does not waste room: a shard holds at least
//!   `(capacity - ghost_bytes) / charge - 1` entries once full.
//!
//! The sharpest case: a shard of exactly 10 entries' charge holds at most 9
//! once the ghost holds a key.
//!
//! `memory_budget_bound`, `cache_sized_charge` and `table_cache_metadata`
//! (§4.5) are existing targets, run unchanged.
//!
//! Not covered here: that the ghost of the engine's sized page cache
//! (`BlockCache::for_pages`) allocates nothing per insert. Its values,
//! `CachedPage`s, cannot be made outside the crate; the engine's allocation
//! tests and `cache.rs`'s own `a_sized_cache_does_not_grow_*` unit tests
//! are where that shows.
//!
//! Seeds: `GLUON_S3FIFO_SEEDS` (default 2), `GLUON_S3FIFO_SEED=n` replays
//! one; failures name the seed.
//!
//! Red on `main`: `s3fifo_stats` is a `todo!` stub.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test s3fifo_memory`.

use std::env;
use std::sync::Arc;

use gluon_storage::cache::{BlockCache, ENTRY_OVERHEAD, PAGE_CHARGE, Priority};
use gluon_storage::fs::SimRng;

type Cache = BlockCache<u64>;

const LEN: u64 = PAGE_CHARGE;
const C: u64 = LEN + ENTRY_OVERHEAD;

fn seeds() -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_S3FIFO_SEED") {
        return vec![s.trim().parse().expect("GLUON_S3FIFO_SEED must be a u64")];
    }
    let n = env::var("GLUON_S3FIFO_SEEDS")
        .ok()
        .map(|s| {
            s.trim()
                .parse::<u64>()
                .expect("GLUON_S3FIFO_SEEDS must be a u64")
        })
        .unwrap_or(2);
    (0..n).collect()
}

fn put(c: &Cache, f: u64, i: u64) {
    c.insert_with(f, i, Arc::new(f << 32 | i), LEN, Priority::Normal);
}

/// The invariants above, on every shard; with only `Normal` entries of
/// charge `C` held.
fn check(c: &Cache, ctx: &str) {
    let cap = c.shard_capacity();
    let (mut entries, mut bytes) = (0u64, 0u64);
    for s in 0..c.shards() {
        let st = c.s3fifo_stats(s);
        let data = st.small_bytes + st.main_bytes;
        let n = st.small_entries + st.main_entries;
        assert_eq!(data, n * C, "{ctx}: shard {s}: queue charges: {st:?}");
        assert!(
            data + st.ghost_bytes <= cap,
            "{ctx}: shard {s}: entries {data} B + ghost {} B above the shard's {cap} B: {st:?}",
            st.ghost_bytes
        );
        assert!(
            st.ghost_bytes >= 16 * st.ghost_entries,
            "{ctx}: shard {s}: {} ghost keys charged {} B: {st:?}",
            st.ghost_entries,
            st.ghost_bytes
        );
        assert!(
            st.ghost_bytes <= 64 * st.ghost_entries + cap / 100,
            "{ctx}: shard {s}: {} ghost keys charged {} B, more than keys: {st:?}",
            st.ghost_entries,
            st.ghost_bytes
        );
        entries += n;
        bytes += data;
    }
    assert_eq!(entries, c.entries(), "{ctx}: entries on the queues");
    assert_eq!(bytes, c.usage(), "{ctx}: the queues' charge is usage()");
    assert_eq!(c.usage(), c.entries() * C, "{ctx}: usage() is the entries'");
}

/// A shard of exactly 10 entries' charge: once the ghost holds a key, it
/// holds at most 9 entries.
#[test]
fn a_shard_of_exactly_10_entries_holds_9_beside_the_ghost() {
    let c = Cache::with_shares(10 * C, 1, 100, 50);
    for k in 0..10 {
        put(&c, 1, k);
        check(&c, &format!("insert {k}"));
    }
    for k in 10..100 {
        put(&c, 1, k);
        let ctx = format!("insert {k}");
        check(&c, &ctx);
        let st = c.s3fifo_stats(0);
        assert!(st.ghost_entries > 0, "{ctx}: the ghost is empty: {st:?}");
        assert!(
            c.entries() <= 9,
            "{ctx}: {} entries of {C} B beside a ghost of {} B in {} B",
            c.entries(),
            st.ghost_bytes,
            c.capacity()
        );
        assert!(
            c.s3fifo_place(1, k).is_some(),
            "{ctx}: the new entry was not admitted"
        );
    }
}

/// The h2h cache (8 MiB, 16 shards of 121 pages), churned by skewed gets
/// and inserts on misses (some keys hit, most evicted): the invariants
/// hold throughout, and each full shard uses the room the ghost leaves.
#[test]
fn the_h2h_cache_charges_its_ghosts_under_churn() {
    for seed in seeds() {
        let ctx = format!("seed {seed} (replay with GLUON_S3FIFO_SEED={seed})");
        let c = Cache::with_shares(8 << 20, 16, 100, 50);
        let mut rng = SimRng::new(seed ^ 0x0055_6E05);
        let keys = 8 * 1_936u64;
        for op in 0..100_000u64 {
            // Skewed: the minimum of three uniform draws.
            let k = rng.below(keys).min(rng.below(keys)).min(rng.below(keys));
            let (f, i) = (k % 3, k << 2);
            if c.get(f, i).is_none() {
                put(&c, f, i);
            }
            if op % 5_000 == 0 {
                check(&c, &format!("{ctx}: op {op}"));
            }
        }
        check(&c, &format!("{ctx}: after the churn"));
        let cap = c.shard_capacity();
        for s in 0..c.shards() {
            let st = c.s3fifo_stats(s);
            let n = st.small_entries + st.main_entries;
            let room = (cap - st.ghost_bytes) / C;
            assert!(
                n + 1 >= room,
                "{ctx}: shard {s} holds {n} entries; {room} fit beside the ghost: {st:?}"
            );
            assert!(
                st.ghost_entries > 0,
                "{ctx}: shard {s}: no ghost key: {st:?}"
            );
        }
    }
}

/// Edge sizes: a shard too small for one entry caches nothing and charges
/// no ghost beyond its capacity; capacity 0 likewise.
#[test]
fn caches_too_small_for_an_entry_hold_nothing() {
    for cap in [0, C - 1] {
        let c = Cache::with_shares(cap, 1, 100, 50);
        for k in 0..20 {
            put(&c, 1, k);
            assert_eq!(c.entries(), 0, "capacity {cap}: insert {k} was kept");
        }
        if cap > 0 {
            let st = c.s3fifo_stats(0);
            assert!(st.ghost_bytes <= cap, "capacity {cap}: {st:?}");
            assert_eq!(
                st.small_entries + st.main_entries,
                0,
                "capacity {cap}: {st:?}"
            );
        }
    }
}
