//! Slice 012 (block cache), acceptance 2: unit tests of `cache::BlockCache`.
//!
//! The interface (fixed by this red commit, `src/cache.rs`):
//!
//! - `BlockCache::<V>::new(capacity)` and `with_shards(capacity, shards)`;
//! - `get(file, offset) -> Option<Arc<V>>`;
//! - `insert(file, offset, Arc<V>, len)` charging `len + ENTRY_OVERHEAD`;
//! - `usage()`, `capacity()`, `shards()`, and `shard_count(cores, capacity)`.
//!
//! Readings of the slice these tests rely on:
//!
//! - **Bound.** "The total charge never exceeds capacity, except
//!   transiently by one entry per shard on insert." Read as: while inserts
//!   are in flight, `usage <= capacity + shards * largest charge` (the
//!   8-thread test checks this); once an insert has returned and none is in
//!   flight, `usage <= capacity` (the single-threaded tests check this, so
//!   an entry larger than the capacity is not kept). Capacity 0 "caches
//!   nothing".
//! - **Usage is the charge of what is held.** With no insert in flight,
//!   `usage()` equals the sum of `len + ENTRY_OVERHEAD` over the keys `get`
//!   finds. Inserting a key that is already held does not charge it twice.
//! - **Policy.** CLOCK or LRU per shard (requirement 2). The tests check
//!   only what both guarantee, on one shard: nothing is evicted while the
//!   charge fits, a new entry is admitted, and an entry hit before every
//!   insert survives a stream of one-time inserts (at most two misses; a
//!   FIFO misses about once per capacity's worth of inserts).
//!
//! Seeds: `GLUON_CACHE_SEEDS` (default 4) and `GLUON_CACHE_SEED=n` to replay
//! one. A failure names its seed.

use std::collections::BTreeMap;
use std::env;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gluon_storage::cache::{BlockCache, ENTRY_OVERHEAD, shard_count};
use gluon_storage::fs::SimRng;

type Cache = BlockCache<Vec<u8>>;

fn seeds() -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_CACHE_SEED") {
        return vec![s.trim().parse().expect("GLUON_CACHE_SEED must be a u64")];
    }
    let n = env::var("GLUON_CACHE_SEEDS")
        .ok()
        .map(|s| {
            s.trim()
                .parse::<u64>()
                .expect("GLUON_CACHE_SEEDS must be a u64")
        })
        .unwrap_or(4);
    (0..n).collect()
}

/// A block whose bytes name its key, so a value served for the wrong key
/// is caught: `file ‖ offset` (LE), then a fill derived from both.
fn block(file: u64, offset: u64, len: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(len.max(16));
    v.extend_from_slice(&file.to_le_bytes());
    v.extend_from_slice(&offset.to_le_bytes());
    let fill = (file.wrapping_mul(31) ^ offset) as u8;
    v.resize(len.max(16), fill);
    v.truncate(len.max(16));
    v
}

fn charge(len: u64) -> u64 {
    len + ENTRY_OVERHEAD
}

/// The sum of the charges of the keys in `lens` that the cache holds.
fn resident_charge(c: &Cache, lens: &BTreeMap<(u64, u64), u64>) -> u64 {
    lens.iter()
        .filter(|((f, o), _)| c.get(*f, *o).is_some())
        .map(|(_, &l)| charge(l))
        .sum()
}

// ---------------------------------------------------------------------------
// Charge

/// Requirement 1: the per-entry overhead is a stated, real constant.
#[test]
fn entry_overhead_is_stated_and_nonzero() {
    // `black_box`: the constant must be checked at run time, whatever it is.
    assert!(
        std::hint::black_box(ENTRY_OVERHEAD) > 0,
        "ENTRY_OVERHEAD must charge the per-entry metadata, so it is above 0"
    );
}

/// The charge is the block's length plus `ENTRY_OVERHEAD`, summed exactly,
/// including a zero-length block; a re-insert of a held key is not charged
/// twice.
#[test]
fn usage_is_length_plus_overhead() {
    let c = Cache::with_shards(1 << 20, 1);
    assert_eq!(c.usage(), 0, "a new cache is empty");
    assert_eq!(c.capacity(), 1 << 20);
    assert_eq!(c.shards(), 1);

    c.insert(1, 0, Arc::new(block(1, 0, 100)), 100);
    assert_eq!(c.usage(), charge(100));
    c.insert(1, 4096, Arc::new(block(1, 4096, 3000)), 3000);
    assert_eq!(c.usage(), charge(100) + charge(3000));
    c.insert(2, 0, Arc::new(Vec::new()), 0);
    assert_eq!(c.usage(), charge(100) + charge(3000) + charge(0));

    // The same key again, same length: one entry, one charge.
    c.insert(1, 0, Arc::new(block(1, 0, 100)), 100);
    assert_eq!(
        c.usage(),
        charge(100) + charge(3000) + charge(0),
        "re-inserting a held key charged it twice"
    );
}

/// The charge follows the `len` argument, not a fixed per-entry figure:
/// one large block fills what many small ones would.
#[test]
fn charge_scales_with_block_length() {
    let big = 64 << 10;
    let c = Cache::with_shards(4 * charge(big), 1);
    for i in 0..4u64 {
        c.insert(9, i * big, Arc::new(block(9, i * big, big as usize)), big);
    }
    assert_eq!(c.usage(), 4 * charge(big));
    // A fifth large block cannot fit beside the four.
    c.insert(9, 4 * big, Arc::new(block(9, 4 * big, big as usize)), big);
    let held = (0..5u64).filter(|i| c.get(9, i * big).is_some()).count();
    assert!(
        held <= 4,
        "five blocks of {big} B held in a cache of four ({held} held)"
    );
    assert!(c.usage() <= c.capacity());
}

// ---------------------------------------------------------------------------
// Hits and misses

/// A hit returns the inserted `Arc` itself.
#[test]
fn hit_returns_the_same_arc() {
    for c in [Cache::with_shards(1 << 20, 1), Cache::new(1 << 20)] {
        let v = Arc::new(block(7, 8192, 500));
        c.insert(7, 8192, Arc::clone(&v), 500);
        for _ in 0..3 {
            let got = c.get(7, 8192).expect("a just-inserted block is a hit");
            assert!(Arc::ptr_eq(&got, &v), "a hit returned a different Arc");
        }
    }
}

/// The key is `(file, offset)`: the same offset in another file, or another
/// offset in the same file, is a different entry. Includes the extremes
/// (`u64::MAX`, all `FF` bytes).
#[test]
fn key_is_file_and_offset() {
    let c = Cache::with_shards(1 << 20, 1);
    assert!(c.get(1, 0).is_none(), "an empty cache misses");
    let keys = [
        (1u64, 0u64),
        (2, 0),
        (1, 4096),
        (0, 0),
        (u64::MAX, 0),
        (0, u64::MAX),
        (u64::MAX, u64::MAX),
    ];
    for &(f, o) in &keys {
        c.insert(f, o, Arc::new(block(f, o, 64)), 64);
    }
    for &(f, o) in &keys {
        let got = c
            .get(f, o)
            .unwrap_or_else(|| panic!("({f}, {o}) inserted and not found"));
        assert_eq!(*got, block(f, o, 64), "({f}, {o}) returned another block");
    }
    assert!(c.get(3, 0).is_none());
    assert!(c.get(1, 1).is_none());
    assert!(c.get(2, 4096).is_none());
    assert_eq!(c.usage(), keys.len() as u64 * charge(64));
}

/// Capacity 0 caches nothing, on one shard or many.
#[test]
fn capacity_zero_caches_nothing() {
    for c in [
        Cache::with_shards(0, 1),
        Cache::with_shards(0, 8),
        Cache::new(0),
    ] {
        for i in 0..64u64 {
            c.insert(i % 4, i * 512, Arc::new(block(i % 4, i * 512, 0)), 0);
            c.insert(i, 0, Arc::new(block(i, 0, 300)), 300);
            assert_eq!(c.usage(), 0, "a cache of capacity 0 holds a charge");
        }
        for i in 0..64u64 {
            assert!(c.get(i, 0).is_none(), "capacity 0 cached ({i}, 0)");
            assert!(c.get(i % 4, i * 512).is_none());
        }
        assert_eq!(c.usage(), 0);
    }
}

/// The largest capacity works: no overflow in the charge arithmetic.
#[test]
fn largest_capacity_caches_without_overflow() {
    for c in [Cache::with_shards(u64::MAX, 1), Cache::new(u64::MAX)] {
        assert_eq!(c.capacity(), u64::MAX);
        c.insert(1, 0, Arc::new(block(1, 0, 4096)), 4096);
        c.insert(
            u64::MAX,
            u64::MAX,
            Arc::new(block(u64::MAX, u64::MAX, 16)),
            16,
        );
        assert!(c.get(1, 0).is_some());
        assert!(c.get(u64::MAX, u64::MAX).is_some());
        assert_eq!(c.usage(), charge(4096) + charge(16));
    }
}

/// An entry larger than the whole capacity is not kept.
#[test]
fn entry_larger_than_capacity_is_not_kept() {
    let c = Cache::with_shards(1000, 1);
    c.insert(1, 0, Arc::new(block(1, 0, 100)), 100);
    c.insert(1, 4096, Arc::new(block(1, 4096, 5000)), 5000);
    assert!(
        c.get(1, 4096).is_none(),
        "a 5000 B block kept in a 1000 B cache"
    );
    assert!(c.usage() <= 1000, "usage {} above capacity 1000", c.usage());
}

// ---------------------------------------------------------------------------
// Capacity bound

/// Random block sizes and keys, one shard and several: after every insert
/// the charge is within the stated bound, and with nothing in flight
/// `usage()` is exactly the charge of the entries `get` finds.
#[test]
fn capacity_bound_holds_under_random_inserts() {
    for seed in seeds() {
        for (cap, shards) in [(16 << 10, 1usize), (64 << 10, 4), (256 << 10, 64)] {
            let ctx = format!(
                "seed {seed} (replay with GLUON_CACHE_SEED={seed}), capacity {cap}, {shards} shards"
            );
            let mut rng = SimRng::new(seed ^ 0xCAC4E);
            let c = Cache::with_shards(cap, shards);
            assert_eq!(c.shards(), shards, "{ctx}");
            let mut lens: BTreeMap<(u64, u64), u64> = BTreeMap::new();
            let max_len = 6000u64;
            for i in 0..3000 {
                let f = rng.below(32);
                let o = rng.below(64) * 4096;
                // One length per key: a block's bytes never change.
                let len = *lens.entry((f, o)).or_insert_with(|| rng.below(max_len + 1));
                c.insert(f, o, Arc::new(block(f, o, len as usize)), len);
                let u = c.usage();
                assert!(
                    u <= cap,
                    "{ctx}: after insert {i} usage {u} is above the bound"
                );
                if i % 97 == 0 {
                    assert_eq!(
                        u,
                        resident_charge(&c, &lens),
                        "{ctx}: after insert {i} usage is not the charge of what is held"
                    );
                }
            }
            let held = resident_charge(&c, &lens);
            assert_eq!(c.usage(), held, "{ctx}: final usage");
            assert!(held <= cap, "{ctx}: holds {held} B");
            // Something is cached: the cache is not a no-op.
            assert!(held > 0, "{ctx}: a non-zero cache held nothing");
        }
    }
}

// ---------------------------------------------------------------------------
// Eviction policy (one shard, so the order is observable)

const SLOT: u64 = 1000;
const SLOTS: u64 = 8;

/// A one-shard cache that holds exactly `SLOTS` blocks of `SLOT` bytes.
fn slots_cache() -> Cache {
    Cache::with_shards(SLOTS * charge(SLOT) + charge(SLOT) / 2, 1)
}

/// Nothing is evicted while the charge fits; the next insert evicts and is
/// itself admitted.
#[test]
fn eviction_only_when_full_and_new_entry_admitted() {
    let c = slots_cache();
    for i in 0..SLOTS {
        c.insert(
            1,
            i * SLOT,
            Arc::new(block(1, i * SLOT, SLOT as usize)),
            SLOT,
        );
    }
    for i in 0..SLOTS {
        assert!(
            c.get(1, i * SLOT).is_some(),
            "block {i} evicted while {SLOTS} blocks fit"
        );
    }
    assert_eq!(c.usage(), SLOTS * charge(SLOT));

    c.insert(2, 0, Arc::new(block(2, 0, SLOT as usize)), SLOT);
    assert!(c.get(2, 0).is_some(), "a new entry was not admitted");
    let held = (0..SLOTS).filter(|i| c.get(1, i * SLOT).is_some()).count() as u64;
    assert_eq!(held, SLOTS - 1, "one old block makes room for the new one");
    assert_eq!(c.usage(), SLOTS * charge(SLOT));
}

/// An entry hit before every insert survives a long stream of one-time
/// inserts, under LRU and CLOCK alike. A FIFO cache fails this.
#[test]
fn hot_entry_survives_a_stream_of_cold_inserts() {
    let c = slots_cache();
    let hot = Arc::new(block(100, 0, SLOT as usize));
    c.insert(100, 0, Arc::clone(&hot), SLOT);
    let mut misses = 0;
    let cold = 25 * SLOTS;
    for i in 0..cold {
        match c.get(100, 0) {
            Some(v) => assert_eq!(*v, *hot),
            None => {
                misses += 1;
                c.insert(100, 0, Arc::clone(&hot), SLOT);
            }
        }
        c.insert(
            200,
            i * SLOT,
            Arc::new(block(200, i * SLOT, SLOT as usize)),
            SLOT,
        );
        assert!(c.usage() <= c.capacity());
    }
    assert!(
        misses <= 2,
        "the hot block missed {misses} times in {cold} cold inserts: \
         the policy ignores hits (FIFO-like)"
    );
    let cold_held = (0..cold).filter(|i| c.get(200, i * SLOT).is_some()).count() as u64;
    assert!(
        cold_held < SLOTS,
        "{cold_held} cold blocks held beside the hot one"
    );
}

/// Blocks never hit again are the ones evicted: after a working set of
/// half the capacity is hit between cold inserts, all of it is still held.
#[test]
fn hit_working_set_is_kept_over_cold_blocks() {
    let c = slots_cache();
    let hot: Vec<u64> = (0..SLOTS / 2).collect();
    for &h in &hot {
        c.insert(
            300,
            h * SLOT,
            Arc::new(block(300, h * SLOT, SLOT as usize)),
            SLOT,
        );
    }
    let mut misses = 0;
    for i in 0..20 * SLOTS {
        for &h in &hot {
            if c.get(300, h * SLOT).is_none() {
                misses += 1;
                c.insert(
                    300,
                    h * SLOT,
                    Arc::new(block(300, h * SLOT, SLOT as usize)),
                    SLOT,
                );
            }
        }
        c.insert(
            400,
            i * SLOT,
            Arc::new(block(400, i * SLOT, SLOT as usize)),
            SLOT,
        );
    }
    assert!(
        misses <= 2 * hot.len(),
        "the hit working set missed {misses} times"
    );
    for &h in &hot {
        assert!(c.get(300, h * SLOT).is_some(), "hot block {h} evicted");
    }
}

// ---------------------------------------------------------------------------
// Shards

/// Requirement 2 with the maintainer's ruling (RocksDB's rule): the
/// smaller of the next power of two at or above 4 × cores (capped at 64)
/// and the largest power of two at or below `capacity / 512 KiB`, at least
/// 1. So 8 MiB on 12 cores is 16 shards, and 256 KiB is one.
#[test]
fn shard_count_follows_cores_and_capacity() {
    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    // The core limit alone: 1 GiB allows 2048 shards, so it never binds.
    for (cores, want) in [
        (1usize, 4usize),
        (2, 8),
        (3, 16),
        (4, 16),
        (5, 32),
        (8, 32),
        (9, 64),
        (12, 64),
        (16, 64),
        (17, 64),
        (64, 64),
        (1000, 64),
    ] {
        assert_eq!(shard_count(cores, GIB), want, "shard_count({cores}, 1 GiB)");
    }
    // The capacity limit, at 1, 12 and 64 cores.
    for (capacity, want) in [
        (0u64, [1usize, 1, 1]),
        (8 * KIB, [1, 1, 1]),
        (256 * KIB, [1, 1, 1]),
        (512 * KIB - 1, [1, 1, 1]),
        (512 * KIB, [1, 1, 1]),
        (MIB, [2, 2, 2]),
        (3 * MIB, [4, 4, 4]),
        (8 * MIB, [4, 16, 16]),
        (GIB, [4, 64, 64]),
        (u64::MAX, [4, 64, 64]),
    ] {
        for (cores, w) in [1usize, 12, 64].into_iter().zip(want) {
            assert_eq!(
                shard_count(cores, capacity),
                w,
                "shard_count({cores}, {capacity})"
            );
        }
    }
    // `new` applies the rule: small caches get one shard whatever the core
    // count, and no cache gets more than the capacity allows.
    for (capacity, most) in [(8 * KIB, 1usize), (256 * KIB, 1), (8 * MIB, 16), (GIB, 64)] {
        let c = Cache::new(capacity);
        let s = c.shards();
        assert!(
            s.is_power_of_two() && s <= most,
            "Cache::new({capacity}) has {s} shards, at most {most} allowed"
        );
        assert_eq!(c.capacity(), capacity);
    }
}

// ---------------------------------------------------------------------------
// Concurrency

/// Eight threads get and insert over shared keys. Every hit is the block of
/// its key, the charge stays within the bound throughout, and afterwards
/// `usage()` is exactly the charge of what is held.
#[test]
fn eight_threads_get_insert_keep_capacity_and_values() {
    const THREADS: u64 = 8;
    const OPS: u64 = 20_000;
    const FILES: u64 = 16;
    const OFFSETS: u64 = 64;
    const MAX_LEN: u64 = 2048;
    // One length per key, derived from the key.
    let len_of = |f: u64, o: u64| (f * 7919 + o / 4096 * 104_729) % (MAX_LEN + 1);

    for seed in seeds() {
        let ctx = format!("seed {seed} (replay with GLUON_CACHE_SEED={seed})");
        let cap = 64 << 10;
        let c = Arc::new(Cache::new(cap));
        let bound = cap + c.shards() as u64 * charge(MAX_LEN);
        let hits = Arc::new(AtomicU64::new(0));
        let handles: Vec<_> = (0..THREADS)
            .map(|t| {
                let c = Arc::clone(&c);
                let hits = Arc::clone(&hits);
                let ctx = ctx.clone();
                std::thread::spawn(move || {
                    let mut rng = SimRng::new(seed.wrapping_mul(1000) + t);
                    for i in 0..OPS {
                        // Skewed keys, so some are hot and hit.
                        let f = rng.below(FILES).min(rng.below(FILES));
                        let o = rng.below(OFFSETS).min(rng.below(OFFSETS)) * 4096;
                        let len = len_of(f, o);
                        match c.get(f, o) {
                            Some(v) => {
                                assert_eq!(
                                    *v,
                                    block(f, o, len as usize),
                                    "{ctx}: thread {t} op {i}: ({f}, {o}) returned another block"
                                );
                                hits.fetch_add(1, Ordering::Relaxed);
                            }
                            None => {
                                c.insert(f, o, Arc::new(block(f, o, len as usize)), len);
                            }
                        }
                        let u = c.usage();
                        assert!(
                            u <= bound,
                            "{ctx}: thread {t} op {i}: usage {u} above the bound {bound}"
                        );
                    }
                })
            })
            .collect();
        for h in handles {
            if let Err(e) = h.join() {
                std::panic::resume_unwind(e);
            }
        }
        let lens: BTreeMap<(u64, u64), u64> = (0..FILES)
            .flat_map(|f| (0..OFFSETS).map(move |o| ((f, o * 4096), len_of(f, o * 4096))))
            .collect();
        for (&(f, o), &len) in &lens {
            if let Some(v) = c.get(f, o) {
                assert_eq!(
                    *v,
                    block(f, o, len as usize),
                    "{ctx}: ({f}, {o}) after the run"
                );
            }
        }
        let held = resident_charge(&c, &lens);
        assert_eq!(c.usage(), held, "{ctx}: usage after the run");
        assert!(held <= bound, "{ctx}: holds {held} B");
        assert!(
            hits.load(Ordering::Relaxed) > 0,
            "{ctx}: no hit in {} ops",
            THREADS * OPS
        );
    }
}
