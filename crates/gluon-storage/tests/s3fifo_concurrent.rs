//! Slice 055, acceptance 4 (concurrency): **a hit raises the frequency
//! under the read lock only**, and **8 threads lose no entries and keep
//! the charge exact.**
//!
//! The seam for "no write lock on a hit" is the `#[doc(hidden)]` counter
//! `BlockCache::write_locks()`: the times any shard's write lock was
//! taken. Hits (and misses) must leave it unchanged while raising the
//! frequency `s3fifo_place` reports; an insert must move it (so the
//! counter is live).
//!
//! The 8-thread model test: each thread gets skewed keys and inserts each
//! miss `Normal`, over 4 shards far smaller than the keys, so entries move
//! between small, main and the ghost while other threads hit them. Every
//! hit must return its key's value (the model: a value is a function of
//! its key). At quiescence:
//!
//! - every entry the map holds is on a queue and every queued entry is
//!   held: the keys `s3fifo_place` finds number `entries()`, as do the
//!   queues' counts;
//! - the charge is exact: the queues' charges add up to `usage()`, which is
//!   `entries() × charge`; each shard's entries and ghost fit its capacity;
//! - every frequency is at most 3;
//! - the cache still works: a stream of fresh keys is admitted one by one
//!   and the invariants hold after it.
//!
//! The threads start at a barrier; nothing sleeps. Seeds:
//! `GLUON_S3FIFO_SEEDS` (default 2), `GLUON_S3FIFO_SEED=n` replays one;
//! every failure names its seed and thread.
//!
//! Red on `main`: `write_locks`, `s3fifo_place` and `s3fifo_stats` are
//! `todo!` stubs.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test s3fifo_concurrent`.

use std::env;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};

use gluon_storage::cache::{BlockCache, ENTRY_OVERHEAD, PAGE_CHARGE, Priority, S3Queue};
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

fn value(f: u64, i: u64) -> u64 {
    f.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i
}

fn put(c: &Cache, f: u64, i: u64) {
    c.insert_with(f, i, Arc::new(value(f, i)), LEN, Priority::Normal);
}

#[test]
fn a_hit_takes_no_write_lock_and_raises_the_frequency() {
    for shards in [1usize, 16] {
        let c = Cache::with_shares(64 * C * shards as u64, shards, 100, 50);
        for k in 0..32 {
            put(&c, 1, k);
        }
        let w0 = c.write_locks();
        for round in 1..=5u8 {
            for k in 0..32 {
                assert_eq!(c.get(1, k).as_deref(), Some(&value(1, k)));
                assert_eq!(
                    c.s3fifo_place(1, k),
                    Some((S3Queue::Small, round.min(3))),
                    "{shards} shards: key {k} after {round} hits"
                );
            }
            // Misses take no write lock either.
            assert!(c.get(2, u64::from(round)).is_none());
        }
        assert_eq!(
            c.write_locks(),
            w0,
            "{shards} shards: 160 hits and 5 misses took a write lock"
        );
        put(&c, 3, 0);
        assert!(
            c.write_locks() > w0,
            "{shards} shards: an insert did not count a write lock (the seam is dead)"
        );
    }
}

/// 8 threads hit 64 held keys, 10 times each: no write lock, and every
/// frequency ends at 3.
#[test]
fn eight_threads_of_hits_take_no_write_lock() {
    const THREADS: usize = 8;
    let c = Cache::with_shares(4 * 128 * C, 4, 100, 50);
    for k in 0..64 {
        put(&c, 1, k);
    }
    let w0 = c.write_locks();
    let start = Barrier::new(THREADS);
    std::thread::scope(|s| {
        for t in 0..THREADS {
            let (c, start) = (&c, &start);
            s.spawn(move || {
                start.wait();
                for r in 0..10u64 {
                    for k in 0..64u64 {
                        let k = (k * 7 + r + t as u64) % 64;
                        let v = c.get(1, k);
                        assert_eq!(v.as_deref(), Some(&value(1, k)), "thread {t}: key {k}");
                    }
                }
            });
        }
    });
    assert_eq!(c.write_locks(), w0, "hits took a write lock");
    assert_eq!(c.entries(), 64);
    for k in 0..64 {
        assert_eq!(c.s3fifo_place(1, k), Some((S3Queue::Small, 3)), "key {k}");
    }
}

/// Every held key (of the key space) and its place; checks the
/// invariants at quiescence.
fn check_quiescent(c: &Cache, files: u64, indexes: u64, ctx: &str) {
    let mut found = 0u64;
    for f in 0..files {
        for i in 0..indexes {
            if let Some((_, freq)) = c.s3fifo_place(f, i) {
                found += 1;
                assert!(freq <= 3, "{ctx}: ({f}, {i}) frequency {freq}");
                let v = c.get(f, i);
                assert_eq!(
                    v.as_deref(),
                    Some(&value(f, i)),
                    "{ctx}: ({f}, {i}) is placed but its get returned {v:?}"
                );
            }
        }
    }
    let (mut queued, mut bytes) = (0u64, 0u64);
    for s in 0..c.shards() {
        let st = c.s3fifo_stats(s);
        queued += st.small_entries + st.main_entries;
        bytes += st.small_bytes + st.main_bytes;
        assert!(
            st.small_bytes + st.main_bytes + st.ghost_bytes <= c.shard_capacity(),
            "{ctx}: shard {s} past its capacity: {st:?}"
        );
    }
    assert_eq!(found, c.entries(), "{ctx}: keys placed against entries()");
    assert_eq!(
        queued,
        c.entries(),
        "{ctx}: queued entries against entries()"
    );
    assert_eq!(
        bytes,
        c.usage(),
        "{ctx}: the queues' charge against usage()"
    );
    assert_eq!(
        c.usage(),
        c.entries() * C,
        "{ctx}: usage() is not the entries' charge"
    );
}

#[test]
fn eight_threads_lose_no_entries_and_keep_the_charge_exact() {
    const THREADS: u64 = 8;
    const OPS: u64 = 20_000;
    const FILES: u64 = 4;
    const INDEXES: u64 = 600;
    for seed in seeds() {
        let ctx = format!("seed {seed} (replay with GLUON_S3FIFO_SEED={seed})");
        // 4 shards of 64 entries: 256 entries for 2,400 keys.
        let c = Cache::with_shares(4 * (64 * C + C / 2), 4, 100, 50);
        let hits = AtomicU64::new(0);
        let start = Barrier::new(THREADS as usize);
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let (c, hits, start, ctx) = (&c, &hits, &start, &ctx);
                s.spawn(move || {
                    let mut rng = SimRng::new(seed.wrapping_mul(1_000) + t);
                    start.wait();
                    for op in 0..OPS {
                        let f = rng.below(FILES).min(rng.below(FILES));
                        let i = rng.below(INDEXES).min(rng.below(INDEXES));
                        match c.get(f, i) {
                            Some(v) => {
                                assert_eq!(
                                    *v,
                                    value(f, i),
                                    "{ctx}: thread {t} op {op}: ({f}, {i}) returned another value"
                                );
                                hits.fetch_add(1, Ordering::Relaxed);
                            }
                            None => put(c, f, i),
                        }
                        let u = c.usage();
                        assert!(
                            u <= c.capacity(),
                            "{ctx}: thread {t} op {op}: usage {u} above the capacity"
                        );
                    }
                });
            }
        });
        assert!(hits.load(Ordering::Relaxed) > 0, "{ctx}: no hit");
        check_quiescent(&c, FILES, INDEXES, &format!("{ctx}: after the threads"));
        // Still working: fresh keys are admitted one by one.
        for k in 0..2 * 256 {
            put(&c, FILES, k);
            assert!(
                c.s3fifo_place(FILES, k).is_some(),
                "{ctx}: fresh key {k} was not admitted after the threads"
            );
        }
        check_quiescent(
            &c,
            FILES + 1,
            INDEXES,
            &format!("{ctx}: after a fresh stream"),
        );
    }
}
