//! Slice 055, acceptance 2: **the S3-FIFO policy's rules**, on one shard
//! (so the order is observable) through the `#[doc(hidden)]` diagnostics
//! `BlockCache::s3fifo_place` (an entry's queue and frequency, read
//! without counting as a hit) and `s3fifo_ghost_holds`.
//!
//! Every entry here is admitted `Normal` (slice §2.1: "each shard's policy
//! for pages admitted as Normal becomes S3-FIFO") and charged
//! `PAGE_CHARGE + ENTRY_OVERHEAD`; the caches hold a whole number of
//! entries plus half an entry of room, for the ghost's charge.
//!
//! - a new entry starts on the small FIFO with frequency 0;
//! - a hit raises the frequency by 1, and it saturates at 3;
//! - small-queue eviction: an entry with frequency > 0 moves to main (it
//!   stays held); one with frequency 0 leaves, its key going to the ghost;
//! - while nothing was ever hit or readmitted, every entry is on small;
//! - an insert whose key the ghost holds goes straight to main, frequency
//!   0, and leaves the ghost;
//! - main-queue eviction: an entry with frequency > 0 is reinserted with
//!   frequency − 1 (never evicted while above 0, one step per pass), and
//!   with 0 it is evicted;
//! - the small FIFO holds about 10% of the shard (5% to 15% of the entries
//!   once main has filled);
//! - the ghost holds about main's entry count of keys (at most what the
//!   shard holds; at least 80% of main's count, at most 110% of it plus
//!   one, once full), the most recent evictions: the newest evicted key is
//!   in it and a key evicted twice the shard's entries ago is not.
//!
//! **Readings the slice did not settle** (for the maintainer):
//!
//! - §2.1 and §4.2 say promotion out of small at **frequency > 0**; the
//!   tool's `s3fifo` model, whose -12.6% the slice names as the target,
//!   promotes at **> 1** (its `s3fifo-1` is the > 0 rule, -12.4%). These
//!   tests follow the slice text: one hit promotes
//!   (`a_hit_entry_moves_from_small_to_main`). The other tests warm with
//!   two or three hits, so they hold under either rule.
//! - "A ghost ... sized like the main queue's entry count": read as main's
//!   target count (as in the model, `cap - cap / 10`); only bounds that
//!   hold under either reading (target or current count) are asserted,
//!   after main has filled.
//! - Whether a key that main evicts goes to the ghost: not pinned (the
//!   model does not put it there).
//! - Whether promotion to main resets the frequency: not pinned.
//!
//! Red on `main`: the diagnostics are `todo!` stubs.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test s3fifo_policy`.

use std::sync::Arc;

use gluon_storage::cache::{BlockCache, ENTRY_OVERHEAD, PAGE_CHARGE, Priority, S3Queue};

type Cache = BlockCache<u64>;

const LEN: u64 = PAGE_CHARGE;
const C: u64 = LEN + ENTRY_OVERHEAD;

/// One shard holding `pages` entries, plus half an entry of room.
fn cache(pages: u64) -> Cache {
    let c = Cache::with_shares(pages * C + C / 2, 1, 100, 50);
    assert_eq!(c.shards(), 1);
    c
}

fn put(c: &Cache, f: u64, i: u64) {
    c.insert_with(f, i, Arc::new(f << 32 | i), LEN, Priority::Normal);
}

fn hit(c: &Cache, f: u64, i: u64) {
    let v = c
        .get(f, i)
        .unwrap_or_else(|| panic!("({f}, {i}) is not held"));
    assert_eq!(*v, f << 32 | i, "({f}, {i}) returned another value");
}

fn place(c: &Cache, f: u64, i: u64) -> Option<(S3Queue, u8)> {
    c.s3fifo_place(f, i)
}

/// The file of keys never hit (a stream).
const FRESH: u64 = 2;

/// Inserts fresh keys `(FRESH, n)` from `*n` on, calling `each` after every
/// insert, until it returns true; at most `limit` keys.
fn stream_until(c: &Cache, n: &mut u64, limit: u64, mut each: impl FnMut(&Cache, u64) -> bool) {
    for _ in 0..limit {
        put(c, FRESH, *n);
        *n += 1;
        if each(c, *n - 1) {
            return;
        }
    }
    panic!("the condition was not met within {limit} inserts");
}

#[test]
fn a_new_entry_starts_on_small_with_frequency_0() {
    let c = cache(20);
    put(&c, 1, 0);
    assert_eq!(place(&c, 1, 0), Some((S3Queue::Small, 0)));
    // `insert` is `Normal` too.
    c.insert(1, 1, Arc::new(1 << 32 | 1), LEN);
    assert_eq!(place(&c, 1, 1), Some((S3Queue::Small, 0)));
    assert_eq!(place(&c, 1, 2), None, "a key never inserted");
    assert!(!c.s3fifo_ghost_holds(1, 0));
}

#[test]
fn a_hit_raises_the_frequency_and_it_saturates_at_3() {
    let c = cache(20);
    put(&c, 1, 0);
    for want in [1u8, 2, 3, 3, 3, 3, 3] {
        hit(&c, 1, 0);
        assert_eq!(place(&c, 1, 0), Some((S3Queue::Small, want)));
    }
    // Keys of `FF` bytes are keys like any other.
    put(&c, u64::MAX, u64::MAX);
    for want in [1u8, 2, 3, 3] {
        hit(&c, u64::MAX, u64::MAX);
        assert_eq!(place(&c, u64::MAX, u64::MAX), Some((S3Queue::Small, want)));
    }
    // A diagnostic read is not a hit.
    for _ in 0..5 {
        let _ = place(&c, 1, 1);
    }
    put(&c, 1, 1);
    assert_eq!(place(&c, 1, 1), Some((S3Queue::Small, 0)));
    let _ = place(&c, 1, 1);
    assert_eq!(place(&c, 1, 1), Some((S3Queue::Small, 0)));
}

/// Small-queue eviction: A (hit once, frequency 1) moves to main and stays
/// held; B (never hit) leaves, its key to the ghost.
#[test]
fn a_hit_entry_moves_from_small_to_main() {
    let c = cache(20);
    put(&c, 1, 0); // A
    hit(&c, 1, 0);
    put(&c, 1, 1); // B
    let mut n = 0;
    let (mut a_main, mut b_gone) = (false, false);
    stream_until(&c, &mut n, 200, |c, k| {
        match place(c, 1, 0) {
            Some((S3Queue::Small, _)) => {}
            Some((S3Queue::Main, _)) => a_main = true,
            None => panic!(
                "A (frequency 1) was evicted after fresh key {k}: an entry hit on small moves \
                 to main"
            ),
        }
        match place(c, 1, 1) {
            Some((S3Queue::Small, 0)) => {}
            Some(p) => panic!("B (never hit) is at {p:?} after fresh key {k}"),
            None if !b_gone => {
                b_gone = true;
                assert!(
                    c.s3fifo_ghost_holds(1, 1),
                    "B left the cache after fresh key {k} but the ghost does not hold it"
                );
            }
            None => {}
        }
        a_main && b_gone
    });
}

/// With no hit and no readmission, main stays empty: every entry is on
/// small, and each evicted key goes to the ghost.
#[test]
fn an_entry_never_hit_leaves_small_for_the_ghost() {
    let c = cache(20);
    let n = 21;
    for k in 0..n {
        put(&c, FRESH, k);
        let st = c.s3fifo_stats(0);
        assert_eq!(st.main_entries, 0, "fresh key {k}: {st:?}");
    }
    // 21 inserts in a 20-entry cache: at least one eviction, the oldest
    // key (two if the ghost's charge takes the last entry's room).
    let held: Vec<u64> = (0..n).filter(|&k| place(&c, FRESH, k).is_some()).collect();
    assert!(held.len() >= 19 && held.len() <= 20, "{} held", held.len());
    assert_eq!(place(&c, FRESH, 0), None, "the oldest goes first (FIFO)");
    assert!(c.s3fifo_ghost_holds(FRESH, 0));
    for &k in &held {
        assert_eq!(place(&c, FRESH, k), Some((S3Queue::Small, 0)), "key {k}");
    }
    let st = c.s3fifo_stats(0);
    assert_eq!(st.main_entries, 0, "{st:?}");
    assert_eq!(st.small_entries, held.len() as u64, "{st:?}");
}

/// Ghost readmission: a key the ghost holds is inserted straight to main
/// with frequency 0, and leaves the ghost.
#[test]
fn a_ghost_key_is_inserted_straight_to_main() {
    let c = cache(20);
    let mut n = 0;
    stream_until(&c, &mut n, 200, |c, _| place(c, FRESH, 0).is_none());
    assert!(
        c.s3fifo_ghost_holds(FRESH, 0),
        "the evicted key is in the ghost"
    );
    put(&c, FRESH, 0);
    assert_eq!(place(&c, FRESH, 0), Some((S3Queue::Main, 0)));
    assert!(
        !c.s3fifo_ghost_holds(FRESH, 0),
        "a readmitted key stays in the ghost"
    );
    // A hit on main raises the frequency as on small.
    for want in [1u8, 2, 3, 3] {
        hit(&c, FRESH, 0);
        assert_eq!(place(&c, FRESH, 0), Some((S3Queue::Main, want)));
    }
    // A key not in the ghost still starts on small.
    put(&c, 9, 9);
    assert_eq!(place(&c, 9, 9), Some((S3Queue::Small, 0)));
}

/// Main-queue eviction: A, on main with frequency 3, is passed over and
/// reinserted with frequency 2, 1, then 0, one step at a time, never
/// evicted while above 0, then evicted. Main evictions are driven by
/// readmitting each key the ghost just took (straight to main, frequency
/// 0), which fills main until small is below its share.
#[test]
fn main_reinserts_an_entry_with_frequency_minus_1() {
    let c = cache(20);
    put(&c, 1, 0); // A
    hit(&c, 1, 0);
    hit(&c, 1, 0);
    let mut n = 0;
    stream_until(&c, &mut n, 200, |c, _| {
        matches!(place(c, 1, 0), Some((S3Queue::Main, _)))
    });
    for _ in 0..3 {
        hit(&c, 1, 0);
    }
    assert_eq!(place(&c, 1, 0), Some((S3Queue::Main, 3)));
    let mut f = 3u8;
    let mut seen = vec![3u8];
    // Checks A after one insert; true once A is gone.
    let mut check = |c: &Cache, what: &str| -> bool {
        match place(c, 1, 0) {
            Some((S3Queue::Main, g)) => {
                assert!(
                    g <= f && f - g <= 1,
                    "after {what}: A's frequency went from {f} to {g} (one pass takes 1 off)"
                );
                if g < f {
                    seen.push(g);
                    f = g;
                }
                false
            }
            Some((S3Queue::Small, g)) => panic!("after {what}: A is back on small ({g})"),
            None => {
                assert_eq!(
                    f, 0,
                    "after {what}: A was evicted from main with frequency {f}"
                );
                true
            }
        }
    };
    let mut gone = false;
    for _ in 0..2_000 {
        put(&c, FRESH, n);
        n += 1;
        if check(&c, &format!("fresh key {}", n - 1)) {
            gone = true;
            break;
        }
        let back = (n.saturating_sub(60)..n)
            .rev()
            .find(|&k| place(&c, FRESH, k).is_none() && c.s3fifo_ghost_holds(FRESH, k));
        if let Some(k) = back {
            put(&c, FRESH, k);
            assert_eq!(
                place(&c, FRESH, k),
                Some((S3Queue::Main, 0)),
                "readmitted {k}"
            );
            if check(&c, &format!("readmitting {k}")) {
                gone = true;
                break;
            }
        }
    }
    assert!(gone, "A was never evicted: frequencies seen {seen:?}");
    assert_eq!(seen, [3, 2, 1, 0], "A's frequency on main, pass by pass");
}

/// 100 hot entries hit twice, then 1,000 fresh ones: main fills with the
/// hot entries, and the small FIFO settles at about 10% of the shard.
/// The ghost then holds about main's count of the most recent evictions.
#[test]
fn the_small_fifo_holds_about_10_percent_and_the_ghost_about_main() {
    const PAGES: u64 = 100;
    let c = cache(PAGES);
    for h in 0..PAGES {
        put(&c, 1, h);
    }
    for _ in 0..2 {
        for h in 0..PAGES {
            hit(&c, 1, h);
        }
    }
    let mut n = 0;
    let mut step = 0u64;
    stream_until(&c, &mut n, 1_000, |c, k| {
        step += 1;
        let st = c.s3fifo_stats(0);
        let held = st.small_entries + st.main_entries;
        assert_eq!(held, c.entries(), "fresh key {k}: {st:?}");
        assert!(
            st.ghost_entries <= PAGES,
            "fresh key {k}: the ghost holds {} keys, more than the shard's {PAGES} entries: {st:?}",
            st.ghost_entries
        );
        if step > 500 {
            assert!(
                st.small_entries * 100 >= 5 * held && st.small_entries * 100 <= 15 * held,
                "fresh key {k}: small holds {} of {held} entries: {st:?}",
                st.small_entries
            );
            assert!(
                st.small_bytes * 100 <= 15 * c.capacity(),
                "fresh key {k}: small's charge {} of {}: {st:?}",
                st.small_bytes,
                c.capacity()
            );
        }
        // Stop after the 1,000th fresh key: the stream is all the test wants.
        step == 1_000
    });
    let st = c.s3fifo_stats(0);
    assert!(
        st.main_entries * 100 >= 80 * PAGES,
        "main holds {} of {PAGES}: {st:?}",
        st.main_entries
    );
    let hot = (0..PAGES).filter(|&h| place(&c, 1, h).is_some()).count() as u64;
    assert!(
        hot * 100 >= 80 * PAGES,
        "{hot} of {PAGES} hot entries kept through a stream of 10x the shard"
    );
    // The ghost: about main's count, the newest evictions.
    assert!(
        st.ghost_entries * 10 >= st.main_entries * 8
            && st.ghost_entries * 10 <= st.main_entries * 11 + 10,
        "the ghost holds {} keys, main {}: {st:?}",
        st.ghost_entries,
        st.main_entries
    );
    let newest_gone = (0..n)
        .rev()
        .find(|&k| place(&c, FRESH, k).is_none())
        .expect("a fresh key was evicted");
    assert!(
        c.s3fifo_ghost_holds(FRESH, newest_gone),
        "the newest evicted key {newest_gone} is not in the ghost"
    );
    let old = n - 1 - 2 * PAGES;
    assert!(
        !c.s3fifo_ghost_holds(FRESH, old),
        "key {old}, evicted over {} inserts ago, is still in the ghost",
        2 * PAGES - 1
    );
}
