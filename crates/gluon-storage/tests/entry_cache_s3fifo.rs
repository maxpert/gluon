//! Slice 025 (design 04 §4.5): admission and eviction, S3-FIFO with
//! probation, on one 4 MiB stripe so that ring sizes are known
//! (`EntryCache::layout`).
//!
//! Every entry here is 256 bytes (an 8-byte key and a 216-byte value), so
//! ring S holds `ring_s_bytes / 256` of them, and both rings about 3 per
//! bucket on average when full: no bucket fills up unless a test means it
//! to. Keys are `key_hash` of their bytes, as in the `Db`.
//!
//! Slice 051 (§4.5 amendment of 2026-12-14): while ring M has free bytes,
//! a fill that S cannot place without evicting borrows M, so S evicts
//! nothing until both rings are full. The tests of S3-FIFO's steady state
//! (probation evicting, promotion, ghost hits, M's tail walk) therefore
//! first fill M with never-hit entries ([`fill_main`]); from there on the
//! rules are the ones they always tested. `entry_cache_policy.rs` tests
//! the borrow itself.
//!
//! Readings the spec leaves open, which these tests avoid depending on:
//! - whether an entry copied from S to M keeps its frequency or restarts
//!   at 0 (§4.5 says only that it is copied);
//! - how many entries of exactly `ring_s_bytes` fit, given wrap-around:
//!   the tests leave a margin of whole entries.

mod entry_cache_util;

use gluon_storage::entry_cache::{EntryCache, Fill, MAX_FREQ, Ring, bucket_of, entry_bytes};
use gluon_storage::key::key_hash;

const MIB: u64 = 1 << 20;
const VLEN: usize = 216;
const SEQ: u64 = 100;

fn cache() -> EntryCache {
    EntryCache::with_stripes(4 * MIB, 1024, 1).expect("4 MiB cache")
}

fn key(tag: char, i: u64) -> Vec<u8> {
    let k = format!("{tag}{i:07}").into_bytes();
    assert_eq!(k.len(), 8);
    k
}

fn val(i: u64) -> Vec<u8> {
    let mut v = i.to_le_bytes().to_vec();
    v.resize(VLEN, b'.');
    v
}

/// Fills `k`; asserts it went live.
fn fill(c: &EntryCache, k: &[u8], i: u64) {
    let f = c.fill(key_hash(k), k, Some(&val(i)), SEQ, SEQ);
    assert_eq!(f, Fill::Live, "fill {}", String::from_utf8_lossy(k));
}

fn hit(c: &EntryCache, k: &[u8], i: u64) {
    assert_eq!(
        c.get(key_hash(k), k, SEQ),
        Some(Some(val(i))),
        "hit {}",
        String::from_utf8_lossy(k)
    );
}

fn ring(c: &EntryCache, k: &[u8]) -> Option<Ring> {
    c.peek(key_hash(k), k).map(|v| v.ring)
}

/// Entries of 256 bytes that ring S holds.
fn per_s(c: &EntryCache) -> u64 {
    assert_eq!(entry_bytes(8, VLEN), 256);
    c.layout().ring_s_bytes / 256
}

fn per_m(c: &EntryCache) -> u64 {
    c.layout().ring_m_bytes / 256
}

/// Fills both rings with never-hit 256-byte keys `q…`, none in bucket
/// `skip`: the first `per_s` go to S, the next `per_m` borrow M (slice
/// 051), after which M has no room for another entry and S evicts its
/// tail as S3-FIFO does. Returns the keys in fill order.
fn fill_main_except(c: &EntryCache, skip: Option<u64>) -> Vec<Vec<u8>> {
    let (n, m) = (per_s(c), per_m(c));
    let buckets = c.layout().buckets;
    let mut keys = Vec::new();
    let mut i = 0;
    while (keys.len() as u64) < n + m {
        let k = key('q', i);
        i += 1;
        if skip.is_some_and(|b| bucket_of(key_hash(&k), buckets) == b) {
            continue;
        }
        fill(c, &k, i);
        keys.push(k);
    }
    // The state the tests start from: S full, M full, nothing evicted.
    let st = c.stats();
    assert_eq!(
        (st.evictions, st.entries),
        (0, n + m),
        "fixture: {n} + {m} fills fill both rings without evicting (slice 051): {st:?}"
    );
    assert_eq!(
        ring(c, &keys[0]),
        Some(Ring::S),
        "fixture: S took the first"
    );
    assert_eq!(
        ring(c, &keys[n as usize]),
        Some(Ring::M),
        "fixture: the first fill past S borrowed M"
    );
    assert_eq!(
        ring(c, &keys[(n + m - 1) as usize]),
        Some(Ring::M),
        "fixture: M took {m}"
    );
    keys
}

fn fill_main(c: &EntryCache) -> Vec<Vec<u8>> {
    fill_main_except(c, None)
}

#[test]
fn a_new_entry_goes_to_probation_with_frequency_0() {
    let c = cache();
    let k = key('a', 0);
    fill(&c, &k, 0);
    let v = c.peek(key_hash(&k), &k).unwrap();
    assert_eq!((v.ring, v.freq), (Ring::S, 0));
}

#[test]
fn a_hit_raises_the_frequency_to_3_and_moves_nothing() {
    let c = cache();
    let k = key('a', 0);
    fill(&c, &k, 0);
    for want in [1, 2, 3, 3, 3] {
        hit(&c, &k, 0);
        let v = c.peek(key_hash(&k), &k).unwrap();
        assert_eq!(v.freq, want);
        assert!(v.freq <= MAX_FREQ);
        assert_eq!(v.ring, Ring::S, "a hit moves nothing");
    }
}

#[test]
fn probation_evicts_unhit_entries_oldest_first() {
    let c = cache();
    let n = per_s(&c);
    assert!(n > 500, "ring S holds {n} entries of 256 bytes");
    fill_main(&c);
    for i in 0..3 * n {
        fill(&c, &key('p', i), i);
    }
    for i in 0..n {
        assert_eq!(
            ring(&c, &key('p', i)),
            None,
            "the oldest third is evicted: {i}"
        );
    }
    for i in 3 * n - n / 2..3 * n {
        assert_eq!(
            ring(&c, &key('p', i)),
            Some(Ring::S),
            "the newest stay in S: {i}"
        );
    }
    let st = c.stats();
    assert!(st.evictions >= 2 * n - 2, "{st:?}");
    assert_eq!(st.promotions, 0, "nothing was hit: {st:?}");
    // Nothing went to M: an entry never hit never leaves probation alive.
    // (A fill whose fingerprint collides with a ghost goes straight to M;
    // those are the only ones allowed there.)
    let in_m = (0..3 * n)
        .filter(|&i| ring(&c, &key('p', i)) == Some(Ring::M))
        .count() as u64;
    assert!(
        in_m <= st.ghost_hits,
        "{in_m} never-hit entries reached M with {} ghost hits: {st:?}",
        st.ghost_hits
    );
}

#[test]
fn a_hit_on_probation_promotes_to_main() {
    let c = cache();
    let n = per_s(&c);
    fill_main(&c);
    let h = key('h', 0);
    fill(&c, &h, 0);
    hit(&c, &h, 0);
    for i in 0..2 * n {
        fill(&c, &key('f', i), i);
    }
    assert_eq!(
        ring(&c, &h),
        Some(Ring::M),
        "copied to M when S's tail reached it"
    );
    hit(&c, &h, 0);
    assert!(c.stats().promotions >= 1);
}

#[test]
fn a_ghost_hit_goes_straight_to_main() {
    let c = cache();
    let n = per_s(&c);
    fill_main(&c);
    let g = key('g', 0);
    fill(&c, &g, 0);
    // Just enough to push `g` out of S, and only a few more.
    let mut i = 0;
    while ring(&c, &g).is_some() {
        fill(&c, &key('f', i), i);
        i += 1;
        assert!(i <= n + 8, "g still in S after {i} fills of {n}");
    }
    // (A filler whose fingerprint collides with a ghost may have been a
    // ghost hit too: count from here.)
    let before = c.stats().ghost_hits;
    fill(&c, &g, 0);
    assert_eq!(
        ring(&c, &g),
        Some(Ring::M),
        "its fingerprint was in the ghost set"
    );
    assert_eq!(c.stats().ghost_hits, before + 1);
    // A key never seen is not a ghost.
    let fresh = key('z', 0);
    fill(&c, &fresh, 0);
    assert_eq!(ring(&c, &fresh), Some(Ring::S));
}

#[test]
fn one_hit_keys_never_displace_main() {
    let c = cache();
    let n = per_s(&c);
    fill_main(&c);
    // Set A: 500 entries promoted to M.
    for i in 0..500 {
        fill(&c, &key('A', i), i);
        hit(&c, &key('A', i), i);
    }
    for i in 0..2 * n {
        fill(&c, &key('f', i), i);
    }
    for i in 0..500 {
        assert_eq!(ring(&c, &key('A', i)), Some(Ring::M), "A {i} promoted");
    }
    // A scan of ten rings of one-hit keys.
    for i in 0..10 * n {
        fill(&c, &key('s', i), i);
    }
    for i in 0..500 {
        assert_eq!(
            ring(&c, &key('A', i)),
            Some(Ring::M),
            "A {i} survives the scan"
        );
    }
}

#[test]
fn main_keeps_what_is_hit_and_evicts_the_rest() {
    let c = cache();
    let n = per_s(&c);
    let m = per_m(&c);
    fill_main(&c);
    // Set A, promoted and never hit again; H, promoted and hit often.
    let hot = key('H', 0);
    fill(&c, &hot, 0);
    hit(&c, &hot, 0);
    for i in 0..200 {
        fill(&c, &key('A', i), i);
        hit(&c, &key('A', i), i);
    }
    for i in 0..2 * n {
        fill(&c, &key('f', i), i);
    }
    assert_eq!(ring(&c, &hot), Some(Ring::M));
    // Churn M eight times over with new entries, each hit once on
    // probation so it is promoted; hit H every 200 of them.
    for i in 0..8 * m {
        let k = key('c', i);
        fill(&c, &k, i);
        hit(&c, &k, i);
        if i % 200 == 0 {
            hit(&c, &hot, 0);
        }
    }
    assert_eq!(
        ring(&c, &hot),
        Some(Ring::M),
        "H is hit faster than M turns over"
    );
    for i in 0..200 {
        assert_eq!(ring(&c, &key('A', i)), None, "A {i} was never hit in M");
    }
    let st = c.stats();
    assert!(st.promotions >= 8 * m / 2, "{st:?}");
}

/// 17 hashes in one bucket (one stripe, so the bucket is
/// `bucket_of(h, buckets)`), each with its own key.
fn same_bucket(c: &EntryCache) -> (u64, Vec<(u64, Vec<u8>)>) {
    let buckets = c.layout().buckets;
    let h0 = key_hash(b"bucket-base");
    let b = bucket_of(h0, buckets);
    let mut out = Vec::new();
    let mut j = 0u64;
    while out.len() < 17 {
        let h = h0 ^ (j << 12);
        j += 1;
        if bucket_of(h, buckets) == b && !out.iter().any(|(x, _)| *x == h) {
            let k = format!("b{:07}", out.len()).into_bytes();
            out.push((h, k));
        }
        assert!(j < 1 << 20, "could not find 17 hashes in one bucket");
    }
    (b, out)
}

/// Churns S with keys outside bucket `b`.
fn churn_elsewhere(c: &EntryCache, b: u64, count: u64) {
    let buckets = c.layout().buckets;
    let mut i = 0;
    let mut done = 0;
    while done < count {
        let k = key('x', i);
        i += 1;
        if bucket_of(key_hash(&k), buckets) == b {
            continue;
        }
        fill(c, &k, i);
        done += 1;
    }
}

#[test]
fn a_full_bucket_replaces_its_lowest_frequency_probation_entry() {
    let c = cache();
    let (_, hs) = same_bucket(&c);
    for (i, (h, k)) in hs.iter().take(16).enumerate() {
        assert_eq!(
            c.fill(*h, k, Some(&val(i as u64)), SEQ, SEQ),
            Fill::Live,
            "way {i}"
        );
    }
    // Every way but 7 is hit once.
    for (i, (h, k)) in hs.iter().take(16).enumerate() {
        if i != 7 {
            assert!(c.get(*h, k, SEQ).is_some(), "way {i}");
        }
    }
    let (h16, k16) = &hs[16];
    assert_eq!(c.fill(*h16, k16, Some(&val(16)), SEQ, SEQ), Fill::Live);
    assert_eq!(
        c.peek(hs[7].0, &hs[7].1),
        None,
        "way 7 had the lowest frequency"
    );
    for (i, (h, k)) in hs.iter().enumerate() {
        if i != 7 {
            assert!(c.peek(*h, k).is_some(), "entry {i} stays");
        }
    }
}

#[test]
fn a_full_bucket_of_main_entries_drops_the_fill() {
    let c = cache();
    let n = per_s(&c);
    let (b, hs) = same_bucket(&c);
    fill_main_except(&c, Some(b));
    for (i, (h, k)) in hs.iter().take(16).enumerate() {
        assert_eq!(
            c.fill(*h, k, Some(&val(i as u64)), SEQ, SEQ),
            Fill::Live,
            "way {i}"
        );
        assert!(c.get(*h, k, SEQ).is_some());
    }
    churn_elsewhere(&c, b, 2 * n);
    for (i, (h, k)) in hs.iter().take(16).enumerate() {
        assert_eq!(
            c.peek(*h, k).map(|v| v.ring),
            Some(Ring::M),
            "way {i} promoted"
        );
    }
    let before = c.stats().dropped_fills;
    let (h16, k16) = &hs[16];
    assert_eq!(c.fill(*h16, k16, Some(&val(16)), SEQ, SEQ), Fill::Dropped);
    assert_eq!(c.stats().dropped_fills, before + 1, "dropped and counted");
    assert_eq!(c.peek(*h16, k16), None);
    for (i, (h, k)) in hs.iter().take(16).enumerate() {
        assert!(c.peek(*h, k).is_some(), "way {i} stays");
    }
}

#[test]
fn a_killed_entry_frees_its_way() {
    let c = cache();
    let (_, hs) = same_bucket(&c);
    for (i, (h, k)) in hs.iter().take(16).enumerate() {
        assert_eq!(c.fill(*h, k, Some(&val(i as u64)), SEQ, SEQ), Fill::Live);
        // All hit, so no probation entry is a cheap victim.
        assert!(c.get(*h, k, SEQ).is_some());
    }
    c.kill(hs[3].0, &hs[3].1);
    let (h16, k16) = &hs[16];
    assert_eq!(c.fill(*h16, k16, Some(&val(16)), SEQ, SEQ), Fill::Live);
    for (i, (h, k)) in hs.iter().enumerate() {
        if i != 3 {
            assert!(
                c.peek(*h, k).is_some(),
                "entry {i}: the dead way was reused"
            );
        }
    }
}
