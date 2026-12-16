//! Slice 055 test helpers: the recorded YCSB C trace, the replay of the
//! real `BlockCache` over a trace, and the cases that both
//! `s3fifo_replay.rs` and `s3fifo_canary.rs` run.
//!
//! # The fixture `ycsb-c-1m-8m.gets`
//!
//! The block cache gets of the h2h YCSB C cell, recorded with
//! `gluon-bench run --cache-trace` (slice 055's recorder) on `main`
//! `59fcb35` + the recorder `5016f77`, and reduced to the gets alone:
//!
//! ```sh
//! gluon-bench load --dir s --keys 1000000 --key-size 16 --value-size 100 --seed 1 \
//!   --order random --uncached --block-cache 8M --gluon-background threads --settle compact
//! gluon-bench run ycsb-c --dir s --ops 600000 --dist zipf --uncached --block-cache 8M \
//!   --gluon-background threads --warmup-scan --scan-len 100 --readers 1 --writers 0 \
//!   --cache-trace c.trace
//! ```
//!
//! The record has 969,059 events, exactly as the 2026-12-16 baseline's
//! (`the design notes`), and
//! `cache_replay` gives the same numbers on it: today 306,312 timed misses
//! (equal to the run's `query_read_ops`, 0 replay mismatches), `s3fifo`
//! 267,601 (-12.64%), `s3fifo-1` 268,300 (-12.41%). Every insert in it is a
//! `Normal` insert after a missed get (a key page with no run), so the gets
//! alone are the trace: the replay gets each key and inserts it `Normal`
//! on a miss, as the engine does.
//!
//! Layout (little-endian): `b"g055gets"`; `u32` version 1; `u32` file
//! count `n` (at most 2); `n` × `u64` table file numbers, ascending; `u32`
//! gets in the warm-up (the full scan, before the recorder's mark); `u32`
//! gets in all; then one `u16` per get, `slot << 15 | page`: the key is
//! `(files[slot], page << 2)` (class 0, a key page). 1,263,030 bytes.

#![allow(dead_code)]

use std::sync::Arc;

use gluon_storage::cache::{BlockCache, PAGE_CHARGE, Priority};

/// The fixture's bytes.
pub const YCSB_C: &[u8] = include_bytes!("ycsb-c-1m-8m.gets");

/// XXH3-64 (seed 0) of [`YCSB_C`]: the fixture is the one calibrated.
pub const YCSB_C_XXH3: u64 = 0xa361_880e_5027_e0be;

/// The h2h cache: 8 MiB in 16 shards of 512 KiB (121 pages each), the
/// default shares (`key_page_share` 100, `meta_page_share` 50).
pub const H2H_CAPACITY: u64 = 8 << 20;
pub const H2H_SHARDS: usize = 16;

/// A parsed trace: every get's key, and where the timed run starts.
pub struct Trace {
    pub keys: Vec<(u64, u64)>,
    pub timed_from: usize,
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
}

/// Parses the fixture (panics on a malformed one: it is a test input).
pub fn ycsb_c() -> Trace {
    let b = YCSB_C;
    assert_eq!(&b[..8], b"g055gets", "fixture magic");
    assert_eq!(u32_at(b, 8), 1, "fixture version");
    let n = u32_at(b, 12) as usize;
    assert!((1..=2).contains(&n), "fixture: {n} files");
    let mut at = 16;
    let files: Vec<u64> = (0..n)
        .map(|i| u64::from_le_bytes(b[at + 8 * i..at + 8 * i + 8].try_into().expect("8 bytes")))
        .collect();
    at += 8 * n;
    let warm = u32_at(b, at) as usize;
    let total = u32_at(b, at + 4) as usize;
    at += 8;
    assert_eq!(b.len(), at + 2 * total, "fixture length");
    let (words, rest) = b[at..].as_chunks::<2>();
    assert!(rest.is_empty(), "fixture: a trailing byte");
    let keys = words
        .iter()
        .map(|&w| {
            let v = u16::from_le_bytes(w);
            let slot = usize::from(v >> 15);
            assert!(slot < n, "fixture: file slot {slot}");
            (files[slot], u64::from(v & 0x7FFF) << 2)
        })
        .collect();
    Trace {
        keys,
        timed_from: warm,
    }
}

/// The value the replay caches: the policy is all that is measured.
pub type ReplayCache = BlockCache<(), Arc<()>>;

/// Replays `t` through `cache` as the engine reads: get each key, and on
/// a miss insert it `Normal` at `PAGE_CHARGE`. Returns the timed run's
/// misses.
pub fn replay(cache: &ReplayCache, t: &Trace) -> u64 {
    let unit = Arc::new(());
    let mut misses = 0u64;
    for (i, &(f, k)) in t.keys.iter().enumerate() {
        if cache.get(f, k).is_none() {
            if i >= t.timed_from {
                misses += 1;
            }
            cache.insert_with(f, k, Arc::clone(&unit), PAGE_CHARGE, Priority::Normal);
        }
    }
    misses
}

/// The h2h cache, made as the engine's (16 shards, default shares).
pub fn h2h_cache() -> ReplayCache {
    let c = ReplayCache::with_shares(H2H_CAPACITY, H2H_SHARDS, 100, 50);
    assert_eq!(c.shards(), H2H_SHARDS);
    assert_eq!(c.shard_capacity(), 512 << 10);
    c
}

// ---------------------------------------------------------------------------
// Test 1 (a): the recorded YCSB C trace.

/// Today's policy (CLOCK, slice 043) on the fixture: `cache_replay`'s
/// "today (replayed)" row, and this file's red run on `main`.
pub const C_OLD_MISSES: u64 = 306_312;
/// `cache_replay`'s `s3fifo` model (promotion when the count is above 1)
/// on the fixture, 121 pages per shard, ghost uncharged.
pub const C_S3FIFO_MODEL: u64 = 267_601;
/// `cache_replay`'s `s3fifo-1` model (promotion when the count is above
/// 0, the rule of the slice's §2.1) on the fixture.
pub const C_S3FIFO_1_MODEL: u64 = 268_300;

/// Checks the misses of the real cache on the fixture against the gates:
/// at most the `s3fifo` model + 1%, and at most 0.90 × today's.
pub fn check_c_gate(misses: u64) -> Result<(), String> {
    let model_gate = C_S3FIFO_MODEL * 101 / 100;
    let old_gate = C_OLD_MISSES * 9 / 10;
    let pct = |m: u64, base: u64| 100.0 * (m as f64 - base as f64) / base as f64;
    if misses > model_gate || misses > old_gate {
        return Err(format!(
            "YCSB C replay: {misses} timed misses ({:+.2}% vs today's {C_OLD_MISSES}, {:+.2}% vs \
             the s3fifo model's {C_S3FIFO_MODEL}); gates: at most {model_gate} (model + 1%) and \
             at most {old_gate} (0.90 x today)",
            pct(misses, C_OLD_MISSES),
            pct(misses, C_S3FIFO_MODEL),
        ));
    }
    Ok(())
}

/// Test 1 (a), as a case: the fixture through the real h2h cache meets
/// the gates; then the shards' S3-FIFO state is consistent.
pub fn ycsb_c_case() {
    let t = ycsb_c();
    let c = h2h_cache();
    let misses = replay(&c, &t);
    if let Err(e) = check_c_gate(misses) {
        panic!("{e}");
    }
    check_shards(&c, "after the YCSB C replay");
}

// ---------------------------------------------------------------------------
// Test 1 (b): a hot set through a stream of one-hit pages.

/// One shard of the h2h cache (512 KiB, 121 pages).
pub const HOT_CAPACITY: u64 = 512 << 10;
/// Hot pages: about 40% of the shard.
pub const HOT_PAGES: u64 = 48;
/// Rounds of the timed run.
pub const HOT_ROUNDS: u64 = 50;
/// One-hit pages after each hot page's get.
pub const HOT_FRESH: u64 = 5;

/// The trace: a warm-up of 3 gets of each hot page (file 1, page `h`),
/// then `HOT_ROUNDS` rounds that each get every hot page once (in the
/// order `(7j + r) mod 48`), each followed by `HOT_FRESH` gets of pages
/// never seen before (file 2). A hot page's reuse distance is 288 gets,
/// over twice the shard's 121 pages; the ghost remembers about 109.
pub fn hot_set_trace() -> Trace {
    let mut keys = Vec::new();
    for h in 0..HOT_PAGES {
        for _ in 0..3 {
            keys.push((1, h << 2));
        }
    }
    let timed_from = keys.len();
    let mut n = 0u64;
    for r in 0..HOT_ROUNDS {
        for j in 0..HOT_PAGES {
            keys.push((1, ((7 * j + r) % HOT_PAGES) << 2));
            for _ in 0..HOT_FRESH {
                keys.push((2, n << 2));
                n += 1;
            }
        }
    }
    Trace { keys, timed_from }
}

/// The timed one-hit pages: compulsory misses under any policy.
pub const HOT_COMPULSORY: u64 = HOT_ROUNDS * HOT_PAGES * HOT_FRESH;
/// `cache_replay`'s `s3fifo` and `s3fifo-1` models on this trace (121
/// pages; also at 120): 12,000, the compulsory misses alone. The models'
/// code, ported line by line and checked to give the tool's numbers on the
/// fixture, also gives 13,350 with promotion out of the small FIFO
/// removed (the canary `S3fifoNeverPromotes`).
pub const HOT_S3FIFO_MODEL: u64 = 12_000;
/// Today's policy (CLOCK, slice 043) on this trace: 14,365, measured by
/// the red run of `s3fifo_replay.rs` on `main` `59fcb35` (of the 2,400 timed
/// hot gets, 2,365 miss).
pub const HOT_OLD_MISSES: u64 = 14_365;

pub fn check_hot_gate(misses: u64) -> Result<(), String> {
    let model_gate = HOT_S3FIFO_MODEL * 101 / 100;
    let old_gate = HOT_OLD_MISSES * 9 / 10;
    if misses > model_gate || misses > old_gate {
        return Err(format!(
            "hot set replay: {misses} timed misses ({} of them one-hit pages); today's policy \
             {HOT_OLD_MISSES}, the s3fifo model {HOT_S3FIFO_MODEL}; gates: at most {model_gate} \
             (model + 1%) and at most {old_gate} (0.90 x today)",
            HOT_COMPULSORY
        ));
    }
    Ok(())
}

/// Test 1 (b), as a case.
pub fn hot_set_case() {
    let t = hot_set_trace();
    let c = ReplayCache::with_shares(HOT_CAPACITY, 1, 100, 50);
    let misses = replay(&c, &t);
    if let Err(e) = check_hot_gate(misses) {
        panic!("{e}");
    }
    check_shards(&c, "after the hot set replay");
}

/// With only `Normal` entries held: every entry is on a queue, the queues'
/// charges are the usage, and each shard's entries and ghost fit its
/// capacity.
pub fn check_shards(c: &ReplayCache, ctx: &str) {
    let (mut entries, mut bytes) = (0u64, 0u64);
    for s in 0..c.shards() {
        let st = c.s3fifo_stats(s);
        entries += st.small_entries + st.main_entries;
        bytes += st.small_bytes + st.main_bytes;
        assert!(
            st.small_bytes + st.main_bytes + st.ghost_bytes <= c.shard_capacity(),
            "{ctx}: shard {s}: entries {} B + ghost {} B above the shard's {} B: {st:?}",
            st.small_bytes + st.main_bytes,
            st.ghost_bytes,
            c.shard_capacity()
        );
        assert!(
            st.ghost_bytes >= 16 * st.ghost_entries,
            "{ctx}: shard {s}: the ghost's {} keys charged {} B, under 16 B a key: {st:?}",
            st.ghost_entries,
            st.ghost_bytes
        );
    }
    assert_eq!(entries, c.entries(), "{ctx}: entries on the queues");
    assert_eq!(bytes, c.usage(), "{ctx}: the queues' charge");
}

/// The text of a caught panic.
pub fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = e.downcast_ref::<String>() {
        s.clone()
    } else if let Some(s) = e.downcast_ref::<&str>() {
        (*s).to_string()
    } else {
        "a panic without a message".to_string()
    }
}
