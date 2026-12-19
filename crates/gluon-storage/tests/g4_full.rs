//! Slice 043, acceptance 4: **a cache full of protected key pages still
//! serves every read correctly**; run pages are read and returned, even
//! if never admitted.
//!
//! The store (one L0 table, `C` = 512) has more `Key`-class pages (groups
//! with runs) than the caches below hold. Each cache (one shard: under
//! 1 MiB) is first filled with key pages: an inline key of every group is
//! read, twice, so the cache holds nothing but protected key pages (at a
//! share of 100%, set explicitly: slice 061 made the default 50). Then every read runs against a `BTreeMap` model
//! (`g4_util::check_every_read`): every key by `get` (run values of 700 B
//! and 1,500 B, some across two run pages, inline values, empty values,
//! tombstones), absent keys (keys of `FF` bytes among them), `multi_get`
//! batches, and scans with limits and to the end. The charge and capacity
//! invariants hold after each step.
//!
//! Caches of exactly 1, 2 and 3 pages, 64 KiB and 512 KiB, and one a byte
//! short of a page (it caches nothing).
//!
//! Slice 055 (S3-FIFO, ruling 5 on its red tests): the ghost's keys are
//! charged against the shard, so a full cache holds its capacity less the
//! ghost's charge, in whole pages: `(capacity - ghost_bytes) / PAGE_COST`
//! (`BlockCache::s3fifo_stats`), and no longer the capacity's pages. Every
//! cache here is one shard (under 1 MiB).
//!
//! A guard on `main` (every page is CLOCK's, and reads are correct): it
//! fails if a change lets protected key pages starve a read of the run
//! page it needs, or charge pages it did not admit.

mod g3c_util;
mod g3d_util;
mod g4_util;

use g4_util::*;

/// [`read_opts`] at an explicit `key_page_share` of 100, the share this
/// target was written for (slice 043's default; slice 061 made the default
/// 50, which `kps_default.rs` tests).
fn opts_at_full_share(cache: u64) -> gluon_storage::Options {
    let mut o = read_opts(cache);
    o.key_page_share = 100;
    o
}

fn store() -> Store {
    fn deleted(i: usize) -> bool {
        i % 11 == 3
    }
    let s = Store::build(
        "full",
        &[
            Region::new("a", 6_000, quarter_runs),
            Region {
                deleted,
                ..Region::new("b", 1_000, mixed)
            },
            Region::new("c", 600, all_run),
        ],
    );
    let with_runs = (0..s.geo.groups()).filter(|&o| s.run_pages(o) > 0).count() as u64;
    assert!(
        with_runs > capacity_pages(512 << 10),
        "test bug: {with_runs} Key-class pages do not overfill a 512 KiB cache"
    );
    s
}

fn full_of_key_pages(s: &Store, cache: u64) {
    let ctx = format!("full: cache {cache} B ({} pages)", capacity_pages(cache));
    for seed in g4_seeds(2) {
        let ctx = format!("{ctx}, seed {seed}");
        let (db, log) = s.open(opts_at_full_share(cache), &ctx);
        let groups: Vec<u32> = (0..s.geo.groups())
            .filter(|&o| s.run_pages(o) > 0)
            .collect();
        let keys = inline_key_per_group(s, &groups, usize::MAX);
        for _ in 0..2 {
            for k in &keys {
                get_logged(&db, &log, s, k, &ctx);
            }
        }
        let pages = db.page_cache().expect("a block cache");
        assert_eq!(pages.shards(), 1, "{ctx}: test bug: more than one shard");
        assert_eq!(
            pages.shard_capacity(),
            cache,
            "{ctx}: test bug: shard capacity"
        );
        let ghost = pages.s3fifo_stats(0).ghost_bytes;
        assert!(
            ghost <= cache,
            "{ctx}: the ghost is charged {ghost} B of {cache} B"
        );
        let want = ((cache - ghost) / PAGE_COST).min(keys.len() as u64);
        assert_eq!(
            db.cache_entries(),
            want,
            "{ctx}: the cache is not full of key pages after reading {} of them: {want} pages \
             of {PAGE_COST} B fit in {cache} B beside a ghost charged {ghost} B",
            keys.len()
        );
        assert_charge(&db, cache, &ctx);
        check_every_read(&db, s, cache, seed, &ctx);
        db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    }
}

#[test]
fn a_cache_of_one_page_full_of_a_key_page_serves_every_read() {
    full_of_key_pages(&store(), PAGE_COST);
}

#[test]
fn a_cache_of_two_and_three_pages_full_of_key_pages_serves_every_read() {
    let s = store();
    full_of_key_pages(&s, 2 * PAGE_COST);
    full_of_key_pages(&s, 3 * PAGE_COST);
}

#[test]
fn a_64_kib_cache_full_of_key_pages_serves_every_read() {
    full_of_key_pages(&store(), 64 << 10);
}

#[test]
fn a_512_kib_cache_full_of_key_pages_serves_every_read() {
    full_of_key_pages(&store(), 512 << 10);
}

/// A cache a byte short of one page holds nothing, and every read is
/// still correct.
#[test]
fn a_cache_smaller_than_a_page_holds_nothing_and_serves_every_read() {
    let s = store();
    let cache = PAGE_COST - 1;
    for seed in g4_seeds(2) {
        let ctx = format!("full: cache {cache} B, seed {seed}");
        let (db, _log) = s.open(read_opts(cache), &ctx);
        check_every_read(&db, &s, cache, seed, &ctx);
        assert_eq!(db.cache_entries(), 0, "{ctx}: a page was cached");
        db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    }
}
