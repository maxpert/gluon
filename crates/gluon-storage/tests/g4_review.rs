//! Slice 043 review: three test gaps the review found, closed.
//!
//! 1. **Key pages first read by `multi_get` are `Protected`** (Contents 2:
//!    "key page on a point read or scan: `Protected`"). `g4_priority.rs`
//!    covers key pages first read by `get`; here the same workload loads
//!    the key pages with `Db::multi_get` instead, at a share of 100: a
//!    stream of run pages (each needed by a `get`, over 4x the cache) must
//!    leave every one resident. Fails if `multi_get`'s batch view of the
//!    cache admits its key pages as `Normal`.
//! 2. **Key pages first read by a scan are `Normal`** (slice 062, which
//!    reverses 043's rule here: a scan's key pages no longer take
//!    protection, so a long scan cannot push point reads' key pages out of
//!    it): key pages of groups with runs, loaded by a scan over their
//!    groups at a share of 100, are all resident and none is protected.
//!    Fails if the scan's fill admits its key pages as `Protected`.
//! 3. **The bypass pre-check** (`cache.rs`, "Bypass"): on one shard of
//!    4C at a share of 50, holding two `Protected` entries of C and one
//!    `Normal` entry of C, a `Normal` insert charged 2.5C could fit only
//!    by evicting protected entries (4C - 2C < 2.5C), so it is bypassed
//!    *before* anything is evicted: the `Normal` entry already held
//!    survives. Without the pre-check, room is sought from the unprotected
//!    entries first, the `Normal` entry is evicted, and only then is the
//!    insert found not to fit.

mod g3c_util;
mod g3d_util;
mod g4_util;

use std::sync::Arc;

use gluon_storage::cache::{BlockCache, ENTRY_OVERHEAD, Priority};
use gluon_storage::{Db, Options};

use g3c_util::show;
use g3d_util::LogFs;
use g4_util::*;

const CACHE: u64 = 1 << 20;

/// The read options at an explicit share of 100.
fn opts_at_full_share() -> Options {
    let mut o = read_opts(CACHE);
    o.key_page_share = 100;
    o
}

/// The `k` groups' key pages (groups with runs) of about 20% of the cache,
/// one inline key of each, checked to be what the test needs.
fn key_set(s: &Store, ctx: &str) -> Vec<Vec<u8>> {
    let cap = capacity_pages(CACHE);
    let groups = s.groups_of("k");
    let keys = inline_key_per_group(s, &groups, (cap / 5) as usize);
    assert!(
        keys.len() as u64 >= cap / 6,
        "{ctx}: test bug: {} key pages, want about {}",
        keys.len(),
        cap / 5
    );
    for k in &keys {
        let o = s.group(k);
        assert!(s.run_pages(o) > 0, "{ctx}: test bug: group {o} has no run");
    }
    keys
}

/// How many of `keys` a `get` answers with no table read: their key pages
/// are resident.
fn resident(db: &Db, log: &LogFs, s: &Store, keys: &[Vec<u8>], ctx: &str) -> u64 {
    keys.iter()
        .filter(|k| get_logged(db, log, s, k, ctx).is_empty())
        .count() as u64
}

/// Every key of the `t` region through `get`: every run page of the region
/// read once and needed by its `get`. Returns the run pages streamed.
fn run_stream(db: &Db, log: &LogFs, s: &Store, ctx: &str) -> u64 {
    let t_groups = s.groups_of("t");
    for &o in &t_groups {
        for k in s.keys_of(o) {
            get_logged(db, log, s, &k, ctx);
        }
    }
    let pages: u64 = t_groups.iter().map(|&o| s.run_pages(o)).sum();
    assert!(
        pages >= 4 * capacity_pages(CACHE),
        "{ctx}: test bug: a stream of {pages} run pages for {} cache pages",
        capacity_pages(CACHE)
    );
    pages
}

/// Gap 1: key pages first read by `multi_get` stay cached through a stream
/// of run pages at a share of 100.
#[test]
fn multi_get_key_pages_are_protected() {
    let ctx = "share 100, Key pages first read by multi_get";
    let s = share_store(ctx, 2_100, 1_700, 3_000);
    let keys = key_set(&s, ctx);
    let (db, log) = s.open(opts_at_full_share(), ctx);

    // Load: one multi_get of every key (each reads its key page alone),
    // then a second that must read nothing.
    g3c_util::check_multi_get(&db, &s.model, &keys, &format!("{ctx}: load"));
    let loaded_reads = table_reads(&log, &s.file);
    assert!(
        !loaded_reads.is_empty(),
        "{ctx}: test bug: the first multi_get read nothing (the pages were cached already)"
    );
    g3c_util::check_multi_get(&db, &s.model, &keys, &format!("{ctx}: reload"));
    let again = table_reads(&log, &s.file);
    assert!(
        again.is_empty(),
        "{ctx}: test bug: a second multi_get of the set read {} times: the set did not fit",
        again.len()
    );
    let protected = db.cache_protected_usage();
    assert_charge(&db, CACHE, &format!("{ctx}: after the load"));

    let stream = run_stream(&db, &log, &s, ctx);
    assert_charge(&db, CACHE, &format!("{ctx}: after the stream"));

    let kept = resident(&db, &log, &s, &keys, ctx);
    assert_charge(&db, CACHE, &format!("{ctx}: after the probe"));
    assert_eq!(
        kept,
        keys.len() as u64,
        "{ctx}: a stream of {stream} run pages ({} cache pages) evicted {} of the {} key \
         pages multi_get read (protected charge after the load: {protected} B, want {} B)",
        capacity_pages(CACHE),
        keys.len() as u64 - kept,
        keys.len(),
        keys.len() as u64 * PAGE_COST
    );
    assert_eq!(
        protected,
        keys.len() as u64 * PAGE_COST,
        "{ctx}: the key pages multi_get read are not all protected"
    );
}

/// Gap 2 (slice 062): key pages (of groups with runs) first read by a scan
/// are cached `Normal`, not `Protected`, at a share of 100.
#[test]
fn scan_key_pages_are_normal() {
    let ctx = "share 100, Key pages first read by a scan";
    let s = share_store(ctx, 2_100, 1_700, 3_000);
    let keys = key_set(&s, ctx);
    let groups: Vec<u32> = keys.iter().map(|k| s.group(k)).collect();
    // The set's groups are consecutive `k` groups: one scan reads them all.
    for w in groups.windows(2) {
        assert_eq!(
            w[1],
            w[0] + 1,
            "{ctx}: test bug: the set's groups are not consecutive"
        );
    }
    let first = s.keys_of(groups[0])[0].clone();
    let n: usize = groups.iter().map(|&o| s.keys_of(o).len()).sum();
    let (db, log) = s.open(opts_at_full_share(), ctx);

    // Load: one scan over exactly the set's groups.
    g3c_util::check_scan(
        &db,
        &s.model,
        &first,
        None,
        n,
        &format!("{ctx}: scan from {} limit {n}", show(&first)),
    );
    let scan_reads = table_reads(&log, &s.file);
    assert!(
        !scan_reads.is_empty(),
        "{ctx}: test bug: the scan read nothing (the pages were cached already)"
    );
    let protected = db.cache_protected_usage();
    assert_charge(&db, CACHE, &format!("{ctx}: after the scan"));
    assert_eq!(
        protected,
        0,
        "{ctx}: {protected} B protected ({} pages) after a scan of {} key pages with runs into \
         a fresh cache: slice 062 admits a scan's key pages Normal",
        protected / PAGE_COST,
        keys.len()
    );
    let resident_after = resident(&db, &log, &s, &keys, ctx);
    assert_eq!(
        resident_after,
        keys.len() as u64,
        "{ctx}: only {resident_after} of {} key pages the scan read are resident (admitted \
         Normal, they must still be cached)",
        keys.len()
    );
    assert_eq!(
        db.cache_protected_usage(),
        0,
        "{ctx}: gets that hit the scan's key pages made them protected (a hit promotes nothing)"
    );
}

/// Gap 3: a `Normal` insert that only evicting protected entries would make
/// room for is bypassed before anything is evicted.
#[test]
fn bypass_is_decided_before_any_eviction() {
    const C: u64 = 1_000;
    // Charges are `len + ENTRY_OVERHEAD`.
    let len = |charge: u64| charge - ENTRY_OVERHEAD;
    let cache: BlockCache<u32> = BlockCache::with_key_page_share(4 * C, 1, 50);
    assert_eq!(cache.shards(), 1);

    cache.insert_with(1, 0, Arc::new(10), len(C), Priority::Protected);
    cache.insert_with(1, 1, Arc::new(11), len(C), Priority::Protected);
    cache.insert_with(2, 0, Arc::new(20), len(C), Priority::Normal);
    assert_eq!(
        cache.protected_usage(),
        2 * C,
        "test bug: the two protected entries are not both protected"
    );
    assert_eq!(cache.usage(), 3 * C, "test bug: the setup's charge");
    assert_eq!(cache.entries(), 3, "test bug: the setup's entries");

    // 2.5C: room only by evicting protected entries (4C - 2C < 2.5C).
    cache.insert_with(3, 0, Arc::new(30), len(5 * C / 2), Priority::Normal);

    assert!(
        cache.get(3, 0).is_none(),
        "the insert of 2.5C past 4C - 2C protected was kept"
    );
    assert_eq!(
        cache.get(2, 0).as_deref(),
        Some(&20),
        "the Normal entry was evicted for an insert that was then bypassed (file 2: {:?})",
        cache.file_usage(2)
    );
    assert_eq!(cache.get(1, 0).as_deref(), Some(&10));
    assert_eq!(cache.get(1, 1).as_deref(), Some(&11));
    assert_eq!(cache.protected_usage(), 2 * C);
    assert_eq!(cache.usage(), 3 * C);
    assert_eq!(cache.entries(), 3);
    assert_eq!(cache.file_usage(1), (2, 2 * C));
    assert_eq!(cache.file_usage(2), (1, 0));
    assert_eq!(cache.file_usage(3), (0, 0));
}
