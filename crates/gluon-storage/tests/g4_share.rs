//! Slice 043, acceptance 5 and Contents 4: **`Options::key_page_share`**
//! (percent, default 50 since slice 061 (100 before), valid `0..=100`).
//!
//! This target names the new field, so it does not compile until the
//! field exists (the brief allows that for this one field; every other
//! `g4_*` target compiles on `main` and fails on behaviour).
//!
//! - **Default and validation:** `Options::default().key_page_share` is
//!   50 (slice 061; it was 100); an open with 101, 150 or 255 is
//!   `InvalidArgument`; 0, 1, 50, 99 and 100 open.
//! - **At 0% nothing is protected:** no protected charge, and the
//!   workload of `g4_priority.rs` (key pages of 20% of the cache, then a
//!   stream of run pages of over 4x the cache, each needed by a `get`)
//!   loses at least 95% of the key pages. Slice 055: that stream's run
//!   pages are each read by about 2.7 consecutive `get`s, so they are hit
//!   and churn S3-FIFO's main queue; the replay tool's `s3fifo-1` model,
//!   ghost charged, keeps 0 of 48 (see `g4_priority.rs`). Over a one-hit
//!   stream (`g4_stream_util::Stream::OneHit`) the same pages, hit twice,
//!   are all kept (ruling 5: "hit pages now survive a one-hit stream"; the
//!   model keeps 48 of 48, CLOCK none).
//! - **At 100% key pages are never evicted by run pages while they fit:**
//!   the same workload keeps every one.
//! - **At 50%:** key pages of about 15% of the cache (with the stream's
//!   own, about 22%) fit the share and are all kept; key pages of about
//!   80% of the cache overflow it, and the stream leaves about the share:
//!   at least the share's pages less the stream's own key pages (which may
//!   take protected room: "within the protected set, `Key` frames evict
//!   each other") less 8 pages of slack, and at most the share's pages
//!   plus 8 ("above the share, key pages compete as `Normal`"), with no
//!   more than the share's charge protected. Slice 055 (ruling 5): the
//!   upper bound follows the S3-FIFO rule. The pages above the share were
//!   hit (frequency 2) and so reach the main queue, but this stream's run
//!   pages are hit too and churn main: the `s3fifo-1` model, ghost
//!   charged, keeps 103 or 104 (the share's 120 pages less the stream's
//!   17 key pages, and at most one page above it), so the bound stays the
//!   share plus 8. The probe reads the keys in reverse
//!   (`g4_stream_util::Probe::Reversed`): in order, its own misses demote
//!   protected pages it has yet to read, and whether those survive until
//!   it reaches them depends on where a demoted page goes, which the slice
//!   leaves to the implementer (the model: 0 to 103 kept in order, 103 or
//!   104 in reverse; CLOCK 103 in order, 104 in reverse).
//! - **Every read is correct at every share** (0, 1, 50, 100), on a cache
//!   of 1 MiB and one of 64 KiB, with the charge and capacity invariants
//!   after each step.
//!
//! The share is of the whole cache's capacity in bytes; with pages of
//! `PAGE_CHARGE + ENTRY_OVERHEAD` bytes, 50% of 1 MiB is about 121 pages
//! (60 per shard of the two a 1 MiB cache has). Whether the implementer
//! applies the share per shard or over the cache, the bounds above hold.

mod g3c_util;
mod g3d_util;
mod g4_stream_util;
mod g4_util;

use gluon_storage::{Error, Options};

use g4_stream_util::*;
use g4_util::*;

const CACHE: u64 = 1 << 20;

fn with_share(cache: u64, share: u8) -> Options {
    let mut o = read_opts(cache);
    o.key_page_share = share;
    o
}

/// Slice 061: the default is 50 (slice 043 shipped 100; POC I7).
#[test]
fn key_page_share_defaults_to_50() {
    assert_eq!(Options::default().key_page_share, 50);
}

#[test]
fn key_page_share_is_validated() {
    let s = Store::build("validate", &[Region::new("k", 200, quarter_runs)]);
    for bad in [101u8, 150, 255] {
        let ctx = format!("key_page_share {bad}");
        let r = gluon_storage::Db::open(
            std::sync::Arc::new(s.sim.clone()),
            g3c_util::dir(),
            with_share(CACHE, bad),
        );
        match r {
            Err(Error::InvalidArgument(_)) => {}
            Err(e) => panic!("{ctx}: open must be InvalidArgument, got {e:?}"),
            Ok(db) => {
                db.close().unwrap();
                panic!("{ctx}: open must be InvalidArgument, it opened");
            }
        }
    }
    for good in [0u8, 1, 50, 99, 100] {
        let ctx = format!("key_page_share {good}");
        let (db, _log) = s.open(with_share(CACHE, good), &ctx);
        g3c_util::check_gets(&db, &s.model, &s.keys, &ctx);
        db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    }
}

/// Key pages of about `frac` of the cache from the `k` region.
fn k_keys(s: &Store, frac_percent: u64, ctx: &str) -> Vec<Vec<u8>> {
    let cap = capacity_pages(CACHE);
    let want = (cap * frac_percent / 100) as usize;
    let keys = inline_key_per_group(s, &s.groups_of("k"), want);
    assert_eq!(keys.len(), want, "{ctx}: test bug: too few k groups");
    for k in &keys {
        let o = s.group(k);
        assert!(s.run_pages(o) > 0, "{ctx}: test bug: group {o} has no run");
    }
    keys
}

fn run_stream(share: u8, frac_percent: u64, k_region: usize) -> StreamResult {
    run_stream_with(
        share,
        frac_percent,
        k_region,
        Stream::EveryKey,
        Probe::InOrder,
    )
    .0
}

/// The workload with the stream and probe given; also the protected
/// charge after the probe.
fn run_stream_with(
    share: u8,
    frac_percent: u64,
    k_region: usize,
    stream: Stream,
    probe: Probe,
) -> (StreamResult, u64) {
    let ctx = format!(
        "share {share}%, key pages of {frac_percent}% of the cache, {stream:?} stream, \
         {probe:?} probe"
    );
    let s = share_store(&ctx, k_region, 1_700, 3_000);
    let keys = k_keys(&s, frac_percent, &ctx);
    let (db, log) = s.open(with_share(CACHE, share), &ctx);
    let r = key_pages_against(&db, &log, &s, &keys, CACHE, stream, probe, &ctx);
    assert!(
        r.stream_pages >= 4 * r.capacity_pages,
        "{ctx}: test bug: a stream of {} run pages for {} cache pages",
        r.stream_pages,
        r.capacity_pages
    );
    let protected = db.cache_protected_usage();
    (r, protected)
}

#[test]
fn at_share_0_nothing_is_protected() {
    let (r, protected) = run_stream_with(0, 20, 2_100, Stream::EveryKey, Probe::InOrder);
    assert_eq!(protected, 0, "share 0%: {r:?}: {protected} B protected");
    assert!(
        r.kept * 20 <= r.loaded,
        "share 0%: {r:?}: {} of {} key pages survived a stream of run pages of {:.1}x the \
         cache, each page hit by the gets after the one that read it; at 0% nothing is \
         protected",
        r.kept,
        r.loaded,
        r.stream_pages as f64 / r.capacity_pages as f64
    );
}

/// Slice 055 (ruling 5): at 0% the key pages are `Normal`, and those hit
/// twice survive a one-hit stream of run pages of over 4x the cache.
#[test]
fn at_share_0_key_pages_that_were_hit_survive_a_one_hit_run_stream() {
    let (r, protected) = run_stream_with(0, 20, 2_100, Stream::OneHit, Probe::InOrder);
    assert_eq!(protected, 0, "share 0%: {r:?}: {protected} B protected");
    assert_eq!(
        r.kept,
        r.loaded,
        "share 0%: {r:?}: a one-hit stream of {:.1}x the cache evicted {} of the {} key \
         pages, each hit twice before it: a page hit on the small queue moves to main, and \
         a one-hit stream leaves main alone",
        r.stream_pages as f64 / r.capacity_pages as f64,
        r.loaded - r.kept,
        r.loaded
    );
}

#[test]
fn at_share_100_key_pages_that_fit_are_never_evicted_by_run_pages() {
    let r = run_stream(100, 20, 2_100);
    assert_eq!(
        r.kept,
        r.loaded,
        "share 100%: {r:?}: run pages evicted {} of {} key pages that fit",
        r.loaded - r.kept,
        r.loaded
    );
}

#[test]
fn at_share_50_key_pages_within_the_share_are_kept() {
    let r = run_stream(50, 15, 2_100);
    assert!(
        r.loaded + r.stream_key_pages < r.capacity_pages * 50 / 100 - 16,
        "test bug: {r:?} does not fit the share with room per shard"
    );
    assert_eq!(
        r.kept,
        r.loaded,
        "share 50%: {r:?}: run pages evicted {} of {} key pages within the share",
        r.loaded - r.kept,
        r.loaded
    );
}

#[test]
fn at_share_50_key_pages_above_the_share_compete() {
    let (r, protected) = run_stream_with(50, 80, 8_600, Stream::EveryKey, Probe::Reversed);
    assert!(
        protected <= CACHE * 50 / 100,
        "share 50%: {r:?}: {protected} B protected, past the share of {} B",
        CACHE * 50 / 100
    );
    let share_pages = r.capacity_pages * 50 / 100;
    let lo = share_pages - r.stream_key_pages - 8;
    let hi = share_pages + 8;
    assert!(
        (lo..=hi).contains(&r.kept),
        "share 50%: {r:?}: {} of {} key pages (about 80% of the cache) survived a stream of \
         run pages of {:.1}x the cache; the share protects about {share_pages} pages: want \
         {lo}..={hi} (fewer: protected pages were evicted; more: pages above the share \
         were protected)",
        r.kept,
        r.loaded,
        r.stream_pages as f64 / r.capacity_pages as f64
    );
}

#[test]
fn every_read_is_correct_at_every_share() {
    let s = Store::build(
        "every-read",
        &[
            Region::new("a", 1_500, quarter_runs),
            Region::new("b", 1_500, mixed),
            Region::new("c", 1_000, all_run),
        ],
    );
    for cache in [CACHE, 64 << 10] {
        for share in [0u8, 1, 50, 100] {
            for seed in g4_seeds(1) {
                let ctx = format!("every read, cache {cache} B, share {share}%");
                let (db, _log) = s.open(with_share(cache, share), &ctx);
                check_every_read(&db, &s, cache, seed, &ctx);
                db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
            }
        }
    }
}
