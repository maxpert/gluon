//! Slice 043, acceptance 5 at the default `key_page_share` (100% until
//! slice 061, 50% since: the set of 20% of the cache, with the stream's
//! own key pages, fits either share; the explicit 100% case is
//! `g4_share.rs`'s `at_share_100_...`), with no
//! use of the new field (so this target compiles on `main`; the explicit
//! shares 0%, 50% and 100% and the option's validation are in
//! `g4_share.rs`).
//!
//! The workload (`g4_util::key_pages_against_a_run_stream`), on a 1 MiB
//! cache (about 242 pages):
//!
//! 1. a set of key pages is loaded by `get`s of inline keys (each reads
//!    its key page alone), twice, until every one is a hit;
//! 2. a stream of run pages: every key of a region of 1,500 B values is
//!    read with `get`, so each of its run pages (over 4x the cache) is
//!    read once, needed by a `get` and admitted `Normal`;
//! 3. the set is read again, and the key pages still resident counted.
//!
//! - **`Key` pages are never evicted by run pages while they fit**
//!   (Contents 1, acceptance 5): a set of `Key`-class pages (groups with
//!   runs) of about 20% of the cache is kept whole. On `main` (CLOCK) the
//!   stream evicts all of it: this fails with about 0 kept.
//! - **A key page with no run is `Normal`** (Contents 2: "`Normal` for a
//!   key page with no runs, the `Data` class of §2.3"): the same workload
//!   over a set of `Data`-class pages (groups of 100 B values) loses it.
//!   A guard: it fails if the change protects every key page.
//! - The charge and capacity invariants hold after every phase.
//!
//! **Slice 055 (S3-FIFO, ruling 5 on its red tests).** This stream is not
//! a one-hit stream: a run value is 1,500 B, so each run page is read by
//! about 2.7 consecutive `get`s (a miss, then hits). Replayed through the
//! replay tool's `s3fifo-1` model (promotion at frequency > 0) with the
//! ghost charged, every such run page moves to the main queue and churns
//! it, and the `Data` pages (frequency 2) leave: 0 of 48 kept, for every
//! ghost charge from 0 to 64 B a key and wherever demoted pages go. So the
//! `Normal` guard above holds under S3-FIFO as it did under CLOCK, and is
//! kept. What S3-FIFO adds, the ruling's "hit pages now survive a one-hit
//! stream", is asserted over a stream that is one-hit
//! (`g4_stream_util::Stream::OneHit`: each run page read once): the same
//! `Data` pages, hit twice, are all kept (the model: 48 of 48; CLOCK keeps
//! none, so that test is red until the slice lands).

mod g3c_util;
mod g3d_util;
mod g4_stream_util;
mod g4_util;

use g4_stream_util::*;
use g4_util::*;

const CACHE: u64 = 1 << 20;

/// `Key` pages of about 20% of the cache survive a stream of run pages of
/// over 4x the cache, at the default share.
#[test]
fn key_pages_that_fit_are_not_evicted_by_run_pages_at_the_default_share() {
    let ctx = "default share, Key pages of 20% of the cache";
    let s = share_store(ctx, 2_100, 1_700, 3_000);
    let cap = capacity_pages(CACHE);
    let groups = s.groups_of("k");
    let keys = inline_key_per_group(&s, &groups, (cap / 5) as usize);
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
    let (db, log) = s.open(read_opts(CACHE), ctx);
    let r = key_pages_against_a_run_stream(&db, &log, &s, &keys, CACHE, ctx);
    assert!(
        r.stream_pages >= 4 * r.capacity_pages,
        "{ctx}: test bug: a stream of {} run pages for {} cache pages",
        r.stream_pages,
        r.capacity_pages
    );
    assert_eq!(
        r.kept,
        r.loaded,
        "{ctx}: {r:?}: run pages evicted {} of the {} Key-class pages (with the stream's \
         {} key pages, {} pages, of a {}-page cache, under the default share)",
        r.loaded - r.kept,
        r.loaded,
        r.stream_key_pages,
        r.loaded + r.stream_key_pages,
        r.capacity_pages
    );
}

/// `Data`-class key pages (no run) are `Normal`: a stream of run pages
/// that are themselves hit (each read by about 2.7 consecutive `get`s)
/// evicts them, under CLOCK and under S3-FIFO alike (the module
/// documentation).
#[test]
fn key_pages_with_no_run_compete_with_run_pages() {
    let ctx = "default share, Data pages of 20% of the cache";
    let s = share_store(ctx, 2_100, 1_700, 3_000);
    let cap = capacity_pages(CACHE);
    let groups = s.groups_of("d");
    let keys = inline_key_per_group(&s, &groups, (cap / 5) as usize);
    assert!(
        keys.len() as u64 >= cap / 6,
        "{ctx}: test bug: {} key pages, want about {}",
        keys.len(),
        cap / 5
    );
    for k in &keys {
        let o = s.group(k);
        assert_eq!(s.run_pages(o), 0, "{ctx}: test bug: group {o} has a run");
    }
    let (db, log) = s.open(read_opts(CACHE), ctx);
    let r = key_pages_against_a_run_stream(&db, &log, &s, &keys, CACHE, ctx);
    assert!(
        r.kept * 20 <= r.loaded,
        "{ctx}: {r:?}: {} of {} Data-class key pages (no run) survived a stream of run \
         pages of {:.1}x the cache, each page hit by the gets after the one that read it: \
         they are protected, not Normal",
        r.kept,
        r.loaded,
        r.stream_pages as f64 / r.capacity_pages as f64
    );
}

/// Slice 055 (ruling 5): `Data`-class key pages (no run, `Normal`) that
/// were hit survive a one-hit stream of run pages of over 4x the cache:
/// S3-FIFO moves a page hit on the small queue to main, and a stream whose
/// pages are never hit is evicted from the small queue (its keys to the
/// ghost) without touching main. CLOCK evicts them all.
#[test]
fn key_pages_with_no_run_that_were_hit_survive_a_one_hit_run_stream() {
    let ctx = "default share, Data pages of 20% of the cache, one-hit stream";
    let s = share_store(ctx, 2_100, 1_700, 3_000);
    let cap = capacity_pages(CACHE);
    let keys = inline_key_per_group(&s, &s.groups_of("d"), (cap / 5) as usize);
    assert!(
        keys.len() as u64 >= cap / 6,
        "{ctx}: test bug: {} key pages, want about {}",
        keys.len(),
        cap / 5
    );
    for k in &keys {
        let o = s.group(k);
        assert_eq!(s.run_pages(o), 0, "{ctx}: test bug: group {o} has a run");
    }
    let (db, log) = s.open(read_opts(CACHE), ctx);
    let r = key_pages_against(
        &db,
        &log,
        &s,
        &keys,
        CACHE,
        Stream::OneHit,
        Probe::InOrder,
        ctx,
    );
    assert!(
        r.stream_pages >= 4 * r.capacity_pages,
        "{ctx}: test bug: a one-hit stream of {} run pages for {} cache pages",
        r.stream_pages,
        r.capacity_pages
    );
    assert_eq!(
        r.kept,
        r.loaded,
        "{ctx}: {r:?}: a one-hit stream of {:.1}x the cache evicted {} of the {} Data-class \
         key pages, each hit twice before it: a page hit on the small queue moves to main, \
         and a one-hit stream leaves main alone",
        r.stream_pages as f64 / r.capacity_pages as f64,
        r.loaded - r.kept,
        r.loaded
    );
}
