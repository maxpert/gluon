//! Slice 054, the engine: the block cache's frames come from a wired frame
//! arena (`Options::wire_frames`, default true).
//!
//! - Acceptance 2 (wired state): [`point_misses_read_into_wired_frames`]
//!   (macOS: every single-page point read lands in a frame whose VM pages
//!   are wired at the moment of the read, by `gluon_sys::vm_wired`) and
//!   [`with_wire_frames_off_no_frame_is_wired`]. Off macOS:
//!   [`frames_are_not_wired_off_macos`] (the arena is allocated but not
//!   wired; `vm_wired` exists on macOS only, so these targets check the
//!   store's report).
//! - Acceptance 4 (memory budget):
//!   [`wired_bytes_stay_within_cache_spares_and_headroom`]. The spec's
//!   "threads × `SPARE_PAGES`" and "small headroom" are unsized; the bound
//!   allows 64 threads and 1 MiB (`wired_util::arena_bound`), wired in
//!   whole 1 MiB slabs. `memory_budget_bound` and the cache charge tests
//!   run unchanged in their own files; the charge invariant is also
//!   checked here (`g4_util::assert_charge`).
//! - Acceptance 5 (correctness): [`concurrent_reads_through_arena_frames_match_the_model`]
//!   and [`reads_through_recycled_arena_frames_match_the_model`] (also the
//!   named tests of the engine canary `ArenaDoubleHandout`).
//!
//! Acceptance 3 (fallback) is in `wired_frames_fallback.rs`, a binary of
//! its own (its `mlock` hook is process-wide); the RSS check of acceptance
//! 4 is `gluon-bench`'s `tests/wired_frames_rss.rs` (one test per process).

mod g3c_util;
mod g3d_util;
mod g4_util;
mod wired_util;

use g4_util::{Region, Store, all_inline, alternating, assert_charge, read_opts};
use wired_util::{
    assert_within_bound, cache_frames, gets_logging_frames, open_wired, seeds, small_store,
};

#[cfg(target_os = "macos")]
#[test]
fn point_misses_read_into_wired_frames() {
    let ctx = "wired frames";
    let s = small_store(ctx);
    let cache = 8 << 20;
    let o = read_opts(cache);
    assert!(
        o.wire_frames,
        "{ctx}: Options::wire_frames defaults to false"
    );
    let (db, wfs) = open_wired(&s, o, ctx);
    let reads = gets_logging_frames(&db, &wfs, &s, ctx);
    assert!(
        reads.len() >= 50,
        "{ctx}: test bug: only {} single-page reads into frames",
        reads.len()
    );
    for r in &reads {
        assert_eq!(
            r.wired,
            Some(true),
            "{ctx}: the read of page {} went into an unwired frame at {:#x}",
            r.offset / wired_util::PS as u64,
            r.dest
        );
    }
    let st = db.frame_stats();
    assert!(
        st.wired,
        "{ctx}: the store reports its frames unwired: {st:?}"
    );
    assert!(
        st.arena_frames >= cache_frames(cache),
        "{ctx}: an arena of {} frames for a cache of {} frames: {st:?}",
        st.arena_frames,
        cache_frames(cache)
    );
    assert!(st.wired_bytes > 0, "{ctx}: nothing wired: {st:?}");
    assert_eq!(st.fallbacks, 0, "{ctx}: fallbacks in a roomy arena: {st:?}");
    assert_within_bound(&st, cache, ctx);
    db.close().unwrap();
}

#[test]
fn with_wire_frames_off_no_frame_is_wired() {
    let ctx = "wire_frames off";
    let s = small_store(ctx);
    let cache = 8 << 20;
    let mut o = read_opts(cache);
    o.wire_frames = false;
    let (db, wfs) = open_wired(&s, o, ctx);
    let reads = gets_logging_frames(&db, &wfs, &s, ctx);
    for r in &reads {
        assert_ne!(
            r.wired,
            Some(true),
            "{ctx}: the read of page {} went into a wired frame at {:#x}",
            r.offset / wired_util::PS as u64,
            r.dest
        );
    }
    let st = db.frame_stats();
    assert!(
        !st.wired,
        "{ctx}: the store reports its frames wired: {st:?}"
    );
    assert_eq!(st.wired_bytes, 0, "{ctx}: bytes wired: {st:?}");
    db.close().unwrap();
}

/// Off macOS the arena is allocated but not wired, whatever
/// `wire_frames` says.
#[cfg(not(target_os = "macos"))]
#[test]
fn frames_are_not_wired_off_macos() {
    let ctx = "off macOS";
    let s = small_store(ctx);
    let cache = 8 << 20;
    let o = read_opts(cache);
    assert!(
        o.wire_frames,
        "{ctx}: Options::wire_frames defaults to false"
    );
    let (db, wfs) = open_wired(&s, o, ctx);
    gets_logging_frames(&db, &wfs, &s, ctx);
    let st = db.frame_stats();
    assert!(
        !st.wired,
        "{ctx}: the store reports its frames wired: {st:?}"
    );
    assert_eq!(st.wired_bytes, 0, "{ctx}: bytes wired: {st:?}");
    assert!(
        st.arena_frames >= cache_frames(cache),
        "{ctx}: an arena of {} frames for a cache of {} frames: {st:?}",
        st.arena_frames,
        cache_frames(cache)
    );
    db.close().unwrap();
}

#[test]
fn wired_bytes_stay_within_cache_spares_and_headroom() {
    let ctx = "budget bound";
    // About 3 MiB of pages against a 1 MiB cache: the cache turns over.
    let s = Store::build(
        ctx,
        &[
            Region::new("a", 12_000, all_inline),
            Region::new("b", 2_000, alternating),
        ],
    );
    for seed in seeds(2) {
        let cache = 1 << 20;
        let ctx = format!("{ctx}: seed {seed}");
        let (db, _wfs) = open_wired(&s, read_opts(cache), &ctx);
        assert_within_bound(&db.frame_stats(), cache, &format!("{ctx}: after open"));
        wired_util::on_threads(8, |t| {
            let ctx = format!("{ctx}, thread {t}");
            for round in 0..6 {
                wired_util::concurrent_reads_match_the_model(
                    &db,
                    &s,
                    1,
                    400,
                    seed ^ ((t as u64) << 20) ^ round,
                    &format!("{ctx}, round {round}"),
                );
                assert_within_bound(&db.frame_stats(), cache, &format!("{ctx}, round {round}"));
            }
        });
        let st = db.frame_stats();
        assert_within_bound(&st, cache, &format!("{ctx}: at the end"));
        #[cfg(target_os = "macos")]
        assert!(
            st.wired_bytes > 0,
            "{ctx}: nothing wired at the end: {st:?}"
        );
        assert_charge(&db, cache, &format!("{ctx}: at the end"));
        db.close().unwrap();
    }
}

#[test]
fn concurrent_reads_through_arena_frames_match_the_model() {
    for seed in seeds(2) {
        wired_util::concurrent_reads_case(seed);
    }
}

#[test]
fn reads_through_recycled_arena_frames_match_the_model() {
    for seed in seeds(2) {
        wired_util::recycled_reads_case(seed);
    }
}
