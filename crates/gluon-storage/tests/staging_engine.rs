//! Slice 058, the engine: packed read staging (spec §2.2, §2.3 and the
//! engine items of §3).
//!
//! A single-page point miss (`ReadScratch::read_frame`) claims a slot of
//! the store's `gluon_sys::StagingSlots`, reads the page into it, copies
//! it into the cache frame and frees the slot before it returns. With no
//! slot free it reads straight into the frame, as before the slice.
//!
//! # The interface under test
//!
//! ```text
//! Db::staging_slots() -> Option<&gluon_sys::StagingSlots>   #[doc(hidden)] test hook:
//!                                     the page cache's slots, shared by every reader
//! FrameStats::staged                  single-page reads staged since the open
//! FrameStats::staging_full            single-page reads that found no free slot
//! ```
//!
//! # What the tests observe
//!
//! `wired_util::WiredFs` logs every `read_exact_at` of a table file with
//! its destination address. A frame read (4,096 bytes into a 4 KiB-aligned
//! destination, `WiredRead::is_frame_read`) is a `read_frame` read: the
//! point path's multi-page scratch reads are at least two pages (a whole
//! group whose run is not all cached, or a run cluster of two or more
//! pages), so the scratch's one-page case never serves a point miss.
//!
//! - A staged read's destination lies in the slots' region
//!   (`StagingSlots::region`); a direct read's does not.
//! - Every frame read is counted once, as `staged` or as `staging_full`.
//! - Bytes: every `get` matches the model, on the miss (the page copied out
//!   of its slot and verified in the frame) and again from the cache.
//!
//! - [`staged_point_misses_return_the_same_bytes`]: acceptance "a page read
//!   through `read_frame` has the same bytes as before".
//! - [`staged_grows_by_one_per_single_page_miss`]: "`staged` grows on
//!   misses".
//! - [`with_every_slot_held_reads_go_direct_and_count_staging_full`]:
//!   "with every slot held, the read still succeeds, through the direct
//!   path, and `staging_full` counts it".
//! - [`a_failed_read_recycles_the_frame_and_frees_the_slot`]: "a failed
//!   read under `SimFs` fault injection still recycles the frame and
//!   releases the slot".
//! - [`concurrent_misses_are_staged_and_free_every_slot`]: eight readers
//!   at once (at most eight slots held), against the model.
//!
//! Seeds: `GLUON_STAGING_SEED` replays one seed; otherwise
//! `0..GLUON_STAGING_SEEDS` (default 2). Every failure message names its
//! seed or its key.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod wired_util;

use std::io;
use std::ops::Range;
use std::path::Path;

use gluon_storage::Db;
use gluon_storage::db::FrameStats;
use gluon_storage::fs::SimOp;
use gluon_sys::{SlotGuard, StagingSlots};

use g3c_util::show;
use g4_util::{PAGE_COST, Store, inline_key_per_group, read_opts};
use wired_util::{
    PS, WiredFs, WiredRead, concurrent_reads_match_the_model, gets_logging_frames, open_wired,
    small_store,
};

const N: usize = StagingSlots::SLOTS;

/// A cache that holds every page of [`small_store`].
const ROOMY: u64 = 8 << 20;

fn seeds(default: u64) -> Vec<u64> {
    g3c_util::seeds("GLUON_STAGING_SEEDS", "GLUON_STAGING_SEED", default)
}

fn slots<'a>(db: &'a Db, ctx: &str) -> &'a StagingSlots {
    db.staging_slots()
        .unwrap_or_else(|| panic!("{ctx}: a store with a page cache has no staging slots"))
}

/// Claims every free slot of `db`'s staging slots.
fn hold_all<'a>(db: &'a Db, ctx: &str) -> Vec<SlotGuard<'a>> {
    let s = slots(db, ctx);
    let mut held = Vec::new();
    while let Some(g) = s.claim() {
        held.push(g);
        assert!(held.len() <= N, "{ctx}: more than {N} slots claimed");
    }
    held
}

/// Every slot is free: the count says so, and all `N` can be claimed.
fn assert_all_free(db: &Db, ctx: &str) {
    let s = slots(db, ctx);
    assert_eq!(s.available(), N, "{ctx}: free staging slots");
    let held = hold_all(db, ctx);
    assert_eq!(held.len(), N, "{ctx}: staging slots that could be claimed");
    drop(held);
    assert_eq!(
        s.available(),
        N,
        "{ctx}: free staging slots after the check"
    );
}

fn in_slots(r: &Range<usize>, read: &WiredRead) -> bool {
    r.start <= read.dest && read.dest + read.len <= r.end
}

fn frame_reads(wfs: &WiredFs) -> Vec<WiredRead> {
    wfs.take()
        .into_iter()
        .filter(WiredRead::is_frame_read)
        .collect()
}

fn delta(a: &FrameStats, b: &FrameStats) -> (u64, u64) {
    (b.staged - a.staged, b.staging_full - a.staging_full)
}

fn open(s: &Store, cache: u64, ctx: &str) -> (Db, WiredFs) {
    open_wired(s, read_opts(cache), ctx)
}

/// Inline keys of distinct groups of region `a` of [`small_store`]: a cold
/// `get` of one reads its key page alone, a single-page read.
fn cold_keys(s: &Store, max: usize) -> Vec<Vec<u8>> {
    let keys = inline_key_per_group(s, &s.groups_of("a"), max);
    assert!(
        keys.len() >= max.min(40),
        "test bug: only {} groups of inline keys",
        keys.len()
    );
    keys
}

fn get_ok(db: &Db, s: &Store, k: &[u8], ctx: &str) {
    let got = db
        .get(k)
        .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
    assert!(
        got.as_ref() == s.model.get(k),
        "{ctx}: get {}: got {:?} B, want {:?} B",
        show(k),
        got.as_ref().map(Vec::len),
        s.model.get(k).map(Vec::len)
    );
}

#[test]
fn staged_point_misses_return_the_same_bytes() {
    let ctx = "staged bytes";
    let s = small_store(ctx);
    let (db, wfs) = open(&s, ROOMY, ctx);
    let region = slots(&db, ctx).region();
    assert_eq!(
        region.end - region.start,
        N * PS,
        "{ctx}: the slots' region {region:#x?}"
    );
    let st0 = db.frame_stats();
    // Every key, cold: each miss staged, each value the model's.
    let reads = gets_logging_frames(&db, &wfs, &s, ctx);
    assert!(
        reads.len() >= 50,
        "{ctx}: test bug: only {} single-page reads",
        reads.len()
    );
    for r in &reads {
        assert!(
            in_slots(&region, r),
            "{ctx}: the read of page {} went to {:#x}, outside the staging slots {region:#x?}",
            r.offset / PS as u64,
            r.dest
        );
    }
    let st1 = db.frame_stats();
    assert_eq!(
        delta(&st0, &st1),
        (reads.len() as u64, 0),
        "{ctx}: (staged, staging_full) after {} single-page misses with every slot free: \
         {st0:?} -> {st1:?}",
        reads.len()
    );
    // Again, from the cache: the frames the copies filled.
    let again = gets_logging_frames(&db, &wfs, &s, &format!("{ctx}: from the cache"));
    assert!(
        again.is_empty(),
        "{ctx}: test bug: {} single-page reads with a cache that holds the store",
        again.len()
    );
    assert_eq!(
        delta(&st1, &db.frame_stats()),
        (0, 0),
        "{ctx}: staging counted on cache hits"
    );
    assert_all_free(&db, ctx);
    db.close().unwrap();
}

#[test]
fn staged_grows_by_one_per_single_page_miss() {
    let ctx = "staged per miss";
    let s = small_store(ctx);
    let (db, wfs) = open(&s, ROOMY, ctx);
    let region = slots(&db, ctx).region();
    for k in cold_keys(&s, 40) {
        let ctx = format!("{ctx}: key {}", show(&k));
        let st0 = db.frame_stats();
        get_ok(&db, &s, &k, &ctx);
        let reads = frame_reads(&wfs);
        assert_eq!(
            reads.len(),
            1,
            "{ctx}: test bug: a cold inline key's reads: {reads:?}"
        );
        assert!(
            in_slots(&region, &reads[0]),
            "{ctx}: the miss read into {:#x}, outside the staging slots {region:#x?}",
            reads[0].dest
        );
        let st1 = db.frame_stats();
        assert_eq!(
            delta(&st0, &st1),
            (1, 0),
            "{ctx}: (staged, staging_full) across one miss: {st0:?} -> {st1:?}"
        );
        // A hit reads nothing and stages nothing.
        get_ok(&db, &s, &k, &format!("{ctx}, a hit"));
        assert!(frame_reads(&wfs).is_empty(), "{ctx}: a hit read a page");
        assert_eq!(
            delta(&st1, &db.frame_stats()),
            (0, 0),
            "{ctx}: staging counted on a hit"
        );
        assert_eq!(
            slots(&db, &ctx).available(),
            N,
            "{ctx}: a slot still held after the get returned"
        );
    }
    db.close().unwrap();
}

#[test]
fn with_every_slot_held_reads_go_direct_and_count_staging_full() {
    let ctx = "every slot held";
    let s = small_store(ctx);
    let (db, wfs) = open(&s, ROOMY, ctx);
    let region = slots(&db, ctx).region();
    let keys = cold_keys(&s, 60);
    let (direct, staged) = keys.split_at(keys.len() / 2);

    let held = hold_all(&db, ctx);
    assert_eq!(held.len(), N, "{ctx}: slots claimed on an idle store");
    assert_eq!(slots(&db, ctx).available(), 0, "{ctx}");
    for k in direct {
        let ctx = format!("{ctx}: key {}", show(k));
        let st0 = db.frame_stats();
        get_ok(&db, &s, k, &ctx);
        let reads = frame_reads(&wfs);
        assert_eq!(reads.len(), 1, "{ctx}: test bug: reads {reads:?}");
        assert!(
            !in_slots(&region, &reads[0]),
            "{ctx}: with every slot held, the miss read into a slot at {:#x}",
            reads[0].dest
        );
        let st1 = db.frame_stats();
        assert_eq!(
            delta(&st0, &st1),
            (0, 1),
            "{ctx}: (staged, staging_full) across a miss with every slot held: {st0:?} -> {st1:?}"
        );
        // Read direct, the frame is admitted and serves the hit.
        get_ok(&db, &s, k, &format!("{ctx}, a hit"));
        assert!(frame_reads(&wfs).is_empty(), "{ctx}: a hit read a page");
    }
    // The held slots were never written by a reader: each still holds
    // the byte its holder wrote.
    let mut held = held;
    for g in &mut held {
        let tag = g.index() as u8 ^ 0x5A;
        g.fill(tag);
    }
    let k = &staged[0];
    get_ok(
        &db,
        &s,
        k,
        &format!("{ctx}: key {} with slots tagged", show(k)),
    );
    frame_reads(&wfs);
    for g in &held {
        let tag = g.index() as u8 ^ 0x5A;
        assert!(
            g.iter().all(|&b| b == tag),
            "{ctx}: a reader wrote into held slot {}",
            g.index()
        );
    }
    drop(held);
    assert_all_free(&db, ctx);

    // Slots free again: misses are staged again.
    for k in &staged[1..] {
        let ctx = format!("{ctx}: after the release, key {}", show(k));
        let st0 = db.frame_stats();
        get_ok(&db, &s, k, &ctx);
        let reads = frame_reads(&wfs);
        assert_eq!(reads.len(), 1, "{ctx}: test bug: reads {reads:?}");
        assert!(
            in_slots(&region, &reads[0]),
            "{ctx}: the miss read into {:#x}, outside the staging slots",
            reads[0].dest
        );
        assert_eq!(
            delta(&st0, &db.frame_stats()),
            (1, 0),
            "{ctx}: (staged, staging_full)"
        );
    }
    // Every key, again: the direct and the staged frames serve the same
    // bytes.
    g3c_util::check_gets(&db, &s.model, &s.keys, &format!("{ctx}: every key after"));
    db.close().unwrap();
}

#[test]
fn a_failed_read_recycles_the_frame_and_frees_the_slot() {
    let ctx = "failed read";
    let s = small_store(ctx);
    let (db, wfs) = open(&s, ROOMY, ctx);
    let region = slots(&db, ctx).region();
    let table = s.file.clone();
    let is_table = move |p: &Path| p.file_name().is_some_and(|n| n == table.as_str());
    let keys = cold_keys(&s, 60);
    let (free, full) = keys.split_at(keys.len() / 2);

    // Phase 1, every slot free: the staged read fails.
    for (i, k) in free.iter().enumerate() {
        let ctx = format!("{ctx}: staged, key {i} {}", show(k));
        let before = db.frame_stats();
        let fired = s.sim.faults_fired();
        s.sim
            .fail_next(SimOp::Read, is_table.clone(), io::ErrorKind::Other, 1);
        let r = db.get(k);
        s.sim.clear_faults();
        assert_eq!(
            s.sim.faults_fired(),
            fired + 1,
            "{ctx}: test bug: the fault did not fire"
        );
        assert!(
            r.is_err(),
            "{ctx}: the get succeeded over a failed read: {r:?}"
        );
        let reads = frame_reads(&wfs);
        assert_eq!(
            reads.len(),
            1,
            "{ctx}: test bug: the failed get's reads: {reads:?}"
        );
        assert!(
            in_slots(&region, &reads[0]),
            "{ctx}: with every slot free, the failed read went to {:#x}, outside the slots",
            reads[0].dest
        );
        // The slot is free again (a leak would exhaust the 64 slots within
        // this loop), and the frame went back: no frame more is out.
        assert_all_free(&db, &ctx);
        let after = db.frame_stats();
        assert!(
            after.frames_out <= before.frames_out,
            "{ctx}: frames out {} -> {}: the failed read's frame was not recycled",
            before.frames_out,
            after.frames_out
        );
        // The fault spent, the same get succeeds, staged.
        let st0 = db.frame_stats();
        get_ok(&db, &s, k, &format!("{ctx}, retried"));
        assert_eq!(frame_reads(&wfs).len(), 1, "{ctx}: the retry's reads");
        assert_eq!(
            delta(&st0, &db.frame_stats()),
            (1, 0),
            "{ctx}: the retry's (staged, staging_full)"
        );
    }

    // Phase 2, every slot held: the direct read fails; the frame still
    // goes back, and releasing the held slots leaves every slot free.
    let held = hold_all(&db, ctx);
    assert_eq!(held.len(), N, "{ctx}: slots claimed");
    for (i, k) in full.iter().enumerate() {
        let ctx = format!("{ctx}: direct, key {i} {}", show(k));
        let before = db.frame_stats();
        s.sim
            .fail_next(SimOp::Read, is_table.clone(), io::ErrorKind::Other, 1);
        let r = db.get(k);
        s.sim.clear_faults();
        assert!(
            r.is_err(),
            "{ctx}: the get succeeded over a failed read: {r:?}"
        );
        let reads = frame_reads(&wfs);
        assert_eq!(reads.len(), 1, "{ctx}: test bug: reads {reads:?}");
        assert!(
            !in_slots(&region, &reads[0]),
            "{ctx}: with every slot held, the failed read went into a slot"
        );
        assert_eq!(slots(&db, &ctx).available(), 0, "{ctx}: held slots");
        let after = db.frame_stats();
        assert!(
            after.frames_out <= before.frames_out,
            "{ctx}: frames out {} -> {}: the failed read's frame was not recycled",
            before.frames_out,
            after.frames_out
        );
        get_ok(&db, &s, k, &format!("{ctx}, retried"));
        frame_reads(&wfs);
    }
    drop(held);
    assert_all_free(&db, &format!("{ctx}: after the held slots were dropped"));
    g3c_util::check_gets(&db, &s.model, &s.keys, &format!("{ctx}: every key after"));
    db.close().unwrap();
}

#[test]
fn concurrent_misses_are_staged_and_free_every_slot() {
    for seed in seeds(2) {
        let ctx = format!("concurrent staging: seed {seed}");
        let s = small_store(&ctx);
        // 32 pages: frames are evicted and recycled all the time, so most
        // reads miss.
        let cache = 32 * PAGE_COST;
        let (db, wfs) = open(&s, cache, &ctx);
        let region = slots(&db, &ctx).region();
        let st0 = db.frame_stats();
        concurrent_reads_match_the_model(&db, &s, 8, 1_500, seed, &ctx);
        let reads = frame_reads(&wfs);
        let st1 = db.frame_stats();
        assert!(
            reads.len() >= 100,
            "{ctx}: test bug: only {} single-page reads",
            reads.len()
        );
        // Eight readers hold at most eight of the 64 slots: none is ever
        // refused one.
        assert_eq!(
            delta(&st0, &st1),
            (reads.len() as u64, 0),
            "{ctx}: (staged, staging_full) after {} single-page reads by 8 readers: \
             {st0:?} -> {st1:?}",
            reads.len()
        );
        let outside = reads.iter().filter(|r| !in_slots(&region, r)).count();
        assert_eq!(
            outside,
            0,
            "{ctx}: {outside} of {} single-page reads outside the staging slots",
            reads.len()
        );
        assert_all_free(&db, &ctx);
        g3c_util::check_gets(&db, &s.model, &s.keys, &format!("{ctx}: every key after"));
        db.close().unwrap();
    }
}
