//! Slice 054, acceptance 4 (memory budget): **RSS after open with an empty
//! cache is within 2 MiB of today's** (slab wiring: the arena wires slab
//! by slab as the cache fills, so opening a store with a large cache
//! wires, and makes resident, at most a slab, not the cache's capacity).
//!
//! "Today's" is measured on the same binary with `wire_frames = false`
//! (the arena unwired, so nothing of it is touched at open). The resident
//! set is process-wide, so this file is a test binary with one test.
//! `gluon_bench::process::resident_bytes` reads it on macOS only; other
//! targets have no reading and no wiring, and skip the test.

#![cfg(target_os = "macos")]

use std::path::Path;
use std::sync::Arc;

use gluon_bench::process::resident_bytes;
use gluon_storage::cache::PAGE_CHARGE;
use gluon_storage::db::FrameStats;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Options};

const MIB: u64 = 1 << 20;
const CACHE: u64 = 256 * MIB;

fn opts(wire: bool) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 4 << 20;
    o.max_imms = 1;
    o.block_cache_bytes = CACHE;
    o.memory_budget = 512 * MIB;
    o.wire_frames = wire;
    o
}

/// Opens an empty store with a 256 MiB cache; the resident set's growth
/// over the open, and the store's frame stats.
fn open_delta(wire: bool) -> (i64, FrameStats) {
    let fs = Arc::new(SimFs::new());
    let before = resident_bytes().expect("resident set");
    let db = Db::open(fs, Path::new("/db"), opts(wire))
        .unwrap_or_else(|e| panic!("wire {wire}: open: {e}"));
    let after = resident_bytes().expect("resident set");
    let st = db.frame_stats();
    db.close().unwrap();
    (after as i64 - before as i64, st)
}

#[test]
fn rss_after_open_with_an_empty_cache_is_within_2_mib_of_unwired() {
    // Warm-up: first-use costs (lazy statics, thread-locals, the
    // allocator's own) fall here, outside both arms.
    open_delta(false);
    let (off1, _) = open_delta(false);
    let (on, st) = open_delta(true);
    let (off2, _) = open_delta(false);
    let off = off1.max(off2);
    assert!(
        on <= off + 2 * MIB as i64,
        "the open with wired frames grew the resident set by {on} B, the unwired opens by \
         {off1} B and {off2} B: more than 2 MiB apart"
    );
    assert!(st.wired, "the store reports its frames unwired: {st:?}");
    assert!(
        st.arena_frames >= CACHE / PAGE_CHARGE,
        "an arena of {} frames for a cache of {} frames: {st:?}",
        st.arena_frames,
        CACHE / PAGE_CHARGE
    );
    assert!(
        st.wired_bytes <= MIB,
        "{} B wired at open with an empty cache (at most one slab): {st:?}",
        st.wired_bytes
    );
}
