//! Slice RD-1, review finding M1: a merge that cannot fit is refused before
//! its inputs' fragment lists are loaded. Measured on the real heap, so this
//! test is alone in its binary.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_snapshot_heap`.

mod bg_util;
mod mem2_util;
mod rdel_e2e_util;
mod rdel_gc_util;
mod rdel_util;

use std::sync::Arc;

use gluon_storage::Db;
use gluon_storage::db::Background;
use gluon_storage::fs::StdFs;

use mem2_util::{MIB, Scratch, heap};
use rdel_e2e_util::small;
use rdel_gc_util::{self as gc, dkey};

#[global_allocator]
static HEAP: heap::Counting = heap::Counting;

fn key(i: u64, c: u8) -> Vec<u8> {
    let mut k = dkey(i, c);
    k.resize(1_000, c);
    k
}

/// Deletes in key order under a snapshot: L0's merges never meet L1, which
/// ends up with fragments worth several times all the shares together.
/// `compact_all` then wants to merge all of L1 at once.
///
/// The bound: the peak above the heap before the call is at most the
/// shares' limits, whose sum is within `memory_budget`, plus an allowance:
/// - two background limits for lists read but not charged yet: a carry's
///   room is at most two (`carry_most`), and loading stops at the first
///   list that takes the inputs past it;
/// - 4 MiB for what no share counts: the version and the manifest's records
///   (two 1,000-byte bounds a table) and the job's buffers.
#[test]
fn a_merge_too_large_is_refused_before_its_lists_are_loaded() {
    const N: u64 = 30_000;
    let ctx = "compact_all over an L1 of many fragments";
    let dir = Scratch::new("rd1-heap");
    let mut o = small(Background::Inline);
    o.memtable_bytes = 2 << 20;
    o.memtable_range_del_bytes = 128 << 10;
    o.table_range_del_bytes = 64 << 10;
    o.wal_segment_bytes = 8 << 20;
    o.l0_compaction_trigger = 4;
    o.level_base_bytes = 1 << 40;
    o.metadata_limit = Some(1);
    let db = Db::open(Arc::new(StdFs), &dir.db(), o.clone()).expect("open");
    let snap = db.snapshot();
    for i in 0..N {
        db.delete_range(&key(i, b'a'), Some(&key(i, b'b')))
            .unwrap_or_else(|e| panic!("{ctx}: delete {i}: {e}"));
    }
    db.flush().expect("flush");
    let shape = db.shape();
    drop(snap);

    let u = db.memory_usage();
    let limits = u.memtables.limit
        + u.block_cache.limit
        + u.background.limit
        + u.decoder_pool.limit
        + u.metadata.limit;
    assert!(limits <= o.memory_budget, "{ctx}: {u:?}");
    let lists = N * 2_000;
    assert!(
        lists > 2 * limits,
        "{ctx}: fixture: {lists} B of bounds, {limits} B of shares"
    );
    let before = heap::live();
    heap::reset_peak();
    db.compact_all().expect("compact_all");
    let peak = u64::try_from(heap::peak() - before).unwrap_or(0);
    let allowed = limits + 2 * u.background.limit + 4 * MIB;
    eprintln!(
        "{ctx}: {shape:?}; {lists} B of bounds; peak {peak} B above the heap before, {allowed} B \
         allowed ({limits} B of shares, {} B background); {} carries refused; now {:?}",
        u.background.limit,
        db.memory_usage().carry_refusals - u.carry_refusals,
        db.shape()
    );
    gc::no_fragments(&db, ctx);
    assert!(peak <= allowed, "{ctx}: peak {peak} B, {allowed} B allowed");
}
