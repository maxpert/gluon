//! Slice 016, review finding L2: `Memtable::insert` must release the
//! counted entry that `base::SkipList::insert` hands back.
//!
//! # What is observable
//!
//! `base::RefEntry` has no `Drop`: an entry that is never released keeps
//! its node's reference count one too high, silently. While the node stays
//! linked that is invisible, because dropping the skiplist frees every
//! linked node whatever its count. It shows when a node is unlinked: the
//! skiplist then frees it (through the epoch collector) only once its count
//! reaches zero, so an unreleased node is leaked, with its key and value.
//!
//! The memtable unlinks a node in exactly one case: inserting the same
//! `(key, seq)` twice, which replaces the first node. That is a caller bug,
//! and debug builds assert against it before touching the map, so this
//! test runs in release builds only, where the insert goes through.
//!
//! A counting `GlobalAlloc` that forwards to `System` (allowed in test
//! binaries by `the guidelines` rule 5) tracks live allocations. The test loads a
//! memtable, replaces every entry once, drops the memtable, then flushes the
//! epoch collector until its deferred frees have run, and asserts that the
//! live allocation count is back to where it started (within a small slack
//! for the collector's own bookkeeping). Without the release, every
//! replaced node, key and value stays live: about 3 allocations per entry.
//!
//! This binary holds one test, so no other test pins the epoch or allocates
//! concurrently.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

struct Counting;

/// Live allocations (allocs minus deallocs) across the process.
static LIVE_ALLOCS: AtomicIsize = AtomicIsize::new(0);

// SAFETY: every method forwards to `System` with the caller's arguments,
// unchanged, and only updates a counter besides; `System` upholds the
// `GlobalAlloc` contract.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            LIVE_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            LIVE_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from this allocator,
        // which is `System`'s.
        unsafe { System.dealloc(ptr, layout) };
        LIVE_ALLOCS.fetch_sub(1, Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds the contract. A
        // realloc keeps the allocation count unchanged.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[cfg(not(debug_assertions))]
#[test]
fn replaced_and_dropped_nodes_are_all_freed() {
    use gluon_storage::key::{Kind, MAX_SEQ};
    use gluon_storage::memtable::Memtable;

    /// Entries; each is inserted twice.
    const N: u64 = 10_000;
    /// Allocations the epoch collector may still hold for its own
    /// bookkeeping (sealed-bag queue nodes and the like). Far below the
    /// ~`3 * N` a missing release leaks.
    const SLACK: isize = 256;

    /// Flushes this thread's epoch garbage until the live count is at most
    /// `limit` or `rounds` flushes have run; returns the live count.
    fn settle(limit: isize, rounds: usize) -> isize {
        for _ in 0..rounds {
            let live = LIVE_ALLOCS.load(Ordering::Relaxed);
            if live <= limit {
                return live;
            }
            crossbeam_epoch::pin().flush();
        }
        LIVE_ALLOCS.load(Ordering::Relaxed)
    }

    let key = |i: u64| {
        let mut k = (2 * i).to_be_bytes().to_vec();
        k.extend_from_slice(b"-suffix-");
        k
    };
    // Built before the baseline so they are not counted.
    let keys: Vec<Vec<u8>> = (0..N).map(key).collect();

    // Register this thread with the collector and let lazy statics settle
    // before taking the baseline.
    {
        let m = Memtable::new();
        m.insert(b"warm", 1, Kind::Value, b"up");
        assert!(m.get(b"warm", MAX_SEQ).is_some());
        drop(m);
        settle(isize::MIN, 1000);
    }
    let baseline = LIVE_ALLOCS.load(Ordering::Relaxed);

    let m = Memtable::new();
    for (seq, k) in (1..).zip(&keys) {
        m.insert(k, seq, Kind::Value, b"first");
    }
    // The same (key, seq) again: release builds replace the first node,
    // which the skiplist unlinks and hands to the epoch collector.
    for (seq, k) in (1..).zip(&keys) {
        m.insert(k, seq, Kind::Value, b"second");
    }
    for (seq, k) in (1..).zip(&keys) {
        assert_eq!(
            m.get(k, MAX_SEQ),
            Some((seq, Kind::Value, b"second".to_vec())),
            "the second insert replaced the first"
        );
    }
    drop(m);

    let live = settle(baseline + SLACK, 100_000);
    assert!(
        live <= baseline + SLACK,
        "{} allocations still live after dropping a memtable of {N} replaced entries \
         (baseline {baseline}, slack {SLACK}): replaced skiplist nodes were never freed, \
         so an insert left its node's reference count raised",
        live - baseline
    );
}
