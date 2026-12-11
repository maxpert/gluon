//! Slice 012, requirement 2 (implementer test): `BlockCache::get` never
//! allocates, hit or miss. The writer's compaction iterators probe the
//! cache through `get` only, so this is what keeps the writer from
//! allocating while it holds a shard lock.
//!
//! This binary installs a global allocator that forwards to `System` and
//! counts the allocations made by threads that armed the counter.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use gluon_storage::cache::BlockCache;

struct Counting;

thread_local! {
    // `const` initialisers and no destructors: reading these never
    // allocates, so the allocator can use them.
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

fn count() {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counter only touches
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocations `f` makes on this thread.
fn allocations<R>(f: impl FnOnce() -> R) -> (u64, R) {
    ALLOCS.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    (ALLOCS.with(Cell::get), r)
}

#[test]
fn get_allocates_nothing_on_hit_or_miss() {
    for shards in [1usize, 16] {
        let c: BlockCache<Vec<u8>> = BlockCache::with_shards(1 << 20, shards);
        for i in 0..200u64 {
            c.insert(i % 7, i * 4096, Arc::new(vec![i as u8; 1000]), 1000);
        }
        let mut hits = 0;
        let (n, ()) = allocations(|| {
            for i in 0..400u64 {
                // Half hit, half miss (other files).
                if c.get(i % 7, (i % 200) * 4096).is_some() {
                    hits += 1;
                }
                assert!(c.get(1000 + i, i).is_none());
            }
        });
        assert!(hits > 0, "{shards} shards: no hit");
        assert_eq!(n, 0, "{shards} shards: get allocated {n} times");
    }
}
