//! Slice 041, maintainer ruling (implementer's test): a long scan across
//! a level of many tables makes a bounded number of allocations of 64 KiB
//! or more, and that number does not grow with the table count.
//!
//! A store holds one level of tables (L0 empty, the memtable empty), cut
//! at `table_bytes` = 512 KiB (about 128 pages each, so a table's scan
//! reaches 64-page reads). A full `Db::scan(b"", None, usize::MAX)`, after
//! a warm-up full scan that loads every table into the table cache, is
//! measured by a counting `GlobalAlloc` (forwarding to `System`) that
//! counts this thread's fresh allocations (`alloc`, `alloc_zeroed`) of 64
//! KiB or more; the result `Vec`'s growth is a `realloc`, counted apart and
//! only printed.
//!
//! The level iterator hands one read-ahead buffer from table to table, so
//! a full scan allocates its read-ahead buffers while the read size grows
//! (16, 32 and 64 pages are 64 KiB or more) and then reuses them. Before
//! the fix every table's iterator allocated a fresh 64-page buffer: the
//! count was the table count. With a block cache (1 MiB, smaller than the
//! data, so the measured scan misses) and without one.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Options, WriteBatch};

const BIG: usize = 64 << 10;

thread_local! {
    /// This thread's fresh allocations of at least [`BIG`] bytes.
    static T_BIG_FRESH: Cell<u64> = const { Cell::new(0) };
    /// This thread's `realloc`s to at least [`BIG`] bytes.
    static T_BIG_REALLOC: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn bump(c: &'static std::thread::LocalKey<Cell<u64>>) {
    let _ = c.try_with(|c| c.set(c.get() + 1));
}

struct Counting;

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over; the counters are
// `const`-initialised thread-locals, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= BIG {
            bump(&T_BIG_FRESH);
        }
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= BIG {
            bump(&T_BIG_FRESH);
        }
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size >= BIG {
            bump(&T_BIG_REALLOC);
        }
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn counts() -> (u64, u64) {
    (T_BIG_FRESH.with(Cell::get), T_BIG_REALLOC.with(Cell::get))
}

fn key(i: u64) -> Vec<u8> {
    format!("user{i:012}").into_bytes()
}

fn value(i: u64) -> Vec<u8> {
    let mut v = vec![0u8; 100];
    let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for b in v.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    v
}

fn opts(cache: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 8 << 20;
    o.table_bytes = 512 << 10;
    o.l0_compaction_trigger = 4;
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    o
}

/// Fresh allocations of 64 KiB or more a full scan may make: the
/// read-ahead buffer growing to 16, 32 and 64 pages, with room to spare.
const LEVEL_SCAN_BIG: u64 = 8;

/// A store of `n` keys in one level of tables; returns the table count
/// and the fresh allocations of 64 KiB or more of one full scan.
fn full_scan_big_allocs(n: u64, cache: u64) -> (usize, u64) {
    let fs = SimFs::new();
    {
        let db = Db::open(Arc::new(fs.clone()), Path::new("/db"), opts(cache)).expect("open");
        let mut b = WriteBatch::new();
        for i in 0..n {
            b.put(&key(i), &value(i));
            if b.len() == 256 || i + 1 == n {
                db.write(&b, false).unwrap();
                b = WriteBatch::new();
            }
        }
        db.compact_all().unwrap();
        db.close().unwrap();
    }
    let db = Db::open(Arc::new(fs.clone()), Path::new("/db"), opts(cache)).expect("reopen");
    let s = db.shape();
    assert!(
        s.tables.first().copied().unwrap_or(0) == 0
            && s.tables.iter().filter(|&&t| t > 0).count() == 1
            && s.imms == 0,
        "{n} keys: fixture: one level of tables, L0 empty: {s:?}"
    );
    let tables: usize = s.tables.iter().sum();
    db.check_table_cache().unwrap();
    // Warm-up: every table loaded, the cache's map and ring at their size.
    assert_eq!(db.scan(b"", None, usize::MAX).unwrap().len() as u64, n);
    let (f0, r0) = counts();
    let got = db.scan(b"", None, usize::MAX).unwrap();
    let (f1, r1) = counts();
    assert_eq!(got.len() as u64, n, "{n} keys: pairs");
    drop(got);
    println!(
        "g3d_level_alloc: {n} keys, {tables} tables, cache {} KiB: a full scan made {} fresh \
         allocations of 64 KiB or more, {} reallocs to 64 KiB or more (the result Vec)",
        cache >> 10,
        f1 - f0,
        r1 - r0
    );
    db.close().unwrap();
    (tables, f1 - f0)
}

#[test]
fn a_long_scan_across_a_level_makes_a_bounded_number_of_large_allocations() {
    for cache in [1u64 << 20, 0] {
        let few = full_scan_big_allocs(20_000, cache);
        let many = full_scan_big_allocs(80_000, cache);
        assert!(
            many.0 >= 3 * few.0 && few.0 >= 4,
            "test bug: table counts {} and {}",
            few.0,
            many.0
        );
        assert!(
            few.1 <= LEVEL_SCAN_BIG && many.1 <= LEVEL_SCAN_BIG && many.1 <= few.1,
            "cache {} KiB: fresh allocations of 64 KiB or more per full scan: {} over {} \
             tables, {} over {} tables; at most {LEVEL_SCAN_BIG}, and no more for more tables",
            cache >> 10,
            few.1,
            few.0,
            many.1,
            many.0
        );
    }
}
