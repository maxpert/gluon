//! What the block cache is charged for rows of tables, against what the
//! system's allocator really gave for them: the sum of the sizes of all blocks that
//! are alive, as the allocator says them, not as they were asked for.
#![cfg(any(target_os = "macos", target_os = "linux"))]

mod frame_store_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, Ordering::Relaxed};

use frame_store_util::{Store, key, mix, options, value};

struct Real;
static REAL: AtomicI64 = AtomicI64::new(0);

// SAFETY: the C library's functions that say how long a block of its `malloc` is.
unsafe extern "C" {
    #[cfg_attr(target_os = "macos", link_name = "malloc_size")]
    #[cfg_attr(target_os = "linux", link_name = "malloc_usable_size")]
    fn size_of_block(p: *const u8) -> usize;
}

fn size(p: *mut u8) -> i64 {
    // SAFETY: `System` gave the block, and it is alive.
    unsafe { size_of_block(p) as i64 }
}

// SAFETY: every method hands the caller's arguments to `System` unchanged.
unsafe impl GlobalAlloc for Real {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: the caller upholds the contract of `alloc`.
        let p = unsafe { System.alloc(l) };
        REAL.fetch_add(size(p), Relaxed);
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        REAL.fetch_sub(size(p), Relaxed);
        // SAFETY: `p` came from `System` through this allocator.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static GLOBAL: Real = Real;

/// Charged and real bytes of the cache, less what the store holds for reading apart
/// from its entries: `beside`. `entries`: those a row has, on average.
fn compare(name: &str, s: &Store, before: i64, beside: i64, entries: f64) {
    let (charged, real) = (
        s.db.cache_usage() as f64,
        (REAL.load(Relaxed) - before - beside) as f64,
    );
    let apart = 100. * (real / charged - 1.);
    println!(
        "{name}: {} entries, {charged:.0} charged, {real:.0} real, {apart:+.1}%",
        s.db.cache_entries()
    );
    let row = entries / s.db.cache_entries() as f64;
    println!(
        "    a row: {:.0} charged, {:.0} real",
        charged * row,
        real * row
    );
    assert!(apart.abs() <= 3., "{name}: {apart:+.1}%");
}

/// Entries of small rows, and those of mixed ones with pieces of long values: full,
/// and after the cache was replaced ten times.
#[test]
fn the_cache_is_charged_what_it_takes() {
    let mixed = |i: u64| match mix(i) % 100 {
        0..90 => 200 + (mix(i) >> 32) as usize % 201,
        90..98 => 2_048 + (mix(i) >> 32) as usize % 6_145,
        _ => 32_769 + (mix(i) >> 32) as usize % 30_000,
    };
    let small = |_: u64| 300_usize;
    for (name, n, len) in [
        ("small", 160_000, &small as &dyn Fn(u64) -> usize),
        ("mixed", 50_000, &mixed),
    ] {
        let mut opts = options(32 << 20);
        opts.memory_budget = 1 << 30;
        let s = Store::with(opts);
        for i in 0..n {
            s.db.put(&key(2 * i), &value(i, len(i))).unwrap();
        }
        let mut s = s.settle();
        let get =
            |s: &Store, i: u64| assert_eq!(s.db.get(&key(2 * i)).unwrap().unwrap().len(), len(i));
        // All rows in the cache.
        let mut opts = s.opts.clone();
        opts.block_cache_bytes = 256 << 20;
        s = s.reopen(opts);
        (0..n).for_each(|i| get(&s, i));
        let entries = s.db.cache_entries() as f64 / n as f64;
        for cache in [8 << 20, 32 << 20] {
            // The same reads without a cache leave the same buffers and tables.
            let mut opts = s.opts.clone();
            opts.block_cache_bytes = 0;
            s = s.reopen(opts.clone());
            (0..200).for_each(|i| get(&s, mix(i) % n));
            s.reads();
            let before = REAL.load(Relaxed);
            opts.block_cache_bytes = cache;
            s = s.reopen(opts);
            (0..200).for_each(|i| get(&s, mix(i) % n));
            s.reads();
            // Pages of a table's index, which are read into frames of an arena, one
            // slab of 1 MiB at a time, and the slots that wait for reads.
            let slab = (1 << 20) + (16 << 10) + (64 * 4_096);
            let (mut read, mut turn) = (0, 1);
            for i in 0.. {
                let i = mix(i ^ 77) % n;
                get(&s, i);
                read += len(i) as u64 + 15;
                if i.is_multiple_of(1_024) {
                    s.reads();
                }
                if read >= 2 * cache * turn {
                    s.reads();
                    if turn == 1 || turn == 5 {
                        let name = format!("{name}, {} MiB, {} turns", cache >> 20, 2 * turn);
                        compare(&name, &s, before, slab, entries);
                    }
                    if turn == 5 {
                        break;
                    }
                    turn += 1;
                }
            }
        }
    }
}
