//! Slice 016, maintainer request (report only): the memtable's real heap
//! bytes per entry against its charge (`approximate_bytes`), which sets the
//! flush cadence.
//!
//! A counting `GlobalAlloc` that forwards to `System` (allowed in test
//! binaries by `the guidelines` rule 5) tracks live heap bytes. The test builds
//! the keys and the value first, then measures the live bytes before and
//! after loading the memtable, so only the memtable's own allocations are
//! counted. It reports:
//!
//! - `requested`: the bytes the memtable asked the allocator for;
//! - `rounded16`: the same, each allocation rounded up to 16 bytes (the
//!   size-class quantum of the macOS and glibc allocators for small
//!   blocks), a closer estimate of what the allocator really spends;
//! - `allocs`: live allocations per entry;
//! - `charge`: `approximate_bytes() / n`.
//!
//! Ignored: it is a report, not a gate, and loads 1M entries.
//!
//! ```sh
//! scripts/heavy cargo test -p gluon-storage --release --test memtable_prefix_heap -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Knobs: `GLUON_MEMTABLE_HEAP_N` (entries, default 1,000,000).

use std::alloc::{GlobalAlloc, Layout, System};
use std::env;
use std::sync::atomic::{AtomicUsize, Ordering};

use gluon_storage::fs::SimRng;
use gluon_storage::key::Kind;
use gluon_storage::memtable::Memtable;

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static LIVE_ROUNDED: AtomicUsize = AtomicUsize::new(0);
static LIVE_ALLOCS: AtomicUsize = AtomicUsize::new(0);

fn round16(n: usize) -> usize {
    n.max(1).div_ceil(16) * 16
}

fn add(size: usize) {
    LIVE.fetch_add(size, Ordering::Relaxed);
    LIVE_ROUNDED.fetch_add(round16(size), Ordering::Relaxed);
    LIVE_ALLOCS.fetch_add(1, Ordering::Relaxed);
}

fn sub(size: usize) {
    LIVE.fetch_sub(size, Ordering::Relaxed);
    LIVE_ROUNDED.fetch_sub(round16(size), Ordering::Relaxed);
    LIVE_ALLOCS.fetch_sub(1, Ordering::Relaxed);
}

// SAFETY: every method forwards to `System` with the caller's arguments,
// unchanged, and only updates counters besides; `System` upholds the
// `GlobalAlloc` contract.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            add(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            add(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from this allocator,
        // which is `System`'s.
        unsafe { System.dealloc(ptr, layout) };
        sub(layout.size());
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            sub(layout.size());
            add(new_size);
        }
        p
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[derive(Clone, Copy)]
struct Snapshot {
    live: usize,
    rounded: usize,
    allocs: usize,
}

fn snapshot() -> Snapshot {
    Snapshot {
        live: LIVE.load(Ordering::Relaxed),
        rounded: LIVE_ROUNDED.load(Ordering::Relaxed),
        allocs: LIVE_ALLOCS.load(Ordering::Relaxed),
    }
}

#[test]
#[ignore = "report: run explicitly in release"]
fn report_memtable_heap_bytes_per_entry() {
    let n: u64 = env::var("GLUON_MEMTABLE_HEAP_N")
        .map(|s| {
            s.trim()
                .parse()
                .expect("GLUON_MEMTABLE_HEAP_N must be a u64")
        })
        .unwrap_or(1_000_000);
    const KEY_LEN: usize = 16;
    const VALUE_LEN: usize = 100;

    // `gluon-bench`-shaped 16-byte keys (big-endian `2 * i`, then 8 zero
    // bytes) in a seeded random order, built before the measurement.
    let mut order: Vec<u64> = (0..n).collect();
    let mut rng = SimRng::new(0x0160_4EA9);
    for i in (1..order.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        order.swap(i, j);
    }
    let keys: Vec<[u8; KEY_LEN]> = order
        .iter()
        .map(|&i| {
            let mut k = [0u8; KEY_LEN];
            k[..8].copy_from_slice(&(2 * i).to_be_bytes());
            k
        })
        .collect();
    let value = vec![0x5A; VALUE_LEN];

    let before = snapshot();
    let m = Memtable::new();
    for (seq, k) in (1..).zip(&keys) {
        m.insert(k, seq, Kind::Value, &value);
    }
    let after = snapshot();
    let charge = m.approximate_bytes();

    let per = |x: usize, y: usize| x.saturating_sub(y) as f64 / n.max(1) as f64;
    let requested = per(after.live, before.live);
    let rounded = per(after.rounded, before.rounded);
    let allocs = per(after.allocs, before.allocs);
    let charged = charge as f64 / n.max(1) as f64;
    println!(
        "memtable_heap n={n} key={KEY_LEN} value={VALUE_LEN} requested_b_per_entry={requested:.1} \
         rounded16_b_per_entry={rounded:.1} allocs_per_entry={allocs:.2} \
         charge_b_per_entry={charged:.1} requested_over_charge={:.3} rounded16_over_charge={:.3}",
        requested / charged,
        rounded / charged
    );
    assert!(
        charged >= (KEY_LEN + VALUE_LEN) as f64,
        "the charge covers at least the key and value bytes"
    );
    drop(m);
}
