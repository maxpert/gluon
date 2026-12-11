//! Slice 024, acceptance 3, and requirement 2: one allocation per cached
//! block, and an honest charge.
//!
//! This binary installs a global allocator that forwards to `System` and,
//! on the thread that armed it, records every allocation it makes (address,
//! requested size and the id of the measured call), and forgets each one
//! that is freed, armed or not. So after a measured call the test knows
//! exactly which allocations that call made and kept: the **retained**
//! allocations. Sizes are the `Layout` sizes asked of the allocator: the
//! real size of each allocation, not a constant.
//!
//! Each measured call fills the cache with one block (a `Table::get` of the
//! block's last key, or the `TableIter::next` that loads it), into a
//! single-shard cache large enough that nothing is evicted, so the charge
//! moves by exactly the new entry's charge.
//!
//! - **The block's allocation** is the largest the fill retained. It holds
//!   the payload, so it is at least the payload's length, and it is within
//!   [`HEADER_MAX`] bytes above the framed block (the `Arc` header and the
//!   layout fields).
//! - **Charge (acceptance 3).** Each fill raises `cache_usage()` by that
//!   allocation's size plus `ENTRY_OVERHEAD`, and after N fills
//!   `cache_usage()` is the sum of the N sizes plus N × `ENTRY_OVERHEAD`.
//! - **One allocation (requirement 2).** A fill retains nothing else,
//!   except when the cache's own map or ring grows, which happens
//!   O(log N) times; at most [`allowance`]`(N)` fills may retain more than
//!   one allocation. Today every fill retains two: the `Arc<DataBlock>`
//!   header and the block buffer.
//! - **`ENTRY_OVERHEAD` recomputed (requirement 2).** With the `Arc` header
//!   and the layout inside the block's allocation, the per-entry overhead
//!   is the cache's own memory only (ring slot, map bucket). Checked
//!   against what the cache's structures actually retain after N fills:
//!   `N × ENTRY_OVERHEAD` is at most twice that. Twice, because the
//!   overhead is a worst case (a ring with half its slots spare, a map
//!   just after it doubled).
//!
//! The fills run on the test's own thread (`Table`'s read path runs on the
//! caller's), so nothing else is counted. Readings are listed in the
//! red-commit report.

mod get_chain_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use get_chain_util::{TRAILER, blocks};
use gluon_storage::cache::ENTRY_OVERHEAD;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::Kind;
use gluon_storage::testing::{
    Table, TableBuilder, TableOptions, cache_usage, open_with_cache, table_path,
};

// ---------------------------------------------------------------------------
// Tracking allocator

struct Tracking;

/// Live allocations tracked per thread at most.
const CAP: usize = 2048;

thread_local! {
    // `const` initialisers and no destructors: touching these never
    // allocates, so the allocator can use them.
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static CALL: Cell<u32> = const { Cell::new(0) };
    static N: Cell<usize> = const { Cell::new(0) };
    static OVERFLOW: Cell<bool> = const { Cell::new(false) };
    /// `(address, size, call id)` of each tracked live allocation.
    static LIVE: [Cell<(usize, usize, u32)>; CAP] =
        const { [const { Cell::new((0, 0, 0)) }; CAP] };
}

fn track(ptr: *mut u8, size: usize, call: u32) {
    if ptr.is_null() {
        return;
    }
    let _ = N.try_with(|n| {
        let i = n.get();
        if i >= CAP {
            let _ = OVERFLOW.try_with(|o| o.set(true));
            return;
        }
        let _ = LIVE.try_with(|l| l[i].set((ptr as usize, size, call)));
        n.set(i + 1);
    });
}

/// Forgets `ptr` if it is tracked; returns its call id.
fn forget(ptr: *mut u8) -> Option<u32> {
    N.try_with(|n| {
        let len = n.get();
        if len == 0 {
            return None;
        }
        LIVE.try_with(|l| {
            let at = (0..len).find(|&i| l[i].get().0 == ptr as usize)?;
            let call = l[at].get().2;
            l[at].set(l[len - 1].get());
            n.set(len - 1);
            Some(call)
        })
        .ok()
        .flatten()
    })
    .ok()
    .flatten()
}

fn armed_call() -> Option<u32> {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        CALL.try_with(Cell::get).ok()
    } else {
        None
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The bookkeeping only
// touches thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        let p = unsafe { System.alloc(layout) };
        if let Some(call) = armed_call() {
            track(p, layout.size(), call);
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        let p = unsafe { System.alloc_zeroed(layout) };
        if let Some(call) = armed_call() {
            track(p, layout.size(), call);
        }
        p
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            let old = forget(ptr);
            if let Some(call) = armed_call().or(old) {
                track(p, new_size, call);
            }
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        forget(ptr);
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Tracking = Tracking;

/// Runs `f` as measured call `id`; returns its result and the sizes of the
/// allocations it made and still holds.
fn measured<R>(id: u32, f: impl FnOnce() -> R) -> (R, Vec<usize>) {
    CALL.with(|c| c.set(id));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    (r, retained_by(id))
}

/// Sizes of the tracked live allocations made by call `id`.
fn retained_by(id: u32) -> Vec<usize> {
    let n = N.with(Cell::get);
    LIVE.with(|l| {
        (0..n)
            .map(|i| l[i].get())
            .filter(|e| e.2 == id)
            .map(|e| e.1)
            .collect()
    })
}

/// Sum of the sizes of every tracked live allocation.
fn live_bytes() -> usize {
    let n = N.with(Cell::get);
    LIVE.with(|l| (0..n).map(|i| l[i].get().1).sum())
}

fn assert_no_overflow() {
    assert!(
        !OVERFLOW.with(Cell::get),
        "tracker overflow: more than {CAP} live allocations"
    );
}

// ---------------------------------------------------------------------------
// Fixture

/// How far above the framed block (payload plus trailer) the block's one
/// allocation may be: the `Arc` header and the layout fields, generously.
const HEADER_MAX: u64 = 1024;

/// Fills that may retain more than one allocation: the cache's map and
/// ring each double O(log N) times (plus a few first-use growths).
fn allowance(n: usize) -> usize {
    2 * (usize::BITS - n.leading_zeros()) as usize + 4
}

/// A single-shard cache that holds every block: `shard_count` gives one
/// shard below 1 MiB.
const CACHE: u64 = (1 << 20) - 1;

const NUMBER: u64 = 24;

/// A table of about 100 blocks of about 8 KiB: 1,000-byte values.
fn fixture() -> (Arc<dyn Fs>, PathBuf) {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new("db")).unwrap();
    let path = table_path(Path::new("db"), NUMBER);
    let o = TableOptions {
        block_bytes: 8192,
        ..TableOptions::default()
    };
    let mut b = TableBuilder::new(&fs, &path, NUMBER, o).unwrap();
    for i in 0..760u32 {
        let mut v = format!("value{i:06}").into_bytes();
        v.resize(1000, (i % 251) as u8);
        b.add(format!("key{i:08}").as_bytes(), 1, Kind::Value, &v)
            .unwrap();
    }
    b.finish().unwrap();
    (fs, path)
}

/// Opens the fixture with a fresh cache, after running every read path
/// once on another instance, so first-use allocations (lazy statics,
/// thread-locals) are not counted.
fn open_fresh(fs: &Arc<dyn Fs>, path: &Path) -> Arc<Table> {
    let warm = open_with_cache(fs, path, NUMBER, CACHE).unwrap();
    for i in [0, warm.block_count() / 2, warm.block_count() - 1] {
        let (k, s) = warm.index_entry(i).map(|(k, s)| (k.to_vec(), s)).unwrap();
        assert!(warm.get(&k, s).unwrap().is_some());
        assert!(warm.get(&k, s).unwrap().is_some());
    }
    let mut it = warm.iter();
    for _ in 0..30 {
        it.next().unwrap();
    }
    drop(it);
    drop(warm);
    let t = open_with_cache(fs, path, NUMBER, CACHE).unwrap();
    assert_eq!(cache_usage(&t), 0, "premise: a fresh cache");
    t
}

/// One block fill: the payload length, the charge it added, and the sizes
/// it retained.
#[derive(Debug)]
struct FillRec {
    block: usize,
    payload: u64,
    charge: u64,
    retained: Vec<usize>,
}

/// Checks the charge and the allocations of `fills`, one per block of a
/// table whose cache now charges `usage`.
fn check(fills: &[FillRec], usage: u64, path_name: &str) {
    assert_no_overflow();
    let n = fills.len();
    let mut sum_alloc = 0u64;
    let mut multi = Vec::new();
    for f in fills {
        let ctx = format!("{path_name}: block {} ({} B payload)", f.block, f.payload);
        let Some(&big) = f.retained.iter().max() else {
            panic!(
                "{ctx}: the fill retained no allocation, yet charged {}",
                f.charge
            )
        };
        let big = big as u64;
        assert!(
            big >= f.payload && big <= f.payload + TRAILER + HEADER_MAX,
            "{ctx}: the largest retained allocation, {big} B, does not hold the block \
             (expected {}..={} B); retained {:?}",
            f.payload,
            f.payload + TRAILER + HEADER_MAX,
            f.retained
        );
        assert_eq!(
            f.charge,
            big + ENTRY_OVERHEAD,
            "{ctx}: the charge is not the allocation's real size ({big} B) plus \
             ENTRY_OVERHEAD ({ENTRY_OVERHEAD}); retained {:?}",
            f.retained
        );
        sum_alloc += big;
        if f.retained.len() > 1 {
            multi.push((f.block, f.retained.clone()));
        }
    }
    assert_eq!(
        usage,
        sum_alloc + n as u64 * ENTRY_OVERHEAD,
        "{path_name}: cache_usage() after {n} fills is not the sum of the blocks' \
         allocation sizes ({sum_alloc}) plus {n} x ENTRY_OVERHEAD ({ENTRY_OVERHEAD})"
    );
    assert!(
        multi.len() <= allowance(n),
        "{path_name}: {} of {n} fills retained more than one allocation (at most {} may, \
         for the cache's own growth): a cached block must be one allocation holding the \
         Arc header, the layout and the payload. First few: {:?}",
        multi.len(),
        allowance(n),
        &multi[..multi.len().min(5)]
    );
}

/// Requirement 2: `ENTRY_OVERHEAD` counts the cache's own memory, not the
/// `Arc` header the block's allocation now holds. `live` is every tracked
/// live byte after the fills; the blocks' allocations are subtracted.
fn check_overhead(fills: &[FillRec], live: usize, path_name: &str) {
    let blocks: u64 = fills
        .iter()
        .map(|f| *f.retained.iter().max().unwrap() as u64)
        .sum();
    let structures = live as u64 - blocks;
    let n = fills.len() as u64;
    assert!(
        n * ENTRY_OVERHEAD <= 2 * structures,
        "{path_name}: ENTRY_OVERHEAD ({ENTRY_OVERHEAD}) x {n} entries = {} B is more than \
         twice the {structures} B the cache holds besides the blocks' allocations \
         ({:.1} B per entry): recompute it from the real sizes",
        n * ENTRY_OVERHEAD,
        structures as f64 / n as f64
    );
}

// ---------------------------------------------------------------------------
// Tests

/// Point reads: `Table::get` of each block's last key fills that block.
#[test]
fn get_fill_is_one_allocation_charged_at_its_real_size() {
    let (fs, path) = fixture();
    let want = blocks(&*fs, &path);
    let t = open_fresh(&fs, &path);
    assert_eq!(t.block_count(), want.len());
    assert!(want.len() >= 60, "premise: {} blocks", want.len());
    let live0 = live_bytes();

    let mut fills = Vec::new();
    for (i, b) in want.iter().enumerate() {
        let (k, s) = t.index_entry(i).map(|(k, s)| (k.to_vec(), s)).unwrap();
        let before = cache_usage(&t);
        let (found, retained) = measured(i as u32 + 1, || {
            t.get(&k, s).unwrap().map(|(_, _, v)| v.len())
        });
        assert_eq!(found, Some(1000), "block {i}: the last key's value");
        let charge = cache_usage(&t) - before;
        assert!(charge > 0, "block {i}: the get did not fill the cache");
        fills.push(FillRec {
            block: i,
            payload: b.len,
            charge,
            retained,
        });
    }
    check(&fills, cache_usage(&t), "get");
    check_overhead(&fills, live_bytes() - live0, "get");

    // Hits retain nothing and charge nothing.
    let usage = cache_usage(&t);
    for i in (0..want.len()).step_by(9) {
        let (k, s) = t.index_entry(i).map(|(k, s)| (k.to_vec(), s)).unwrap();
        let (_, retained) = measured(10_000 + i as u32, || t.get(&k, s).unwrap().is_some());
        assert!(
            retained.is_empty(),
            "block {i}: a hit retained {retained:?}"
        );
    }
    assert_eq!(cache_usage(&t), usage, "hits changed the charge");
}

/// Scans: the `TableIter::next` that moves onto a block fills it.
#[test]
fn scan_fill_is_one_allocation_charged_at_its_real_size() {
    let (fs, path) = fixture();
    let want = blocks(&*fs, &path);
    let t = open_fresh(&fs, &path);

    let mut it = t.iter();
    let mut fills = Vec::new();
    let mut entries = 0usize;
    let mut call = 0u32;
    loop {
        call += 1;
        let before = cache_usage(&t);
        let (more, retained) = measured(call, || it.next().unwrap().is_some());
        let charge = cache_usage(&t) - before;
        if charge > 0 {
            let block = fills.len();
            assert!(block < want.len(), "more fills than blocks");
            fills.push(FillRec {
                block,
                payload: want[block].len,
                charge,
                retained,
            });
        }
        if !more {
            break;
        }
        entries += 1;
    }
    assert_eq!(entries, 760, "premise: a full scan");
    assert_eq!(fills.len(), want.len(), "one fill per block");
    let live_end = live_bytes();
    // The iterator's key buffers were retained by its first steps; they
    // go with it. Drop it so only the cache's memory remains.
    drop(it);
    let freed_with_iter = live_end - live_bytes();
    // Retained lists were taken per call, before the iterator dropped its
    // buffers; they may show them as extra allocations (two at most).
    check(&fills, cache_usage(&t), "scan");
    check_overhead(&fills, live_bytes(), "scan");
    assert!(
        freed_with_iter <= 4096,
        "the iterator held {freed_with_iter} B"
    );
}
