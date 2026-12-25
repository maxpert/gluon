//! What a compaction that carries range tombstones allocates, counted by a
//! counting `GlobalAlloc` (per thread, forwarding to `System`; the
//! compactions run on the test's thread).
//!
//! - Cutting outputs at the section cap does not copy the start of every
//!   fragment left at each cut: that took memory nothing charged, and time
//!   that grew with fragments × outputs.
//! - Carried range tombstones add no allocation per user key of the merge.
//!
//! Run: `cargo test -p gluon-storage --release --test rdel_cut_alloc`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Options, WriteBatch};

struct Counting;

thread_local! {
    static CALLS: Cell<u64> = const { Cell::new(0) };
}

fn note() {
    let _ = CALLS.try_with(|c| c.set(c.get() + 1));
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counter is a
// thread-local with a `const` initialiser, which never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note();
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note();
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note();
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

/// The allocations `f` makes on this thread.
fn allocations(f: impl FnOnce()) -> u64 {
    let before = CALLS.with(Cell::get);
    f();
    CALLS.with(Cell::get) - before
}

/// Compactions only when asked, on the caller's thread.
fn open() -> Db {
    let mut o = Options::default();
    o.memtable_bytes = 8 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.background = Background::Inline;
    o.table_range_del_bytes = 4 << 10;
    o.reserve_bytes = Some(0);
    Db::open(Arc::new(SimFs::new()), Path::new("/db"), o).unwrap()
}

/// 20,000 range deletes and no key, all above a snapshot, so that every one is
/// carried, into outputs of 4 KiB of them. At each cut the compaction copied
/// the start of every fragment left: over a million allocations here.
#[test]
fn a_cut_does_not_copy_every_fragment_left() {
    const N: u64 = 20_000;
    let db = open();
    let snap = db.snapshot();
    for i in (0..N).step_by(100) {
        let mut b = WriteBatch::new();
        for i in i..i + 100 {
            let (s, e) = (format!("r{i:06}a"), format!("r{i:06}b"));
            b.delete_range(s.as_bytes(), Some(e.as_bytes()));
        }
        db.write(&b, false).unwrap();
    }
    db.flush().unwrap();
    let n = allocations(|| db.compact_all().unwrap());
    let tables: usize = db.shape().tables.iter().sum();
    assert!(tables > 50, "fixture: {tables} outputs");
    assert!(
        n < 5 * N,
        "{n} allocations to carry {N} fragments into {tables} tables"
    );
    drop(snap);
}

/// 20,000 keys in two overlapping tables, and one range delete past them, if
/// `rd`, above a snapshot, so that it is carried.
fn compact_keys(rd: bool) -> u64 {
    let db = open();
    let snap = db.snapshot();
    for half in 0..2 {
        for i in (half..KEYS).step_by(2) {
            db.put(format!("k{i:06}").as_bytes(), b"value").unwrap();
        }
        if rd && half == 1 {
            let mut b = WriteBatch::new();
            b.delete_range(b"x", Some(b"y"));
            db.write(&b, false).unwrap();
        }
        db.flush().unwrap();
    }
    let n = allocations(|| db.compact_all().unwrap());
    let tables = db.shape().tables;
    assert_eq!(tables[0], 0, "fixture: merged, {tables:?}");
    drop(snap);
    n
}

const KEYS: u64 = 20_000;

/// The section cap is asked at every user key. It allocated the key's successor
/// each time.
#[test]
fn a_carried_range_delete_costs_no_allocation_per_key() {
    let (plain, carried) = (compact_keys(false), compact_keys(true));
    assert!(
        carried < plain + KEYS / 10,
        "{carried} allocations to merge {KEYS} keys with a range delete, {plain} without"
    );
}
