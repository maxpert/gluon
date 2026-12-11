//! Slice 015, requirement 3 ("no extra copy"): on an uncached `StdFs`, a
//! block read keeps the aligned buffer and exposes the block's range in
//! it; the block is not copied into a second, unaligned buffer.
//!
//! Observable: while a point read misses (a table with no cache), this
//! thread makes no heap allocation of 1 KiB or more whose alignment is
//! below 512. The aligned read buffer itself is aligned to at least 512
//! (`io_alignment`'s range, and the override here is 4 KiB), and nothing
//! else on the path is that large: the value returned is at most 100 B and
//! the block's `Arc` header is about 150 B. A copy of the block into a
//! `Vec<u8>` is an allocation of the block's framed size at alignment 1.
//!
//! An aligned buffer allocated outside the global allocator (say
//! `posix_memalign`) is not seen here, which is fine: only the copy is
//! being looked for.
//!
//! This binary installs a global allocator that forwards to `System` and
//! counts, on threads that armed it, allocations of at least `BIG` bytes
//! with alignment below 512.

#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::PathBuf;

use gluon_storage::fs::{SimRng, StdFs};
use gluon_storage::key::{Kind, MAX_SEQ};
use gluon_storage::testing::{Table, TableBuilder, TableOptions, table_path};
use gluon_sys::Alignment;

const BIG: usize = 1024;

struct Counting;

thread_local! {
    // `const` initialisers and no destructors: reading these never
    // allocates, so the allocator can use them.
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static BIG_UNALIGNED: Cell<u64> = const { Cell::new(0) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

fn note(layout: Layout) {
    if ARMED.try_with(Cell::get).unwrap_or(false) && layout.size() >= BIG && layout.align() < 512 {
        let _ = BIG_UNALIGNED.try_with(|c| c.set(c.get() + 1));
        let _ = LARGEST.try_with(|c| c.set(c.get().max(layout.size())));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counter only touches
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout);
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout);
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // A grow is a new allocation of `new_size` at the same alignment.
        if let Ok(l) = Layout::from_size_align(new_size, layout.align()) {
            note(l);
        }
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

/// Big unaligned allocations `f` makes on this thread, and the largest.
fn big_unaligned<R>(f: impl FnOnce() -> R) -> (u64, usize, R) {
    BIG_UNALIGNED.with(|c| c.set(0));
    LARGEST.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    (BIG_UNALIGNED.with(Cell::get), LARGEST.with(Cell::get), r)
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let root = std::env::var_os("GLUON_ALIGNED_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")));
        let p = root.join(format!(
            "gluon-aligned_nocopy-{name}-{}",
            std::process::id()
        ));
        if p.exists() {
            std::fs::remove_dir_all(&p).unwrap();
        }
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

#[test]
fn uncached_block_miss_does_not_copy_the_block() {
    let dir = TempDir::new("get");
    let a = Alignment {
        offset: 4096,
        memory: 4096,
    };
    let fs = StdFs::uncached_with_alignment(a).unwrap();
    let number = 3;
    let path = table_path(&dir.0, number);
    let mut rng = SimRng::new(15);
    let mut m = BTreeMap::new();
    while m.len() < 1500 {
        let k = format!("key{:08}", rng.below(100_000_000)).into_bytes();
        let v: Vec<u8> = (0..1 + rng.below(100))
            .map(|_| rng.next_u64() as u8)
            .collect();
        m.insert(k, v);
    }
    let opts = TableOptions {
        block_bytes: 4096,
        ..TableOptions::default()
    };
    let mut b = TableBuilder::new(&fs, &path, number, opts).unwrap();
    for (i, (k, v)) in m.iter().enumerate() {
        b.add(k, 1 + i as u64, Kind::Value, v).unwrap();
    }
    b.finish().unwrap();
    let t = Table::open(&fs, &path, number).unwrap();

    // Every block but the last is about 4 KiB framed, so a copy of any of
    // them is well over `BIG`.
    let keys: Vec<&Vec<u8>> = m.keys().collect();
    let checked = &keys[..keys.len() - keys.len() / 20];
    for (i, k) in checked.iter().enumerate().step_by(5) {
        let (n, largest, got) = big_unaligned(|| t.get(k, MAX_SEQ).unwrap());
        assert_eq!(
            got.map(|(_, _, v)| v).as_ref(),
            m.get(*k),
            "key {i}: wrong value"
        );
        assert_eq!(
            n, 0,
            "key {i}: a block miss made {n} unaligned allocation(s) of >= {BIG} B \
             (largest {largest} B): the block was copied out of the aligned buffer"
        );
    }
}
