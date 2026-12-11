//! Slice 022, requirement 5: `AlignedBuf::copy_from` and
//! `AlignedBuf::for_read` do not zero-fill, counted with a global
//! allocator.
//!
//! This binary installs a global allocator that forwards to `System` and,
//! on the thread that armed it, counts `alloc`, `alloc_zeroed` and
//! `realloc` calls and logs the first sizes. Zeroing through the allocator
//! (`alloc_zeroed`, which `AlignedBuf::zeroed` uses) is what the slice
//! removes; a separate `memset` after `alloc` is not observable here, and
//! review must catch it. The API is described in `aligned_uninit.rs`.
//!
//! Bounds pinned:
//! - `copy_from(src, align)` with `src` non-empty: exactly one allocation,
//!   by `alloc` (not `alloc_zeroed`), of exactly `src.len()` bytes, the
//!   size the buffer reports and the block cache charges; none for `src`
//!   empty.
//! - `for_read(len, align)`, filled and finished (strictly or short):
//!   exactly one allocation, by `alloc`, of `len` bytes; none for `len` 0.
//!   `finish` returns that allocation (no second one).
//! - A `pread` into a `ReadBuf` allocates nothing.
//! - Control: `zeroed(len, align)` is counted as one `alloc_zeroed`, so
//!   the counter sees zeroing allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use gluon_sys::AlignedBuf;

struct Counting;

const LOG: usize = 16;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static ZEROED: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static SIZES: [Cell<usize>; LOG] = const { [const { Cell::new(0) }; LOG] };
}

fn armed() -> bool {
    ARMED.try_with(Cell::get).unwrap_or(false)
}

fn log_size(size: usize) {
    let n = ALLOCS.try_with(Cell::get).unwrap_or(0)
        + ZEROED.try_with(Cell::get).unwrap_or(0)
        + REALLOCS.try_with(Cell::get).unwrap_or(0);
    if n < LOG {
        let _ = SIZES.try_with(|s| s[n].set(size));
    }
}

fn bump(c: &'static std::thread::LocalKey<Cell<usize>>, size: usize) {
    if armed() {
        log_size(size);
        let _ = c.try_with(|c| c.set(c.get() + 1));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters only touch
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        bump(&ALLOCS, layout.size());
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        bump(&ZEROED, layout.size());
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        bump(&REALLOCS, new_size);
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

#[derive(Debug, Clone, PartialEq, Eq)]
struct Counts {
    allocs: usize,
    zeroed: usize,
    reallocs: usize,
    sizes: Vec<usize>,
}

/// Runs `f` on this thread with counting armed and returns its result and
/// the counts. Everything `f` needs must be allocated before.
fn counted<T>(f: impl FnOnce() -> T) -> (T, Counts) {
    ALLOCS.with(|c| c.set(0));
    ZEROED.with(|c| c.set(0));
    REALLOCS.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let t = f();
    ARMED.with(|a| a.set(false));
    let allocs = ALLOCS.with(Cell::get);
    let zeroed = ZEROED.with(Cell::get);
    let reallocs = REALLOCS.with(Cell::get);
    let n = (allocs + zeroed + reallocs).min(LOG);
    let sizes = SIZES.with(|s| s[..n].iter().map(Cell::get).collect());
    (
        t,
        Counts {
            allocs,
            zeroed,
            reallocs,
            sizes,
        },
    )
}

fn one_plain_alloc(len: usize) -> Counts {
    Counts {
        allocs: 1,
        zeroed: 0,
        reallocs: 0,
        sizes: vec![len],
    }
}

fn nothing() -> Counts {
    Counts {
        allocs: 0,
        zeroed: 0,
        reallocs: 0,
        sizes: vec![],
    }
}

const CASES: [(usize, usize); 8] = [
    (1, 1),
    (7, 8),
    (4096, 4096),
    (4097, 4096),
    (5000, 1),
    (16384, 16384),
    (65539, 512),
    (1 << 20, 4096),
];

/// The control: the counter sees a zeroing allocation.
#[test]
fn control_zeroed_is_counted_as_alloc_zeroed() {
    for (len, align) in CASES {
        let (b, c) = counted(|| AlignedBuf::zeroed(len, align).unwrap());
        black_box(&b);
        assert_eq!(
            c,
            Counts {
                allocs: 0,
                zeroed: 1,
                reallocs: 0,
                sizes: vec![len],
            },
            "zeroed({len}, {align})"
        );
    }
}

#[test]
fn copy_from_allocates_once_without_zeroing() {
    for (len, align) in CASES {
        let src = vec![0xA5u8; len];
        let (b, c) = counted(|| AlignedBuf::copy_from(black_box(&src), align).unwrap());
        assert!(*b == src[..], "copy_from({len}, {align}): bytes");
        assert_eq!(c, one_plain_alloc(len), "copy_from({len}, {align})");
    }
    for align in [1, 4096] {
        let (b, c) = counted(|| AlignedBuf::copy_from(&[], align).unwrap());
        black_box(&b);
        assert_eq!(c, nothing(), "copy_from(empty, {align})");
    }
}

#[test]
fn for_read_allocates_once_without_zeroing() {
    for (len, align) in CASES {
        let src = vec![0x5Au8; len];
        // Filled and finished strictly.
        let (b, c) = counted(|| {
            let mut rb = AlignedBuf::for_read(len, align).unwrap();
            rb.fill_from(black_box(&src)).unwrap();
            rb.finish(len).unwrap()
        });
        assert!(*b == src[..], "for_read({len}, {align}): bytes");
        assert_eq!(c, one_plain_alloc(len), "for_read({len}, {align}) strict");
        // Half filled, finished short: the tail is written, not reallocated.
        let half = len / 2;
        let (b, c) = counted(|| {
            let mut rb = AlignedBuf::for_read(len, align).unwrap();
            rb.fill_from(black_box(&src[..half])).unwrap();
            rb.finish(half).unwrap()
        });
        assert!(b[..half] == src[..half] && b[half..].iter().all(|&x| x == 0));
        assert_eq!(c, one_plain_alloc(len), "for_read({len}, {align}) short");
        // Dropped unfinished.
        let ((), c) = counted(|| drop(AlignedBuf::for_read(len, align).unwrap()));
        assert_eq!(c, one_plain_alloc(len), "for_read({len}, {align}) dropped");
        // A failed finish: its error may allocate a message, but nothing
        // is zeroed.
        let (failed, c) = counted(|| AlignedBuf::for_read(len, align).unwrap().finish(len + 1));
        assert!(failed.is_err());
        assert_eq!(c.zeroed, 0, "for_read({len}, {align}) failed finish: {c:?}");
        assert_eq!(
            c.reallocs, 0,
            "for_read({len}, {align}) failed finish: {c:?}"
        );
    }
    let (b, c) = counted(|| AlignedBuf::for_read(0, 4096).unwrap().finish(0).unwrap());
    black_box(&b);
    assert_eq!(c, nothing(), "for_read(0)");
}

#[cfg(unix)]
#[test]
#[cfg_attr(miri, ignore = "calls the OS")]
fn a_pread_into_a_read_buf_allocates_nothing() {
    use std::hash::{BuildHasher, Hasher};
    use std::os::fd::AsFd;
    let root = std::env::var_os("GLUON_ALIGNED_TMPDIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u32(std::process::id());
    let dir = root.join(format!("gluon-022-{:016x}", h.finish()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("data");
    let data: Vec<u8> = (0..3 * 4096 + 5).map(|i| (i % 251) as u8).collect();
    std::fs::write(&path, &data).unwrap();
    let f = std::fs::File::open(&path).unwrap();
    let mut rb = AlignedBuf::for_read(8192, 4096).unwrap();
    let (n, c) = counted(|| rb.pread(f.as_fd(), 8192).unwrap());
    assert_eq!(n, 4101);
    assert_eq!(c, nothing(), "pread");
    let (b, c) = counted(|| rb.finish(4101).unwrap());
    assert_eq!(c, nothing(), "finish");
    assert!(b[..4101] == data[8192..]);
    drop(f);
    let _ = std::fs::remove_dir_all(&dir);
}
