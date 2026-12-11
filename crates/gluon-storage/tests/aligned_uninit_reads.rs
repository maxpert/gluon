//! Slice 022, requirement 5, storage half: the uncached `StdFs`'s aligned
//! read buffer and `DataBlock::right_sized`'s copy are not zero-filled.
//!
//! This binary installs a global allocator that forwards to `System` and,
//! on the thread that armed it, counts `alloc_zeroed` calls and logs their
//! sizes. The slice removes the two zeroing allocations a cold read makes
//! through an uncached `StdFs`: the aligned buffer the OS read fills
//! (`AlignedReadable::read_aligned`, now through `AlignedBuf::for_read`)
//! and the right-sized copy the block cache keeps
//! (`DataBlock::right_sized`, now through `AlignedBuf::copy_from`). So a
//! cold `Table::get`, with or without a block cache, a `read_block` and a
//! `read_exact_at` on a table file make no `alloc_zeroed` call at all.
//! The bytes read are checked too.
//!
//! Out of scope, so not asserted: the default `ReadableFile::read_block`
//! (`SimFs`, the cached `StdFs`), which the slice does not own.
//!
//! Files live in a fresh `gluon-022-<random>` directory under
//! `GLUON_ALIGNED_TMPDIR` if set, else `$TMPDIR`.

#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::fs::{Fs, StdFs};
use gluon_storage::key::{Kind, MAX_SEQ};
use gluon_storage::testing::{Table, TableBuilder, TableOptions, open_with_cache, table_path};
use gluon_sys::{AlignedBuf, Alignment};

// ---------------------------------------------------------------------------
// Counting allocator

struct Counting;

const LOG: usize = 32;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ZEROED: Cell<usize> = const { Cell::new(0) };
    static SIZES: [Cell<usize>; LOG] = const { [const { Cell::new(0) }; LOG] };
}

fn armed() -> bool {
    ARMED.try_with(Cell::get).unwrap_or(false)
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters only touch
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if armed() {
            let _ = ZEROED.try_with(|c| {
                let n = c.get();
                if n < LOG {
                    let _ = SIZES.try_with(|s| s[n].set(layout.size()));
                }
                c.set(n + 1);
            });
        }
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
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

/// Runs `f` with counting armed on this thread; returns its result and the
/// sizes of the `alloc_zeroed` calls it made (the first `LOG` of them).
fn zeroed_during<T>(f: impl FnOnce() -> T) -> (T, Vec<usize>) {
    ZEROED.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let t = f();
    ARMED.with(|a| a.set(false));
    let n = ZEROED.with(Cell::get);
    let sizes = SIZES.with(|s| s[..n.min(LOG)].iter().map(Cell::get).collect());
    (t, sizes)
}

// ---------------------------------------------------------------------------
// Fixture

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        use std::hash::{BuildHasher, Hasher};
        let base = std::env::var_os("GLUON_ALIGNED_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u32(std::process::id());
        h.write(name.as_bytes());
        let p = base.join(format!("gluon-022-{:016x}-{name}", h.finish()));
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

const N: usize = 2000;
const NUMBER: u64 = 7;

fn key(i: usize) -> Vec<u8> {
    format!("key{i:06}").into_bytes()
}

fn value(i: usize) -> Vec<u8> {
    (0..100 + i % 50).map(|j| (i * 7 + j) as u8).collect()
}

fn fixture(name: &str) -> (TempDir, Arc<dyn Fs>, PathBuf) {
    let dir = TempDir::new(name);
    let fs = StdFs::uncached_with_alignment(Alignment {
        offset: 4096,
        memory: 4096,
    })
    .unwrap();
    let path = table_path(&dir.0, NUMBER);
    let mut b = TableBuilder::new(
        &fs,
        &path,
        NUMBER,
        TableOptions {
            block_bytes: 1024,
            ..TableOptions::default()
        },
    )
    .unwrap();
    for i in 0..N {
        b.add(&key(i), i as u64 + 1, Kind::Value, &value(i))
            .unwrap();
    }
    b.finish().unwrap();
    (dir, fs, path)
}

/// Keys far apart, so each `get` reads a block no earlier one read.
fn cold_keys() -> Vec<usize> {
    (0..N).step_by(97).collect()
}

fn get_cold(t: &Table, ctx: &str) {
    for i in cold_keys() {
        let k = key(i);
        let (got, sizes) = zeroed_during(|| t.get(&k, MAX_SEQ));
        let got = got.unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}"));
        assert_eq!(
            got,
            Some((i as u64 + 1, Kind::Value, value(i))),
            "{ctx}: get {i}"
        );
        assert!(
            sizes.is_empty(),
            "{ctx}: a cold get of key {i} zero-filled {} buffer(s) of {sizes:?} B",
            sizes.len()
        );
    }
}

// ---------------------------------------------------------------------------
// Tests

/// The counter sees a zeroing allocation (a control for the tests below).
#[test]
fn control_a_zeroed_aligned_buffer_is_counted() {
    let (b, sizes) = zeroed_during(|| AlignedBuf::zeroed(8192, 4096).unwrap());
    assert_eq!(b.len(), 8192);
    assert_eq!(sizes, vec![8192]);
}

/// A cold `get` through a table with a block cache: the aligned read and
/// the right-sized copy the cache keeps are both filled without zeroing.
#[test]
fn a_cold_cached_get_on_an_uncached_std_fs_zero_fills_nothing() {
    let (_dir, fs, path) = fixture("cached");
    let t = open_with_cache(&fs, &path, NUMBER, 64 << 20).unwrap();
    get_cold(&t, "cached");
    // And warm: served from the cache, still right.
    get_cold(&t, "cached, warm");
}

/// A cold `get` through a table with no cache: the aligned read only.
#[test]
fn a_cold_uncached_get_on_an_uncached_std_fs_zero_fills_nothing() {
    let (_dir, fs, path) = fixture("nocache");
    let t = Table::open(&fs, &path, NUMBER).unwrap();
    get_cold(&t, "no cache");
}

/// `read_block` and `read_exact_at` on a table file, at aligned and
/// unaligned offsets and up to the end of the file: right bytes, no
/// zero-fill.
#[test]
fn reads_of_a_table_file_zero_fill_nothing() {
    let (_dir, fs, path) = fixture("reads");
    let want = std::fs::read(&path).unwrap();
    let f = fs.open(Path::new(&path)).unwrap();
    let len = want.len();
    let cases = [
        (0usize, 1usize),
        (0, 4096),
        (1, 4095),
        (4095, 2),
        (5000, 10_000),
        (len - 1, 1),
        (len - 5000, 5000),
        (len / 2, len - len / 2),
    ];
    for (off, n) in cases {
        let ctx = format!("read of {n} B at {off} of {len}");
        let (b, sizes) = zeroed_during(|| f.read_block(off as u64, n, None));
        let b = b.unwrap_or_else(|e| panic!("{ctx}: read_block: {e}"));
        assert!(b[..] == want[off..off + n], "{ctx}: read_block bytes");
        assert!(sizes.is_empty(), "{ctx}: read_block zero-filled {sizes:?}");
        let mut buf = vec![0u8; n];
        let (r, sizes) = zeroed_during(|| f.read_exact_at(off as u64, &mut buf));
        r.unwrap_or_else(|e| panic!("{ctx}: read_exact_at: {e}"));
        assert!(buf == want[off..off + n], "{ctx}: read_exact_at bytes");
        assert!(
            sizes.is_empty(),
            "{ctx}: read_exact_at zero-filled {sizes:?}"
        );
    }
    // Past the end: an error, and nothing exposed.
    let r = f.read_block(len as u64 - 10, 11, None);
    assert!(r.is_err(), "a read past the end succeeded");
}
