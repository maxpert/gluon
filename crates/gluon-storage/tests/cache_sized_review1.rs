//! Slice 021 review 1.
//!
//! - **Low finding: reads that do not fill copy nothing, even when the
//!   table has a cache.** A non-filling iterator (`iter_with(false)`: flush
//!   and compaction) over a table *with* a block cache makes no right-sized
//!   copy of the blocks it reads, directly through `testing::iter_with`
//!   and through `Db::compact`. The `Fs` is `SizedFs` in `Mode::Wide`
//!   (`cache_sized_util`), whose read buffers are 4096-aligned and at least
//!   three times the block, so a copy (alignment below 4096, about the
//!   payload's size) is told apart from them by the counting allocator.
//!   - The table iterator: every block-sized allocation is a fresh buffer
//!     of the `Fs`, and none falls in `[plen, plen + slack]` for the
//!     blocks' payload lengths. The same check under `iter_with(true)`
//!     finds one copy per block, which shows the check sees copies.
//!   - Compaction: allocations of copy shape (alignment below 4096, size in
//!     the blocks' `[plen, plen + slack]` range) are counted on the thread
//!     that runs `Db::compact` (inline background). The count with the
//!     cache on must equal the count with the cache off: compaction's own
//!     buffers (builder scratch, index) can have that shape, so the cache-
//!     off run is the baseline.
//! - **`Db::cache_entries`** counts the blocks the cache holds.
//!
//! Slice 040 re-baseline: the engine writes table v2. The table-iterator
//! test builds a v1 table with the v1 table API and is unchanged; the
//! compaction test's copy shape is a 4 KiB page, and `cache_entries`
//! counts cached pages (`cache_sized_util`).
//!
//! This binary installs a global allocator that forwards to `System` and
//! counts, on the thread that armed it, allocations by shape.

mod cache_sized_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use cache_sized_util::{
    Block, Mode, SizedFs, load, model, only_table_blocks, only_table_group_pages,
    right_sized_pages, slack, v1_blocks,
};
use gluon_storage::cache::ENTRY_OVERHEAD;
use gluon_storage::fs::SimFs;
use gluon_storage::key::Kind;
use gluon_storage::testing::{self, TableBuilder, TableOptions, table_path};
use gluon_storage::{Db, Options, WriteBatch};

// ---------------------------------------------------------------------------
// Counting allocator

struct Counting;

/// Allocations of at least this many bytes are block-sized.
const BUF_MIN: usize = 2048;
/// The `Fs`'s read buffers are aligned to this; a copy is not.
const PAGE_ALIGN: usize = 4096;

thread_local! {
    // `const` initialisers and no destructors: reading these never
    // allocates, so the allocator can use them.
    static ARMED: Cell<bool> = const { Cell::new(false) };
    /// Block-sized allocations.
    static BIG: Cell<u64> = const { Cell::new(0) };
    /// Block-sized allocations aligned to `PAGE_ALIGN`: the `Fs`'s buffers.
    static PAGE: Cell<u64> = const { Cell::new(0) };
    /// Allocations of copy shape: alignment below `PAGE_ALIGN` and size in
    /// `[LO, HI]`.
    static COPY: Cell<u64> = const { Cell::new(0) };
    static LO: Cell<usize> = const { Cell::new(usize::MAX) };
    static HI: Cell<usize> = const { Cell::new(0) };
}

fn bump(c: &'static std::thread::LocalKey<Cell<u64>>) {
    let _ = c.try_with(|c| c.set(c.get() + 1));
}

fn note(size: usize, align: usize) {
    if !ARMED.try_with(Cell::get).unwrap_or(false) {
        return;
    }
    if size >= BUF_MIN {
        bump(&BIG);
        if align >= PAGE_ALIGN {
            bump(&PAGE);
        }
    }
    let lo = LO.try_with(Cell::get).unwrap_or(usize::MAX);
    let hi = HI.try_with(Cell::get).unwrap_or(0);
    if align < PAGE_ALIGN && size >= lo && size <= hi {
        bump(&COPY);
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters only touch
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size(), layout.align());
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout.size(), layout.align());
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note(new_size, layout.align());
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

/// What one measured call allocated on this thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Shapes {
    big: u64,
    page: u64,
    copy: u64,
}

/// Measures `f`, counting copy-shaped allocations of `[lo, hi]` bytes.
fn measure<R>(lo: usize, hi: usize, f: impl FnOnce() -> R) -> (Shapes, R) {
    for c in [&BIG, &PAGE, &COPY] {
        c.with(|c| c.set(0));
    }
    LO.with(|c| c.set(lo));
    HI.with(|c| c.set(hi));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    let s = Shapes {
        big: BIG.with(Cell::get),
        page: PAGE.with(Cell::get),
        copy: COPY.with(Cell::get),
    };
    (s, r)
}

/// The copy-shaped size range of `blocks`: from the smallest payload to
/// the largest payload plus its slack. Blocks smaller than `BUF_MIN` are
/// left out (the last block of a table may be small).
fn copy_range(blocks: &[Block]) -> (usize, usize) {
    let big: Vec<&Block> = blocks
        .iter()
        .filter(|b| b.len as usize >= BUF_MIN)
        .collect();
    assert!(!big.is_empty(), "no block-sized block");
    let lo = big.iter().map(|b| b.len).min().unwrap();
    let hi = big.iter().map(|b| b.len + slack(b.len)).max().unwrap();
    (lo as usize, hi as usize)
}

const DIR: &str = "/db";

// ---------------------------------------------------------------------------
// The table iterator

/// A non-filling iterator over a table with a cache copies nothing and
/// caches nothing; a filling one copies each block once.
#[test]
fn non_filling_table_iter_with_a_cache_copies_nothing() {
    let m = model(31, 1500, 200, false, false);
    let sized = SizedFs::new(Arc::new(SimFs::new()), Mode::Wide);
    let fs = sized.arc();
    fs.create_dir_all(Path::new(DIR)).unwrap();
    let number = 5;
    let path = table_path(Path::new(DIR), number);
    let opts = TableOptions {
        block_bytes: 4096,
        ..TableOptions::default()
    };
    let mut b = TableBuilder::new(&fs, &path, number, opts).unwrap();
    for (i, (k, v)) in m.iter().enumerate() {
        b.add(k, 1 + i as u64, Kind::Value, v).unwrap();
    }
    b.finish().unwrap();
    let bl = v1_blocks(&*sized.inner, &path);
    assert!(bl.len() > 20, "{} blocks", bl.len());
    let (lo, hi) = copy_range(&bl);
    let big_blocks = bl.iter().filter(|b| b.len as usize >= BUF_MIN).count() as u64;

    let t = testing::open_with_cache(&fs, &path, number, 64 << 20).unwrap();
    for round in 0..2 {
        let ctx = format!("iter_with(false), round {round}");
        let mut it = testing::iter_with(&t, false);
        let fresh = sized.ctl.fresh();
        let reads = sized.ctl.reads();
        let (s, n) = measure(lo, hi, || {
            let mut n = 0usize;
            while it.next().unwrap().is_some() {
                n += 1;
            }
            n
        });
        assert_eq!(n, m.len(), "{ctx}: entries");
        assert_eq!(
            sized.ctl.reads() - reads,
            bl.len() as u64,
            "{ctx}: premise: every block is read (nothing is cached)"
        );
        assert_eq!(
            s.big,
            sized.ctl.fresh() - fresh,
            "{ctx}: block-sized allocations {s:?}; only the Fs's read buffers are expected"
        );
        assert_eq!(
            s.copy, 0,
            "{ctx}: {s:?}: a non-filling read made a right-sized copy ({lo}..={hi} B)"
        );
        assert_eq!(
            testing::cache_usage(&t),
            0,
            "{ctx}: a non-filling read filled"
        );
    }

    // The same check sees the copies of a filling iterator.
    let mut it = testing::iter_with(&t, true);
    let (s, n) = measure(lo, hi, || {
        let mut n = 0usize;
        while it.next().unwrap().is_some() {
            n += 1;
        }
        n
    });
    assert_eq!(n, m.len(), "iter_with(true): entries");
    assert_eq!(
        s.copy, big_blocks,
        "iter_with(true): {s:?}: expected one right-sized copy per block-sized block"
    );
    // Slice 024 (maintainer ruling, rule 8: honest charge): a copy is
    // charged its allocation, the payload rounded up to a word plus the
    // word-sized reference count.
    let w = std::mem::size_of::<usize>() as u64;
    let payload: u64 = bl
        .iter()
        .map(|b| b.len.next_multiple_of(w) + w + ENTRY_OVERHEAD)
        .sum();
    assert_eq!(
        testing::cache_usage(&t),
        payload,
        "iter_with(true): the cache holds the payloads"
    );
}

// ---------------------------------------------------------------------------
// Compaction

/// Four overlapping flushes of 100-byte values, then a measured
/// `Db::compact`, with the cache `cache` bytes. Returns the shapes and the
/// reads the compaction made. Slice 040 re-baseline: the copy shape is a
/// 4 KiB page (`[PAGE, PAGE + slack]`), the cache unit of table v2; v1
/// parsed every input table's blocks for their payload range.
fn compaction(cache: u64) -> (Shapes, u64) {
    let sized = SizedFs::new(Arc::new(SimFs::new()), Mode::Wide);
    let db = Db::open(sized.arc(), Path::new(DIR), {
        let mut o = Options::legacy_runs();
        o.block_cache_bytes = cache;
        o.l0_compaction_trigger = 64;
        o.l0_stop_trigger = 64;
        // Slice 028: these shares exceed the 256 MiB default budget.
        o.memory_budget = 1 << 40;
        o
    })
    .unwrap();
    for round in 0..4u32 {
        let mut b = WriteBatch::new();
        for i in (0..6000u32).filter(|i| i % 4 != round) {
            let mut v = format!("{round}:{i}:").into_bytes();
            v.resize(100, b'v');
            b.put(format!("key{i:06}").as_bytes(), &v);
        }
        db.write(&b, false).unwrap();
        db.flush().unwrap();
    }
    cache_sized_util::live_v2(&sized.inner, Path::new(DIR));
    let page = cache_sized_util::PAGE;
    let (lo, hi) = (page, page + slack(page as u64) as usize);
    let reads = sized.ctl.reads();
    let (s, ()) = measure(lo, hi, || db.compact().unwrap());
    assert_eq!(
        db.cache_usage(),
        0,
        "cache {cache}: compaction filled the cache"
    );
    assert_eq!(db.shape().tables[0], 0, "cache {cache}: L0 is left");
    (s, sized.ctl.reads() - reads)
}

/// A compaction through a store with a cache makes no right-sized copy:
/// it allocates blocks exactly as with the cache off.
#[test]
fn compaction_with_a_cache_copies_nothing() {
    let (off, off_reads) = compaction(0);
    let (on, on_reads) = compaction(64 << 20);
    eprintln!("cache off {off:?}, cache on {on:?}");
    assert!(
        off_reads > 0 && on_reads == off_reads,
        "premise: the compaction reads its inputs ({off_reads} and {on_reads} reads)"
    );
    assert!(
        on.page > 0,
        "premise: the compaction ran on this thread and read through the Fs: {on:?}"
    );
    assert_eq!(
        on.copy, off.copy,
        "copy-shaped allocations with the cache on ({on:?}) differ from the cache off \
         ({off:?}): compaction copied blocks it does not cache"
    );
    assert_eq!(
        on.big, off.big,
        "block-sized allocations: on {on:?}, off {off:?}"
    );
}

// ---------------------------------------------------------------------------
// `Db::cache_entries`

#[test]
fn cache_entries_counts_the_cached_blocks() {
    let m = model(32, 1500, 200, false, true);
    for mode in [Mode::Forward, Mode::Wide] {
        let ctx = format!("{mode:?}");
        let sized = SizedFs::new(Arc::new(SimFs::new()), mode);
        let db = load(sized.arc(), Path::new(DIR), &m, 64 << 20);
        let bl = only_table_blocks(&sized.inner, Path::new(DIR));
        assert_eq!(db.cache_entries(), 0, "{ctx}: empty after the load");
        // Slice 040 re-baseline: an entry is a 4 KiB page, so a get adds
        // the pages it reads (`Block::pages`), not one block.
        let mut want_n = 0;
        for (i, b) in bl.iter().enumerate() {
            assert_eq!(db.get(&b.last_key).unwrap().as_ref(), m.get(&b.last_key));
            want_n += b.pages();
            assert_eq!(db.cache_entries(), want_n, "{ctx}: after {} fills", i + 1);
        }
        for b in &bl {
            db.get(&b.last_key).unwrap();
        }
        assert_eq!(db.cache_entries(), want_n, "{ctx}: hits add none");
        // Slice 024 (rule 8: honest charge), slice 040: each page is charged
        // its allocation, a page plus `ENTRY_OVERHEAD`, within its
        // size-class slack (v1: the framed buffer or the copy's allocation).
        let (lo, hi) = right_sized_pages(want_n);
        let u = db.cache_usage();
        assert!((lo..=hi).contains(&u), "{ctx}: usage {u}, not {lo}..={hi}");
    }

    // A small cache evicts: entries stay what the usage can hold.
    let sized = SizedFs::new(Arc::new(SimFs::new()), Mode::Wide);
    let db = load(sized.arc(), Path::new(DIR), &m, 128 << 10);
    let group = only_table_group_pages(&sized.inner, Path::new(DIR));
    let got = db.scan(b"", None, usize::MAX).unwrap();
    assert_eq!(got.len(), m.len());
    let n = db.cache_entries();
    assert!(n > 0 && n < group, "{n} of {group} pages cached");
    assert!(
        db.cache_usage() >= n * ENTRY_OVERHEAD && db.cache_usage() <= 128 << 10,
        "{n} entries, usage {}",
        db.cache_usage()
    );

    // No cache: no entries.
    let sized = SizedFs::new(Arc::new(SimFs::new()), Mode::Wide);
    let db = load(sized.arc(), Path::new(DIR), &m, 0);
    db.scan(b"", None, usize::MAX).unwrap();
    assert_eq!(db.cache_entries(), 0);
}
