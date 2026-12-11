//! Slice 021 (the block cache holds right-sized blocks), acceptance 4 and
//! requirements 1 to 3, counted with a global allocator.
//!
//! This binary installs a global allocator that forwards to `System` and,
//! on the thread that armed it, counts allocations (`alloc`,
//! `alloc_zeroed`, `realloc`), logs their sizes, and tracks the net bytes
//! allocated minus freed. Tests run on their own threads.
//!
//! # Bounds
//!
//! The slice-020 bound (`tests/get_alloc_counts.rs`): a `get` that misses
//! the block cache allocates its value plus at most [`BLOCK_ALLOCS`] = 2
//! per block read, the buffer and the cache entry. This slice adds:
//!
//! - **Oversized fill.** Under an `Fs` that returns oversized buffers
//!   (`SizedFs`, see `cache_sized_util`), a filling miss allocates at most
//!   one more, the right-sized copy: at most 3 besides the value. Under
//!   `Mode::Wide` the read buffer is at least three times the block, so
//!   the copy is told apart by size: one allocation between the payload
//!   length and that plus `slack` (requirement 1).
//! - **Exact fill.** Under an exact-size `Fs` (`SimFs`), nothing more: at
//!   most 2, and exactly one allocation of block size, the read buffer
//!   (requirement 3: no copy).
//! - **Hit.** Exactly one allocation, the value, as before.
//! - **Retained memory.** Filling a large cache with N blocks read into
//!   oversized buffers leaves at most the payloads, their slack and
//!   `ENTRY_OVERHEAD` each allocated, not the read buffers (requirement 1:
//!   the aligned read buffer is never retained by the cache).
//! - **No fill, no copy.** With the cache off, and through a table with no
//!   cache, every block-sized allocation is the `Fs`'s own read buffer
//!   (requirement 2).
//!
//! The steady-eviction fixture is the one of `tests/get_alloc_counts.rs`
//! (see its "Warm-up" notes): 8,000 keys of 1,001-byte values, 3 per
//! block, a 1 MiB cache, warmed by three passes, and about 1,200 blocks
//! read before each measured miss so that its block was evicted.

mod cache_sized_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;

use cache_sized_util::{Mode, SizedFs, TRAILER, load, model, only_table_blocks, slack};
use gluon_storage::cache::ENTRY_OVERHEAD;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::testing::Table;
use gluon_storage::{Db, Options, WriteBatch};

// ---------------------------------------------------------------------------
// Counting allocator

struct Counting;

/// Sizes logged per measurement; later allocations are counted only.
const LOG: usize = 256;

thread_local! {
    // `const` initialisers and no destructors: reading these never
    // allocates, so the allocator can use them.
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static NET: Cell<i64> = const { Cell::new(0) };
    static SIZES: [Cell<usize>; LOG] = const { [const { Cell::new(0) }; LOG] };
}

fn armed() -> bool {
    ARMED.try_with(Cell::get).unwrap_or(false)
}

fn count(size: usize) {
    if armed() {
        let _ = ALLOCS.try_with(|c| {
            let n = c.get();
            if n < LOG {
                let _ = SIZES.try_with(|s| s[n].set(size));
            }
            c.set(n + 1);
        });
    }
}

fn net(delta: i64) {
    if armed() {
        let _ = NET.try_with(|c| c.set(c.get() + delta));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters only touch
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        net(layout.size() as i64);
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        net(layout.size() as i64);
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
        net(new_size as i64 - layout.size() as i64);
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        net(-(layout.size() as i64));
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The allocations one measured call made on this thread.
#[derive(Debug)]
struct Allocs {
    total: usize,
    /// Bytes allocated minus bytes freed.
    net: i64,
    /// Sizes of the first [`LOG`] of them.
    sizes: Vec<usize>,
}

impl Allocs {
    fn of_len(&self, len: usize) -> usize {
        self.sizes.iter().filter(|&&s| s == len).count()
    }

    /// Allocations of at least [`BUF_MIN`] bytes: block buffers and copies.
    fn big(&self) -> Vec<usize> {
        self.sizes
            .iter()
            .copied()
            .filter(|&s| s >= BUF_MIN)
            .collect()
    }
}

fn measure<R>(f: impl FnOnce() -> R) -> (Allocs, R) {
    ALLOCS.with(|c| c.set(0));
    NET.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    let total = ALLOCS.with(Cell::get);
    let net = NET.with(Cell::get);
    let sizes = SIZES.with(|s| s[..total.min(LOG)].iter().map(Cell::get).collect());
    (Allocs { total, net, sizes }, r)
}

/// `f` twice unmeasured, then measured.
fn steady<R>(mut f: impl FnMut() -> R) -> (Allocs, R) {
    drop(f());
    drop(f());
    measure(f)
}

// ---------------------------------------------------------------------------
// Fixtures

/// Value length of the steady-eviction fixture: 3 entries per 4 KiB block.
const VLEN_BIG: usize = 1001;
/// Allocations this large are block buffers or block copies: a block of
/// the fixture holds at least 3 KiB. Nothing else on a `get` is near it.
const BUF_MIN: usize = 2048;
/// The slice-020 allocations per block a filling miss may add.
const BLOCK_ALLOCS: usize = 2;
/// What this slice allows on top, for an oversized read: the copy.
const COPY_ALLOCS: usize = 1;

const DIR: &str = "/db";

fn key(i: u32) -> Vec<u8> {
    format!("key{i:06}").into_bytes()
}

fn value(i: u32, tag: u8, len: usize) -> Vec<u8> {
    let mut v = format!("{tag}:{i:06}:").into_bytes();
    v.resize(len, b'v');
    v
}

const UN: u32 = 8000;

/// The steady-eviction fixture over a `SizedFs` in `mode`: L1 holds every
/// key.
struct Steady {
    fs: SizedFs,
    db: Db,
}

impl Steady {
    fn new(mode: Mode, cache: u64) -> Steady {
        let fs = SizedFs::new(Arc::new(SimFs::new()), mode);
        let db = Db::open(
            fs.arc(),
            Path::new(DIR),
            Options {
                block_cache_bytes: cache,
                l0_compaction_trigger: 64,
                ..Options::default()
            },
        )
        .unwrap();
        let mut b = WriteBatch::new();
        for i in 0..UN {
            b.put(&key(i), &value(i, 0, VLEN_BIG));
            if b.len() >= 512 {
                db.write(&b, false).unwrap();
                b = WriteBatch::new();
            }
        }
        db.write(&b, false).unwrap();
        db.flush().unwrap();
        db.compact().unwrap();
        for _ in 0..3 {
            for i in 0..UN {
                black_box(db.get(&key(i)).unwrap());
            }
        }
        Steady { fs, db }
    }

    /// Reads the upper half of the store, about 1,200 blocks, so a read in
    /// the lower half misses.
    fn evict(&self) {
        for j in UN / 2..UN {
            black_box(self.db.get(&key(j)).unwrap());
        }
    }

    /// A measured `get` of `key(i)`, which must miss the cache: one block
    /// read. Returns the allocations and the block's payload length.
    fn miss(&self, i: u32, ctx: &str) -> (Allocs, u64) {
        self.evict();
        let k = key(i);
        let reads = self.fs.ctl.reads();
        let (a, got) = measure(|| self.db.get(&k).unwrap());
        assert_eq!(got, Some(value(i, 0, VLEN_BIG)), "{ctx}: wrong value");
        assert_eq!(
            self.fs.ctl.reads() - reads,
            1,
            "{ctx}: premise: the read missed the cache and read one block"
        );
        eprintln!("{ctx}: {} allocations, sizes {:?}", a.total, a.sizes);
        assert_eq!(
            a.of_len(VLEN_BIG),
            1,
            "{ctx}: the value; sizes {:?}",
            a.sizes
        );
        (a, self.fs.ctl.last_len() - TRAILER)
    }
}

// ---------------------------------------------------------------------------
// Acceptance 4

/// A filling miss under oversized buffers: at most the slice-020 bound plus
/// the copy, and under `Wide` the copy is right-sized.
#[test]
fn oversized_filling_miss_adds_at_most_the_copy() {
    for mode in [Mode::Aligned, Mode::Wide] {
        let s = Steady::new(mode, 1 << 20);
        for i in [8, 400, 1000, 1600] {
            let ctx = format!("{mode:?}, filling miss of key {i}");
            let (a, plen) = s.miss(i, &ctx);
            let beyond = a.total - 1;
            assert!(
                beyond <= BLOCK_ALLOCS + COPY_ALLOCS,
                "{ctx}: the value plus {beyond} more; the bound is the buffer, the copy \
                 and the cache entry ({}); sizes {:?}",
                BLOCK_ALLOCS + COPY_ALLOCS,
                a.sizes
            );
            if mode == Mode::Wide {
                let framed = (plen + TRAILER) as usize;
                let copies: Vec<usize> = a
                    .big()
                    .into_iter()
                    .filter(|&s| (s as u64) >= plen && (s as u64) <= plen + slack(plen))
                    .collect();
                assert_eq!(
                    copies.len(),
                    1,
                    "{ctx}: expected one right-sized copy of the {plen}-byte payload \
                     ({plen}..={} B) besides the {}+ B read buffer; block-sized \
                     allocations {:?}",
                    plen + slack(plen),
                    3 * framed,
                    a.big()
                );
            }
        }
    }
}

/// A filling miss under an exact-size `Fs` adds nothing: the slice-020
/// bound, and the read buffer is the only block-sized allocation.
#[test]
fn exact_filling_miss_adds_nothing() {
    let s = Steady::new(Mode::Forward, 1 << 20);
    for i in [8, 400, 1000, 1600] {
        let ctx = format!("exact SimFs, filling miss of key {i}");
        let (a, plen) = s.miss(i, &ctx);
        let beyond = a.total - 1;
        assert!(
            beyond <= BLOCK_ALLOCS,
            "{ctx}: the value plus {beyond} more; the bound is the buffer and the \
             cache entry ({BLOCK_ALLOCS}); sizes {:?}",
            a.sizes
        );
        assert_eq!(
            a.big(),
            vec![(plen + TRAILER) as usize],
            "{ctx}: the one block-sized allocation is the framed read buffer; no copy"
        );
    }
}

/// A cached hit allocates the value only, under every `Fs`.
#[test]
fn hit_allocates_only_the_value() {
    for mode in [Mode::Forward, Mode::Aligned, Mode::Wide] {
        let s = Steady::new(mode, 1 << 20);
        for i in [8, 4100] {
            let ctx = format!("{mode:?}, hit of key {i}");
            let k = key(i);
            let reads = s.fs.ctl.reads();
            let (a, got) = steady(|| s.db.get(&k).unwrap());
            assert_eq!(got, Some(value(i, 0, VLEN_BIG)), "{ctx}");
            assert_eq!(
                s.fs.ctl.reads() - reads,
                1,
                "{ctx}: the first of three gets read"
            );
            assert_eq!(
                (a.total, a.of_len(VLEN_BIG)),
                (1, 1),
                "{ctx}: a hit allocates its value only; sizes {:?}",
                a.sizes
            );
        }
    }
}

/// Requirement 1: after filling a large cache with blocks read into
/// oversized buffers, what stays allocated is about the payloads plus
/// `ENTRY_OVERHEAD` each, not the read buffers, and the charge matches it.
#[test]
fn cache_does_not_retain_the_read_buffers() {
    let m = model(21, 3000, 100, true, false);
    for mode in [Mode::Forward, Mode::Aligned, Mode::Wide] {
        let ctx = format!("{mode:?}");
        let fs = SizedFs::new(Arc::new(SimFs::new()), mode);
        let db = load(fs.arc(), Path::new(DIR), &m, 64 << 20);
        let blocks = only_table_blocks(&*fs.inner, Path::new(DIR));
        assert!(blocks.len() > 60, "{ctx}: {} blocks", blocks.len());
        // Warm the thread (epoch and version pins) and the cache's first
        // entry, unmeasured.
        black_box(db.get(&blocks[0].last_key).unwrap());
        black_box(db.get(b"absent").unwrap());
        let rest = &blocks[1..];
        let usage0 = db.cache_usage();
        let reads = fs.ctl.reads();
        let (a, ()) = measure(|| {
            for b in rest {
                black_box(db.get(&b.last_key).unwrap());
            }
        });
        assert_eq!(
            fs.ctl.reads() - reads,
            rest.len() as u64,
            "{ctx}: premise: each get read its block"
        );
        let charged = db.cache_usage() - usage0;
        let payload: u64 = rest.iter().map(|b| b.len).sum();
        let bound: u64 = rest
            .iter()
            .map(|b| b.len + slack(b.len) + ENTRY_OVERHEAD)
            .sum::<u64>()
            + 4096;
        let held = a.net;
        eprintln!(
            "{ctx}: {} blocks, payload {payload} B, net allocated {held} B, charged {charged} B",
            rest.len()
        );
        assert!(
            held >= payload as i64,
            "{ctx}: only {held} B stay allocated for {payload} B of cached payload"
        );
        assert!(
            held <= bound as i64,
            "{ctx}: {held} B stay allocated after caching {} blocks of {payload} B payload; \
             right-sized is at most {bound} B: the cache keeps the read buffers",
            rest.len()
        );
        assert!(
            charged + 4096 >= held as u64,
            "{ctx}: the charge {charged} B is below what is held ({held} B)"
        );
    }
}

/// Requirement 2: with the cache off, and through a table with no cache,
/// nothing is copied: every block-sized allocation is the `Fs`'s own read
/// buffer.
#[test]
fn reads_that_do_not_fill_copy_nothing() {
    let m = model(22, 1500, 200, false, false);
    for mode in [Mode::Aligned, Mode::Wide] {
        // Cache off: point reads.
        let ctx = format!("{mode:?}, cache off");
        let fs = SizedFs::new(Arc::new(SimFs::new()), mode);
        let db = load(fs.arc(), Path::new(DIR), &m, 0);
        let blocks = only_table_blocks(&*fs.inner, Path::new(DIR));
        for b in blocks.iter().step_by(9) {
            // Twice unmeasured (thread registration), then measured.
            for _ in 0..2 {
                black_box(db.get(&b.last_key).unwrap());
            }
            let fresh = fs.ctl.fresh();
            let (a, got) = measure(|| db.get(&b.last_key).unwrap());
            assert_eq!(got.as_ref(), m.get(&b.last_key), "{ctx}");
            assert_eq!(
                fs.ctl.fresh() - fresh,
                1,
                "{ctx}: premise: a point read with the cache off reads a fresh buffer"
            );
            assert_eq!(
                a.big().len(),
                1,
                "{ctx}: block-sized allocations {:?}; only the read buffer is expected",
                a.big()
            );
        }

        // A table with no cache: gets and a full iteration.
        let ctx = format!("{mode:?}, table with no cache");
        let path = cache_sized_util::tables(&*fs.inner, Path::new(DIR))
            .pop()
            .unwrap();
        let number = u64::from_str_radix(path.file_stem().unwrap().to_str().unwrap(), 16).unwrap();
        let sfs: Arc<dyn Fs> = fs.arc();
        let t = Table::open(&sfs, &path, number).unwrap();
        for b in blocks.iter().step_by(9) {
            let fresh = fs.ctl.fresh();
            let (a, got) = measure(|| t.get(&b.last_key, MAX_SEQ).unwrap());
            assert_eq!(got.map(|(_, _, v)| v).as_ref(), m.get(&b.last_key), "{ctx}");
            assert_eq!(
                a.big().len() as u64,
                fs.ctl.fresh() - fresh,
                "{ctx}: get: block-sized allocations {:?}; only the read buffer is expected",
                a.big()
            );
        }
        let mut it = t.iter();
        let fresh = fs.ctl.fresh();
        let (a, n) = measure(|| {
            let mut n = 0usize;
            while it.next().unwrap().is_some() {
                n += 1;
            }
            n
        });
        assert_eq!(n, m.len(), "{ctx}: iteration");
        assert_eq!(
            a.big().len() as u64,
            fs.ctl.fresh() - fresh,
            "{ctx}: iteration: block-sized allocations {:?}; only read buffers are expected",
            a.big()
        );
    }
}
