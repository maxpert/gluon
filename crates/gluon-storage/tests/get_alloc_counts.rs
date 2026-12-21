//! Slice 020 (point reads without per-call allocations), acceptance 1 and
//! 4: allocation counts of `Db::get`, `Db::get_at` and `Db::multi_get`.
//!
//! This binary installs a global allocator that forwards to `System` and
//! counts the allocations (`alloc`, `alloc_zeroed` and `realloc`) made by
//! the thread that armed it, logging each one's size. Tests run on their
//! own threads, so background work and other tests never count.
//!
//! # Bounds (requirement 2)
//!
//! - A hit allocates exactly 1: the returned value. Every value in these
//!   tests is non-empty and of a length no other allocation has
//!   ([`VLEN`] or [`VLEN_BIG`]), so the log tells the value apart.
//! - A miss or a tombstone allocates 0 when its blocks are cached.
//! - A read that misses the block cache may also allocate, per block it
//!   reads, the block buffer and the cache entry: at most
//!   [`BLOCK_ALLOCS`] = 2. The uncached tests check that the read missed by
//!   counting `Fs` reads (slice 040 re-baseline; it was the one allocation
//!   of block size).
//! - `multi_get` of k keys allocates its result `Vec`, one value per hit,
//!   and at most [`MULTI_GET_SCRATCH`] more, for every k and any number of
//!   tables (requirement 3, "O(1) per call").
//!
//! # Warm-up (steady state)
//!
//! A measured call is preceded by two identical unmeasured calls on the
//! same thread ([`steady`]). They register the thread with crossbeam-epoch
//! (the memtable's guard) and arc-swap (the version pin), put every block
//! the call reads into the block cache, and grow that cache shard's map
//! and ring to hold it. The third call is measured.
//!
//! The uncached tests cannot repeat the call. They run the cache in steady
//! eviction instead ([`Uncached`]): a 1 MiB cache (at most 2 shards)
//! under about 8.5 MiB of blocks, warmed by reading every key three times
//! in key order, so every shard's map, ring and free list are at their
//! high-water mark and an insert only evicts. Before each measured read
//! the test reads 3,800 other keys (about 4 MiB of blocks), so the
//! measured key's block was evicted; the log checks that a block buffer
//! was allocated.
//!
//! # Readings the spec left open (see the red-commit report)
//!
//! - `Db::get_at` is held to the same bounds as `Db::get`: it is the same
//!   lookup at a snapshot's seq.
//! - The O(1) scratch bound for `multi_get` is the constant
//!   [`MULTI_GET_SCRATCH`] = 7 (8 with the result `Vec`), checked for k up
//!   to 1,024 over 4 L0 tables and about 14 L1 tables.
//! - A store with the block cache off allocates at most the buffer and one
//!   more per block read, as with the cache on.
//!
//! # Microbenchmark (acceptance 4)
//!
//! ```sh
//! scripts/heavy cargo test -p gluon-storage --release --test get_alloc_counts -- --ignored --nocapture
//! GLUON_GET_BENCH_KEYS=20000 scripts/heavy cargo test -p gluon-storage --release --test get_alloc_counts -- --ignored --nocapture
//! ```
//!
//! `get_cached_ns_and_allocs_per_op` reports ns/op and allocations/op of
//! cached `Db::get` hits and misses at 1M keys (`GLUON_GET_BENCH_KEYS`). It
//! uses only the `Db` API, so the same test gives the "before" figure on
//! the parent commit.

mod g3c_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::key_hash;
use gluon_storage::table2::Table2;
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
    static SIZES: [Cell<usize>; LOG] = const { [const { Cell::new(0) }; LOG] };
}

fn count(size: usize) {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| {
            let n = c.get();
            if n < LOG {
                let _ = SIZES.try_with(|s| s[n].set(size));
            }
            c.set(n + 1);
        });
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counter only touches
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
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

/// The allocations one measured call made on this thread.
#[derive(Debug)]
struct Allocs {
    total: usize,
    /// Sizes of the first [`LOG`] of them.
    sizes: Vec<usize>,
}

impl Allocs {
    /// Allocations of exactly `len` bytes: the returned values.
    fn of_len(&self, len: usize) -> usize {
        self.sizes.iter().filter(|&&s| s == len).count()
    }
}

/// The allocations `f` makes on this thread.
fn measure<R>(f: impl FnOnce() -> R) -> (Allocs, R) {
    ALLOCS.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    let total = ALLOCS.with(Cell::get);
    let sizes = SIZES.with(|s| s[..total.min(LOG)].iter().map(Cell::get).collect());
    (Allocs { total, sizes }, r)
}

/// `f` twice unmeasured, then measured (see "Warm-up" above).
fn steady<R>(mut f: impl FnMut() -> R) -> (Allocs, R) {
    drop(f());
    drop(f());
    measure(f)
}

// ---------------------------------------------------------------------------
// Fixtures

/// Value length of the cached fixtures; odd, so no buffer of `u64`s or
/// pointers, nor any block buffer, has it.
const VLEN: usize = 99;
/// Value length of the uncached fixture: about 7 entries per 4 KiB block or
/// key page. Slice 040 re-baseline: 501 (was 1,001), so the value is inline
/// at the default `C` = 512 and an uncached `get` reads one page (a run
/// value would read its run pages too); still odd, so no other allocation
/// has its length.
const VLEN_BIG: usize = 501;
/// Allocations a read that misses the block cache may add per block: the
/// block buffer and the cache entry.
const BLOCK_ALLOCS: usize = 2;
/// Scratch allocations `multi_get` may add to its result `Vec` and values.
const MULTI_GET_SCRATCH: usize = 7;

const DIR: &str = "/db";

fn key(i: u32) -> Vec<u8> {
    format!("key{i:06}").into_bytes()
}

/// An absent key just after `key(i)`, before `key(i + 1)`.
fn absent(i: u32, j: u32) -> Vec<u8> {
    format!("key{i:06}m{j}").into_bytes()
}

/// A `len`-byte value naming `i` and `tag`.
fn value(i: u32, tag: u8, len: usize) -> Vec<u8> {
    let mut v = format!("{tag}:{i:06}:").into_bytes();
    v.resize(len, b'v');
    v
}

/// Options that never compact on their own: every table stays where the
/// test put it.
fn opts() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.l0_compaction_trigger = 64;
        o
    }
}

struct Store {
    fs: Arc<dyn Fs>,
    /// Counts every table read (slice 040 re-baseline: a read, not a
    /// buffer size, tells a cache miss).
    io: g3c_util::IoFs,
    db: Db,
}

impl Store {
    fn open(opts: Options) -> Store {
        let io = g3c_util::IoFs::over(Arc::new(SimFs::new()));
        let fs: Arc<dyn Fs> = io.arc();
        let db = Db::open(Arc::clone(&fs), Path::new(DIR), opts).unwrap();
        Store { fs, io, db }
    }

    fn put_range(&self, keys: impl Iterator<Item = u32>, tag: u8, len: usize) {
        let mut b = WriteBatch::new();
        for i in keys {
            b.put(&key(i), &value(i, tag, len));
            if b.len() >= 512 {
                self.db.write(&b, false).unwrap();
                b = WriteBatch::new();
            }
        }
        if !b.is_empty() {
            self.db.write(&b, false).unwrap();
        }
    }

    /// Every live table of the store, opened on its own (no cache). Slice 040
    /// re-baseline: as a table v2, under its manifest identity.
    fn tables(&self) -> Vec<Arc<Table2>> {
        g3c_util::assert_store_v2(&self.fs, "tables")
            .into_iter()
            .map(|t| Arc::new(t.table))
            .collect()
    }
}

/// Whether some table of `tables` covering `k` passes its filter.
fn filter_positive(tables: &[Arc<Table2>], k: &[u8]) -> bool {
    let h = key_hash(k);
    tables.iter().any(|t| covers(t, k) && t.may_contain(h))
}

/// Whether `k` lies inside `t`'s key range: from its first key to the
/// last key (the footer's `smallest` and `largest`).
fn covers(t: &Arc<Table2>, k: &[u8]) -> bool {
    let f = t.footer();
    f.smallest.as_slice() <= k && k <= f.largest.as_slice()
}

/// An absent key in `0..n` that some table's filter passes (a false
/// positive), so the read reaches a block and searches it.
fn false_positive(tables: &[Arc<Table2>], n: u32) -> Vec<u8> {
    for j in 0..200 {
        for i in 0..n - 1 {
            let k = absent(i, j);
            if filter_positive(tables, &k) {
                return k;
            }
        }
    }
    panic!(
        "no filter false positive among {} candidates",
        200 * (n - 1)
    );
}

/// An absent key in `0..n` that every table's filter rejects.
fn filter_negative(tables: &[Arc<Table2>], n: u32) -> Vec<u8> {
    let h = |k: &[u8]| key_hash(k);
    for i in 0..n - 1 {
        let k = absent(i, 0);
        if tables.iter().all(|t| !t.may_contain(h(&k))) {
            return k;
        }
    }
    panic!("no filter-negative absent key");
}

/// Asserts a hit: `want`, with exactly one allocation, the value.
fn assert_hit(case: &str, (a, got): (Allocs, Option<Vec<u8>>), want: &[u8]) {
    assert_eq!(got.as_deref(), Some(want), "{case}: wrong value");
    eprintln!("{case}: {} allocations, sizes {:?}", a.total, a.sizes);
    assert_eq!(
        a.total, 1,
        "{case}: a hit allocates its value only; got {} allocations, sizes {:?}",
        a.total, a.sizes
    );
    assert_eq!(
        a.of_len(want.len()),
        1,
        "{case}: the one allocation is the value"
    );
}

/// Asserts a miss or tombstone: `None`, with no allocation.
fn assert_none(case: &str, (a, got): (Allocs, Option<Vec<u8>>)) {
    assert_eq!(got, None, "{case}: wrong result");
    eprintln!("{case}: {} allocations, sizes {:?}", a.total, a.sizes);
    assert_eq!(
        a.total, 0,
        "{case}: a cached miss or tombstone allocates nothing; got {} allocations, sizes {:?}",
        a.total, a.sizes
    );
}

const N: u32 = 2000;

/// 2,000 keys of 99-byte values in one table, flushed to L0; L1 too after
/// `compact`.
fn flushed(compact: bool) -> Store {
    let s = Store::open(opts());
    s.put_range(0..N, 0, VLEN);
    s.db.flush().unwrap();
    if compact {
        s.db.compact().unwrap();
    }
    s
}

// ---------------------------------------------------------------------------
// Memtable

#[test]
fn memtable_hit_allocates_only_the_value() {
    let s = Store::open(opts());
    s.put_range(0..N, 0, VLEN);
    let k = key(777);
    assert_hit(
        "memtable hit",
        steady(|| s.db.get(&k).unwrap()),
        &value(777, 0, VLEN),
    );
}

#[test]
fn memtable_hit_over_tables_allocates_only_the_value() {
    let s = flushed(true);
    s.put_range(0..N, 0, VLEN);
    s.db.flush().unwrap();
    s.put_range([500].into_iter(), 1, VLEN);
    let k = key(500);
    assert_hit(
        "memtable hit over L0 and L1",
        steady(|| s.db.get(&k).unwrap()),
        &value(500, 1, VLEN),
    );
}

#[test]
fn memtable_miss_allocates_nothing() {
    let s = Store::open(opts());
    s.put_range(0..N, 0, VLEN);
    let k = absent(10, 0);
    assert_none("memtable miss, no table", steady(|| s.db.get(&k).unwrap()));
}

#[test]
fn memtable_tombstone_allocates_nothing() {
    let s = flushed(true);
    s.db.delete(&key(42)).unwrap();
    let k = key(42);
    assert_none(
        "memtable tombstone over L1",
        steady(|| s.db.get(&k).unwrap()),
    );
}

// ---------------------------------------------------------------------------
// L0

#[test]
fn l0_hit_cached_allocates_only_the_value() {
    let s = flushed(false);
    let k = key(1234);
    assert_hit(
        "L0 cached hit",
        steady(|| s.db.get(&k).unwrap()),
        &value(1234, 0, VLEN),
    );
}

#[test]
fn l0_miss_filter_positive_cached_allocates_nothing() {
    let s = flushed(false);
    let k = false_positive(&s.tables(), N);
    assert_none("L0 miss past the filter", steady(|| s.db.get(&k).unwrap()));
}

#[test]
fn l0_miss_out_of_range_allocates_nothing() {
    let s = flushed(false);
    assert_none(
        "L0 miss above the range",
        steady(|| s.db.get(b"zzz").unwrap()),
    );
    assert_none(
        "L0 miss below the range",
        steady(|| s.db.get(b"a").unwrap()),
    );
}

#[test]
fn l0_tombstone_cached_allocates_nothing() {
    let s = flushed(true);
    s.db.delete(&key(900)).unwrap();
    s.db.flush().unwrap();
    let k = key(900);
    assert_none("L0 tombstone over L1", steady(|| s.db.get(&k).unwrap()));
}

/// A hit in the oldest of four L0 tables, under three newer ones that
/// cover its key (their filters reject it or pass it to a cached block).
#[test]
fn l0_hit_under_newer_tables_allocates_only_the_value() {
    let s = Store::open(opts());
    for t in 0..4u32 {
        s.put_range((0..N).filter(|i| i % 4 == t), 0, VLEN);
        s.db.flush().unwrap();
    }
    let k = key(1000); // 1000 % 4 == 0: the oldest table
    assert_hit(
        "L0 hit in the oldest of 4 tables",
        steady(|| s.db.get(&k).unwrap()),
        &value(1000, 0, VLEN),
    );
}

// ---------------------------------------------------------------------------
// L1

#[test]
fn l1_hit_cached_allocates_only_the_value() {
    let s = flushed(true);
    let k = key(321);
    assert_hit(
        "L1 cached hit",
        steady(|| s.db.get(&k).unwrap()),
        &value(321, 0, VLEN),
    );
}

#[test]
fn l1_miss_filter_positive_cached_allocates_nothing() {
    let s = flushed(true);
    let k = false_positive(&s.tables(), N);
    assert_none("L1 miss past the filter", steady(|| s.db.get(&k).unwrap()));
}

#[test]
fn l1_hit_under_l0_allocates_only_the_value() {
    let s = flushed(true);
    for t in 0..3u32 {
        s.put_range((0..N).filter(|i| i % 4 == t + 1), 1, VLEN);
        s.db.flush().unwrap();
    }
    let k = key(1600); // 1600 % 4 == 0: only in L1
    assert_hit(
        "L1 hit under 3 L0 tables",
        steady(|| s.db.get(&k).unwrap()),
        &value(1600, 0, VLEN),
    );
}

/// L1 split into many tables: the level's table search is part of the
/// path.
#[test]
fn l1_many_tables_hit_and_miss() {
    let s = Store::open({
        let mut o = opts();
        o.table_bytes = 16 << 10;
        o
    });
    s.put_range(0..N, 0, VLEN);
    s.db.flush().unwrap();
    s.db.compact().unwrap();
    let tables = s.tables();
    assert!(tables.len() >= 8, "only {} L1 tables", tables.len());
    let k = key(1999);
    assert_hit(
        "L1 hit, last of many tables",
        steady(|| s.db.get(&k).unwrap()),
        &value(1999, 0, VLEN),
    );
    let k = false_positive(&tables, N);
    assert_none(
        "L1 miss past a filter, many tables",
        steady(|| s.db.get(&k).unwrap()),
    );
}

// ---------------------------------------------------------------------------
// Filters and snapshots

#[test]
fn filter_negative_miss_allocates_nothing() {
    let s = flushed(true);
    s.put_range((0..N).filter(|i| i % 2 == 0), 1, VLEN);
    s.db.flush().unwrap();
    let k = filter_negative(&s.tables(), N);
    assert_none(
        "filter-negative miss in L0 and L1",
        steady(|| s.db.get(&k).unwrap()),
    );
}

#[test]
fn get_at_snapshot_has_the_same_bounds() {
    let s = flushed(true);
    let snap = s.db.snapshot();
    s.put_range([77].into_iter(), 1, VLEN);
    s.db.delete(&key(79)).unwrap();
    s.db.flush().unwrap();
    // A key written after the snapshot.
    s.put_range([N + 5].into_iter(), 1, VLEN);
    s.db.flush().unwrap();

    let k = key(77);
    assert_hit(
        "get_at: the old version, under a newer one",
        steady(|| s.db.get_at(&snap, &k).unwrap()),
        &value(77, 0, VLEN),
    );
    let k = key(79);
    assert_hit(
        "get_at: the old version, under a newer tombstone",
        steady(|| s.db.get_at(&snap, &k).unwrap()),
        &value(79, 0, VLEN),
    );
    let k = key(N + 5);
    assert_none(
        "get_at: a key written after the snapshot",
        steady(|| s.db.get_at(&snap, &k).unwrap()),
    );
    let k = key(79);
    assert_none("get: the tombstone", steady(|| s.db.get(&k).unwrap()));
}

// ---------------------------------------------------------------------------
// Uncached reads

/// The steady-eviction fixture (see "Warm-up" above): 8,000 keys of
/// 1,001-byte values. L1 holds every key; L0 (one table, above L1) holds
/// tombstones for `i % 8 == 3` and new values for `i % 8 == 5`, both only
/// in the upper half, so the lower half's reads never reach L0.
struct Uncached {
    s: Store,
}

const UN: u32 = 8000;

impl Uncached {
    fn new(cache: u64) -> Uncached {
        let s = Store::open({
            let mut o = opts();
            o.block_cache_bytes = cache;
            o
        });
        s.put_range(0..UN, 0, VLEN_BIG);
        s.db.flush().unwrap();
        s.db.compact().unwrap();
        let mut b = WriteBatch::new();
        for i in UN / 2..UN {
            match i % 8 {
                3 => {
                    b.delete(&key(i));
                }
                5 => {
                    b.put(&key(i), &value(i, 1, VLEN_BIG));
                }
                _ => {}
            }
        }
        s.db.write(&b, false).unwrap();
        s.db.flush().unwrap();
        for _ in 0..3 {
            for i in 0..UN {
                black_box(s.db.get(&key(i)).unwrap());
            }
        }
        Uncached { s }
    }

    /// Reads the upper half of the store but its first 200 keys, about
    /// 1,000 blocks: every block read before then is evicted, so a read of
    /// a key in the lower half or the first 200 of the upper half misses
    /// the cache.
    fn evict(&self) {
        for j in UN / 2 + 200..UN {
            black_box(self.s.db.get(&key(j)).unwrap());
        }
    }
}

/// The block part of an uncached read: everything but `values` value
/// allocations of `vlen` bytes. Checks that the read made exactly one table
/// read (`reads`), i.e. that it did miss the cache. Slice 040 re-baseline:
/// the premise counts `Fs` reads, not allocations of block size, which
/// depend on how a format reads its pages.
fn block_part(case: &str, a: &Allocs, reads: u64, vlen: usize, values: usize) -> usize {
    eprintln!(
        "{case}: {} allocations, sizes {:?}, {reads} reads",
        a.total, a.sizes
    );
    assert_eq!(
        reads, 1,
        "{case}: expected one block or page read (the test's premise); sizes {:?}",
        a.sizes
    );
    assert_eq!(
        a.of_len(vlen),
        values,
        "{case}: value allocations; sizes {:?}",
        a.sizes
    );
    a.total - values
}

/// [`measure`], and the table reads `f` made.
fn measure_io<R>(io: &g3c_util::IoFs, f: impl FnOnce() -> R) -> (Allocs, u64, R) {
    let r0 = io.reads();
    let (a, r) = measure(f);
    (a, io.reads() - r0, r)
}

/// [`steady`], and the table reads the measured call made.
fn steady_io<R>(io: &g3c_util::IoFs, mut f: impl FnMut() -> R) -> (Allocs, u64, R) {
    drop(f());
    drop(f());
    measure_io(io, f)
}

fn assert_uncached(case: &str, a: &Allocs, reads: u64, vlen: usize, values: usize) {
    let block = block_part(case, a, reads, vlen, values);
    assert!(
        block <= BLOCK_ALLOCS,
        "{case}: {values} value allocation(s) plus {block} more (block buffer and cache \
         entry: at most {BLOCK_ALLOCS}); sizes {:?}",
        a.sizes
    );
}

#[test]
fn uncached_l1_hit_allocates_value_buffer_and_entry() {
    let u = Uncached::new(1 << 20);
    for i in [8, 400, 1000, 1600] {
        u.evict();
        let k = key(i);
        let (a, reads, got) = measure_io(&u.s.io, || u.s.db.get(&k).unwrap());
        assert_eq!(got, Some(value(i, 0, VLEN_BIG)), "key {i}");
        assert_uncached(&format!("uncached L1 hit, key {i}"), &a, reads, VLEN_BIG, 1);
    }
}

#[test]
fn uncached_l0_hit_allocates_value_buffer_and_entry() {
    let u = Uncached::new(1 << 20);
    for i in [UN / 2 + 5, UN / 2 + 101] {
        u.evict();
        let k = key(i);
        let (a, reads, got) = measure_io(&u.s.io, || u.s.db.get(&k).unwrap());
        assert_eq!(got, Some(value(i, 1, VLEN_BIG)), "key {i}");
        assert_uncached(&format!("uncached L0 hit, key {i}"), &a, reads, VLEN_BIG, 1);
    }
}

#[test]
fn uncached_tombstone_allocates_buffer_and_entry_only() {
    let u = Uncached::new(1 << 20);
    for i in [UN / 2 + 3, UN / 2 + 99] {
        u.evict();
        let k = key(i);
        let (a, reads, got) = measure_io(&u.s.io, || u.s.db.get(&k).unwrap());
        assert_eq!(got, None, "key {i}");
        assert_uncached(
            &format!("uncached L0 tombstone, key {i}"),
            &a,
            reads,
            VLEN_BIG,
            0,
        );
    }
}

/// With the cache off every table read is uncached; there is no entry to
/// keep, so the same bound holds.
#[test]
fn no_cache_hit_allocates_value_and_buffer() {
    let s = Store::open({
        let mut o = opts();
        o.block_cache_bytes = 0;
        o
    });
    s.put_range(0..UN / 4, 0, VLEN_BIG);
    s.db.flush().unwrap();
    s.db.compact().unwrap();
    let k = key(700);
    let (a, reads, got) = steady_io(&s.io, || s.db.get(&k).unwrap());
    assert_eq!(got, Some(value(700, 0, VLEN_BIG)));
    assert_uncached("cache off, L1 hit", &a, reads, VLEN_BIG, 1);
    let k = key(UN);
    let (a, got) = steady(|| s.db.get(&k).unwrap());
    assert_eq!(got, None);
    assert_eq!(a.total, 0, "cache off, out of range: sizes {:?}", a.sizes);
}

// ---------------------------------------------------------------------------
// multi_get

/// A store over every layer: about 14 L1 tables of all 2,000 keys; four L0
/// tables, each overwriting (`i % 5 == t`, `t < 3`) or deleting
/// (`i % 5 == 3`) a fifth of the keys; and the memtable overwriting
/// `i % 10 == 4`. Returns it with its model.
fn layered() -> (Store, BTreeMap<Vec<u8>, Vec<u8>>) {
    let s = Store::open({
        let mut o = opts();
        o.table_bytes = 16 << 10;
        o
    });
    let mut model = BTreeMap::new();
    s.put_range(0..N, 0, VLEN);
    for i in 0..N {
        model.insert(key(i), value(i, 0, VLEN));
    }
    s.db.flush().unwrap();
    s.db.compact().unwrap();
    for t in 0..4u32 {
        if t == 3 {
            let mut b = WriteBatch::new();
            for i in (0..N).filter(|i| i % 5 == 3) {
                b.delete(&key(i));
                model.remove(&key(i));
            }
            s.db.write(&b, false).unwrap();
        } else {
            let tag = 1 + t as u8;
            s.put_range((0..N).filter(|i| i % 5 == t), tag, VLEN);
            for i in (0..N).filter(|i| i % 5 == t) {
                model.insert(key(i), value(i, tag, VLEN));
            }
        }
        s.db.flush().unwrap();
    }
    s.put_range((0..N).filter(|i| i % 10 == 4), 9, VLEN);
    for i in (0..N).filter(|i| i % 10 == 4) {
        model.insert(key(i), value(i, 9, VLEN));
    }
    (s, model)
}

/// `k` keys spread over the key space in a seeded order: stored keys of
/// every layer, tombstones and absent keys.
fn request(k: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = SimRng::new(seed);
    (0..k)
        .map(|_| {
            let i = rng.below(u64::from(N)) as u32;
            if rng.chance(1, 8) {
                absent(i, 0)
            } else {
                key(i)
            }
        })
        .collect()
}

#[test]
fn multi_get_scratch_is_constant() {
    let (s, model) = layered();
    assert!(s.tables().len() >= 12, "only {} tables", s.tables().len());
    let mut report = Vec::new();
    for k in [1usize, 2, 16, 128, 1024] {
        let keys = request(k, k as u64);
        let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
        let want: Vec<Option<Vec<u8>>> = keys.iter().map(|k| model.get(k).cloned()).collect();
        let (a, got) = steady(|| s.db.multi_get(&refs).unwrap());
        assert_eq!(got, want, "multi_get of {k} keys: wrong results");
        let hits = got.iter().flatten().count();
        let scratch = a.total - hits;
        report.push((k, a.total, hits, scratch));
    }
    for &(k, total, hits, scratch) in &report {
        eprintln!("multi_get k={k}: {total} allocations, {hits} hits, {scratch} beyond the values");
    }
    for &(k, total, hits, scratch) in &report {
        assert!(
            scratch <= 1 + MULTI_GET_SCRATCH,
            "multi_get of {k} keys: {total} allocations, {hits} of them values; the other \
             {scratch} exceed the result Vec plus {MULTI_GET_SCRATCH} scratch; all: {report:?}"
        );
    }
}

/// Guardrail G3 stays: keys of one block are read with one block read.
/// With the cache off every block (v2: key page) is read from the file, so
/// `Fs` reads count block reads (slice 040 re-baseline: v2 key pages, from
/// index level 0, and `Fs` reads rather than buffers).
#[test]
fn multi_get_reads_each_block_once() {
    let s = Store::open({
        let mut o = opts();
        o.block_cache_bytes = 0;
        o
    });
    s.put_range(0..UN / 4, 0, VLEN_BIG);
    s.db.flush().unwrap();
    s.db.compact().unwrap();
    let t = &s.tables()[0];
    // Every key of key page 5: those after page 4's last key, up to page 5's.
    let lo = t.group_last(4).unwrap().0.to_vec();
    let hi = t.group_last(5).unwrap().0.to_vec();
    let keys: Vec<Vec<u8>> = (0..UN / 4)
        .map(key)
        .filter(|k| *k > lo && *k <= hi)
        .collect();
    assert!(keys.len() >= 3, "block 5 holds {} keys", keys.len());
    // Twice each, out of order.
    let mut refs: Vec<&[u8]> = keys.iter().chain(&keys).map(Vec::as_slice).collect();
    refs.reverse();
    let (a, reads, got) = steady_io(&s.io, || s.db.multi_get(&refs).unwrap());
    assert!(got.iter().all(Option::is_some));
    eprintln!("multi_get of one block, cache off: sizes {:?}", a.sizes);
    assert_eq!(
        reads,
        1,
        "{} keys of one block read it {reads} times; sizes {:?}",
        refs.len(),
        a.sizes
    );
}

// ---------------------------------------------------------------------------
// Microbenchmark

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn get_cached_ns_and_allocs_per_op() {
    let n: u32 = std::env::var("GLUON_GET_BENCH_KEYS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1_000_000);
    let s = Store::open({
        let mut o = Options::legacy_runs();
        o.block_cache_bytes = 1 << 30;
        // Slice 028: these shares exceed the 256 MiB default budget.
        o.memory_budget = 1 << 40;
        o
    });
    s.put_range(0..n, 0, 100);
    s.db.flush().unwrap();
    s.db.compact().unwrap();
    for i in 0..n {
        assert!(s.db.get(&key(i)).unwrap().is_some());
    }
    let mut rng = SimRng::new(20);
    let hits: Vec<Vec<u8>> = (0..n)
        .map(|_| key(rng.below(u64::from(n)) as u32))
        .collect();
    let misses: Vec<Vec<u8>> = (0..n)
        .map(|_| absent(rng.below(u64::from(n)) as u32, 0))
        .collect();
    // Warm every miss's blocks too (filter false positives).
    for k in &misses {
        black_box(s.db.get(k).unwrap());
    }
    println!(
        "level {}: cached Db::get, {n} keys, 100-byte values, 4 KiB blocks",
        gluon_simd::kernels().level()
    );
    println!("| probes | ns/op (median of 5) | allocations/op |");
    println!("|---|---|---|");
    for (name, probes) in [("hits", &hits), ("misses", &misses)] {
        let mut passes = Vec::new();
        for _ in 0..5 {
            let t = Instant::now();
            let mut sum = 0usize;
            for k in probes {
                sum += s.db.get(black_box(k)).unwrap().map_or(0, |v| v.len());
            }
            black_box(sum);
            passes.push(t.elapsed().as_nanos() as f64 / probes.len() as f64);
        }
        let (a, ()) = measure(|| {
            for k in probes {
                black_box(s.db.get(black_box(k)).unwrap());
            }
        });
        println!(
            "| {name} | {:.1} | {:.3} |",
            median(passes),
            a.total as f64 / probes.len() as f64
        );
    }
}
