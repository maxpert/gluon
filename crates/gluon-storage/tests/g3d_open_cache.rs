//! Slice 041, review ruling L3: `Db::open` sizes its block cache for the
//! pages it holds (`Pages::for_pages`), so that inserting a page never
//! allocates beyond the page, from the first insert into the empty cache
//! through its first evictions and on.
//!
//! This binary installs a global allocator that forwards to `System` and
//! counts the allocations (`alloc`, `alloc_zeroed`, `realloc`) made by the
//! thread that armed it. The test runs on its own thread with
//! `Background::Inline`, so nothing else counts.
//!
//! A store holds one table of 100-byte values (one page per group). It is
//! reopened with a 1 MiB block cache (about 240 pages, at most 2 shards),
//! every table loaded, and the thread warmed by three gets of the first
//! group's last key. Then one `get` per later group, in key order, of the
//! group's last key: every one misses the cache and inserts one page,
//! filling the empty cache and then evicting (about four times the
//! cache's pages). Each get's allocations are counted alone.
//!
//! **The rule** (slice 045, Contents 2): a get that finds a spare frame on
//! its thread reads its page into it and allocates its value alone; a get
//! that finds none allocates exactly the page beyond that (its
//! `Arc<CachedPage>` and its frame). Each get that evicts hands the
//! evicted page to the thread as a spare (at most `SPARE_PAGES`); a get
//! that fills the cache evicts nothing. So while the cache fills each get
//! allocates the page (but where a shard already churns and left a
//! spare), and in the churn every get allocates its value alone. Nothing
//! else: a cache whose maps, rings and free lists start empty
//! (`Pages::new`) grows them while it fills and when it first evicts, each
//! growth one more allocation in the get that caused it, at fixed points:
//! the test fails on every run, not on an unlucky one.
//!
//! **Slice 054 (§10, ruling R3).** The rule above holds as it is with
//! `wire_frames = false` (boxed frames). With the frame arena (the default,
//! `wire_frames = true`), a get that finds no spare takes its frame from
//! the arena: it allocates its value and the page's handle (its
//! `Arc<CachedPage>`), never a page frame (no 4 KiB-aligned 4 KiB
//! allocation), plus at most one allocation, the slab, in the get that
//! opens a new slab of the arena (`FrameStats::slabs` grows by one across
//! it, ruling R1). A spare comes from the arena's pool as it came from the
//! thread's, so the churn allocates the value alone, as before.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3c_util;
mod g3d_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;

use g3d_util::Geometry;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::pipeline::SPARE_PAGES;
use gluon_storage::{Db, Options, WriteBatch};

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<u64> = const { Cell::new(0) };
    /// Allocations of a heap page frame's layout: 4 KiB at 4 KiB.
    static FRAMES: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn note(layout: Layout) {
    let _ = ARMED.try_with(|a| {
        if a.get() {
            let _ = COUNT.try_with(|c| c.set(c.get() + 1));
            if layout.size() == FRAME_BYTES && layout.align() == FRAME_BYTES {
                let _ = FRAMES.try_with(|c| c.set(c.get() + 1));
            }
        }
    });
}

/// A heap page frame's size and alignment.
const FRAME_BYTES: usize = 4096;

struct Counting;

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over; the counters are
// `const`-initialised thread-locals, which never allocate.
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
        // The new layout: `new_size` at the old alignment.
        note(Layout::from_size_align(new_size, layout.align()).unwrap_or(layout));
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// `f`'s result, the allocations it made on this thread, and how many of
/// them had a heap page frame's layout.
fn counted<R>(f: impl FnOnce() -> R) -> (R, u64, u64) {
    COUNT.with(|c| c.set(0));
    FRAMES.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    (r, COUNT.with(|c| c.get()), FRAMES.with(|c| c.get()))
}

const KEYS: u64 = 32_000;
const VALUE: usize = 100;
const CACHE: u64 = 1 << 20;
/// A `get`'s own allocation: the value it returns.
const VALUE_ALLOCS: u64 = 1;
/// A page admitted with no spare frame to reuse (slice 045): its
/// `Arc<CachedPage>` and its 4 KiB-aligned frame.
const PAGE_ALLOCS: u64 = 2;
/// Slice 054 (ruling R3): a page whose frame comes from the frame arena
/// allocates its handle (`Arc<CachedPage>`) alone.
const HANDLE_ALLOCS: u64 = 1;
/// Slice 054 (ruling R3): what a get may allocate beyond that in the get
/// that opens a new slab of the arena: the slab.
const SLAB_ALLOCS: u64 = 1;

fn key(i: u64) -> Vec<u8> {
    let mut k = vec![0u8; 16];
    k[..8].copy_from_slice(&(2 * i).to_be_bytes());
    k
}

fn value(i: u64) -> Vec<u8> {
    let mut v = vec![0u8; VALUE];
    let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for b in v.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    v
}

fn opts(cache: u64) -> Options {
    opts_wired(cache, false)
}

/// [`opts`] with `wire_frames` (slice 054).
fn opts_wired(cache: u64, wire: bool) -> Options {
    let mut o = Options::legacy_runs();
    o.wire_frames = wire;
    o.memtable_bytes = 16 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    o
}

/// Ruling L3: from the first insert into the empty cache through its
/// churn, a `get` that misses allocates the same as every other: the
/// cache's insert path allocates nothing.
///
/// Slice 054 (ruling R3): today's assertion with `wire_frames = false`,
/// then the wired case (see the module notes).
#[test]
fn every_cold_get_allocates_alike_from_an_empty_cache_through_its_churn() {
    cold_gets(false);
    cold_gets(true);
}

fn cold_gets(wire: bool) {
    let mode = if wire { "wired" } else { "boxed" };
    let sim = SimFs::new();
    {
        let db = Db::open(Arc::new(sim.clone()), g3c_util::dir(), opts(CACHE)).expect("open");
        let mut b = WriteBatch::new();
        for i in 0..KEYS {
            b.put(&key(i), &value(i));
            if b.len() == 256 {
                db.write(&b, false).unwrap();
                b = WriteBatch::new();
            }
        }
        if !b.is_empty() {
            db.write(&b, false).unwrap();
        }
        db.flush().unwrap();
        assert_eq!(db.shape().tables.first().copied(), Some(1), "one L0 table");
        db.close().unwrap();
    }
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    let ts = g3c_util::assert_store_v2(&fs, "open cache");
    let geo = Geometry::of(&ts[0].table);
    assert!(
        geo.len.iter().all(|&l| l == 1),
        "test bug: every group one page"
    );
    // Each group's last key: a get of it reads that group alone.
    let keys: Vec<Vec<u8>> = geo.last.iter().map(|(k, _)| k.clone()).collect();
    let values: BTreeMap<Vec<u8>, Vec<u8>> = (0..KEYS).map(|i| (key(i), value(i))).collect();

    let db = Db::open(
        Arc::new(sim.clone()),
        g3c_util::dir(),
        opts_wired(CACHE, wire),
    )
    .expect("reopen");
    let st = db.frame_stats();
    assert_eq!(
        st.arena_frames > 0,
        wire,
        "{mode}: premise: the cache has a frame arena exactly when wire_frames is on: {st:?}"
    );
    db.check_table_cache().unwrap();
    assert_eq!(db.cache_entries(), 0, "test bug: the cache starts empty");
    // Warm-up: the thread's first reads register it with the memtable's
    // epoch and the version pin, and size its point-read scratch.
    for _ in 0..3 {
        assert!(db.get(&keys[0]).unwrap().is_some());
    }
    let mut counts: Vec<u64> = Vec::new();
    let mut entries = Vec::new();
    let mut filling = Vec::new();
    // Slice 054: per get, the heap page frames it allocated and the slabs
    // of the arena it opened.
    let mut frames = Vec::new();
    let mut opened = Vec::new();
    for k in &keys[1..] {
        let e0 = db.cache_entries();
        let s0 = db.frame_stats().slabs;
        let (v, n, f) = counted(|| db.get(k).unwrap());
        let s1 = db.frame_stats().slabs;
        assert!(
            s1 >= s0,
            "{mode}: the arena's slabs went from {s0} to {s1} across a get"
        );
        frames.push(f);
        opened.push(s1 - s0);
        assert_eq!(v.as_ref(), values.get(k), "test bug: a get's value");
        let e1 = db.cache_entries();
        // Every get misses and admits its page: the cache grows by one
        // (filling) or stays as large, having evicted one (churning).
        assert!(
            e1 == e0 || e1 == e0 + 1,
            "test bug: a get changed the cache from {e0} to {e1} pages"
        );
        counts.push(n);
        entries.push(e1);
        filling.push(e1 == e0 + 1);
    }
    let most = *entries.iter().max().unwrap();
    let first_full = entries.iter().position(|&e| e == most).unwrap();
    assert!(
        counts.len() > 3 * (first_full + 1),
        "test bug: the gets should churn the cache ({} gets, full after {})",
        counts.len(),
        first_full + 1
    );
    // Slice 045 (Contents 2): a get reads its page into one of the
    // thread's spare frames when it holds one, and allocates its value
    // alone; with no spare it allocates its value and the page (its
    // `Arc<CachedPage>` and its frame). A get that evicts (churning) hands
    // the evicted page to the thread as a spare, after its read; a get
    // that fills the cache evicts nothing. In the churn every get finds
    // the spare the get before it left, so it allocates its value alone.
    // The insert path adds nothing to either.
    // Slice 054 (ruling R3): with the arena, the page is its handle alone;
    // a get that opens a slab may allocate the slab too (below).
    let churning = VALUE_ALLOCS;
    let page = if wire { HANDLE_ALLOCS } else { PAGE_ALLOCS };
    let filled = VALUE_ALLOCS + page;
    let mut spares = 0usize;
    let mut want = Vec::with_capacity(counts.len());
    for &f in &filling {
        if spares > 0 {
            spares -= 1;
            want.push(churning);
        } else {
            want.push(filled);
        }
        if !f {
            spares = (spares + 1).min(SPARE_PAGES);
        }
    }
    // A get is odd when it allocated otherwise than `want`; with the arena,
    // a get that opened one slab may allocate `SLAB_ALLOCS` more.
    let allowed = |j: usize| {
        if wire && opened[j] == 1 {
            want[j]..=want[j] + SLAB_ALLOCS
        } else {
            want[j]..=want[j]
        }
    };
    let odd: Vec<String> = counts
        .iter()
        .enumerate()
        .filter(|&(j, &n)| !allowed(j).contains(&n))
        .map(|(j, &n)| {
            format!(
                "get {} ({}, {} pages cached after, {} slabs opened): {n}, want {:?}",
                j + 1,
                if filling[j] { "filling" } else { "churning" },
                entries[j],
                opened[j],
                allowed(j)
            )
        })
        .collect();
    if wire {
        // Ruling R3: never a page frame, and at most one slab per get.
        let framed: Vec<String> = frames
            .iter()
            .enumerate()
            .filter(|&(_, &f)| f > 0)
            .map(|(j, &f)| format!("get {}: {f} page frames", j + 1))
            .collect();
        assert!(
            framed.is_empty(),
            "wired: {} of {} cold gets allocated a heap page frame (4 KiB at 4 KiB) instead of \
             taking one from the arena:\n{}",
            framed.len(),
            counts.len(),
            framed
                .iter()
                .take(40)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
        let most_opened = opened.iter().copied().max().unwrap_or(0);
        assert!(
            most_opened <= 1,
            "wired: a get opened {most_opened} slabs of the arena; a page needs one frame"
        );
    }
    // Deep in the churn: the value alone.
    assert_eq!(
        counts[counts.len() - 1],
        churning,
        "{mode}: the last get, deep in the churn, allocated otherwise than its value"
    );
    let fills = filling.iter().filter(|&&f| f).count();
    assert!(
        fills > 0 && fills < counts.len(),
        "test bug: {fills} filling gets of {}",
        counts.len()
    );
    let mut hist: BTreeMap<u64, usize> = BTreeMap::new();
    for &n in &counts {
        *hist.entry(n).or_default() += 1;
    }
    println!(
        "{mode}: {} cold gets into a {} KiB cache (full at {most} pages after {} gets): \
         allocations per get {hist:?}, slabs opened {}",
        counts.len(),
        CACHE >> 10,
        first_full + 1,
        opened.iter().sum::<u64>()
    );
    assert!(
        odd.is_empty(),
        "{mode}: {} of {} cold gets allocated otherwise than their value ({churning}), plus the \
         page ({page}) for a get that finds no spare frame (wired: plus the slab \
         ({SLAB_ALLOCS}) in a get that opens one): the cache's insert path allocated \
         (allocations per get {hist:?}, {fills} filling gets):\n{}",
        odd.len(),
        counts.len(),
        odd.iter().take(40).cloned().collect::<Vec<_>>().join("\n")
    );
    db.close().unwrap();
}
