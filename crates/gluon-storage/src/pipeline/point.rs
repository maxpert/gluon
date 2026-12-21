//! The cold `get`'s parts (slice 044a, design 04 §3.1 and §3.2): the
//! reader gap, the whole-group rule, run-page clusters, the per-thread read
//! scratch, and the prefetch points.
//!
//! # The reader gap `g`
//!
//! `g` counts the pages strictly between two wanted pages that one read may
//! move rather than split into two reads (D03 §4.5). It is
//! `Options::read_gap_pages`, `0..=63`, default 1, and the writer's run cap
//! is `R = min(g + 1, 64)`, so a group of small values is read whole with
//! its key page. No calibration yet (slice 044, ruling 1).
//!
//! # Reads
//!
//! - **Whole group** ([`whole_group`]): a key-page miss whose group's run
//!   is at most `min(g + 1, 63)` pages is one read from the key page to the
//!   last run page not cached, so no read passes 64 pages (ruling 4).
//! - **Run-page clusters** ([`next_cluster`]): the value's missing pages,
//!   split where more than `g` cached pages lie between two of them.
//! - Every read of the point path goes through [`ReadScratch`]: one
//!   buffer per thread that `ReadableFile::read_exact_at` fills with
//!   exactly the read's pages, so a read allocates nothing once the buffer
//!   is as large as the reads (at least [`SCRATCH_MIN_PAGES`], at most
//!   [`MAX_READ_PAGES`] pages; not charged to the budget, ruling 7). Pages
//!   the read admits are copied out of it into their own cache frames;
//!   read-through pages are never copied. The buffer is aligned to 4 KiB,
//!   so the uncached `StdFs` reads straight into it (`read_exact_at` of an
//!   aligned range into an aligned buffer: no bounce buffer, no copy);
//!   `read_exact_at` rather than `read_block`, as `cache_sized_charge` pins
//!   point reads as exact.
//!
//! # Frames (slice 045)
//!
//! - A **single-page read** (a key page alone, a one-page run cluster, a
//!   group whose run pages are all cached) goes through
//!   [`ReadScratch::read_frame`]: straight into the cache frame that will
//!   hold the page (`read_exact_at` into its 4 KiB-aligned bytes, which the
//!   uncached `StdFs` reads into with one OS read and no copy), verified
//!   there, and admitted as is. A frame that fails verification, or whose
//!   read fails, is never admitted: it goes back as a spare.
//! - A **multi-page read** stays in the scratch above; each page it admits
//!   is copied once into a frame, its read-through pages never
//!   ([`page_copies`] counts the copies in debug builds).
//! - **Spares** ([`take_frame`], [`recycle`]): up to [`SPARE_PAGES`]
//!   uncharged frames per thread, newest first. A page becomes a spare when
//!   the cache hands it back from an insert (the first page the insert
//!   evicted, or the page itself when not kept) or when the op that read it
//!   ends and the cache did not keep it, and only if no one else holds it
//!   (one strong count, no weak ones); otherwise it is dropped. So once the
//!   cache is full, or with it off, a single-page miss allocates nothing.
//! - Choices the slice left open: the frame is a `Box` of a 4 KiB-aligned
//!   page type (8 bytes, safe Rust; no `gluon-sys` frame and no `unsafe`),
//!   with the layout's `Option` niche-packed, so `PAGE_CHARGE` stays 4,160
//!   bytes on 64-bit; `read_exact_at` rather than `read_block` with a spare
//!   (the aligned read path of 044a already reads in place); a whole-group
//!   miss whose run pages are all cached reads its key page into a frame
//!   (a single-page read).
//!
//! # Prefetch (§3.1, under `GLUON_PREFETCH`)
//!
//! [`prefetch_lines`] issues one hint per 64 bytes from a span's first
//! byte. P0 is the filter slot of each candidate table (one line per
//! plane), P2 the first `min(64 × front, burst_cap)` bytes of a cached key
//! page, P3 the value's first [`VALUE_PREFETCH_BYTES`] bytes (inline: in
//! the key page; run: in its first run page). In debug builds a per-thread
//! counter per point counts the hints ([`super::testing::prefetches`]).
//!
//! # Choices the slice left open (044a)
//!
//! - `Table2::get`, which needs no value, reads key pages alone; only
//!   `get_value_gap` (and `get_value` at `g` = 1, and `read_value` at `g`
//!   = 1) reads whole groups.
//! - A whole-group miss looks up every run page of the group (at most 63)
//!   and holds the cached ones for the op, so a needed page cached at the
//!   lookup is served from the cache even if evicted meanwhile.
//! - Clusters are read in page order; each cluster's missing pages are
//!   verified before any of them is admitted. A later cluster's failure
//!   leaves an earlier cluster's verified pages admitted. A key page read
//!   alone is admitted when it verifies, before the value's reads (as on
//!   `main`).
//! - P3 is issued once K3 has matched the key (overlapping it with the
//!   compare needs `KeyPageView` changes, not this slice's), and for a run
//!   value only when its first run page is cached. P0 covers the first 16
//!   candidate tables and skips tables that are not loaded (a prefetch
//!   never loads a table). The counters exist in debug builds only, as
//!   slice 024's.
//! - The gap reaches the tables through the table cache
//!   (`TableCache::set_read_gap`, copied by each table when it loads), so
//!   `multi_get`'s per-key loop (044b replaces it) reads by the same rule.
//! - The cluster split and the run-page lookups run over at most 17 and 63
//!   pages with one cache lookup each: bit operations, no SIMD path;
//!   [`next_cluster`] has a scalar oracle test.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use crate::error::{Error, Result};
use crate::fs::ReadableFile;
use crate::page::Canary;
use crate::page::{PAGE_SIZE, PageBuf, planted};
use crate::table2::CachedPage;
use gluon_sys::{AlignedBuf, PageFrame, SlotGuard, StagingSlots, WiredFrames};

/// `Options::read_gap_pages` by default: 1, so `R` = 2, the writer's run
/// cap before the gap existed (bytes unchanged at the default).
pub const DEFAULT_READ_GAP_PAGES: u8 = 1;

/// The largest reader gap: 63, so a whole-group read is at most 64 pages.
pub const MAX_READ_GAP_PAGES: u8 = 63;

/// The most pages one read of the point path moves (ruling 4). A large
/// extent is not read through this path.
pub const MAX_READ_PAGES: usize = 64;

/// The most run pages one run value lies on: 65,536 bytes from any offset.
pub(crate) const MAX_VALUE_PAGES: usize = 17;

/// The read scratch's first size, in pages: any run value's pages, and a
/// whole group at a gap of up to 15.
pub(crate) const SCRATCH_MIN_PAGES: usize = MAX_VALUE_PAGES;

/// The most spare cache frames a thread keeps between point reads (slice
/// 045, ruling 1): uncharged, never a frame any reader still holds.
pub const SPARE_PAGES: usize = 4;

/// Pages copied into cache frames on this thread so far (slice 045,
/// acceptance 1: a single-page read is admitted as read, with no copy; a
/// multi-page read copies each admitted page once), in debug builds;
/// `None` in release builds.
pub(crate) fn page_copies() -> Option<u64> {
    #[cfg(debug_assertions)]
    {
        Some(COPIES.with(Cell::get))
    }
    #[cfg(not(debug_assertions))]
    {
        None
    }
}

#[cfg(debug_assertions)]
thread_local! {
    static COPIES: Cell<u64> = const { Cell::new(0) };
}

/// Counts one page copied into a cache frame on this thread (debug
/// builds; nothing in release).
#[inline(always)]
pub(crate) fn count_copy() {
    #[cfg(debug_assertions)]
    COPIES.with(|c| c.set(c.get() + 1));
}

/// The writer's run cap `R` at reader gap `g`: `min(g + 1, 64)`.
#[inline]
pub(crate) fn run_cap_pages(gap: u8) -> usize {
    (usize::from(gap) + 1).min(MAX_READ_PAGES)
}

/// Whether a key-page miss of a group whose run is `run` pages reads the
/// whole group at gap `gap`: `run ≤ min(g + 1, 63)` (a group with no run
/// is read alone, which is the same read).
#[inline]
pub(crate) fn whole_group(run: u8, gap: u8) -> bool {
    u32::from(run) <= (u32::from(gap) + 1).min(MAX_READ_PAGES as u32 - 1)
}

/// The first cluster of `missing` (bit `i`: page `i` of a value is not
/// cached) at or after bit `from`: `(first, last)`, the first and last
/// missing page of the longest run of missing pages whose inner gaps (the
/// cached pages strictly between two of them) are at most `gap`. `None`
/// when no bit at or after `from` is set.
#[inline]
pub(crate) fn next_cluster(missing: u32, from: u32, gap: u8) -> Option<(u32, u32)> {
    let rest = if from >= 32 {
        0
    } else {
        missing & (u32::MAX << from)
    };
    if rest == 0 {
        return None;
    }
    let first = rest.trailing_zeros();
    let mut last = first;
    loop {
        let after = match last.checked_add(1) {
            Some(b) if b < 32 => missing >> b,
            _ => 0,
        };
        if after == 0 {
            return Some((first, last));
        }
        // Cached pages strictly between `last` and the next missing one.
        let between = after.trailing_zeros();
        if between > u32::from(gap) {
            return Some((first, last));
        }
        last += between + 1;
    }
}

// ---------------------------------------------------------------------------
// Spare frames (slice 045, Contents 2)

thread_local! {
    /// The thread's spare cache frames: pages no one else holds, kept
    /// between reads so a miss reads into one instead of allocating
    /// (ruling 1: at most [`SPARE_PAGES`], uncharged). Newest last.
    static SPARES: RefCell<Spares> = const { RefCell::new(Spares::new()) };
}

struct Spares {
    pages: [Option<Arc<CachedPage>>; SPARE_PAGES],
    n: usize,
}

impl Spares {
    const fn new() -> Spares {
        Spares {
            pages: [const { None }; SPARE_PAGES],
            n: 0,
        }
    }
}

impl Spares {
    /// The newest spare, taken.
    #[inline]
    fn pop(&mut self) -> Option<Arc<CachedPage>> {
        let n = self.n.checked_sub(1)?;
        self.n = n;
        self.pages.get_mut(n)?.take()
    }

    /// Keeps `page` if there is room; hands it back if not.
    #[inline]
    fn push(&mut self, page: Arc<CachedPage>) -> Option<Arc<CachedPage>> {
        let n = self.n;
        match self.pages.get_mut(n) {
            Some(slot) => {
                *slot = Some(page);
                self.n = n + 1;
                None
            }
            None => Some(page),
        }
    }
}

/// The thread's newest spare frame (boxed: arena frames are never kept
/// here), taken.
#[inline]
fn thread_spare() -> Option<Arc<CachedPage>> {
    SPARES
        .try_with(|s| s.try_borrow_mut().ok()?.pop())
        .ok()
        .flatten()
}

/// A frame to read or copy a page into, held only by the caller: its bytes
/// are the old page's until overwritten, its layout cleared. `true` with
/// it: a spare.
///
/// - No arena (`arena` `None`: no block cache, `wire_frames` off, or a
///   copy that is not a cache frame): the thread's newest spare, else a new
///   boxed frame (two allocations, `PAGE_CHARGE` bytes), as before slice
///   054.
/// - Through `arena` (slice 054): a spare of the arena's pool (this
///   thread's shard), else a free frame of the arena (one allocation, the
///   handle), else (the arena exhausted, or its slab could not be wired)
///   the thread's newest spare, else a new boxed frame, counted as a
///   fallback.
#[inline]
pub(crate) fn take_frame(arena: Option<&FrameArena>) -> (Arc<CachedPage>, bool) {
    let Some(a) = arena else {
        return match thread_spare() {
            Some(f) => (f, true),
            None => (CachedPage::blank(), false),
        };
    };
    #[cfg(gluon_canary)]
    a.plant(planted(Canary::ArenaDoubleHandout));
    if let Some(f) = a.pooled() {
        return (f, true);
    }
    if let Some(w) = a.take() {
        return (CachedPage::in_frame(w), false);
    }
    match thread_spare() {
        Some(f) => (f, true),
        None => {
            a.fallbacks.fetch_add(1, Ordering::Relaxed);
            (CachedPage::blank(), false)
        }
    }
}

/// Keeps `page` as a spare frame if no one else holds it (the uniqueness
/// rule: a page any reader or the cache still holds is never reused): a
/// boxed frame among the thread's spares (at most [`SPARE_PAGES`]); else
/// drops this reference. An arena frame is dropped, which gives it back to
/// its arena (slice 054: a thread's spare would keep a closed store's
/// whole arena alive); [`recycle_into`] keeps it in its arena's pool.
#[inline]
pub(crate) fn recycle(page: Arc<CachedPage>) {
    recycle_into(page, None);
}

/// [`recycle`], keeping a page whose frame is `arena`'s in the arena's pool
/// of spares (slice 054: this thread's shard, at most [`SPARE_PAGES`]), so
/// the next miss reads into it with no allocation. The pool goes with the
/// arena when the store closes.
#[inline]
pub(crate) fn recycle_into(page: Arc<CachedPage>, arena: Option<&FrameArena>) {
    // With one strong count and no weak ones (none is ever made), no one
    // else holds the page, and no one can get it again: only the cache
    // hands out new references, and it does not hold it.
    if Arc::strong_count(&page) != 1 || Arc::weak_count(&page) != 0 {
        return;
    }
    if page.frame().is_arena() {
        if let Some(a) = arena.filter(|a| a.owns(&page)) {
            a.keep(page);
        }
        return;
    }
    let _ = SPARES.try_with(|s| {
        if let Ok(mut s) = s.try_borrow_mut() {
            drop(s.push(page));
        }
    });
}

/// Spare frames this thread holds (tests).
#[cfg(test)]
pub(crate) fn spares() -> usize {
    SPARES.with(|s| s.borrow().n)
}

// ---------------------------------------------------------------------------
// The frame arena (slice 054)

/// Frames the arena holds past the cache's own ([`FrameArena::for_cache`]):
/// [`SPARE_PAGES`] for each of 16 threads, and 64 frames of headroom for
/// pages readers and iterators hold after the cache let them go: 512 KiB.
/// The arena holds heap only for the slabs it has opened (one 1 MiB slab
/// at a time as frames are first handed out, §10 ruling R1), so the
/// headroom costs heap only once used.
const ARENA_EXTRA_FRAMES: usize = 16 * SPARE_PAGES + 64;

/// Slice 058: the bytes of a page cache's staging slots
/// ([`StagingSlots`], 64 × 4 KiB), charged to the metadata share while the
/// store is open (`Db::open`), as the I/O controller's state is.
pub(crate) const STAGING_CHARGE: u64 = (StagingSlots::SLOTS * StagingSlots::SLOT_BYTES) as u64;

/// The block cache's page frames (slice 054): a [`WiredFrames`] arena sized
/// to the cache, wired slab by slab as it fills (macOS), and a count of the
/// frames that had to be boxed instead. Held by the store's page cache
/// ([`crate::cache::Pages`]); only the frames' bytes are in it, so the
/// cache's charge (`PAGE_CHARGE` per page) is unchanged.
#[doc(hidden)]
pub struct FrameArena {
    /// `None`: the arena could not be made (every frame is boxed, counted
    /// as a fallback).
    frames: Option<WiredFrames>,
    /// Frames boxed because the arena was exhausted or could not be wired.
    fallbacks: AtomicU64,
    /// Slice 058: the packed staging slots every reader's single-page miss
    /// reads through ([`ReadScratch::read_frame`]), wired as the arena is;
    /// `None` when they could not be allocated (reads go direct).
    staging: Option<StagingSlots>,
    /// Slice 058: single-page reads staged through a slot.
    staged: AtomicU64,
    /// Slice 058: single-page reads that found every slot held and read
    /// straight into the frame.
    staging_full: AtomicU64,
    /// Spare pages whose frames are the arena's ([`recycle_into`]): one
    /// shard per thread slot ([`pool_shard`]), each at most
    /// [`SPARE_PAGES`], uncharged as the threads' spares are. Dropped with
    /// the arena.
    pools: [PoolShard; POOL_SHARDS],
}

/// Shards of a [`FrameArena`]'s spare pool.
const POOL_SHARDS: usize = 16;

/// One shard of a [`FrameArena`]'s spare pool, on a cache line pair of its
/// own.
#[repr(align(128))]
struct PoolShard(Mutex<Spares>);

thread_local! {
    /// This thread's pool shard, `usize::MAX` until first used.
    static POOL_SHARD: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// Pool shards handed to threads so far (round robin).
static NEXT_POOL_SHARD: AtomicUsize = AtomicUsize::new(0);

/// This thread's pool shard: assigned round robin on first use.
#[inline]
fn pool_shard() -> usize {
    POOL_SHARD
        .try_with(|c| {
            let s = c.get();
            if s != usize::MAX {
                return s;
            }
            let s = NEXT_POOL_SHARD.fetch_add(1, Ordering::Relaxed) % POOL_SHARDS;
            c.set(s);
            s
        })
        .unwrap_or(0)
}

impl std::fmt::Debug for FrameArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrameArena")
            .field("frames", &self.frames)
            .field("fallbacks", &self.fallbacks)
            .finish_non_exhaustive()
    }
}

impl FrameArena {
    /// The arena of a page cache of `capacity` bytes: `capacity /
    /// PAGE_CHARGE` frames (the most pages it holds) plus
    /// [`ARENA_EXTRA_FRAMES`]. `wire`: wire it (macOS). Allocates no slab
    /// (§10 ruling R1). Never fails: an arena that cannot be made leaves
    /// every frame boxed.
    pub(crate) fn for_cache(capacity: u64, wire: bool) -> FrameArena {
        let cached = usize::try_from(capacity / crate::cache::PAGE_CHARGE).unwrap_or(usize::MAX);
        let n = cached.saturating_add(ARENA_EXTRA_FRAMES);
        FrameArena {
            frames: WiredFrames::new(n, wire).ok(),
            fallbacks: AtomicU64::new(0),
            staging: StagingSlots::new(wire).ok(),
            staged: AtomicU64::new(0),
            staging_full: AtomicU64::new(0),
            pools: std::array::from_fn(|_| PoolShard(Mutex::new(Spares::new()))),
        }
    }

    /// A free frame of the arena, if one is free and wired.
    #[inline]
    fn take(&self) -> Option<PageFrame> {
        self.frames.as_ref()?.take().map(PageFrame::from)
    }

    /// This thread's shard of the spare pool.
    #[inline]
    fn pool(&self) -> std::sync::MutexGuard<'_, Spares> {
        let shard = &self.pools[pool_shard() % POOL_SHARDS];
        shard.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A spare page of the pool (this thread's shard), taken.
    #[inline]
    fn pooled(&self) -> Option<Arc<CachedPage>> {
        self.pool().pop()
    }

    /// Keeps `page` (unique, its frame the arena's) in the pool; dropped
    /// (its frame given back to the arena) when the shard is full.
    #[inline]
    fn keep(&self, page: Arc<CachedPage>) {
        let full = self.pool().push(page);
        drop(full);
    }

    /// Whether `page`'s frame is one of this arena's.
    #[inline]
    fn owns(&self, page: &CachedPage) -> bool {
        self.frames.as_ref().is_some_and(|a| a.owns(page.frame()))
    }

    /// Canary `ArenaDoubleHandout`: planted (or not) on the arena as on
    /// this thread.
    #[cfg(gluon_canary)]
    fn plant(&self, on: bool) {
        if let Some(a) = &self.frames {
            a.plant_double_handout(on);
        }
    }

    /// The arena's state: `(wired, frames, wired bytes, fallbacks)`.
    pub(crate) fn stats(&self) -> (bool, u64, u64, u64) {
        let fallbacks = self.fallbacks.load(Ordering::Relaxed);
        match &self.frames {
            Some(a) => (
                a.is_wired(),
                a.capacity() as u64,
                a.wired_bytes() as u64,
                fallbacks,
            ),
            None => (false, 0, 0, fallbacks),
        }
    }

    /// Slice 058: the staging slots, if allocated.
    #[inline]
    pub(crate) fn staging(&self) -> Option<&StagingSlots> {
        self.staging.as_ref()
    }

    /// Slice 058: a free staging slot, claimed and counted as `staged`;
    /// `None` (counted as `staging_full` when every slot is held) when the
    /// read must go straight into the frame.
    #[inline]
    fn stage(&self) -> Option<SlotGuard<'_>> {
        let slots = self.staging.as_ref()?;
        match slots.claim() {
            Some(g) => {
                self.staged.fetch_add(1, Ordering::Relaxed);
                Some(g)
            }
            None => {
                self.staging_full.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Slice 058: `(staged, staging_full)` since the open.
    pub(crate) fn staging_stats(&self) -> (u64, u64) {
        (
            self.staged.load(Ordering::Relaxed),
            self.staging_full.load(Ordering::Relaxed),
        )
    }

    /// The arena's slabs: `(slabs opened, frames handed out)` (§10 ruling
    /// R1).
    pub(crate) fn slab_stats(&self) -> (u64, u64) {
        self.frames
            .as_ref()
            .map_or((0, 0), |a| (a.slab_count() as u64, a.frames_out() as u64))
    }
}

// ---------------------------------------------------------------------------
// The read scratch

thread_local! {
    /// The thread's point-read buffer between reads.
    static SCRATCH: Cell<Option<AlignedBuf>> = const { Cell::new(None) };
}

fn corrupt(msg: impl Into<String>) -> Error {
    Error::Corruption(msg.into())
}

/// One point read's view of the thread's read buffer: taken on the first
/// read (a `get` that reads nothing never touches it), handed back on
/// drop. A nested user (none today) finds none and allocates its own.
///
/// The buffer is aligned to [`PAGE_SIZE`], and every read is whole pages at
/// page offsets, so the uncached `StdFs` reads straight into it (one OS
/// read, no buffer of its own, no copy) wherever its alignment is at most
/// 4 KiB.
#[derive(Debug, Default)]
pub(crate) struct ReadScratch {
    buf: Option<AlignedBuf>,
    taken: bool,
    /// Under the `SpareSkipsUniqueness` canary: the bytes a spare frame
    /// held before [`ReadScratch::read_frame`] read into it, put back by
    /// [`ReadScratch::before_admit`] (the frame admitted with its old
    /// bytes for the page read). Always `None` otherwise.
    stale: Option<Box<PageBuf>>,
    /// Slice OPT1 (design 06 §I.6 `Db::stats`): the pages read through it
    /// so far ([`ReadScratch::pages_read`]).
    pages: u64,
}

impl ReadScratch {
    pub(crate) fn new() -> ReadScratch {
        ReadScratch::default()
    }

    /// Reads `pages` whole pages from logical page `first` of `file` in
    /// one `read_exact_at` of exactly their bytes and returns them. `pages`
    /// is `1..=MAX_READ_PAGES`.
    pub(crate) fn read(
        &mut self,
        file: &dyn ReadableFile,
        first: u32,
        pages: usize,
    ) -> Result<&[PageBuf]> {
        if pages == 0 || pages > MAX_READ_PAGES {
            return Err(corrupt(format!("a point read of {pages} pages")));
        }
        if !self.taken {
            self.taken = true;
            if self.buf.is_none() {
                self.buf = SCRATCH.with(Cell::take);
            }
        }
        let len = pages * PAGE_SIZE;
        let buf = match self.buf.take() {
            Some(b) if b.len() >= len => b,
            // One allocation, not zeroed by the allocator: `finish(0)` sets
            // its bytes to 0 once. The old buffer is dropped.
            _ => AlignedBuf::for_read(len.max(SCRATCH_MIN_PAGES * PAGE_SIZE), PAGE_SIZE)?
                .finish(0)?,
        };
        let b = &mut self.buf.insert(buf)[..len];
        file.read_exact_at(u64::from(first) * PAGE_SIZE as u64, b)?;
        self.pages += pages as u64;
        let (b, _) = b.as_chunks::<PAGE_SIZE>();
        Ok(b)
    }

    /// Reads logical page `page` of `file` straight into a cache frame
    /// (slice 045, Contents 1): the thread's newest spare, else a new one.
    /// The frame is 4 KiB-aligned, so the uncached `StdFs` reads into it
    /// with one OS read and no copy. The frame comes back with no layout;
    /// the caller verifies it in place, then admits it or, if it fails,
    /// [`recycle`]s it. A failed read recycles it here. Slice 054: the
    /// frame comes through `arena`, the cache's (see [`take_frame`]).
    ///
    /// Slice 058: with the arena's staging slots, the page is read into a
    /// claimed slot (packed with the other readers' in the same VM pages)
    /// and copied into the frame; the slot is freed before this returns,
    /// whether the read failed or not. With every slot held, or no slots,
    /// the read goes straight into the frame.
    pub(crate) fn read_frame(
        &mut self,
        file: &dyn ReadableFile,
        page: u32,
        arena: Option<&FrameArena>,
    ) -> Result<Arc<CachedPage>> {
        let (mut f, spare) = take_frame(arena);
        // Unique (a spare, or new), so this never copies.
        let m = Arc::make_mut(&mut f);
        m.clear_meta();
        if spare && planted(Canary::SpareSkipsUniqueness) {
            self.stale = Some(Box::new(*m.bytes()));
        }
        let at = u64::from(page) * PAGE_SIZE as u64;
        let read = match arena.and_then(FrameArena::stage) {
            Some(mut slot) => {
                let r = file.read_exact_at(at, &mut slot[..]);
                if r.is_ok() {
                    m.frame_mut().copy_from_slice(&slot[..]);
                }
                r
            }
            None => file.read_exact_at(at, m.frame_mut()),
        };
        match read {
            Ok(()) => {
                self.pages += 1;
                Ok(f)
            }
            Err(e) => {
                recycle(f);
                Err(e.into())
            }
        }
    }

    /// Slice OPT1: the pages this scratch read so far (each
    /// [`ReadScratch::read`] and [`ReadScratch::read_frame`] that did not
    /// fail).
    #[inline]
    pub(crate) fn pages_read(&self) -> u64 {
        self.pages
    }

    /// Called on a page [`ReadScratch::read_frame`] read, once it is
    /// verified and before it is admitted. Does nothing, except under the
    /// `SpareSkipsUniqueness` canary, which puts the spare's old bytes back
    /// (a frame reused while another page's reader still held it).
    #[inline(always)]
    pub(crate) fn before_admit(&mut self, f: &mut Arc<CachedPage>) {
        if let Some(old) = self.stale.take() {
            Arc::make_mut(f).frame_mut().copy_from_slice(&old[..]);
        }
    }
}

impl Drop for ReadScratch {
    fn drop(&mut self) {
        if let Some(b) = self.buf.take() {
            let _ = SCRATCH.try_with(|s| s.set(Some(b)));
        }
    }
}

// ---------------------------------------------------------------------------
// Prefetch

/// Bytes per prefetch hint: the smallest cache line of the targets (x86-64;
/// Apple's 128-byte lines take two hints each, the second a no-op).
const LINE: usize = 64;

/// Most bytes of a value P3 prefetches; a longer value is copied front to
/// back, which the hardware prefetcher follows (slice 024's figure).
pub(crate) const VALUE_PREFETCH_BYTES: usize = crate::table::VALUE_PREFETCH_BYTES;

/// `burst_cap` by default: 2,048 bytes (design 04 §3.1; slice 044, ruling 8).
pub const DEFAULT_BURST_CAP: usize = 2_048;

/// `GLUON_BURST_CAP`, read once per process: P2's cap in bytes, at most a
/// page. A value that does not parse is the default.
static BURST_CAP: LazyLock<usize> = LazyLock::new(|| {
    std::env::var("GLUON_BURST_CAP")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(DEFAULT_BURST_CAP, |c| c.min(PAGE_SIZE))
});

/// P2's cap in bytes ([`BURST_CAP`]).
#[inline]
pub(crate) fn burst_cap() -> usize {
    *BURST_CAP
}

/// Whether the read path prefetches (`GLUON_PREFETCH`, slice 024).
#[inline]
pub(crate) fn prefetch_on() -> bool {
    crate::table::prefetch_on()
}

/// A prefetch point of design 04 §3.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Point {
    /// Each candidate table's filter block, before the first probe.
    P0,
    /// A cached key page's front burst.
    P2,
    /// The value's lines.
    P3,
}

/// Prefetch hints issued per point on one thread (debug builds).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Prefetches {
    pub p0: u64,
    pub p2: u64,
    pub p3: u64,
}

#[cfg(debug_assertions)]
thread_local! {
    static COUNTS: Cell<Prefetches> = const {
        Cell::new(Prefetches { p0: 0, p2: 0, p3: 0 })
    };
}

/// [`Prefetches`] so far on this thread; `None` in release builds.
pub(crate) fn prefetch_counts() -> Option<Prefetches> {
    #[cfg(debug_assertions)]
    {
        Some(COUNTS.with(Cell::get))
    }
    #[cfg(not(debug_assertions))]
    {
        None
    }
}

/// Prefetches `bytes[from..from + len]` (clamped to `bytes`): one hint per
/// [`LINE`] bytes from `from`, whatever [`prefetch_on`] says (callers check
/// it first). A hint only; nothing depends on it.
#[inline]
pub(crate) fn prefetch_lines(point: Point, bytes: &[u8], from: usize, len: usize) {
    let end = from.saturating_add(len).min(bytes.len());
    if from >= end {
        return;
    }
    let base = bytes.as_ptr().wrapping_add(from);
    let n = (end - from).div_ceil(LINE);
    for i in 0..n {
        gluon_simd::prefetch_read(base.wrapping_add(i * LINE));
    }
    #[cfg(debug_assertions)]
    COUNTS.with(|c| {
        let mut p = c.get();
        match point {
            Point::P0 => p.p0 += n as u64,
            Point::P2 => p.p2 += n as u64,
            Point::P3 => p.p3 += n as u64,
        }
        c.set(p);
    });
    #[cfg(not(debug_assertions))]
    let _ = point;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scalar oracle of [`next_cluster`]: `g5_util::clusters`' rule.
    fn clusters_oracle(missing: u32, gap: u8) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = Vec::new();
        let mut prev: Option<u32> = None;
        for p in (0..32).filter(|&b| missing >> b & 1 == 1) {
            match prev {
                Some(q) if p - q - 1 <= u32::from(gap) => out.last_mut().unwrap().1 = p,
                _ => out.push((p, p)),
            }
            prev = Some(p);
        }
        out
    }

    fn clusters(missing: u32, gap: u8) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        let mut from = 0;
        while let Some((a, b)) = next_cluster(missing, from, gap) {
            out.push((a, b));
            from = b + 1;
        }
        out
    }

    #[test]
    fn next_cluster_equals_the_oracle() {
        let mut x: u64 = 0x0044_A000_00C1_u64;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let missing = (x as u32) & (if x >> 40 & 1 == 0 { 0x1_FFFF } else { u32::MAX });
            let gap = (x >> 48) as u8 % 6;
            assert_eq!(
                clusters(missing, gap),
                clusters_oracle(missing, gap),
                "missing {missing:#x} gap {gap}"
            );
        }
        for gap in [0u8, 1, 4, 63, 255] {
            for missing in [0, 1, 1 << 31, u32::MAX, 0x8000_0001, 0b1010_0101] {
                assert_eq!(clusters(missing, gap), clusters_oracle(missing, gap));
            }
        }
    }

    /// Slice 045: a page another holder shares is never kept as a spare; a
    /// unique one is, up to `SPARE_PAGES`; `take_frame` hands back the
    /// newest spare, then new frames.
    #[test]
    fn spares_keep_only_unique_pages_up_to_spare_pages() {
        std::thread::spawn(|| {
            assert_eq!(spares(), 0);
            let shared = CachedPage::blank();
            let other = Arc::clone(&shared);
            recycle(shared);
            assert_eq!(spares(), 0, "a shared page was kept");
            recycle(other);
            assert_eq!(spares(), 1, "the last holder's page was not kept");
            let pages: Vec<_> = (0..SPARE_PAGES + 2).map(|_| CachedPage::blank()).collect();
            let newest = pages[SPARE_PAGES - 2].bytes().as_ptr();
            for p in pages {
                recycle(p);
            }
            assert_eq!(spares(), SPARE_PAGES);
            let (f, spare) = take_frame(None);
            assert!(
                spare && f.bytes().as_ptr() == newest,
                "not the newest spare"
            );
            assert_eq!(Arc::strong_count(&f), 1);
            for _ in 1..SPARE_PAGES {
                assert!(take_frame(None).1);
            }
            assert_eq!(spares(), 0);
            let (f, spare) = take_frame(None);
            assert!(!spare, "a frame from no spare");
            assert!(f.bytes().as_ptr().addr().is_multiple_of(PAGE_SIZE));
        })
        .join()
        .unwrap();
    }

    /// Slice 054: an arena frame is never one of a thread's spares (it
    /// would keep a closed store's whole arena alive): `recycle` gives it
    /// back to its arena, `recycle_into` keeps it in that arena's pool,
    /// which `take_frame` reuses first and which goes with the arena. A
    /// frame of another arena is not pooled. The arena hands out its own
    /// frames, then boxed ones counted as fallbacks once exhausted.
    #[test]
    fn arena_frames_go_back_to_their_arena_never_to_thread_spares() {
        std::thread::spawn(|| {
            let a = FrameArena::for_cache(0, false);
            let (_, frames, _, _) = a.stats();
            let frames = usize::try_from(frames).unwrap();
            assert_eq!(frames, ARENA_EXTRA_FRAMES);
            let (p, spare) = take_frame(Some(&a));
            assert!(!spare && p.frame().is_arena() && a.owns(&p));
            recycle(p);
            assert_eq!(spares(), 0, "an arena frame became a thread spare");
            assert!(a.pooled().is_none());
            let (p, _) = take_frame(Some(&a));
            let at = p.bytes().as_ptr();
            recycle_into(p, Some(&a));
            assert_eq!(spares(), 0);
            let (q, spare) = take_frame(Some(&a));
            assert!(spare && q.bytes().as_ptr() == at, "not the pooled page");
            // Another arena's frame is not pooled here.
            let b = FrameArena::for_cache(0, false);
            let (r, _) = take_frame(Some(&b));
            assert!(!a.owns(&r));
            recycle_into(r, Some(&a));
            assert!(a.pooled().is_none(), "another arena's frame was pooled");
            // Exhaust the arena: every frame out, then boxed fallbacks.
            let mut out = vec![q];
            for _ in 1..frames {
                let (p, _) = take_frame(Some(&a));
                assert!(p.frame().is_arena());
                out.push(p);
            }
            let (p, _) = take_frame(Some(&a));
            assert!(!p.frame().is_arena(), "a frame past the arena's capacity");
            assert_eq!(a.stats().3, 1, "the fallback is not counted");
            // A boxed page is a thread spare again, and reused before a
            // new fallback.
            recycle_into(p, Some(&a));
            assert_eq!(spares(), 1);
            let (_p, spare) = take_frame(Some(&a));
            assert!(spare);
            assert_eq!(a.stats().3, 1);
            drop(out);
            drop(a);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn whole_group_is_run_at_most_g_plus_1_capped_at_63() {
        assert!(whole_group(0, 0));
        assert!(whole_group(1, 0));
        assert!(!whole_group(2, 0));
        assert!(whole_group(2, 1));
        assert!(!whole_group(3, 1));
        assert!(whole_group(5, 4));
        assert!(!whole_group(6, 4));
        assert!(whole_group(63, 62));
        assert!(whole_group(63, 63));
        assert!(!whole_group(64, 63));
        assert!(!whole_group(64, 255));
        assert_eq!(run_cap_pages(0), 1);
        assert_eq!(run_cap_pages(1), 2);
        assert_eq!(run_cap_pages(63), 64);
        assert_eq!(run_cap_pages(255), 64);
    }
}
