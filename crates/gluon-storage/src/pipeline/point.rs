//! What the cold `get` reads through: the joined reads of a `multi_get`, the
//! per-thread read scratch and the frames of the block cache.
//!
//! # Reads
//!
//! - **Joined reads of a `multi_get`** ([`ReadScratch::fill_window`]): when a
//!   key's pages are not cached, the pages the call's next keys need from the
//!   same table are found in memory (filter, index, cached blocks) and read with
//!   them, while the next key's pages start at most [`JOIN_GAP_PAGES`] pages past
//!   the read so far and the whole read is at most [`MAX_JOINED_FRAME_PAGES`]
//!   pages. Pages of the cache are not asked for.
//!   The read only holds the bytes: each key is then resolved, and its pages
//!   verified and admitted, as if it had read them itself. A page that no key
//!   needs is never verified or admitted. A joined read that fails is dropped
//!   and every key reads its own pages, so an error belongs to the key whose
//!   page it is.
//! - Every read of the point path goes through [`ReadScratch`]: one
//!   buffer per thread that `ReadableFile::read_exact_at` fills with
//!   exactly the read's pages, so a read allocates nothing once the buffer
//!   is as large as the reads (at least [`SCRATCH_MIN_PAGES`], at most
//!   [`MAX_READ_PAGES`] pages; not charged to the budget). The buffer is aligned
//!   to 4 KiB, so the uncached `StdFs` reads straight into it (`read_exact_at` of
//!   an aligned range into an aligned buffer: no bounce buffer, no copy).
//!
//! # Frames
//!
//! - A **single-page read** goes through [`ReadScratch::read_frame`]: straight
//!   into the cache frame that will hold the page (`read_exact_at` into its 4
//!   KiB-aligned bytes, which the uncached `StdFs` reads into with one OS read and
//!   no copy), verified there, and admitted as is. A frame that fails
//!   verification, or whose read fails, is never admitted: it goes back as a
//!   spare.
//! - **Spares** ([`take_frame`], [`recycle`]): up to [`SPARE_PAGES`]
//!   uncharged frames per thread, newest first. A page becomes a spare when
//!   the cache hands it back from an insert (the first page the insert
//!   evicted, or the page itself when not kept) or when the op that read it
//!   ends and the cache did not keep it, and only if no one else holds it
//!   (one strong count, no weak ones); otherwise it is dropped. So once the
//!   cache is full, or with it off, a single-page miss allocates nothing.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::error::{Error, Result};
use crate::frame::header::Head;
use crate::fs::ReadableFile;
use crate::key::Seq;
use crate::table::Near;
use crate::table_base::cached::CachedPage;
use crate::table_base::pages::{PAGE_SIZE, PageBuf};
use gluon_sys::{AlignedBuf, PageFrame, SlotGuard, StagingSlots, WiredFrames};

/// The most pages one read of the point path moves. A longer read is not one
/// of this path.
pub const MAX_READ_PAGES: usize = 64;

/// The pages between two keys' pages that a `multi_get` reads rather than
/// split the read: moving 16 pages (64 KiB) costs less than a second read.
pub(crate) const JOIN_GAP_PAGES: u32 = 16;

/// The most pages a joined read of a `multi_get` moves. Long values lie between
/// the rows: 16 near keys of mixed rows take 1.24 reads, against 1.46 with half
/// of it.
const MAX_JOINED_FRAME_PAGES: u32 = MAX_READ_PAGES as u32;

/// The read scratch's first size, in pages: 65,536 bytes from any offset.
pub(crate) const SCRATCH_MIN_PAGES: usize = 17;

/// The most spare cache frames a thread keeps between point reads: uncharged,
/// never a frame any reader still holds.
pub const SPARE_PAGES: usize = 4;

// ---------------------------------------------------------------------------
// Spare frames

thread_local! {
    /// The thread's spare cache frames: pages no one else holds, kept
    /// between reads so a miss reads into one instead of allocating
    /// (at most [`SPARE_PAGES`], uncharged). Newest last.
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
///   boxed frame (two allocations, `PAGE_CHARGE` bytes).
/// - Through `arena`: a spare of the arena's pool (this thread's shard), else
///   a free frame of the arena (one allocation, the handle), else (the arena
///   exhausted, or its slab could not be wired) the thread's newest spare,
///   else a new boxed frame, counted as a fallback.
#[inline]
pub(crate) fn take_frame(arena: Option<&FrameArena>) -> (Arc<CachedPage>, bool) {
    let Some(a) = arena else {
        return match thread_spare() {
            Some(f) => (f, true),
            None => (CachedPage::blank(), false),
        };
    };
    #[cfg(gluon_canary)]
    a.plant(crate::planted::planted(
        crate::planted::Canary::ArenaDoubleHandout,
    ));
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
/// its arena (a thread's spare would keep a closed store's whole arena alive);
/// [`recycle_into`] keeps it in its arena's pool.
#[inline]
pub(crate) fn recycle(page: Arc<CachedPage>) {
    recycle_into(page, None);
}

/// [`recycle`], keeping a page whose frame is `arena`'s in the arena's pool
/// of spares (this thread's shard, at most [`SPARE_PAGES`]), so the next miss
/// reads into it with no allocation. The pool goes with the arena when the
/// store closes.
#[inline]
pub(crate) fn recycle_into(page: Arc<CachedPage>, arena: Option<&FrameArena>) {
    // With one strong count and no weak ones (none is ever made), no one
    // else holds the page, and no one can get it again: only the cache
    // hands out new references, and it does not hold it.
    // A long frame is no page to read into: it is freed.
    if Arc::strong_count(&page) != 1 || Arc::weak_count(&page) != 0 || page.frame().is_long() {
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
// The frame arena

/// Frames the arena holds past the cache's own ([`FrameArena::for_cache`]):
/// [`SPARE_PAGES`] for each of 16 threads, and 64 frames of headroom for
/// pages readers and iterators hold after the cache let them go: 512 KiB.
/// The arena holds heap only for the slabs it has opened (one 1 MiB slab
/// at a time as frames are first handed out), so the headroom costs heap only
/// once used.
const ARENA_EXTRA_FRAMES: usize = 16 * SPARE_PAGES + 64;

/// The bytes of a page cache's staging slots ([`StagingSlots`], 64 × 4 KiB),
/// charged to the metadata share while the store is open (`Db::open`), as the
/// I/O controller's state is.
pub(crate) const STAGING_CHARGE: u64 = (StagingSlots::SLOTS * StagingSlots::SLOT_BYTES) as u64;

/// The block cache's page frames: a [`WiredFrames`] arena sized to the cache,
/// wired slab by slab as it fills (macOS), and a count of the frames that had
/// to be boxed instead. Held by the store's page cache
/// ([`crate::cache::Pages`]); only the frames' bytes are in it, so the cache's
/// charge (`PAGE_CHARGE` per page) is unchanged.
#[doc(hidden)]
pub struct FrameArena {
    /// `None`: the arena could not be made (every frame is boxed, counted
    /// as a fallback).
    frames: Option<WiredFrames>,
    /// Frames boxed because the arena was exhausted or could not be wired.
    fallbacks: AtomicU64,
    /// The packed staging slots every reader's single-page miss reads through
    /// ([`ReadScratch::read_frame`]), wired as the arena is; `None` when they
    /// could not be allocated (reads go direct).
    staging: Option<StagingSlots>,
    /// Single-page reads staged through a slot.
    staged: AtomicU64,
    /// Single-page reads that found every slot held and read straight into the
    /// frame.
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
    /// [`ARENA_EXTRA_FRAMES`]. `wire`: wire it (macOS). Allocates no slab.
    /// Never fails: an arena that cannot be made leaves every frame boxed.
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

    /// The staging slots, if allocated.
    #[inline]
    pub(crate) fn staging(&self) -> Option<&StagingSlots> {
        self.staging.as_ref()
    }

    /// A free staging slot, claimed and counted as `staged`; `None` (counted
    /// as `staging_full` when every slot is held) when the read must go
    /// straight into the frame.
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

    /// `(staged, staging_full)` since the open.
    pub(crate) fn staging_stats(&self) -> (u64, u64) {
        (
            self.staged.load(Ordering::Relaxed),
            self.staging_full.load(Ordering::Relaxed),
        )
    }

    /// The arena's slabs: `(slabs opened, frames handed out)`.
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
    /// The thread's buffer for the key block of a frame between reads: at most
    /// 16 KiB and the unpacker's room.
    static KEYS: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

fn corrupt(msg: impl Into<String>) -> Error {
    Error::Corruption(msg.into())
}

/// One point read's view of the thread's read buffer: taken on the first
/// read (a `get` that reads nothing never touches it), handed back on
/// drop. A nested user (there is none) finds none and allocates its own.
///
/// The buffer is aligned to [`PAGE_SIZE`], and every read is whole pages at
/// page offsets, so the uncached `StdFs` reads straight into it (one OS
/// read, no buffer of its own, no copy) wherever its alignment is at most
/// 4 KiB.
#[derive(Debug, Default)]
pub(crate) struct ReadScratch<'k> {
    buf: Option<AlignedBuf>,
    taken: bool,
    /// The pages of the last joined read; reads within them move nothing.
    window: Option<Window>,
    /// A joined read failed: no other is tried.
    join_failed: bool,
    /// The keys a `multi_get` still asks this table for, in key order.
    ahead: Option<Ahead<'k>>,
    /// Where the index of a table led the last key.
    pub(crate) near: Near,
    /// Pages a reader has already: the number of the first, and their bytes.
    pub(crate) lent: Option<(u32, &'k [PageBuf])>,
    /// The first page of the last frame read, checked: the call's next key may
    /// lie in the same frame.
    pub(crate) frame: Option<HeldFrame>,
    /// Its key block, unpacked. The thread keeps the buffer.
    pub(crate) keys: Vec<u8>,
    /// Where the value goes if the caller can hold a cache entry.
    pub(crate) pin: crate::pinned::Slot,
}

/// The first page of a frame.
#[derive(Debug)]
pub(crate) struct HeldFrame {
    /// The frame's place in its table's file.
    pub at: u64,
    pub head: Head,
    pub page: Arc<CachedPage>,
}

/// Pages `[first, end)` of the file, as read (not verified).
#[derive(Debug)]
struct Window {
    buf: AlignedBuf,
    first: u32,
    end: u32,
}

/// The keys of a `multi_get` that one table is asked for after the current one:
/// `rest` holds, per key and in key order, its index into `keys` and `hashes`
/// (as the second number).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Ahead<'k> {
    pub keys: &'k [&'k [u8]],
    pub hashes: &'k [u64],
    pub rest: &'k [(usize, usize)],
    pub snapshot: Seq,
}

impl<'k> ReadScratch<'k> {
    pub(crate) fn new() -> ReadScratch<'k> {
        ReadScratch::default()
    }

    /// The keys asked for after the next one resolved. Not set once a joined
    /// read failed ([`ReadScratch::fill_window`]).
    #[inline]
    pub(crate) fn set_ahead(&mut self, ahead: Ahead<'k>) {
        if !self.join_failed {
            self.ahead = Some(ahead);
        }
    }

    #[inline]
    pub(crate) fn ahead(&self) -> Option<Ahead<'k>> {
        self.ahead
    }

    /// Whether the window holds pages `[first, end)`.
    #[inline]
    pub(crate) fn holds(&self, first: u32, end: u32) -> bool {
        self.window
            .as_ref()
            .is_some_and(|w| w.first <= first && end <= w.end)
    }

    /// One past the window's last page, 0 with no window.
    pub(crate) fn window_end(&self) -> u32 {
        self.window.as_ref().map_or(0, |w| w.end)
    }

    /// Bytes of pages `[first, first + pages)`, which the window holds
    /// ([`ReadScratch::holds`]).
    fn in_window(&self, first: u32, pages: usize) -> Result<&[PageBuf]> {
        self.window
            .as_ref()
            .and_then(|w| {
                let at = first.checked_sub(w.first)? as usize;
                w.buf.as_chunks::<PAGE_SIZE>().0.get(at..at + pages)
            })
            .ok_or_else(|| corrupt("a page outside the joined read"))
    }

    /// Before a read of pages `[start, end)` of `file` for one key of a
    /// `multi_get`: adds the pages the call's next keys need while they start at
    /// most [`JOIN_GAP_PAGES`] pages past the read and it stays within
    /// [`MAX_JOINED_FRAME_PAGES`], and, if it added any, reads them all at
    /// once into the window. `may_contain`: the table's filter. `next_need`: where a key
    /// leads, from memory alone: a page, and the pages a get of it would read
    /// now, if any; `None` ends the search.
    #[inline]
    pub(crate) fn join(
        &mut self,
        file: &dyn ReadableFile,
        (start, end): (u32, u32),
        may_contain: impl Fn(u64) -> bool,
        mut next_need: impl FnMut(&[u8], Seq) -> Option<(u32, Option<(u32, u32)>)>,
    ) {
        let Some(a) = self.ahead else { return };
        if self.holds(start, end) {
            return;
        }
        let (mut lo, mut hi) = (start, end);
        for &(_, i) in a.rest {
            let (Some(&key), Some(&hash)) = (a.keys.get(i), a.hashes.get(i)) else {
                break;
            };
            if !may_contain(hash) {
                continue;
            }
            let Some((page, need)) = next_need(key, a.snapshot) else {
                break;
            };
            // A key that reads nothing ends the search only when its page is
            // already too far.
            let (s, e) = need.unwrap_or((page, page));
            let (l, h) = (lo.min(s), hi.max(e));
            if s > hi.saturating_add(JOIN_GAP_PAGES)
                || lo > e.saturating_add(JOIN_GAP_PAGES)
                || h - l > MAX_JOINED_FRAME_PAGES
            {
                break;
            }
            if need.is_some() {
                (lo, hi) = (l, h);
            }
        }
        if (lo, hi) != (start, end) {
            self.fill_window(file, lo, hi);
        }
    }

    /// Bytes of pages `[first, end)` if the window or the lent pages hold them
    /// all.
    #[inline]
    pub(crate) fn window(&self, first: u32, end: u32) -> Option<&[PageBuf]> {
        if let Some((at, all)) = self.lent
            && let Some(from) = first.checked_sub(at)
            && let Some(b) = all.get(from as usize..end.saturating_sub(at) as usize)
        {
            return Some(b);
        }
        let pages = end.checked_sub(first)? as usize;
        self.holds(first, end)
            .then(|| self.in_window(first, pages).ok())?
    }

    /// Reads pages `[first, end)` (at most [`MAX_READ_PAGES`]) in one read
    /// into the window. If that fails, no window is left and no other read is
    /// joined: each key then reads its own pages and meets its own error.
    pub(crate) fn fill_window(&mut self, file: &dyn ReadableFile, first: u32, end: u32) {
        let pages = end.saturating_sub(first) as usize;
        let old = self.window.take().map(|w| w.buf);
        if pages == 0 || pages > MAX_READ_PAGES {
            self.buf = self.buf.take().or(old);
            return;
        }
        let len = pages * PAGE_SIZE;
        let read = old
            .map_or_else(|| self.take_buf(len), |b| sized(Some(b), len))
            .and_then(|mut buf| {
                file.read_exact_at(u64::from(first) * PAGE_SIZE as u64, &mut buf[..len])?;
                Ok(buf)
            });
        match read {
            Ok(buf) => {
                self.window = Some(Window { buf, first, end });
            }
            Err(_) => {
                self.join_failed = true;
                self.ahead = None;
            }
        }
    }

    /// The buffer for the key block of a frame: the thread's on the first use.
    pub(crate) fn take_keys(&mut self) -> Vec<u8> {
        let own = std::mem::take(&mut self.keys);
        if own.capacity() > 0 {
            return own;
        }
        KEYS.with(Cell::take)
    }

    /// The scratch's buffer (the thread's on the first use), at least `len`
    /// bytes long.
    fn take_buf(&mut self, len: usize) -> Result<AlignedBuf> {
        if !self.taken {
            self.taken = true;
            if self.buf.is_none() {
                self.buf = SCRATCH.with(Cell::take);
            }
        }
        sized(self.buf.take(), len)
    }

    /// Reads logical page `page` of `file` straight into a cache
    /// frame: the thread's newest spare, else a new one. The frame is 4
    /// KiB-aligned, so the uncached `StdFs` reads into it with one OS read and
    /// no copy. The frame comes back with no layout; the caller verifies it in
    /// place, then admits it or, if it fails, [`recycle`]s it. A failed read
    /// recycles it here. The frame comes through `arena`, the cache's (see
    /// [`take_frame`]).
    ///
    /// With the arena's staging slots, the page is read into a claimed slot
    /// (packed with the other readers' in the same VM pages) and copied into
    /// the frame; the slot is freed before this returns, whether the read
    /// failed or not. With every slot held, or no slots, the read goes
    /// straight into the frame.
    pub(crate) fn read_frame(
        &mut self,
        file: &dyn ReadableFile,
        page: u32,
        arena: Option<&FrameArena>,
    ) -> Result<Arc<CachedPage>> {
        let (mut f, _) = take_frame(arena);
        // Unique (a spare, or new), so this never copies.
        let m = Arc::make_mut(&mut f);
        m.clear_meta();
        if let Some([b]) = self.window(page, page.saturating_add(1)) {
            m.frame_mut().copy_from_slice(b);
            return Ok(f);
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
            Ok(()) => Ok(f),
            Err(e) => {
                recycle(f);
                Err(e.into())
            }
        }
    }
}

/// `buf` if it holds `len` bytes, else a new buffer.
fn sized(buf: Option<AlignedBuf>, len: usize) -> Result<AlignedBuf> {
    match buf {
        Some(b) if b.len() >= len => Ok(b),
        // One allocation, not zeroed by the allocator: `finish(0)` sets
        // its bytes to 0 once. The old buffer is dropped.
        _ => Ok(
            AlignedBuf::for_read(len.max(SCRATCH_MIN_PAGES * PAGE_SIZE), PAGE_SIZE)?.finish(0)?,
        ),
    }
}

impl Drop for ReadScratch<'_> {
    fn drop(&mut self) {
        // The thread keeps one buffer: the larger.
        let window = self.window.take().map(|w| w.buf);
        let keep = match (self.buf.take(), window) {
            (Some(a), Some(b)) => Some(if a.len() >= b.len() { a } else { b }),
            (a, b) => a.or(b),
        };
        if let Some(b) = keep {
            let _ = SCRATCH.try_with(|s| s.set(Some(b)));
        }
        if self.keys.capacity() > 0 {
            let _ = KEYS.try_with(|k| k.set(std::mem::take(&mut self.keys)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame with its blocks unpacked is freed, never kept to read into.
    #[test]
    fn a_long_frame_is_no_spare() {
        std::thread::spawn(|| {
            recycle(CachedPage::blank());
            assert_eq!(spares(), 1);
            let long = CachedPage::in_frame(PageFrame::long(&[7; 9_000]));
            // What the allocator gave, the handle, and the table places of a page for
            // each page beyond the first.
            let beyond = long.frame().held() as u64 - 4_096;
            assert!(beyond >= 9_216 - 4_096);
            let page = crate::cache::PAGE_CHARGE;
            let places = beyond * crate::cache::ENTRY_OVERHEAD / page;
            assert_eq!(long.charge(), page + beyond + places);
            recycle(long);
            assert_eq!(spares(), 1, "a long frame was kept");
        })
        .join()
        .unwrap();
    }

    /// A page another holder shares is never kept as a spare; a unique one is,
    /// up to `SPARE_PAGES`; `take_frame` hands back the newest spare, then new
    /// frames.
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

    /// An arena frame is never one of a thread's spares (it would keep a
    /// closed store's whole arena alive): `recycle` gives it back to its
    /// arena, `recycle_into` keeps it in that arena's pool, which `take_frame`
    /// reuses first and which goes with the arena. A frame of another arena is
    /// not pooled. The arena hands out its own frames, then boxed ones counted
    /// as fallbacks once exhausted.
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
}
