//! What the block cache holds of a table, and what a table held as a shell keeps.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use gluon_simd::Kernels;
use gluon_sys::PageFrame;

use super::pages::{PAGE_SIZE, PageBuf};
use crate::cache::{ENTRY_OVERHEAD, PAGE_CHARGE, Priority};
use crate::page::{IndexPageView, ViewMeta};
use crate::pipeline::point::{FrameArena, take_frame};
use crate::planted::{Canary, planted};

/// The class of a metadata page a table held as a shell reads through the
/// cache. Only the engine's cache views hold metadata pages
/// ([`ReadCache::get_meta`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetaClass {
    /// An index page, cached with the layout its verification derived.
    Index,
    /// A filter page (`GF2`), cached with no layout.
    Filter,
}

impl MetaClass {
    /// The class's code in a cache key (`page << 2 | code`).
    #[inline]
    pub(crate) fn code(self) -> u64 {
        match self {
            MetaClass::Index => 2,
            MetaClass::Filter => 3,
        }
    }
}

/// A verified page as a [`ReadCache`] holds it: its bytes, in a 4 KiB
/// frame of their own, and, for an index page, the layout its verification
/// derived, so a hit reads no header and derives nothing. Only a table
/// reader makes one, after verifying the page.
///
/// A single-page miss reads straight into the frame it admits, verifies it
/// there, and admits that frame; frames the cache evicts, or did not keep, go
/// back to the reading thread as spares ([`crate::pipeline::SPARE_PAGES`])
/// when no one else holds them. The handle is the layout (40 bytes, its
/// `Option` niche-packed) and the frame's 8-byte pointer: `PAGE_CHARGE` is the
/// frame, the handle and the `Arc`'s two counts.
///
/// The frame (one page, aligned to 4 KiB, so that the uncached `StdFs` reads a
/// page straight into it: one OS read, no bounce buffer, no copy) is a
/// [`PageFrame`]: a frame of the cache's wired frame arena (`FrameArena`), or
/// a boxed frame of its own (no arena, or the arena's fallback). A clone's
/// frame is boxed.
#[derive(Clone)]
pub struct CachedPage {
    pub(crate) meta: Option<ViewMeta>,
    frame: PageFrame,
}

impl CachedPage {
    /// A new, zeroed, boxed frame with no layout: two allocations, the
    /// `Arc` and the frame, of `PAGE_CHARGE` bytes together.
    #[inline(never)]
    pub(crate) fn blank() -> Arc<CachedPage> {
        CachedPage::in_frame(PageFrame::zeroed())
    }

    /// `frame`, its bytes as they are, with no layout.
    #[inline]
    pub(crate) fn in_frame(frame: PageFrame) -> Arc<CachedPage> {
        Arc::new(CachedPage { meta: None, frame })
    }

    /// Bytes it holds, as `PAGE_CHARGE` counts a page's, and its share of the cache's
    /// tables beyond that of one entry.
    ///
    /// The tables are made at once for the pages that fit in the cache, and each
    /// entry is charged [`ENTRY_OVERHEAD`] for them. A cache full of longer entries
    /// has fewer of them beside the same tables, so an entry of two pages is charged
    /// for the places of two.
    #[inline]
    pub(crate) fn charge(&self) -> u64 {
        CachedPage::charge_of(self.frame.held())
    }

    /// The charge of an entry whose frame holds `bytes`.
    #[inline]
    pub(crate) fn charge_of(bytes: usize) -> u64 {
        let held = PAGE_CHARGE - PAGE_SIZE as u64 + bytes as u64;
        held + held.saturating_sub(PAGE_CHARGE) * ENTRY_OVERHEAD / PAGE_CHARGE
    }

    /// The page's frame (whose arena it came from).
    #[inline]
    pub(crate) fn frame(&self) -> &PageFrame {
        &self.frame
    }

    /// A page of `bytes` with `meta`, copied into a frame (a spare of this
    /// thread's, else a new one): a shell's load and demotion, which copy a
    /// shell's root once, at load.
    pub(crate) fn filled(meta: Option<ViewMeta>, bytes: &PageBuf) -> Arc<CachedPage> {
        let (mut p, _) = take_frame(None);
        let m = Arc::make_mut(&mut p);
        m.meta = meta;
        m.frame.copy_from_slice(bytes);
        p
    }

    /// Clears the layout (a frame about to be read into).
    #[inline]
    pub(crate) fn clear_meta(&mut self) {
        self.meta = None;
    }

    /// An entry of the cache that is no page: `bytes`, in a frame of their
    /// length.
    pub(crate) fn entry(bytes: &[u8]) -> Arc<CachedPage> {
        CachedPage::in_frame(PageFrame::long(bytes))
    }

    /// All its bytes: a page's, or an entry's.
    #[inline]
    pub(crate) fn all(&self) -> &[u8] {
        self.frame.all()
    }

    /// The frame's bytes, to read into.
    #[inline]
    pub(crate) fn frame_mut(&mut self) -> &mut PageBuf {
        &mut self.frame
    }

    /// The page's 4,096 bytes.
    #[inline]
    pub fn bytes(&self) -> &PageBuf {
        &self.frame
    }

    /// An index page with its layout, read in place.
    pub(crate) fn view(&self, kernels: &'static Kernels) -> Option<IndexPageView<'_>> {
        self.meta
            .map(|m| IndexPageView::attach(self.bytes(), kernels, m))
    }
}

impl std::fmt::Debug for CachedPage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedPage")
            .field("parsed", &self.meta.is_some())
            .finish_non_exhaustive()
    }
}

/// What a cache holds unpacked of a table, by its place in the table's
/// file: a value block with the keys of its rows, a piece of an end value, or the keys
/// of a frame alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockId(u64);

impl BlockId {
    /// Value block `no` (at most 15) of the frame whose first page is `page`.
    #[inline]
    pub(crate) fn entry(page: u32, no: usize) -> BlockId {
        BlockId(1 << 62 | u64::from(page) << 4 | no as u64 & 15)
    }

    /// Piece `no` (at most 4,095) of the end value of the frame whose first page is
    /// `page`.
    #[inline]
    pub(crate) fn piece(page: u32, no: usize) -> BlockId {
        BlockId(1 << 63 | u64::from(page) << 12 | no as u64 & 4095)
    }

    /// The end value of the frame whose first page is `page`, whole, if it has more
    /// than one piece.
    #[inline]
    pub(crate) fn whole(page: u32) -> BlockId {
        BlockId(3 << 62 | u64::from(page))
    }

    /// The keys of all rows of the frame whose first page is `page`, without values.
    #[inline]
    pub(crate) fn keys(page: u32) -> BlockId {
        BlockId(3 << 62 | 1 << 32 | u64::from(page))
    }

    /// The second word of its key in the block cache. A page's is below 2^34.
    #[inline]
    pub(crate) fn key(self) -> u64 {
        self.0
    }
}

/// The page cache a table reads through: verified pages, shared as
/// `Arc`s (the shape of the engine's `BlockCache`, whose `get` returns a
/// handle). It holds a shell's metadata pages, keyed by object, logical page and
/// class, and unpacked blocks, keyed by object and [`BlockId`]. The table verifies
/// what it inserts, and trusts what it gets: an implementation must return only
/// what the table inserted for that key.
/// It may evict at any time; the table then reads and verifies again.
pub trait ReadCache {
    /// The frame arena the cache's pages are read or copied into
    /// (`FrameArena`); `None` (the default): boxed frames.
    #[inline]
    fn frames(&self) -> Option<&FrameArena> {
        None
    }

    /// Metadata page `page` of class `class` of a table held as a shell, if
    /// the cache holds it. The default holds none (a cache that is not the
    /// engine's: every shell read misses).
    #[inline]
    fn get_meta(&mut self, object_id: u64, page: u32, class: MetaClass) -> Option<Arc<CachedPage>> {
        let _ = (object_id, page, class);
        None
    }

    /// Admits a shell's metadata page as `priority`, returning a page the
    /// insert evicted or did not keep, so the reading thread can reuse its
    /// frame when no one else holds it. The default keeps nothing and hands `value` back.
    #[inline]
    fn insert_meta(
        &mut self,
        object_id: u64,
        page: u32,
        class: MetaClass,
        value: Arc<CachedPage>,
        priority: Priority,
    ) -> Option<Arc<CachedPage>> {
        let _ = (object_id, page, class, priority);
        Some(value)
    }

    /// Whether the cache keeps unpacked blocks ([`ReadCache::insert_block`]). If
    /// not, a reader unpacks straight into the caller's buffer.
    #[inline]
    fn keeps_blocks(&self) -> bool {
        false
    }

    /// An unpacked block of a frame table, if the cache holds it.
    #[inline]
    fn get_block(&mut self, object_id: u64, id: BlockId) -> Option<Arc<CachedPage>> {
        self.get_block_at(object_id, id, 0, 0)
    }

    /// [`ReadCache::get_block`] by a reader that will next touch the block's
    /// bytes `[from, from + len)`: a cache that can may start fetching them
    /// before the handle arrives. A hint only.
    #[inline]
    fn get_block_at(
        &mut self,
        object_id: u64,
        id: BlockId,
        from: usize,
        len: usize,
    ) -> Option<Arc<CachedPage>> {
        let _ = (object_id, id, from, len);
        None
    }

    /// [`ReadCache::get_block`] by a reader that only plans a read: no hit is
    /// counted.
    #[inline]
    fn peek_block(&mut self, object_id: u64, id: BlockId) -> Option<Arc<CachedPage>> {
        let _ = (object_id, id);
        None
    }

    /// Whether a long value of `len` bytes is worth its place, asked before its
    /// entry is made.
    #[inline]
    fn earns(&mut self, object_id: u64, id: BlockId, len: usize) -> bool {
        let _ = (object_id, id, len);
        true
    }

    /// Admits an unpacked block, returning a page the insert evicted or did not
    /// keep, as [`ReadCache::insert_meta`].
    #[inline]
    fn insert_block(
        &mut self,
        object_id: u64,
        id: BlockId,
        value: Arc<CachedPage>,
    ) -> Option<Arc<CachedPage>> {
        let _ = (object_id, id);
        Some(value)
    }
}

/// A [`ReadCache`] that holds nothing. A test hook: only a `Table` that is read
/// without a store uses it. A store without a block cache reads through
/// `cache::CacheRef`.
pub(crate) struct NoCache;

impl ReadCache for NoCache {}

/// How a shell's metadata pages are admitted: `Meta`.
#[inline]
pub(crate) fn meta_priority() -> Priority {
    if planted(Canary::MetaAdmittedNormal) {
        Priority::Normal
    } else {
        Priority::Meta
    }
}

/// What a table held as a shell keeps besides its footer: the root index page,
/// verified once at load (its frame, with the layout its verification
/// derived), and the table cache's counters of metadata page reads and hits.
#[derive(Debug)]
pub(crate) struct Shell {
    /// `None` on an entry-free table, which has no index.
    pub(crate) root: Option<Arc<CachedPage>>,
    pub(crate) stats: Arc<MetaPageStats>,
    /// The charge the table would take Full (`TableCharge::wanted`): its
    /// exact Full charge once a region read learned it (a demotion, a load
    /// or a promotion that read the region but did not keep it), else the
    /// estimate that the load decided on.
    wanted: std::sync::atomic::AtomicU64,
    /// A promotion of this shell failed (its region did not read or verify);
    /// it is not tried again, and the shell reads paged.
    promote_failed: std::sync::atomic::AtomicBool,
}

impl Shell {
    pub(crate) fn new(
        root: Option<Arc<CachedPage>>,
        stats: Arc<MetaPageStats>,
        wanted: u64,
    ) -> Shell {
        Shell {
            root,
            stats,
            wanted: std::sync::atomic::AtomicU64::new(wanted),
            promote_failed: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// The root index page; `None` for a table without entries.
    pub(crate) fn root(&self) -> Option<&Arc<CachedPage>> {
        self.root.as_ref()
    }

    pub(crate) fn stats(&self) -> &MetaPageStats {
        &self.stats
    }

    /// The charge the table would take Full.
    pub(crate) fn wanted(&self) -> u64 {
        self.wanted.load(AtomicOrdering::Relaxed)
    }

    /// Records the exact Full charge a region read learned, so a later
    /// promotion is judged by it rather than by the estimate.
    pub(crate) fn set_wanted(&self, bytes: u64) {
        self.wanted.store(bytes, AtomicOrdering::Relaxed);
    }

    /// Whether a promotion of this shell failed.
    pub(crate) fn promote_failed(&self) -> bool {
        self.promote_failed.load(AtomicOrdering::Relaxed)
    }

    /// Records that a promotion of this shell failed.
    pub(crate) fn set_promote_failed(&self) {
        self.promote_failed.store(true, AtomicOrdering::Relaxed);
    }
}

/// A store's counters of the index and filter pages its shells read from a
/// file (a cache miss) and found in the cache. Relaxed atomics, exact.
#[derive(Debug, Default)]
pub(crate) struct MetaPageStats {
    pub(crate) reads: AtomicU64,
    pub(crate) hits: AtomicU64,
}
