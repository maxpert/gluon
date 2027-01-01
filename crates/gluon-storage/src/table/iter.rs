//! An iterator over one table, forward and in reverse, for scans and
//! `Db::iter`. It gives every version of every key; the merge in `crate::iter` resolves them.
//!
//! It finds its frames in the index, in memory or, on a shell, a page of level 0
//! at a time. The rows come from a cached entry if the cache has it, else from the
//! frame. Without a cache nothing is unpacked before its value is asked for. With one,
//! every block of a frame that was read is unpacked and kept when a walk forward comes to
//! it, asked for or not: a block that is not there makes the next walk read the frame
//! again, and of a block whose rows newer ones replace, no value is ever asked for.
//! No block in front of the one that is needed is unpacked with it. A walk in reverse
//! steps onto the row before its last one only to see that the last one is decided. So it
//! unpacks a block when a value of it is asked for or when it goes on past its first row.
//! A place that only the block in front can tell is found in the frame, which is read; if
//! the block behind that place was in the cache, the one in front was all that was missing,
//! and it is unpacked and kept. In the same way a seek in reverse to a place in front of a
//! block keeps that block, if the cache has the one before the place.
//! A range whose values are lent goes from entry to entry as long as the cache has
//! them ([`TableIter::lend`], backwards [`TableIter::lend_back`]), and so does a
//! walk over keys alone ([`TableIter::keys_ahead`]). Such a walk leaves the keys of the
//! frames it reads in the cache, and unpacks no value.
//!
//! **Reads.** Sizes are bytes of the file, never frames or rows. A read starts and
//! ends with a whole frame, and takes its end value, which lies between it and the
//! next, in the same run.
//!
//! - Forward it takes the frames up to the one in which a row limit is reached or
//!   the upper bound lies. Without either it takes one page, then twice as much
//!   each time, up to [`MOST`].
//! - In reverse it ends with the frame that is needed, and stops at the one that
//!   holds the lower bound. The first takes 3 pages.
//! - What is not needed between two frames (cached frames; end values, if only keys
//!   are wanted) is read with them if it has at most [`JOIN_GAP_PAGES`] pages.
//! - A merge takes everything, in reads of the size it is given.
//! - An end value that does not fit in a read with its frame, or that comes after a
//!   cached entry, is read alone, and only if it is asked for.

use std::cell::{OnceCell, RefCell};
use std::cmp::Ordering;
use std::ops::Range;
use std::sync::Arc;

use gluon_simd::Kernels;

use crate::cache::{CacheRef, Pages as BlockCache};
use crate::db::RangeBuf;
use crate::error::{Error, Result};
use crate::frame::key_block::{BlockAt, KeyBlock, RowInfo, Shape};
use crate::frame::value::is_cut;
use crate::iter::{self, Gone, Lazy, Rows, Val};
use crate::key::{Kind, MAX_SEQ, Seq, key_hash};
use crate::page::{IndexPageView, PAGE_SIZE};
use crate::pinned::{PinnedRows, Slot};
use crate::pipeline::point::{JOIN_GAP_PAGES, ReadScratch};
use crate::planted::{Canary, planted};
use crate::table_base::cached::{BlockId, CachedPage, MetaClass, ReadCache};
use crate::table_base::pages::in_table;
use crate::table_base::scan::{BoundKey, READAHEAD_PAGES, ReadAhead};
use crate::table_cache::LoadedTable;

use super::index::{FrameAt, Near, frame_of, starts_of};
use super::read::{Ask, BLOCKS_KEPT, End, Pages, Reader, SEARCHED, Via, unpack_block};
use super::{Table, corrupt};

const PAGE: u64 = PAGE_SIZE as u64;
/// Pages of the first read in reverse.
const FIRST_BACK: u32 = 3;

/// The most pages of one read.
const MOST: u32 = READAHEAD_PAGES as u32;

/// The most entries of the cache that a range asks for before it looks at the first.
const AHEAD: usize = 8;

/// The most entries of the cache that one source of a merge asks for before it comes to
/// them.
const COMING: usize = 4;

/// An entry that the cache holds: the number of its frame, of its block, and it.
type Entry = (u32, usize, Arc<CachedPage>);

/// A block whose rows a caller holds: its id, its entry, and where its value bytes
/// start.
type Lent = (BlockId, Arc<CachedPage>, usize);

/// How a source reads its tables.
#[derive(Debug, Clone)]
pub(crate) struct How<'a> {
    /// Values are not asked for.
    pub keys_only: bool,
    /// The most entries a scan asks for.
    pub limit: Option<usize>,
    /// The reader's lower bound: rows before it are not wanted.
    pub lower: Option<BoundKey<'a>>,
    /// The reader's upper bound, exclusive.
    pub upper: Option<BoundKey<'a>>,
    /// The widest range, in pages, that the first read takes at once.
    /// `u64::MAX`: the reader reads up to its bound.
    pub widest: u64,
    /// The pages of every read, for a reader that takes all of the table (a merge).
    /// `None`: reads grow.
    pub pace: Option<u32>,
}

/// The buffers that go from one table to the next.
#[derive(Debug, Default)]
pub(crate) struct Bufs {
    own: RefCell<Own>,
    /// The key block of the current frame, unpacked.
    keys: Vec<u8>,
    /// The value block of the current row, unpacked.
    block: Lazy,
    /// The key at the edge of the part that was left.
    edge: Vec<u8>,
    key: Vec<u8>,
    starts: Vec<u64>,
}

/// The buffers of the end values that are read alone.
#[derive(Debug, Default)]
struct Own {
    reader: Reader,
    key: Vec<u8>,
}

/// The part that holds the current row: a frame, or a cached entry of it.
#[derive(Debug)]
struct Open {
    /// The number of the frame in the table, or on a shell in the index page.
    no: u32,
    /// Its place in the file.
    at: u64,
    /// The page behind it and its end value.
    end: u32,
    shape: Shape,
    /// The entry, the number of its block, and where its value bytes start; else
    /// the frame's first page is in the span and its key block in `Bufs::keys`.
    cached: Option<(Arc<CachedPage>, usize, usize)>,
}

impl Open {
    /// The frame's first page.
    fn page(&self) -> u32 {
        // The index bounds it.
        (self.at / PAGE) as u32
    }

    fn block(&self) -> Option<usize> {
        self.cached.as_ref().map(|c| c.1)
    }
}

/// A shell's index page of level 0.
#[derive(Debug)]
struct Leaf {
    page: Arc<CachedPage>,
    /// The place of each frame, then the start of the page in which the frame
    /// after the last one starts.
    starts: Vec<u64>,
}

/// Which end value of a table: what a reader keeps of one that it passed.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EndPlace {
    /// Its frame, as in [`Open`].
    no: u32,
    at: u64,
    seq: Seq,
    raw: u32,
}

impl EndPlace {
    /// Bytes of the value.
    pub(crate) fn len(&self) -> usize {
        self.raw as usize
    }

    /// The most bytes of pages that a read of it alone holds.
    pub(crate) fn read_bytes(&self) -> usize {
        // It may start and end within a page.
        (self.len().div_ceil(PAGE_SIZE) + 2) * PAGE_SIZE
    }
}

/// The end value of an iterator's current row, not read yet.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EndAt<'s> {
    it: &'s TableIter<'s>,
    place: EndPlace,
}

impl<'s> EndAt<'s> {
    pub(crate) fn place(&self) -> EndPlace {
        self.place
    }

    pub(crate) fn table(&self) -> &'s Arc<LoadedTable> {
        &self.it.table
    }

    /// Appends the value to `out`. After an error `out` may hold a part of it.
    pub(crate) fn append_to(&self, out: &mut Vec<u8>) -> Result<()> {
        self.it.read_end(&self.place, None, &mut Slot::Off, out)
    }

    /// Leaves the value in `slot`, or appends it to `out` if no entry holds it.
    pub(crate) fn pin_to(&self, slot: &mut Slot, out: &mut Vec<u8>) -> Result<()> {
        self.it.read_end(&self.place, None, slot, out)
    }

    /// Appends the bytes `range` of the value to `out`, as far as it has them.
    pub(crate) fn append_part(&self, range: Range<usize>, out: &mut Vec<u8>) -> Result<()> {
        self.it
            .read_end_part(&self.place, None, range, &mut Slot::Off, out)
    }
}

/// See the notes at the top.
#[derive(Debug)]
pub(crate) struct TableIter<'a> {
    table: Arc<LoadedTable>,
    cache: CacheRef<'a>,
    keys_only: bool,
    limit: Option<u64>,
    lower: Option<BoundKey<'a>>,
    upper: Option<BoundKey<'a>>,
    /// The reader goes up to its bound.
    whole: bool,
    /// [`How::pace`].
    pace: Option<u32>,
    /// The widest range, in pages, that the next read takes at once.
    widest: u32,
    /// The frame that holds the lower bound, or the first one. Once looked up; on
    /// a shell, of the index page.
    first: Option<u32>,
    /// The last frame below the bound, and whether the bound is in it; else all
    /// frames are below it. Once looked up; on a shell, of the index page.
    last: Option<(u32, bool)>,
    near: Near,
    leaf: Option<Leaf>,
    open: Option<Open>,
    /// Past the end, or after an error: nothing until the next seek.
    done: bool,
    /// Moved by a reverse call.
    rev: bool,
    /// The next row forward.
    pos: usize,
    /// The current row.
    row: usize,
    /// The first row of the part at or past the upper bound.
    stop: usize,
    /// The block of the current row, with the place of row `offset_of`.
    block: BlockAt,
    offset_of: usize,
    /// Of the row whose key is `Bufs::edge`: its sequence number, and whether the
    /// row before it in its frame has the same key.
    edge: (Seq, bool),
    /// Pages of the next read without a limit.
    ra: u32,
    yielded: u64,
    /// More rows than the limit were asked for.
    spent: bool,
    span: Pages,
    /// The entry of the current block, if the part is a frame that was read and the block is
    /// unpacked. The cache may not keep it, and all its rows are to hold the same one.
    lent: OnceCell<Lent>,
    /// Entries that a range comes to next, so that their memory is on its way while the
    /// rows before them are taken; and one that [`TableIter::step_entry`] did not take.
    coming: [Option<Entry>; COMING + 1],
    /// The place among the caller's blocks of the last one lent.
    place: usize,
    bufs: Box<Bufs>,
}

/// No block: no row is in it.
const NO_BLOCK: BlockAt = BlockAt {
    no: 0,
    rows: 0..0,
    at: 0,
    stored: 0,
    raw: 0,
    offset: 0,
};

/// The rows of `kb`, of frame `no`, below the bound `upper` ([`TableIter::upper_in`]).
#[inline]
fn rows_below(kb: &KeyBlock<'_>, no: u32, upper: Option<(u32, &[u8])>, k: &Kernels) -> usize {
    match upper {
        Some((l, u)) if l == no => kb.lower_bound(u, k),
        _ => kb.rows(),
    }
}

impl<'a> TableIter<'a> {
    /// An iterator over `table`, through `pages` if given,
    /// before its first entry. `ra`: what the source's table before left.
    pub(crate) fn new(
        table: Arc<LoadedTable>,
        pages: Option<&'a BlockCache>,
        how: How<'a>,
        ra: ReadAhead,
    ) -> TableIter<'a> {
        let whole = how.widest == u64::MAX;
        let mut bufs = ra.frames.unwrap_or_default();
        bufs.own.get_mut().reader.clear();
        let mut it = TableIter {
            table,
            cache: CacheRef::scan(pages),
            keys_only: how.keys_only,
            limit: how.limit.map(|l| l as u64),
            lower: how.lower,
            upper: how.upper,
            whole,
            pace: how.pace,
            // A walk that goes on keeps its size.
            widest: if whole || ra.pages.is_some() {
                0
            } else {
                how.widest as u32
            },
            first: None,
            last: None,
            near: Near::default(),
            leaf: None,
            open: None,
            done: false,
            rev: false,
            pos: 0,
            row: 0,
            stop: 0,
            block: NO_BLOCK,
            offset_of: 0,
            edge: (0, false),
            ra: ra.pages.map_or(1, |g| g.clamp(1, READAHEAD_PAGES) as u32),
            yielded: ra.yielded,
            spent: ra.spent,
            span: Pages::default(),
            lent: OnceCell::new(),
            coming: Default::default(),
            place: usize::MAX,
            bufs,
        };
        it.span.buf = ra.buf;
        it
    }

    /// An iterator that only reads end values whose places are known.
    pub(crate) fn over(table: &Arc<LoadedTable>, pages: Option<&'a BlockCache>) -> TableIter<'a> {
        let how = How {
            keys_only: false,
            limit: None,
            lower: None,
            upper: None,
            widest: 0,
            pace: None,
        };
        TableIter::new(Arc::clone(table), pages, how, ReadAhead::default())
    }

    /// The buffers and the size of the next read, for the source's next table.
    pub(crate) fn take_read_ahead(&mut self) -> ReadAhead {
        self.end();
        self.span.forget();
        if let Some(l) = self.leaf.take() {
            self.bufs.starts = l.starts;
        }
        ReadAhead {
            buf: self.span.buf.take(),
            pages: Some(self.ra.into()),
            yielded: self.yielded,
            spent: self.spent,
            frames: Some(std::mem::take(&mut self.bufs)),
        }
    }

    /// The next read starts small again (a turn).
    pub(crate) fn restart_read_ahead(&mut self) {
        self.ra = 1;
    }

    pub(crate) fn table(&self) -> &Arc<LoadedTable> {
        &self.table
    }

    /// Bytes the iterator holds.
    pub(crate) fn held_bytes(&self) -> usize {
        let b = &*self.bufs;
        let own = b.own.borrow();
        let starts = self.leaf.as_ref().map_or(&b.starts, |l| &l.starts);
        size_of::<Self>()
            + size_of::<Bufs>()
            + self.span.held()
            + own.reader.held()
            + own.key.capacity()
            + b.block.room
            + b.keys.capacity()
            + b.edge.capacity()
            + b.key.capacity()
            + starts.capacity() * size_of::<u64>()
            + self.leaf_bytes()
            + self.entry_bytes()
    }

    /// Bytes of the index page in hand, as [`TableIter::entry_bytes`] counts entries: the
    /// cache may have dropped it. Not of the root, which the table itself holds.
    fn leaf_bytes(&self) -> usize {
        let Some(l) = &self.leaf else {
            return 0;
        };
        let root = self.t().shell.as_deref().and_then(|sh| sh.root());
        if root.is_some_and(|r| Arc::ptr_eq(r, &l.page)) {
            return 0;
        }
        l.page.all().len()
    }

    /// Bytes of the cache entries it holds, each once: the current part, or the entry of
    /// the current block, and those that come next. The cache may have dropped them. A
    /// block that is not unpacked yet counts as if it were, at most: it is asked for
    /// between two steps.
    fn entry_bytes(&self) -> usize {
        let part = match &self.open {
            Some(Open {
                cached: Some((p, ..)),
                ..
            }) => p.all().len(),
            Some(_) if self.cache.is_some() && !self.block.rows.is_empty() => {
                let most = self.block.raw + self.bufs.keys.len();
                self.lent.get().map_or(most, |l| l.1.all().len())
            }
            _ => 0,
        };
        let coming = self.coming.iter().flatten();
        part + coming.map(|e| e.2.all().len()).sum::<usize>()
    }

    #[inline]
    fn t(&self) -> &Table {
        self.table.table()
    }

    /// `r`, whose error names the table.
    fn named<T>(&self, r: Result<T>) -> Result<T> {
        r.map_err(|e| self.name(e))
    }

    #[cold]
    fn name(&self, e: Error) -> Error {
        let t = self.t();
        let id = t.footer.object_id;
        let Error::Corruption(what) = &e else {
            return in_table(e, t.file(), id);
        };
        let path = t.file().path();
        let path = path.map_or_else(|| format!("{id:016x}.gtb"), |p| p.display().to_string());
        if what.starts_with(&path) {
            return e;
        }
        Error::corruption(format!("{path}: {what}"))
    }

    /// As [`TableIter::named`]; an error also ends the iteration.
    fn or_end<T>(&mut self, r: Result<T>) -> Result<T> {
        if r.is_err() {
            self.end();
        }
        self.named(r)
    }

    fn end(&mut self) {
        self.open = None;
        self.done = true;
        self.block = NO_BLOCK;
        self.lent = OnceCell::new();
        self.coming = Default::default();
    }

    /// The key block of the current part.
    #[inline]
    fn rows(&self) -> Result<KeyBlock<'_>> {
        let o = self.open()?;
        o.shape.over(match &o.cached {
            Some((p, ..)) => p.all(),
            None => &self.bufs.keys,
        })
    }

    #[inline]
    fn open(&self) -> Result<&Open> {
        self.open
            .as_ref()
            .ok_or_else(|| corrupt("an iterator without a frame"))
    }

    // ───────────────────────────── the index ─────────────────────────────

    /// The first frame that ends at or after `key`; `None` past the last.
    fn find(&mut self, key: &[u8]) -> Result<Option<u32>> {
        let mut near = self.near;
        let t = self.t();
        if t.footer.entries == 0 {
            return Ok(None);
        }
        if t.shell.is_some() {
            return self.descend(|v| v.seek_internal(key, MAX_SEQ));
        }
        let at = t.index.find(key, MAX_SEQ, t.k, &mut near)?;
        let at = at.map(|a| a.no);
        self.near = near;
        Ok(at)
    }

    /// On a shell: the index page of level 0 that `to` leads to, and its entry.
    fn descend(&mut self, to: impl Fn(&IndexPageView<'_>) -> usize) -> Result<Option<u32>> {
        let mut cache = self.cache;
        let t = self.t();
        let sh = t.shell.as_deref();
        let sh = sh.ok_or_else(|| corrupt("a descent on a full table"))?;
        let at = t.shell_leaf(sh, to, &mut cache, &mut ReadScratch::new())?;
        let Some((page, i)) = at else {
            return Ok(None);
        };
        self.hold(page)?;
        Ok(Some(i as u32))
    }

    fn hold(&mut self, page: Arc<CachedPage>) -> Result<()> {
        let mut starts = match self.leaf.take() {
            Some(l) => l.starts,
            None => std::mem::take(&mut self.bufs.starts),
        };
        starts_of(&self.t().view(&page)?, &mut starts);
        self.leaf = Some(Leaf { page, starts });
        (self.first, self.last) = (None, None);
        Ok(())
    }

    // ───────────────────────────── moving ─────────────────────────────

    /// Positions before the first entry whose key is `>= key`.
    pub(crate) fn seek(&mut self, key: &[u8]) -> Result<()> {
        let r = self.seek_to(key, false);
        self.or_end(r)
    }

    /// `keep`: as for [`TableIter::seek_back`].
    fn seek_to(&mut self, key: &[u8], keep: bool) -> Result<()> {
        (self.rev, self.done) = (false, false);
        let Some(no) = self.find(key)? else {
            self.end();
            return Ok(());
        };
        if !keep {
            self.start_reads(no)?;
        }
        self.load_for(no, key)?;
        let kb = self.rows()?;
        let pos = kb.lower_bound(key, self.t().k);
        if let Some(before) = pos.checked_sub(1)
            && self.cache.is_some()
            && !self.keys_only
            && self.open()?.cached.is_none()
            && pos < kb.rows()
            && kb.cmp_key(pos, key).is_ne()
        {
            // `key` may lie between two blocks. Only the one in front can tell, so the
            // frame was read. If the one behind is cached, that was for nothing else.
            let b = kb.block_of(before);
            let behind = BlockId::entry(self.open()?.page(), b.no + 1);
            let id = self.t().footer.object_id;
            if b.rows.end == pos && { self.cache }.peek_block(id, behind).is_some() {
                // One that is damaged says so when a value of it is asked for.
                self.entry_of(&kb, &b).ok();
            }
        }
        self.pos = pos;
        Ok(())
    }

    /// Positions after the last entry whose key is `<= key`, or `< key` without
    /// `incl`; without a key, after the table's last. `keep`: the read size goes
    /// on (a level that comes from its next table).
    pub(crate) fn seek_back(&mut self, key: Option<&[u8]>, incl: bool, keep: bool) -> Result<()> {
        let r = self.seek_back_to(key, incl, keep);
        self.or_end(r)
    }

    fn seek_back_to(&mut self, key: Option<&[u8]>, incl: bool, keep: bool) -> Result<()> {
        (self.rev, self.done) = (true, false);
        let mut at = match key {
            Some(k) => self.find(k)?.map(|no| (no, Some(k))),
            None => None,
        };
        if at.is_none() && self.t().footer.entries > 0 {
            // Every key is below: the last frame.
            let no = match self.t().shell {
                Some(_) => self.descend(|v| v.len() - 1)?,
                None => self.frames().checked_sub(1),
            };
            at = no.map(|no| (no, None));
        }
        let Some((no, key)) = at else {
            self.end();
            return Ok(());
        };
        if self.first()? > no {
            // It ends below the lower bound.
            self.end();
            return Ok(());
        }
        if !keep {
            self.start_reads(no)?;
        }
        let Some(key) = key else {
            self.load(no, Some(self.blocks(no)? - 1), true)?;
            self.pos = self.rows()?.rows();
            return Ok(());
        };
        self.load_for(no, key)?;
        loop {
            let (kb, k) = (self.rows()?, self.t().k);
            let pos = if incl {
                kb.behind(key, k)
            } else {
                kb.lower_bound(key, k)
            };
            // The versions of `key` may go on in the next part.
            let more = incl && pos == kb.rows() && kb.cmp_key(pos - 1, key).is_eq();
            self.pos = pos;
            if !more || !self.beside(true, false)? {
                break;
            }
        }
        self.keep_behind()
    }

    /// After a seek in reverse that read a frame: if it stands in front of a block, only
    /// that block could tell so from the cache. The rows wanted lie before it. If the cache
    /// has the block that they start in, or there is none, the frame was read for nothing
    /// else, and the block is kept for the next seek.
    fn keep_behind(&self) -> Result<()> {
        let o = self.open()?;
        if !self.cache.is_some() || self.keys_only || o.cached.is_some() {
            return Ok(());
        }
        let kb = self.rows()?;
        if self.pos == kb.rows() {
            return Ok(());
        }
        let b = kb.block_of(self.pos);
        if b.rows.start != self.pos {
            return Ok(());
        }
        let held = if b.no > 0 {
            let before = BlockId::entry(o.page(), b.no - 1);
            let id = self.t().footer.object_id;
            { self.cache }.peek_block(id, before).is_some()
        } else {
            self.holds_before(o.no)?
        };
        if held {
            // One that is damaged says so when a value of it is asked for.
            self.entry_of(&kb, &b).ok();
        }
        Ok(())
    }

    /// Whether the cache holds the last block of the frame before frame `no`, or there is
    /// none. Reads nothing: on a shell that frame may be in the index page before the one
    /// in hand, and if the cache lacks that page, the answer is no.
    fn holds_before(&self, no: u32) -> Result<bool> {
        let (mut cache, t) = (self.cache, self.t());
        let id = t.footer.object_id;
        let (page, blocks) = match (no.checked_sub(1), &self.leaf) {
            (Some(no), _) => (self.page(no)?, self.blocks(no)?),
            (None, None) => return Ok(true),
            (None, Some(l)) => {
                // The first frame is on page 0; else a page of level 0 comes before, as in
                // `cross`.
                let v = t.view(&l.page)?;
                if v.aux() == 0 {
                    return Ok(true);
                }
                let Some(p) = cache.get_meta(id, v.page_no() - 1, MetaClass::Index) else {
                    return Ok(false);
                };
                let v = t.view(&p)?;
                let last = frame_of(&t.footer, v, v.len() - 1)?;
                (last.page(), usize::from(last.blocks).max(1))
            }
        };
        let last = BlockId::entry(page, blocks - 1);
        Ok(cache.peek_block(id, last).is_some())
    }

    /// A seek to a frame that is not here starts the read size again.
    fn start_reads(&mut self, no: u32) -> Result<()> {
        let page = self.page(no)?;
        if !self.span.has(page, page + 1) {
            self.restart_read_ahead();
        }
        Ok(())
    }

    /// Steps to the next entry; `false` at the end.
    #[inline]
    pub(crate) fn next(&mut self) -> Result<bool> {
        let left = self
            .open
            .as_ref()
            .is_some_and(|o| self.pos < o.shape.rows());
        if !left {
            let r = self.next_part();
            if !self.or_end(r)? {
                return Ok(false);
            }
        }
        self.row = self.pos;
        self.pos += 1;
        self.yielded = self.yielded.saturating_add(1);
        let r = self.settle(true);
        self.or_end(r)?;
        Ok(true)
    }

    fn next_part(&mut self) -> Result<bool> {
        if self.done {
            return Ok(false);
        }
        if self.open.is_none() {
            // Not positioned yet: the table's first frame. A level that comes from
            // the table before goes on with its read size.
            self.seek_to(&[], true)?;
            return Ok(self.open.is_some());
        }
        if !self.beside(true, true)? {
            self.end();
            return Ok(false);
        }
        Ok(true)
    }

    /// Steps back to the previous entry; `false` before the first.
    #[inline]
    pub(crate) fn prev(&mut self) -> Result<bool> {
        let Some(o) = &self.open else {
            return Ok(false);
        };
        let from_entry = o.cached.is_some();
        if self.pos == self.block.rows.start && !from_entry {
            self.pass_block();
        }
        if self.pos == 0 {
            let r = match self.at_lower() {
                Ok(true) => Ok(false),
                Ok(false) => self.beside(false, true),
                Err(e) => Err(e),
            };
            if !self.or_end(r)? {
                self.end();
                return Ok(false);
            }
        }
        self.pos = self.pos.saturating_sub(1);
        self.row = self.pos;
        // From an entry to a frame that was read: for this block alone.
        let r = self.settle(from_entry);
        self.or_end(r)?;
        Ok(true)
    }

    /// In reverse, at the first row of the current part: whether every row before it lies
    /// below the lower bound. Reads nothing: on a shell, at the first frame of an index
    /// page, the pages above it tell, and if the cache lacks one of them, the answer is no.
    fn at_lower(&mut self) -> Result<bool> {
        if self.lower.is_none() {
            return Ok(false);
        }
        let first = self.first()?;
        let o = self.open()?;
        if (o.no, o.block().unwrap_or(0)) > (first, 0) {
            return Ok(false);
        }
        if first > 0 {
            // The frame before it ends below the bound.
            return Ok(true);
        }
        let t = self.t();
        let (Some(leaf), Some(sh), Some(lower)) = (&self.leaf, &t.shell, &self.lower) else {
            // The first frame of the table.
            return Ok(true);
        };
        let (mut cache, f) = (self.cache, &t.footer);
        let mut page = None;
        for level in (1..f.index_levels).rev() {
            let Some(p) = page.as_ref().or(sh.root()) else {
                return Ok(false);
            };
            let v = t.view(p)?;
            // Where the bound lies, by the last keys of the pages below.
            let no = v
                .aux()
                .checked_add(v.seek_internal(lower.key(), MAX_SEQ) as u32);
            let no = no.ok_or_else(|| corrupt("index: a page out of place"))?;
            if level == 1 {
                return Ok(no == t.view(&leaf.page)?.page_no());
            }
            page = cache.get_meta(f.object_id, no, MetaClass::Index);
            if page.is_none() {
                return Ok(false);
            }
        }
        // The root is the only page.
        Ok(true)
    }

    /// Loads the part after the current one, or the one before, stands at its near
    /// edge, and checks that the rows go on across it. `false`: there is none.
    /// `all`: as for [`TableIter::load`].
    fn beside(&mut self, forward: bool, all: bool) -> Result<bool> {
        let (no, block) = (self.open()?.no, self.open()?.block());
        let mut key = std::mem::take(&mut self.bufs.edge);
        key.clear();
        let kb = self.rows()?;
        let row = if forward { kb.rows() - 1 } else { 0 };
        kb.key_append(row, &mut key);
        let row = kb.row(row);
        self.edge = (row.seq, row.same_key);
        self.bufs.edge = key;

        let within = match block {
            Some(b) if forward => Some(b + 1).filter(|&b| self.blocks(no).is_ok_and(|n| b < n)),
            Some(b) => b.checked_sub(1),
            None => None,
        };
        let next = if within.is_some() {
            no
        } else if forward {
            if no + 1 < self.frames() {
                no + 1
            } else if self.cross(true)? {
                0
            } else {
                return Ok(false);
            }
        } else if let Some(before) = no.checked_sub(1) {
            before
        } else if self.cross(false)? {
            if self.first()? == self.frames() {
                // All of that index page lies below the lower bound. It is already the one in
                // hand, not that of the open frame: the caller must end the iterator, as
                // `prev` does.
                return Ok(false);
            }
            self.frames() - 1
        } else {
            return Ok(false);
        };
        let b = match within {
            Some(b) => b,
            None if forward => 0,
            None => self.blocks(next)? - 1,
        };
        self.load(next, Some(b), all)?;

        let kb = self.rows()?;
        let (from, to) = match self.open()?.block() {
            Some(_) => (0, kb.rows()),
            None if within.is_some() => (kb.first_row(b), kb.first_row(b + 1)),
            None => (0, kb.rows()),
        };
        let ((seq, same), edge) = (self.edge, &self.bufs.edge);
        // The two rows at the edge. Only within a frame does the later one say
        // that it has the key of the earlier.
        let (order, earlier, later, same) = if forward {
            let row = kb.row(from);
            (kb.cmp_key(from, edge), seq, row.seq, row.same_key)
        } else {
            let last = to.checked_sub(1).ok_or_else(|| corrupt("an empty block"))?;
            (
                kb.cmp_key(last, edge).reverse(),
                kb.row(last).seq,
                seq,
                same,
            )
        };
        let ok = match order {
            Ordering::Greater => !same,
            Ordering::Equal => earlier > later && same == within.is_some(),
            Ordering::Less => false,
        };
        if !ok {
            return Err(corrupt(format!(
                "page {}: its rows do not go on from those beside them",
                self.open()?.page()
            )));
        }
        self.pos = if forward {
            from
        } else if planted(Canary::RevIgnoresContPrev) && within.is_none() && order.is_eq() {
            // The planted bug: the key is decided by its versions in the frame just left.
            kb.lower_bound(edge, self.t().k)
        } else {
            to
        };
        Ok(true)
    }

    // ───────────────────────────── the current part ─────────────────────────────

    /// Makes block `b` of frame `no`, if the cache holds it, or else the frame the
    /// current part. `all`: all its rows are wanted, but for the bounds; else the
    /// reader may stop before the last one.
    fn load(&mut self, no: u32, b: Option<usize>, all: bool) -> Result<()> {
        let page = self.page(no)?;
        match &mut self.open {
            // A turn: the part and its unpacked block stay.
            Some(o) if o.page() == page && (o.cached.is_none() || o.block() == b) => o.no = no,
            _ => {
                let held = match b {
                    Some(b) => self.come_to(no, page, b)?.map(|p| (p, b)),
                    None => None,
                };
                self.open_part(no, held, all)?;
            }
        }
        self.bound(no)
    }

    /// Makes the part of frame `no` the current one where the first row at or after
    /// `key` lies, or the one before it.
    fn load_for(&mut self, no: u32, key: &[u8]) -> Result<()> {
        let page = self.page(no)?;
        let here = |o: &Open| o.page() == page && o.cached.is_none();
        if self.open.as_ref().is_some_and(here) {
            return self.load(no, None, false);
        }
        let held = self.held_for(no, page, key)?;
        self.open_part(no, held, false)?;
        self.bound(no)
    }

    fn held(&self, page: u32, b: usize) -> Option<Arc<CachedPage>> {
        let (mut cache, id) = (self.cache, self.t().footer.object_id);
        cache.get_block_at(id, BlockId::entry(page, b), 0, SEARCHED)
    }

    /// [`TableIter::held`] for a walk. A range forward, which most likely goes on, then
    /// asks for the entries after it.
    fn come_to(&mut self, no: u32, page: u32, b: usize) -> Result<Option<Arc<CachedPage>>> {
        let next = |e: &mut Entry| (e.0, e.1) == (no, b);
        let p = match self.coming.iter_mut().find_map(|e| e.take_if(next)) {
            Some(e) => Some(e.2),
            None => self.held(page, b),
        };
        let range = self.limit.is_some() && !self.rev && self.leaf.is_none();
        if range && p.is_some() && self.coming.iter().all(Option::is_none) {
            let last = self.last()?;
            let end = self.end_of(last);
            let mut at = (no, b);
            for i in 0..COMING {
                at = self.behind_entry(at);
                if at.0 >= end {
                    break;
                }
                let Some(p) = self.held(self.page(at.0)?, at.1) else {
                    break;
                };
                self.coming[i] = Some((at.0, at.1, p));
            }
        }
        Ok(p)
    }

    /// The frame behind the last one with rows below the bound. `last`: [`TableIter::last`].
    #[inline]
    fn end_of(&self, last: Option<(u32, bool)>) -> u32 {
        last.map_or(self.frames(), |(l, _)| l + 1)
    }

    /// The frame that the upper bound lies in, if it lies in one, and the bound.
    #[inline]
    fn upper_in(&self, last: Option<(u32, bool)>) -> Option<(u32, &[u8])> {
        match (last, &self.upper) {
            (Some((l, true)), Some(u)) => Some((l, u.key())),
            _ => None,
        }
    }

    /// The frame and the block of the entry behind that of block `b` of frame `no`.
    fn behind_entry(&self, (no, b): (u32, usize)) -> (u32, usize) {
        if b + 1 < self.t().index.entries(no as usize) {
            (no, b + 1)
        } else {
            (no + 1, 0)
        }
    }

    /// The cached block of frame `no` where the first row at or after `key` lies,
    /// or the one before it. `None`: the frame must tell.
    fn held_for(&self, no: u32, page: u32, key: &[u8]) -> Result<Option<(Arc<CachedPage>, usize)>> {
        if !self.cache.is_some() {
            return Ok(None);
        }
        let t = self.t();
        let blocks = match t.index.blocks(no as usize, key) {
            Some(blocks) => blocks,
            None => 0..=self.blocks(no)? - 1,
        };
        let (first, last) = blocks.clone().into_inner();
        // Whether all rows before block `b` are known to come before the place. Not
        // of a key that comes before all rows of the frame, which the index may
        // lead to any block.
        let mut below = first == 0;
        for b in blocks {
            let Some(p) = self.held(page, b) else {
                below = false;
                continue;
            };
            let kb = KeyBlock::parse_entry(p.all())?.0;
            let (i, found) = kb.seek(key, MAX_SEQ, t.k);
            if i == kb.rows() && b < last {
                below = true;
                continue;
            }
            // Its first row is the newest version of `key`.
            below |= found && i == 0 && !kb.row(0).same_key;
            if i > 0 || below {
                return Ok(Some((p, b)));
            }
            break;
        }
        if first == 0 {
            return Ok(None);
        }
        // A key between the frame before and this one may be led to any block, also to one
        // that no reader asks for. Block 0 can tell: no row of it lies before such a key,
        // and its first row does before every other key that is led past it.
        let id = t.footer.object_id;
        let Some(p) = { self.cache }.peek_block(id, BlockId::entry(page, 0)) else {
            return Ok(None);
        };
        if KeyBlock::parse_entry(p.all())?.0.lower_bound(key, t.k) > 0 {
            return Ok(None);
        }
        Ok(self.held(page, 0).map(|p| (p, 0)))
    }

    fn open_part(
        &mut self,
        no: u32,
        held: Option<(Arc<CachedPage>, usize)>,
        all: bool,
    ) -> Result<()> {
        let left = self.open.take();
        let same = left.as_ref().filter(|o| o.no == no && self.leaf.is_none());
        let same = same.map(|o| (o.at, o.end));
        self.block = NO_BLOCK;
        self.lent = OnceCell::new();
        let (shape, cached) = match held {
            Some((p, b)) => {
                let (kb, values) = KeyBlock::parse_entry(p.all())?;
                let (shape, at) = (kb.shape(), p.all().len() - values.len());
                (shape, Some((p, b, at)))
            }
            None => {
                // A reader in reverse asks for the value of a row after the step to
                // the row before it. If that is in another frame, the pages stay.
                let alone = |o: &Open| o.cached.is_none() && o.shape.rows() == 1;
                let left = left.filter(|o| self.rev && !self.keys_only && alone(o));
                let keep = left.map(|o| (o.page(), o.end));
                (self.fetch(no, all, keep)?, None)
            }
        };
        let (at, end) = match same {
            Some(place) => place,
            None => {
                let e = self.entry(no)?;
                (e.at, self.behind(&e))
            }
        };
        self.open = Some(Open {
            no,
            at,
            end,
            shape,
            cached,
        });
        Ok(())
    }

    /// Finds the upper bound in the current part, which is of frame `no`.
    fn bound(&mut self, no: u32) -> Result<()> {
        let last = self.last()?;
        let kb = self.rows()?;
        self.stop = rows_below(&kb, no, self.upper_in(last), self.t().k);
        Ok(())
    }

    /// Whether the current row is the last one of a cached block and no later block
    /// of the frame has rows below the bound, so that none need be looked at.
    fn ends_at_bound(&self) -> bool {
        let (Some(o), Some(u)) = (&self.open, &self.upper) else {
            return false;
        };
        self.pos == o.shape.rows()
            && self.last == Some((o.no, true))
            && o.block().is_some_and(|b| {
                let blocks = self.t().index.blocks(o.no as usize, u.key());
                blocks.is_some_and(|all| b >= *all.end())
            })
    }

    /// Reads frame `no`, if it is not here, checks it, and leaves its key block in
    /// `Bufs::keys`. `keep`: pages that may be asked for after it.
    fn fetch(&mut self, no: u32, all: bool, keep: Option<(u32, u32)>) -> Result<Shape> {
        let page = self.page(no)?;
        if !self.span.has(page, page + 1) {
            if let Some(shape) = self.held_keys(page)? {
                return Ok(shape);
            }
            let own = &mut self.bufs.own.get_mut().reader.pages;
            own.keep(&mut self.span, keep)?;
            self.read(no, all)?;
        }
        let mut keys = std::mem::take(&mut self.bufs.keys);
        let shape = self.check(no, page, &mut keys);
        self.bufs.keys = keys;
        shape
    }

    /// For a reader of keys alone: the keys of the frame at `page`, if the cache holds
    /// them, copied to `Bufs::keys`.
    fn held_keys(&mut self, page: u32) -> Result<Option<Shape>> {
        if !self.keys_only {
            return Ok(None);
        }
        let (mut cache, id) = (self.cache, self.t().footer.object_id);
        let Some(p) = cache.get_block_at(id, BlockId::keys(page), 0, SEARCHED) else {
            return Ok(None);
        };
        let (kb, keys) = KeyBlock::parse_keys(p.all())?;
        self.bufs.keys.clear();
        self.bufs.keys.extend_from_slice(keys);
        Ok(Some(kb.shape()))
    }

    fn check(&self, no: u32, page: u32, keys: &mut Vec<u8>) -> Result<Shape> {
        let t = self.t();
        let b = self.span.page(page.into());
        let b = b.ok_or_else(|| corrupt("a frame that was not read"))?;
        let head = t.open_frame(b, &self.entry(no)?, keys)?;
        let kb = KeyBlock::parse_known(keys, &head)?;
        if self.cache.is_some() && (self.keys_only || kb.blocks() == 0) {
            let (mut cache, mut own) = (self.cache, self.bufs.own.borrow_mut());
            let scratch = &mut own.reader.scratch;
            if kb.blocks() == 0 {
                // No value of it is unpacked later: this is its entry for all readers.
                t.admit(&kb, page, &kb.block_of(0), &mut cache, scratch, |_| Ok(()))?;
            } else {
                t.admit_keys(keys, &head, page, &mut cache, scratch);
            }
        }
        Ok(kb.shape())
    }

    // ───────────────────────────── the sizes of reads ─────────────────────────────

    /// Reads frame `no`, which is not here, and what goes with it.
    fn read(&mut self, no: u32, all: bool) -> Result<()> {
        let widest = std::mem::take(&mut self.widest);
        let (from, to) = if self.rev {
            if self.whole && self.lower.is_some() {
                self.ra = MOST;
            }
            self.ra = self.ra.max(FIRST_BACK);
            self.extent_back(no, all)?
        } else {
            let last = self.last()?;
            let left = self.left();
            if self.limit.is_some() && left.is_none() && !self.spent {
                (self.spent, self.ra) = (true, 1);
            }
            let most = match self.pace {
                Some(pages) => pages,
                None if left.is_some() || self.whole && last.is_some() => MOST,
                None => self.ra,
            };
            let mut end = None;
            if widest > most && self.limit.is_none() && last.is_some() {
                let (to, whole) = self.extent(no, all, widest)?;
                end = whole.then_some(to);
            }
            let end = match end {
                Some(end) => end,
                None => self.extent(no, all, most)?.0,
            };
            (self.page(no)?, end)
        };
        let t = self.table.table();
        self.span.fill(t.file(), from.into(), to.into())?;
        // What is needed may be more than was planned.
        self.ra = (self.ra.max(to - from) * 2).min(MOST);
        Ok(())
    }

    /// The page behind frame `at` and its end value.
    fn behind(&self, at: &FrameAt<'_>) -> u32 {
        // The index bounds it.
        self.t().end_at_most(at).div_ceil(PAGE) as u32
    }

    /// Where a read forward ends that starts with frame `no` and has at most `most`
    /// pages, but for what is needed, and whether it takes all of the range. `all`:
    /// every row of frame `no` is wanted, but for the bound; else some are.
    fn extent(&mut self, no: u32, all: bool, most: u32) -> Result<(u32, bool)> {
        let (last, left) = (self.last()?, self.left());
        let end_no = last.map_or(self.frames() - 1, |(l, _)| l.max(no));
        let start = self.page(no)?;
        // The most that a frame and its end value take of one read.
        let longest = self.pace.unwrap_or(MOST);
        let mut to = start;
        // Rows up to and with frame `o`, at least.
        let mut rows = 0;
        for o in no..=end_no {
            let at = self.entry(o)?;
            let (first, a) = (o == no, at.page());
            rows += if first && !all { 1 } else { u64::from(at.rows) };
            // Of its rows the last one is an end value.
            let wants_end = !self.keys_only
                && last.is_none_or(|(l, inside)| o < l || !inside)
                && left.is_none_or(|l| rows <= l);
            let z = if wants_end { self.behind(&at) } else { a + 1 };
            let fits = if first && all { longest } else { most };
            let whole = z - start <= fits;
            if !first && (a > to + JOIN_GAP_PAGES || a + 1 - start > most) {
                return Ok((to, false));
            }
            if !whole && !first && z - a <= longest {
                // The next read starts with it.
                return Ok((to, false));
            }
            if first || !self.is_held(&at, wants_end) {
                to = if whole { z } else { a + 1 };
            }
            if !whole {
                // Its end value is read alone.
                return Ok((to, false));
            }
            if left.is_some_and(|l| rows >= l) {
                break;
            }
        }
        Ok((to, true))
    }

    /// The pages of a read in reverse that is made for frame `no`. `all`: as in
    /// [`TableIter::extent`].
    fn extent_back(&mut self, no: u32, all: bool) -> Result<(u32, u32)> {
        let lowest = self.first()?;
        let ends = !self.keys_only;
        // The pages kept from the read before are part of the most that is held.
        let kept = self.bufs.own.get_mut().reader.pages.held() / PAGE_SIZE;
        let most = self.ra.min(MOST.saturating_sub(kept as u32));
        let at = self.entry(no)?;
        let mut from = at.page();
        let to = Some(self.behind(&at)).filter(|z| ends && all && z - from <= MOST);
        let to = to.unwrap_or(from + 1);
        for o in (lowest..no).rev() {
            let at = self.entry(o)?;
            let a = at.page();
            let z = if ends { self.behind(&at) } else { a + 1 };
            if to - a > most || from > z + JOIN_GAP_PAGES {
                break;
            }
            if !self.is_held(&at, ends) {
                from = a;
            }
        }
        Ok((from, to))
    }

    /// Whether the cache holds all rows of the frame at `at`, and if `end` also its
    /// end value.
    fn is_held(&self, at: &FrameAt<'_>, end: bool) -> bool {
        if !self.cache.is_some() {
            return false;
        }
        let (mut cache, t, page) = (self.cache, self.t(), at.page());
        let id = t.footer.object_id;
        if self.keys_only && cache.peek_block(id, BlockId::keys(page)).is_some() {
            return true;
        }
        let blocks = usize::from(at.blocks).max(1);
        if !(0..blocks).all(|b| cache.peek_block(id, BlockId::entry(page, b)).is_some()) {
            return false;
        }
        if !end {
            return true;
        }
        if t.shell.is_some() {
            // Without the note: it has none if no page follows.
            return self.behind(at) == page + 1;
        }
        t.note.find(at.no).is_none_or(|v| {
            let whole = BlockId::whole(page);
            let few = v.lens.len() <= BLOCKS_KEPT;
            if !v.lens.is_empty() && cache.peek_block(id, whole).is_some() {
                return true;
            }
            let held = |no: u32| cache.peek_block(id, BlockId::piece(page, no as usize));
            few && v.pieces(page).map(|p| p.no).map(held).all(|p| p.is_some())
        })
    }

    // ───────────────────────────── the current row ─────────────────────────────

    /// After a step: makes ready for the row's value, but reads nothing. `keep`: a block
    /// that the walk comes to is unpacked for the cache, if there is one; else that waits
    /// until a value is asked for ([`TableIter::block_entry`]) or the walk goes on past
    /// the block ([`TableIter::pass_block`]).
    #[inline]
    fn settle(&mut self, keep: bool) -> Result<()> {
        if self.keys_only {
            return Ok(());
        }
        let (i, at) = (self.row, self.offset_of);
        let kb = self.rows()?;
        if self.block.rows.contains(&i) {
            // The last row's length is not looked at: it may be an end value.
            let offset = self.block.offset;
            self.block.offset = if i == at {
                offset
            } else if i == at + 1 {
                offset + kb.raw(at) as usize
            } else if i + 1 == at {
                offset - kb.raw(i) as usize
            } else {
                kb.block_of(i).offset
            };
        } else {
            let b = kb.block_of(i);
            let mut lent = OnceCell::new();
            if self.unpacks(&b) {
                if !self.cache.is_some() {
                    self.bufs.block.ready(Some(b.raw));
                } else if keep && let Ok(Some(l)) = self.entry_of(&kb, &b) {
                    // One that is damaged says so when a value of it is asked for.
                    lent = OnceCell::from(l);
                }
            }
            (self.block, self.lent) = (b, lent);
        }
        self.offset_of = i;
        Ok(())
    }

    /// In reverse, before a step from the first row of a block of a frame that was read:
    /// keeps the block for the next walk, if no value of it was asked for.
    fn pass_block(&self) {
        let came = self.row == self.pos && !self.block.rows.is_empty();
        if came && !self.keys_only && self.lent.get().is_none() {
            // One that is damaged says so when a value of it is asked for.
            self.rows()
                .and_then(|kb| self.block_entry(&kb).map(drop))
                .ok();
        }
    }

    /// The entry of the current block, made now if it is not there. `None`: without a
    /// cache, or the part is an entry itself.
    #[inline]
    fn block_entry(&self, kb: &KeyBlock<'_>) -> Result<Option<&Lent>> {
        let b = &self.block;
        if let Some(l) = self.lent_of(b) {
            return Ok(Some(l));
        }
        if !self.cache.is_some() || self.open()?.cached.is_some() {
            return Ok(None);
        }
        let l = self.entry_of(kb, b)?;
        Ok(l.map(|l| self.lent.get_or_init(|| l)))
    }

    /// Whether the bytes of `b`, a block of the current part, are read through
    /// [`TableIter::unpack`]: all that go to the cache too.
    fn unpacks(&self, b: &BlockAt) -> bool {
        let entry = self.open.as_ref().is_some_and(|o| o.cached.is_some());
        !entry && (b.stored != b.raw || self.cache.is_some())
    }

    /// The current row's key into `key`; its sequence number and kind.
    #[inline]
    pub(crate) fn entry_into(&self, key: &mut Vec<u8>) -> Result<(Seq, Kind)> {
        let kb = self.rows()?;
        key.clear();
        kb.key_append(self.row, key);
        let row = kb.row(self.row);
        let kind = if row.delete {
            Kind::Tombstone
        } else {
            Kind::Value
        };
        Ok((row.seq, kind))
    }

    /// Whether the current row says that it is the newest version of its key in the table.
    /// For the first row of a frame only the frame before can tell.
    pub(crate) fn is_newest(&self) -> bool {
        let block = self.open.as_ref().and_then(Open::block);
        let inside = self.row > 0 || block.is_some_and(|b| b > 0);
        inside && self.rows().is_ok_and(|kb| !kb.row(self.row).same_key)
    }

    /// Whether the current row's key is `key`.
    pub(crate) fn key_is(&self, key: &[u8]) -> Result<bool> {
        Ok(self.rows()?.cmp_key(self.row, key).is_eq())
    }

    /// The current row's value, until the next step. Its block is unpacked on the
    /// first call for a row of it.
    #[inline]
    pub(crate) fn value(&self) -> Result<Val<'_>> {
        let r = self.value_here();
        self.named(r)
    }

    fn value_here(&self) -> Result<Val<'_>> {
        let (kb, o) = (self.rows()?, self.open()?);
        let row = kb.row(self.row);
        if row.end_value {
            let place = EndPlace {
                no: o.no,
                at: o.at,
                seq: row.seq,
                raw: row.raw,
            };
            return Ok(Val::End(EndAt { it: self, place }));
        }
        if row.raw == 0 {
            return Ok(Val::Bytes(&[]));
        }
        let b = &self.block;
        let bytes = if let Some((_, p, at)) = self.block_entry(&kb)? {
            &p.all()[*at..]
        } else if self.unpacks(b) {
            self.bufs.block.get(|out| self.unpack(&kb, b, out))?
        } else {
            self.stored(b)?
        };
        bytes
            .get(b.offset..b.offset + row.raw as usize)
            .map(Val::Bytes)
            .ok_or_else(|| corrupt("a value block is cut short"))
    }

    /// The bytes of `b`, a block that is not packed, where they lie.
    fn stored(&self, b: &BlockAt) -> Result<&[u8]> {
        let o = self.open()?;
        let bytes = match &o.cached {
            Some((p, _, at)) => p.all().get(*at..),
            None => (self.span.page(o.page().into())).and_then(|p| p.get(b.at..b.at + b.stored)),
        };
        bytes.ok_or_else(|| corrupt("a value block passes its page"))
    }

    /// The entry of `b`, a block of the current part, if the part is a frame that was
    /// read and the walk came to the block.
    #[inline]
    fn lent_of(&self, b: &BlockAt) -> Option<&Lent> {
        let (l, o) = (self.lent.get()?, self.open.as_ref()?);
        (o.cached.is_none() && l.0 == BlockId::entry(o.page(), b.no)).then_some(l)
    }

    /// Appends block `b` of the current frame, whose key block is `kb`, unpacked, to
    /// `out`: from its entry, if there is one.
    fn unpack(&self, kb: &KeyBlock<'_>, b: &BlockAt, out: &mut Vec<u8>) -> Result<()> {
        if let Some((_, p, at)) = self.lent_of(b) {
            out.extend_from_slice(&p.all()[*at..]);
            return Ok(());
        }
        let page = self.span.page(self.open()?.page().into());
        let page = page.ok_or_else(|| corrupt("a frame that was not read"))?;
        let dicts = self.table.frame_dicts(self.t());
        unpack_block(page, b, kb.dict(), &dicts, out)
    }

    /// Appends the end value at `p` to `out`: the current row's, or one that a
    /// reader passed and whose `key` it kept.
    pub(crate) fn read_end(
        &self,
        p: &EndPlace,
        key: Option<&[u8]>,
        pin: &mut Slot,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        self.read_end_part(p, key, 0..usize::MAX, pin, out)
    }

    /// [`TableIter::read_end`] of the bytes `range` of the value, as far as it has
    /// them.
    fn read_end_part(
        &self,
        p: &EndPlace,
        key: Option<&[u8]>,
        range: Range<usize>,
        pin: &mut Slot,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let mut own = self.bufs.own.borrow_mut();
        let before = own.reader.pages.place();
        let r = self.read_end_with(p, key, range, &mut own, pin, out);
        if own.reader.pages.place() != before {
            // It was read alone. Nobody charges for these pages.
            own.reader.pages = Pages::default();
        }
        self.named(r)
    }

    fn read_end_with(
        &self,
        p: &EndPlace,
        key: Option<&[u8]>,
        range: Range<usize>,
        own: &mut Own,
        pin: &mut Slot,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let t = self.t();
        let Own { reader, key: buf } = own;
        let key = match key {
            Some(k) => k,
            None => {
                buf.clear();
                self.rows()?.key_append(self.row, buf);
                buf
            }
        };
        let ask = Ask {
            key,
            hash: key_hash(key),
            snapshot: p.seq,
            range,
        };
        let mut sc = ReadScratch::new();
        sc.lent = self.span.all();
        sc.pin = std::mem::take(pin);
        let mut via = Via {
            dicts: &self.table.frame_dicts(t),
            cache: &mut { self.cache },
            sc: &mut sc,
            rs: reader,
        };
        if t.shell.is_some() {
            let r = t.read_shell_end(&ask, &mut via, out);
            *pin = std::mem::take(&mut sc.pin);
            return r;
        }
        let value = t.note.find(p.no).filter(|v| v.raw == p.raw);
        let end = End {
            at: p.at,
            hash: ask.hash,
            seq: p.seq,
            value: value.ok_or_else(|| corrupt("an end value that the note does not have"))?,
        };
        let r = t.read_end(&end, &ask.range, &mut via, out);
        *pin = std::mem::take(&mut sc.pin);
        r
    }

    // ───────────────────────────── a scan's direct loop ─────────────────────────────

    /// Adds what comes after the current row to `rows`, as
    /// `crate::iter::Source::rest` says. Whether the scan is done: the limit or
    /// the end reached.
    pub(crate) fn rest(
        &mut self,
        range: &mut iter::Range<'_, '_>,
        gone: &mut Gone,
        rows: &mut impl Rows,
    ) -> Result<bool> {
        let mut key = std::mem::take(&mut self.bufs.key);
        let r = self.rest_with(range, gone, rows, &mut key);
        self.bufs.key = key;
        self.or_end(r)
    }

    fn rest_with(
        &mut self,
        range: &mut iter::Range<'_, '_>,
        gone: &mut Gone,
        rows: &mut impl Rows,
        key: &mut Vec<u8>,
    ) -> Result<bool> {
        // How many entries are asked for at once.
        let mut ahead = AHEAD;
        while rows.count() < range.limit {
            if range.span.is_none()
                && let Some(out) = rows.pins()
                && self.lend(range, key, out, &mut ahead)?
            {
                break;
            }
            if self.ends_at_bound() {
                break;
            }
            if !self.next()? {
                return Ok(false);
            }
            let i = self.row;
            if i >= self.stop {
                break;
            }
            let kb = self.rows()?;
            let row = kb.row(i);
            if row.seq > range.snapshot {
                continue;
            }
            key.clear();
            kb.key_append(i, key);
            if rows.last_is(key) || (gone.on && gone.key == *key) {
                continue;
            }
            // Rows of a block whose entry the caller holds.
            if range.span.is_none()
                && !row.delete
                && let Some(out) = rows.pins()
            {
                self.run_on(None, range.snapshot, range.limit, out)?;
                gone.on = false;
                continue;
            }
            // A block whose rows are all returned goes to the caller as one.
            if i == self.block.rows.start && range.span.is_none() && !row.end_value {
                let to = self.block.rows.end;
                let to = to - usize::from(kb.row(to - 1).end_value);
                let plain = |r: usize| {
                    let row = kb.row(r);
                    !row.same_key && row.seq <= range.snapshot
                };
                if to <= self.stop
                    && to - i <= range.limit - rows.count()
                    && (i + 1..to).all(plain)
                    && let Some(out) = rows.whole_blocks()
                {
                    self.take_block(to, gone, out)?;
                    continue;
                }
            }
            let covered = match range.span.as_deref_mut() {
                Some(sp) => sp.seq_at(key)?.0 > row.seq,
                None => false,
            };
            if covered || row.delete {
                gone.set(key);
                continue;
            }
            gone.on = false;
            rows.key(key);
            rows.value(self.value_here()?)?;
        }
        Ok(true)
    }

    /// Lends the current row, which is one to return, and those after it that are to be
    /// returned too, until `out` has `limit` rows. The last one lent is then the current
    /// row. `below`: the next key of the other sources of a merge; then rows go on from
    /// entry to entry as long as the cache has them, and end in front of that key.
    /// Without it they end with the block.
    pub(crate) fn run(
        &mut self,
        below: Option<&[u8]>,
        snapshot: Seq,
        limit: usize,
        out: &mut PinnedRows,
    ) -> Result<()> {
        let r = self.run_on(below, snapshot, limit, out);
        self.or_end(r)
    }

    fn run_on(
        &mut self,
        below: Option<&[u8]>,
        snapshot: Seq,
        limit: usize,
        out: &mut PinnedRows,
    ) -> Result<()> {
        // The current row is lent whatever the limit says.
        debug_assert!(out.len() < limit, "a row past the limit");
        loop {
            let (kb, i) = (self.rows()?, self.row);
            let plain = |r: usize| {
                let row = kb.row(r);
                !row.same_key && row.seq <= snapshot && !row.delete
            };
            let comes_before = |r: usize| below.is_none_or(|k| kb.cmp_key(r, k).is_lt());
            let row = kb.row(i);
            if row.end_value {
                let mut key = std::mem::take(&mut self.bufs.edge);
                key.clear();
                self.rows()?.key_append(i, &mut key);
                out.key(&key);
                let (no, page) = (self.open()?.no, self.open()?.page());
                self.lend_end(no, page, &row, &key, out)?;
                self.bufs.edge = key;
            } else {
                let left = limit.saturating_sub(out.len());
                let end = (self.block.rows.end)
                    .min(self.stop)
                    .min(i.saturating_add(left));
                let end = match below {
                    // Of a newer level mostly one row comes alone: the search is for
                    // the runs.
                    Some(k) if i + 1 < end && comes_before(i + 1) => {
                        end.min(kb.lower_bound(k, self.t().k))
                    }
                    Some(_) => i + 1,
                    None => end,
                };
                let goes_on = |r: &usize| plain(*r) && !kb.row(*r).end_value;
                let to = (i + 1..end).find(|r| !goes_on(r)).unwrap_or(end.max(i + 1));
                self.pin_rows(to, out)?;
            }
            if below.is_none() || out.len() >= limit {
                return Ok(());
            }
            let (kb, i) = (self.rows()?, self.pos);
            if i == kb.rows() {
                if !self.step_entry(below, snapshot, out)? {
                    return Ok(());
                }
                continue;
            }
            // An end value lies behind the rows of its block, in the same part.
            let row = kb.row(i);
            let goes_on = row.end_value && !row.same_key && row.seq <= snapshot;
            if !goes_on || i >= self.stop || below.is_some_and(|k| kb.cmp_key(i, k).is_ge()) {
                return Ok(());
            }
            (self.row, self.pos) = (i, i + 1);
            self.yielded = self.yielded.saturating_add(1);
            self.settle(true)?;
        }
    }

    /// Behind a cached entry whose last row is the last one of `out`: makes the entry
    /// after it the current part and its first row the current row, if the cache has it,
    /// its first key comes before `below` and the bound, and each of its rows is one to
    /// return.
    fn step_entry(
        &mut self,
        below: Option<&[u8]>,
        snapshot: Seq,
        out: &PinnedRows,
    ) -> Result<bool> {
        let o = self.open()?;
        let Some(b) = o.block().filter(|_| !self.rev && self.leaf.is_none()) else {
            return Ok(false);
        };
        let (from, at) = (o.no, (o.at, o.end));
        let last = self.last()?;
        let (no, b) = self.behind_entry((from, b));
        if no >= self.end_of(last) {
            return Ok(false);
        }
        let Some(p) = self.come_to(no, self.page(no)?, b)? else {
            return Ok(false);
        };
        let (kb, values) = KeyBlock::parse_entry(p.all())?;
        let stop = rows_below(&kb, no, self.upper_in(last), self.t().k);
        let edge = out.len().checked_sub(1).and_then(|r| out.get(r));
        if stop == 0
            || below.is_some_and(|k| kb.cmp_key(0, k).is_ge())
            || !edge.is_some_and(|(k, _)| kb.cmp_key(0, k).is_gt())
            || !kb.plain(snapshot)
        {
            // The walk comes to it by the common way.
            self.coming[COMING] = Some((no, b, p));
            return Ok(false);
        }
        let (at, end) = if no == from {
            at
        } else {
            let e = self.entry(no)?;
            (e.at, self.behind(&e))
        };
        let (shape, raw) = (kb.shape(), values.len());
        let start = p.all().len() - raw;
        (self.stop, self.offset_of, self.row, self.pos) = (stop, 0, 0, 1);
        self.block = BlockAt {
            no: 0,
            rows: 0..shape.rows(),
            at: 0,
            stored: raw,
            raw,
            offset: 0,
        };
        self.yielded = self.yielded.saturating_add(1);
        self.open = Some(Open {
            no,
            at,
            end,
            shape,
            cached: Some((p, b, start)),
        });
        Ok(true)
    }

    /// Behind a cached entry whose last row is the last one of `out`: adds the rows
    /// of the entries after it, as long as the cache has them and each of their rows
    /// is one to return. Whether the scan is done; else [`TableIter::rest_with`]
    /// goes on from the last entry added.
    ///
    /// The columns of an entry are set up once, and up to `ahead` entries are asked
    /// for before the first is looked at, so that their memory is fetched at the
    /// same time and not one after the other.
    fn lend(
        &mut self,
        range: &iter::Range<'_, '_>,
        key: &mut Vec<u8>,
        out: &mut PinnedRows,
        ahead: &mut usize,
    ) -> Result<bool> {
        let Some(o) = &self.open else {
            return Ok(false);
        };
        if self.rev || o.cached.is_none() || self.pos != o.shape.rows() || self.leaf.is_some() {
            return Ok(false);
        }
        let kb = self.rows()?;
        let edge = out.len().checked_sub(1).and_then(|r| out.get(r));
        if !edge.is_some_and(|(k, _)| kb.cmp_key(kb.rows() - 1, k).is_eq()) {
            return Ok(false);
        }
        self.lend_on(range, key, out, ahead)
    }

    /// Adds the rows of the entries after the current one, and stands at the last row
    /// added, unless the scan is done.
    fn lend_on(
        &mut self,
        range: &iter::Range<'_, '_>,
        key: &mut Vec<u8>,
        out: &mut PinnedRows,
        ahead: &mut usize,
    ) -> Result<bool> {
        let (last, before) = (self.last()?, out.len());
        let (done, stand) = self.lend_from(last, range, key, out, ahead)?;
        // The limit may be reached with the last row of an entry, and the entry behind
        // it is not in the cache or not lent as a whole: no row of it is taken.
        let done = done || out.len() >= range.limit;
        self.yielded = self.yielded.saturating_add((out.len() - before) as u64);
        if let Some((no, b, _)) = &stand {
            // The walk does not come to those that it went past.
            for e in &mut self.coming {
                e.take_if(|e| (e.0, e.1) <= (*no, *b));
            }
        }
        if let Some((no, b, p)) = stand.filter(|_| !done) {
            self.open_part(no, Some((p, b)), true)?;
            self.bound(no)?;
            self.pos = self.rows()?.rows();
            self.row = self.pos - 1;
        }
        Ok(done)
    }

    /// For a reader of keys alone, at a row that it returns: adds its key and those
    /// behind it to `out`, as far as each row of the part is one to return, and then
    /// those of up to `ahead` cached entries. It stands at the last of them. Whether no
    /// row below the bound comes after them. `below`: only keys below this one, of the
    /// part alone; it is above the current key.
    pub(crate) fn keys_ahead(
        &mut self,
        below: Option<&[u8]>,
        snapshot: Seq,
        ahead: &mut usize,
        out: &mut PinnedRows,
    ) -> Result<bool> {
        let r = self.keys_ahead_with(below, snapshot, ahead, out);
        self.or_end(r)
    }

    fn keys_ahead_with(
        &mut self,
        below: Option<&[u8]>,
        snapshot: Seq,
        ahead: &mut usize,
        out: &mut PinnedRows,
    ) -> Result<bool> {
        let (kb, row) = (self.rows()?, self.row);
        let plain = |r: &usize| {
            let row = kb.row(*r);
            !row.same_key && row.seq <= snapshot && !row.delete
        };
        let stop = match below {
            Some(k) => self.stop.min(kb.lower_bound(k, self.t().k)),
            None => self.stop,
        };
        // Mostly few rows are below another source's key: no look at the whole part.
        let to = if below.is_none() && kb.plain(snapshot) {
            stop
        } else {
            (row + 1..stop).find(|r| !plain(r)).unwrap_or(stop)
        };
        let to = to.max(row + 1);
        out.block(None, 0, row..to, |r, keys| {
            kb.key_append(r, keys);
            0
        });
        let (all, at_bound, one_part) = (to == kb.rows(), to == self.stop, below.is_some());
        (self.row, self.pos) = (to - 1, to);
        if one_part {
            return Ok(false);
        }
        if !all || self.ends_at_bound() {
            return Ok(at_bound);
        }
        if self.leaf.is_some() || self.open()?.cached.is_none() {
            return Ok(false);
        }
        let range = iter::Range {
            snapshot,
            end: None,
            limit: usize::MAX,
            span: None,
        };
        let done = self.lend_on(&range, &mut Vec::new(), out, ahead)?;
        *ahead = (*ahead * 2).min(AHEAD);
        Ok(done)
    }

    /// Backwards, at a row that no later one has the key of: adds it and those before
    /// it to `out`, the last first, as long as the cache can hold their blocks and each
    /// is one to return, and at most until `out` has `limit` rows. It stands at the last
    /// row added. Whether it added any, and whether the scan is done: no row at or above
    /// the lower bound comes before them. A row that this cannot tell about, the reader
    /// decides step by step. `above`: only keys above this one, which is below the
    /// current key, and the scan is not done: another source has it.
    pub(crate) fn lend_back(
        &mut self,
        above: Option<&[u8]>,
        snapshot: Seq,
        limit: usize,
        out: &mut PinnedRows,
    ) -> Result<(bool, bool)> {
        let r = self.lend_back_with(above, snapshot, limit, out);
        self.or_end(r)
    }

    fn lend_back_with(
        &mut self,
        above: Option<&[u8]>,
        snapshot: Seq,
        limit: usize,
        out: &mut PinnedRows,
    ) -> Result<(bool, bool)> {
        if self.keys_only || !self.cache.is_some() || out.len() >= limit {
            return Ok((false, false));
        }
        let (first, last) = (self.first()?, above.is_none());
        let (row, o) = (self.row, self.open()?);
        if o.no < first {
            return Ok((false, last));
        }
        let kb = self.rows()?;
        // The rows of the part that are not above the other source's key.
        let under = above.map_or(0, |k| kb.behind(k, self.t().k));
        if under == 0 && o.cached.is_some() && self.leaf.is_none() && kb.plain(snapshot) {
            let (done, stand) = self.lend_back_from(first, above, snapshot, limit, out)?;
            let (done, lent) = (done && last, stand.is_some());
            if let Some(((no, b, p), row, place)) = stand.filter(|_| !done) {
                self.open_part(no, Some((p, b)), true)?;
                self.bound(no)?;
                (self.row, self.pos, self.place) = (row, row, place);
            }
            return Ok((lent, done));
        }
        // The run of such rows in the current block.
        let b = &self.block;
        let low = match &self.lower {
            Some(l) if o.no == first => kb.lower_bound(l.key(), self.t().k),
            _ => 0,
        };
        if row < low {
            return Ok((false, last));
        }
        // The frame before may end with a newer version of the first row.
        let low = low.max(usize::from(o.block().unwrap_or(0) == 0));
        let low = low
            .max(under)
            .max(b.rows.start)
            .max((row + 1).saturating_sub(limit - out.len()));
        let plain = |r: &usize| {
            let row = kb.row(*r);
            !row.same_key && row.seq <= snapshot && !row.delete && !row.end_value
        };
        let run = (low..row + 1).rev().take_while(plain).count();
        if run == 0 {
            return Ok((false, false));
        }
        let Some((id, p, at)) = self.entry_of(&kb, b)? else {
            return Ok((false, false));
        };
        let from = row + 1 - run;
        let lent = o.cached.is_none().then(|| (id, Arc::clone(&p), at));
        let end = b.offset + kb.raw(row) as usize;
        if end > b.raw {
            return Err(corrupt("a value block of another length"));
        }
        let (mut offset, mut place) = (end, self.place);
        let entry = (&p, &mut place);
        out.block_back(entry, at + end, (from..row + 1).rev(), |r, keys| {
            kb.key_append(r, keys);
            let len = kb.raw(r) as usize;
            offset -= len;
            len
        });
        self.place = place;
        if let Some(l) = lent {
            self.lent = OnceCell::from(l);
        }
        self.block.offset = offset;
        (self.offset_of, self.row, self.pos) = (from, from, from);
        Ok((true, false))
    }

    /// The loop of [`TableIter::lend_back`] from entry to entry: whether the scan is
    /// done, and the last entry of which rows were added, with the lowest of them and
    /// its place among the caller's blocks. `first`: [`TableIter::first`].
    ///
    /// Within a frame a row says if the one before has its key. For the first row of a
    /// frame only the frame before can tell. The row is added, and taken back if that
    /// frame is not here or ends with the same key; but if no other row of its entry is
    /// lent beside it, it waits until that frame has told. So nothing is read or held for
    /// a row that is not returned, or that the reader then returns itself.
    ///
    /// `above`: as for [`TableIter::lend_back`]; all rows of the current entry are.
    #[allow(clippy::type_complexity)]
    fn lend_back_from(
        &self,
        first: u32,
        above: Option<&[u8]>,
        snapshot: Seq,
        limit: usize,
        out: &mut PinnedRows,
    ) -> Result<(bool, Option<(Entry, usize, usize)>)> {
        let (t, o) = (self.t(), self.open()?);
        let Some((p, b, _)) = &o.cached else {
            return Ok((false, None));
        };
        let (mut no, mut b) = (o.no, *b);
        let mut held = [const { None }; AHEAD];
        held[0] = Some((no, b, Arc::clone(p)));
        // Rows of the entry in hand, and its place among the caller's blocks.
        let (mut to, mut place) = (Some(self.row + 1), self.place);
        // Where it stands, and where if the first row of the frame may stay. That row
        // may wait to be added: then `key` is its key.
        let (mut stand, mut maybe): (_, Option<(Entry, usize)>) = (None, None);
        let mut waits = false;
        let mut all = true;
        let mut key = Vec::new();
        // Another source's key mostly ends the run soon.
        let ahead = if above.is_none() { AHEAD } else { 1 };
        let done = 'lend: loop {
            let mut rows = 1;
            for h in &mut held {
                let Some(e) = h.take() else { break };
                let (no, b) = (e.0, e.1);
                let kb = KeyBlock::parse_entry(e.2.all())?.0;
                rows = kb.rows();
                let mut under = 0;
                let to = match to.take() {
                    Some(to) => to,
                    None => {
                        under = above.map_or(0, |k| kb.behind(k, t.k));
                        let last = out.len().checked_sub(1).and_then(|r| out.get(r));
                        let edge = if waits {
                            Some(&key[..])
                        } else {
                            last.map(|r| r.0)
                        };
                        if !edge.is_some_and(|k| kb.cmp_key(rows - 1, k).is_lt()) {
                            break 'lend false;
                        }
                        if let Some((e, mut place)) = maybe.take() {
                            if std::mem::take(&mut waits) {
                                self.add_back(&e, 0..1, &mut place, &mut key, out)?;
                            }
                            stand = Some((e, 0, place));
                        }
                        if out.len() >= limit || !kb.plain(snapshot) {
                            break 'lend false;
                        }
                        place = usize::MAX;
                        rows
                    }
                };
                let low = match &self.lower {
                    Some(l) if no == first => kb.lower_bound(l.key(), t.k),
                    _ => 0,
                };
                if to <= low {
                    break 'lend true;
                }
                if to <= under {
                    break 'lend false;
                }
                let from = low.max(under).max(to.saturating_sub(limit - out.len()));
                // The frame before ends below the bound. Before frame 0 there may be
                // another table of a level.
                let bounded = self.lower.is_some() && no == first && no > 0;
                let unsure = from == 0 && b == 0 && !bounded;
                // Of the rows whose values lie in the entry it is the only one.
                let inner = to - usize::from(to == rows && kb.row(rows - 1).end_value);
                waits = unsure && inner <= 1;
                self.add_back(&e, from + usize::from(waits)..to, &mut place, &mut key, out)?;
                if unsure {
                    if waits {
                        key.clear();
                        kb.key_append(0, &mut key);
                    }
                    if to > 1 {
                        stand = Some((e.clone(), 1, place));
                    }
                    maybe = Some((e, place));
                } else {
                    stand = Some((e, from, place));
                    if from == low && (low > 0 || b == 0) {
                        break 'lend true;
                    }
                    if from > 0 || out.len() >= limit {
                        break 'lend false;
                    }
                }
            }
            if !all {
                break false;
            }
            // Asked for before the first is looked at, as in `lend_from`.
            let left = limit.saturating_sub(out.len());
            let most = left.div_ceil(rows).clamp(1, ahead);
            for h in &mut held[..most] {
                if b > 0 {
                    b -= 1;
                } else if no > first {
                    no -= 1;
                    b = t.index.entries(no as usize) - 1;
                } else {
                    break;
                }
                *h = self.held(self.page(no)?, b).map(|p| (no, b, p));
                if h.is_none() {
                    break;
                }
            }
            all = held[most - 1].is_some();
        };
        if maybe.is_some() && !waits {
            out.pop();
        }
        Ok((done, stand))
    }

    /// Adds `rows` of entry `e` to `out`, the last first. `place`: its place among the
    /// caller's blocks; `key`: a buffer.
    fn add_back(
        &self,
        (no, _, p): &Entry,
        rows: Range<usize>,
        place: &mut usize,
        key: &mut Vec<u8>,
        out: &mut PinnedRows,
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let (kb, values) = KeyBlock::parse_entry(p.all())?;
        let (mut to, last) = (rows.end, kb.row(kb.rows() - 1));
        let mut end = p.all().len();
        if to < kb.rows() {
            end -= values.len();
            end += kb.block_of(to - 1).offset + kb.raw(to - 1) as usize;
        } else if last.end_value {
            to -= 1;
            key.clear();
            kb.key_append(to, key);
            out.key(key);
            self.lend_end(*no, self.page(*no)?, &last, key, out)?;
        }
        if to > rows.start {
            out.block_back((p, place), end, (rows.start..to).rev(), |r, keys| {
                kb.key_append(r, keys);
                kb.raw(r) as usize
            });
        }
        Ok(())
    }

    /// The loop of [`TableIter::lend_on`]: whether the scan is done, and the last
    /// entry of which rows were added. `last`: [`TableIter::last`]. A reader of keys
    /// alone gets one round of entries.
    fn lend_from(
        &self,
        last: Option<(u32, bool)>,
        range: &iter::Range<'_, '_>,
        key: &mut Vec<u8>,
        out: &mut PinnedRows,
        ahead: &mut usize,
    ) -> Result<(bool, Option<Entry>)> {
        let (t, o) = (self.t(), self.open()?);
        // The frame of the upper bound, and its last block with rows below it.
        let upper = self.upper_in(last);
        let bound = upper.map(|(l, u)| {
            let blocks = t.index.blocks(l as usize, u);
            (l, blocks.map_or(usize::MAX, |b| *b.end()))
        });
        let end = self.end_of(last);
        let (mut no, mut b) = (o.no, o.block().unwrap_or(0));
        let (mut rows, mut stand) = (o.shape.rows(), None);
        loop {
            let left = range.limit - out.len();
            if left == 0 {
                return Ok((true, stand));
            }
            let most = left.div_ceil(rows).min(*ahead);
            let mut held = [const { None }; AHEAD];
            let mut done = false;
            for h in &mut held[..most] {
                (no, b) = self.behind_entry((no, b));
                if bound.is_some_and(|(l, last)| no > l || no == l && b > last) {
                    done = true;
                    break;
                }
                if no >= end {
                    break;
                }
                let page = self.page(no)?;
                let Some(p) = self.held(page, b) else { break };
                *h = Some((page, (no, b, p)));
            }
            let all = held[most - 1].is_some();
            for (page, (no, b, p)) in held.into_iter().flatten() {
                let (kb, values) = KeyBlock::parse_entry(p.all())?;
                let edge = out.len().checked_sub(1).and_then(|r| out.get(r));
                let goes_on = edge.is_some_and(|(k, _)| kb.cmp_key(0, k).is_gt());
                if !goes_on || !kb.plain(range.snapshot) {
                    // The next ones may not be lent either.
                    *ahead = 1;
                    return Ok((false, stand));
                }
                rows = kb.rows();
                let stop = rows_below(&kb, no, upper, t.k);
                let to = stop.min(range.limit - out.len());
                let last = kb.row(rows - 1);
                let ends = to == rows && last.end_value && !self.keys_only;
                let lent = to - usize::from(ends);
                if self.keys_only {
                    out.block(None, 0, 0..to, |r, keys| {
                        kb.key_append(r, keys);
                        0
                    });
                } else if lent > 0 {
                    let at = p.all().len() - values.len();
                    let mut new = usize::MAX;
                    out.block(Some((&p, &mut new)), at, 0..lent, |r, keys| {
                        kb.key_append(r, keys);
                        kb.raw(r) as usize
                    });
                }
                if ends {
                    key.clear();
                    kb.key_append(rows - 1, key);
                    out.key(key);
                    self.lend_end(no, page, &last, key, out)?;
                }
                if to < rows {
                    return Ok((true, stand));
                }
                stand = Some((no, b, p));
            }
            if done || !all || self.keys_only {
                return Ok((done, stand));
            }
            *ahead = (*ahead * 2).min(AHEAD);
        }
    }

    /// Leaves the end value of frame `no`, whose first page is `page`, in the last
    /// row of `out`, which is `row` under `key`.
    fn lend_end(
        &self,
        no: u32,
        page: u32,
        row: &RowInfo,
        key: &[u8],
        out: &mut PinnedRows,
    ) -> Result<()> {
        let (raw, mut cache) = (row.raw as usize, self.cache);
        let id = if is_cut(raw) {
            BlockId::whole(page)
        } else {
            BlockId::piece(page, 0)
        };
        let p = cache.get_block(self.t().footer.object_id, id);
        if let Some(p) = p.filter(|p| p.all().len() == raw) {
            out.take(Slot::Held(p, 0, raw), 0);
            return Ok(());
        }
        let place = EndPlace {
            no,
            at: self.entry(no)?.at,
            seq: row.seq,
            raw: row.raw,
        };
        let (mut slot, base) = (Slot::Want, out.own().len());
        self.read_end(&place, Some(key), &mut slot, out.own())?;
        out.take(slot, base);
        Ok(())
    }

    /// Adds the rows of the current block from the current one up to `to` to `out`,
    /// which holds the block's entry, or without a cache a copy of these rows' bytes.
    fn pin_rows(&mut self, to: usize, out: &mut PinnedRows) -> Result<()> {
        if self.cache.is_some() && self.open()?.cached.is_none() {
            // The walk came to the block, so its entry is here, unless that failed.
            self.block_entry(&self.rows()?)?;
        }
        let (kb, b) = (self.rows()?, &self.block);
        let entry = match &self.open()?.cached {
            Some((p, _, at)) => Some((p, *at)),
            None => self.lent_of(b).map(|(_, p, at)| (p, *at)),
        };
        let mut place = self.place;
        let (entry, at) = match entry {
            Some((p, at)) => (Some((p, &mut place)), at + b.offset),
            None => {
                let at = out.own().len();
                let len: usize = (self.row..to).map(|r| kb.raw(r) as usize).sum();
                if len == b.raw && b.stored != b.raw {
                    // All of the block: unpacked where it goes.
                    self.unpack(&kb, b, out.own())?;
                } else if len > 0 {
                    // The block is unpacked once, for all its runs of rows.
                    let all = if b.stored != b.raw {
                        self.bufs.block.get(|to| self.unpack(&kb, b, to))?
                    } else {
                        self.stored(b)?
                    };
                    let run = all.get(b.offset..b.offset + len);
                    let run = run.ok_or_else(|| corrupt("a value block of another length"))?;
                    out.own().extend_from_slice(run);
                }
                (None, at)
            }
        };
        let (mut last, mut end) = (b.offset, b.offset);
        out.block(entry, at, self.row..to, |r, keys| {
            kb.key_append(r, keys);
            let len = kb.raw(r) as usize;
            (last, end) = (end, end + len);
            len
        });
        if end > b.raw {
            return Err(corrupt("a value block of another length"));
        }
        self.place = place;
        self.yielded = self.yielded.saturating_add((to - 1 - self.row) as u64);
        self.block.offset = last;
        (self.offset_of, self.row, self.pos) = (to - 1, to - 1, to);
        Ok(())
    }

    /// The cache entry of block `b` of the current part, and where its value bytes
    /// start: the part itself, if it is an entry; else that of the frame that was read,
    /// made and admitted if it is not there. `None` without a cache.
    fn entry_of(&self, kb: &KeyBlock<'_>, b: &BlockAt) -> Result<Option<Lent>> {
        let (o, mut cache) = (self.open()?, self.cache);
        if let Some((p, no, at)) = &o.cached {
            // In an entry `b` has number 0, whichever block of its frame it is.
            let id = BlockId::entry(o.page(), *no);
            return Ok(Some((id, Arc::clone(p), *at)));
        }
        if !cache.is_some() {
            return Ok(None);
        }
        if let Some(l) = self.lent_of(b) {
            return Ok(Some(l.clone()));
        }
        let (t, no) = (self.t(), o.page());
        let id = BlockId::entry(no, b.no);
        if let Some(p) = cache.get_block(t.footer.object_id, id) {
            let at = p.all().len() - KeyBlock::parse_entry(p.all())?.1.len();
            return Ok(Some((id, p, at)));
        }
        let page = self.span.page(no.into());
        let page = page.ok_or_else(|| corrupt("a frame that was not read"))?;
        let scratch = &mut self.bufs.own.borrow_mut().reader.scratch;
        let dicts = self.table.frame_dicts(t);
        let p = t.admit(kb, no, b, &mut cache, scratch, |to| {
            unpack_block(page, b, kb.dict(), &dicts, to)
        })?;
        let at = p.all().len() - b.raw;
        Ok(Some((id, p, at)))
    }

    /// Adds the rows of the current block from its first, the current one, up to
    /// `to` to `out`: first the keys, then the block, unpacked there. So the last row
    /// ends where `out` ends, as after any other row.
    fn take_block(&mut self, to: usize, gone: &mut Gone, out: &mut RangeBuf) -> Result<()> {
        let (kb, b) = (self.rows()?, &self.block);
        let from = b.rows.start;
        let live = |r: &usize| !kb.row(*r).delete;
        let keys: usize = (from..to).filter(live).map(|r| kb.key_len(r)).sum();
        let base = out.bytes().len() + keys;
        let mut value = base;
        for r in (from..to).filter(live) {
            let at = out.bytes().len();
            kb.key_append(r, out.bytes());
            let end = value + kb.raw(r) as usize;
            out.row_at(at, value..end);
            value = end;
        }
        if self.unpacks(b) && b.raw > 0 {
            self.unpack(&kb, b, out.bytes())?;
        } else {
            out.bytes().extend_from_slice(self.stored(b)?);
        }
        if value != base + b.raw || out.bytes().len() != value {
            return Err(corrupt("a value block of another length"));
        }
        gone.on = false;
        if kb.row(to - 1).delete {
            gone.key.clear();
            kb.key_append(to - 1, &mut gone.key);
            gone.on = true;
        }
        self.yielded = self.yielded.saturating_add((to - 1 - from) as u64);
        (self.row, self.pos) = (to - 1, to);
        // The end value behind it, if there is one, finds its place anew.
        self.block = NO_BLOCK;
        Ok(())
    }
}

/// What a walk over frames needs from the index.
impl TableIter<'_> {
    /// Frames of the table; on a shell, of the index page in hand.
    fn frames(&self) -> u32 {
        match (&self.leaf, &self.t().shell) {
            (Some(l), _) => l.starts.len() as u32 - 1,
            (None, Some(_)) => 0,
            (None, None) => self.t().footer.frames,
        }
    }

    /// The first page of frame `no`; for `frames()` that of the frame behind the
    /// last one, or the page behind the frames.
    fn page(&self, no: u32) -> Result<u32> {
        let at = match &self.leaf {
            Some(l) => l.starts.get(no as usize).map(|at| (at / PAGE) as u32),
            None => self.t().index.start(no as usize),
        };
        at.ok_or_else(|| corrupt("a frame past the index"))
    }

    fn entry(&self, no: u32) -> Result<FrameAt<'_>> {
        let t = self.t();
        match &self.leaf {
            Some(l) => frame_of(&t.footer, t.view(&l.page)?, no as usize),
            None => {
                (t.index.nth(no as usize, t.k)).ok_or_else(|| corrupt("a frame past the index"))
            }
        }
    }

    /// The parts of frame `no` that the cache can hold: its value blocks, or one
    /// if it has none.
    fn blocks(&self, no: u32) -> Result<usize> {
        Ok(match &self.leaf {
            Some(_) => usize::from(self.entry(no)?.blocks).max(1),
            None => self.t().index.entries(no as usize),
        })
    }

    /// On a shell, past the frames of the index page in hand: takes the next
    /// one, or the one before. `false`: there is none, or all are in memory.
    fn cross(&mut self, forward: bool) -> Result<bool> {
        let mut cache = self.cache;
        let t = self.t();
        let (Some(l), Some(sh)) = (&self.leaf, &t.shell) else {
            return Ok(false);
        };
        let lost = || corrupt("index: a page out of place");
        let v = t.view(&l.page)?;
        let first = u64::from(v.aux()) * PAGE;
        let end = *l.starts.last().ok_or_else(lost)?;
        // The first frame is on page 0, and the last one's pages end the frames, so the page beside is one of level 0.
        let no = if forward {
            if end == u64::from(t.footer.frame_pages) * PAGE {
                return Ok(false);
            }
            v.page_no() + 1
        } else {
            if first == 0 {
                return Ok(false);
            }
            v.page_no() - 1
        };
        let page = t.index_page(sh, no, 0, &mut cache, &mut ReadScratch::new())?;
        self.hold(page)?;
        let l = self.leaf.as_ref().ok_or_else(lost)?;
        let touches = if forward {
            l.starts.first().is_some_and(|at| at / PAGE == end / PAGE)
        } else {
            l.starts.last() == Some(&first)
        };
        if touches { Ok(true) } else { Err(lost()) }
    }

    /// The last frame with rows below the bound, and whether the bound is in it.
    /// `None`: no bound.
    fn last(&mut self) -> Result<Option<(u32, bool)>> {
        let Some(u) = &self.upper else {
            return Ok(None);
        };
        if self.last.is_none() {
            let t = self.t();
            let i = match &self.leaf {
                Some(l) => {
                    let v = t.view(&l.page)?;
                    Some(v.seek_internal(u.key(), MAX_SEQ)).filter(|&i| i < v.len())
                }
                None => {
                    let at = (t.index).find(u.key(), MAX_SEQ, t.k, &mut Near::default())?;
                    at.map(|a| a.no as usize)
                }
            };
            self.last = Some(match i {
                Some(i) => (i as u32, true),
                None => (self.frames().saturating_sub(1), false),
            });
        }
        Ok(self.last)
    }

    /// The first frame with rows at or after the lower bound.
    fn first(&mut self) -> Result<u32> {
        let Some(u) = &self.lower else {
            return Ok(0);
        };
        if let Some(first) = self.first {
            return Ok(first);
        }
        let t = self.t();
        let i = match &self.leaf {
            Some(l) => t.view(&l.page)?.seek_internal(u.key(), MAX_SEQ) as u32,
            None => (t.index)
                .find(u.key(), MAX_SEQ, t.k, &mut Near::default())?
                .map_or(self.frames(), |a| a.no),
        };
        self.first = Some(i);
        Ok(i)
    }

    /// Entries the limit still asks for; `None` without one, or once it is
    /// spent.
    fn left(&self) -> Option<u64> {
        let left = self.limit?.saturating_sub(self.yielded);
        (left > 0).then_some(left)
    }
}
