//! The index of a frame table: index pages ([`crate::page`]), with one
//! entry for each frame at level 0, its last key and that row's sequence number.
//! The value of an entry has 5 bytes ([`FrameValue`]):
//!
//! ```text
//! 0  u16  pages from this frame's first page to the next frame's, at least 1
//! 2  u8   where the frame starts in its first page, in units of 16 bytes
//! 3  u8   its value blocks, without its end value
//! 4  u8   its rows
//! ```
//!
//! All pages are held as the file has them and searched in place. Beside them
//! lie, in memory only:
//!
//! - the first bytes of the last key of every frame ([`Heads`]): most keys
//!   differ from all of them there, and are led to their frame without a page;
//! - for every value block but the first of its frame, the first bytes of its
//!   first key, once the frame was read ([`Index::learn`]): they lead a key to
//!   its block, and so to its entry in the block cache.

use std::cmp::Ordering;
use std::ops::RangeInclusive;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU32, AtomicU64};

use gluon_simd::Kernels;

use crate::error::{Error, Result};
use crate::fence::Heads;
use crate::frame::{MAX_BLOCKS, UNIT};
use crate::key::{MAX_KEY_LEN, Seq, head};
use crate::page::{IndexPageView, PAGE_SIZE, PageBuf, PageEntry, ViewMeta};
use crate::table_base::footer::Footer;
use crate::table_base::index::check_level_links;

use super::corrupt;

#[derive(Debug, Default)]
pub(super) struct Index {
    /// Level 0 first, the root last.
    pages: Vec<PageBuf>,
    metas: Vec<ViewMeta>,
    /// The number of the first frame of each level 0 page.
    frames: Vec<u32>,
    /// The first page of each frame.
    ///
    /// Beside it the first of its places in `firsts`: as many as it has value
    /// blocks, or none for fewer than 2. A last element has the page behind the
    /// frames and closes the places.
    starts: Box<[Start]>,
    /// The heads of the last keys of the frames.
    heads: Heads,
    /// The first page of the index in the file.
    first: u32,
    /// Per frame, the checksum of the bytes that last passed every rule of a
    /// frame and agreed with its entry; 0: none has. In memory only.
    checked: Box<[AtomicU64]>,
    /// Place 0 of a frame: the length of its keys' common prefix, plus 1; 0: not
    /// read yet. Place `b`: the head after that prefix of the first key of block
    /// `b`.
    firsts: Box<[AtomicU32]>,
}

/// Where the last key of a call was found: a level 0 page of the index and an
/// entry (from 1; 0: nowhere). Only a guess: every use compares the keys.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Near {
    page: u32,
    entry: u32,
}

/// The page of a frame, and its first place in `Index::firsts`.
#[derive(Debug)]
struct Start {
    page: u32,
    place: u32,
}

const PAGE: u64 = PAGE_SIZE as u64;

/// The value of an entry of level 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FrameValue {
    /// Pages to the first page of the next frame, or to the end of the frames.
    pages: u16,
    /// Where the frame starts in its first page, in units.
    start: u8,
    blocks: u8,
    rows: u8,
}

impl FrameValue {
    const LEN: usize = 5;

    fn to_bytes(self) -> [u8; Self::LEN] {
        let [a, z] = self.pages.to_le_bytes();
        [a, z, self.start, self.blocks, self.rows]
    }

    #[inline]
    fn of(&[a, z, start, blocks, rows]: &[u8; Self::LEN]) -> FrameValue {
        FrameValue {
            pages: u16::from_le_bytes([a, z]),
            start,
            blocks,
            rows,
        }
    }

    /// The place of the frame, whose first page is `page`.
    #[inline]
    fn place(&self, page: u32) -> u64 {
        u64::from(page) * PAGE + u64::from(self.start) * UNIT as u64
    }
}

/// The entries of level 0 of an index that is being written: one for each frame,
/// in order.
#[derive(Debug, Default)]
pub(crate) struct FrameRefs {
    keys: Vec<u8>,
    key_ends: Vec<usize>,
    seqs: Vec<Seq>,
    pages: Vec<u32>,
    values: Vec<FrameValue>,
}

/// Makes room for `more` in a list that is held until its table is finished, and
/// for an eighth of what it has: one that doubles holds up to twice what it needs.
pub(crate) fn room<T>(list: &mut Vec<T>, more: usize) {
    if list.capacity() - list.len() < more {
        list.reserve_exact(more + list.len() / 8);
    }
}

impl FrameRefs {
    /// Adds the frame that starts at place `at` of the file, whose last row is
    /// `key` at `seq`. `next`: the place of the next frame, or the end of the
    /// last page.
    pub(crate) fn push(
        &mut self,
        (at, next): (u64, u64),
        (key, seq): (&[u8], Seq),
        blocks: usize,
        rows: usize,
    ) -> Result<()> {
        let bad = || Error::InvalidArgument("frame: a place that the index cannot hold".into());
        let page = u32::try_from(at / PAGE).map_err(|_| bad())?;
        let pages = (next / PAGE).checked_sub(at / PAGE).filter(|&n| n > 0);
        let start = at % PAGE;
        if !start.is_multiple_of(UNIT as u64) || blocks > MAX_BLOCKS {
            return Err(bad());
        }
        room(&mut self.values, 1);
        self.values.push(FrameValue {
            pages: pages.and_then(|n| n.try_into().ok()).ok_or_else(bad)?,
            // Below 256.
            start: (start / UNIT as u64) as u8,
            blocks: blocks as u8,
            rows: u8::try_from(rows).ok().filter(|&n| n > 0).ok_or_else(bad)?,
        });
        room(&mut self.pages, 1);
        self.pages.push(page);
        room(&mut self.keys, key.len());
        self.keys.extend_from_slice(key);
        room(&mut self.key_ends, 1);
        self.key_ends.push(self.keys.len());
        room(&mut self.seqs, 1);
        self.seqs.push(seq);
        Ok(())
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        self.keys.capacity()
            + self.key_ends.capacity() * size_of::<usize>()
            + self.seqs.capacity() * size_of::<Seq>()
            + self.pages.capacity() * size_of::<u32>()
            + self.values.capacity() * size_of::<FrameValue>()
    }

    pub(crate) fn rows(&self) -> usize {
        self.values.len()
    }

    /// The last key and sequence number of frame `i`, and its first page.
    pub(crate) fn row(&self, i: usize) -> (&[u8], Seq, u32) {
        let from = i.checked_sub(1).map_or(0, |b| self.key_ends[b]);
        (
            &self.keys[from..self.key_ends[i]],
            self.seqs[i],
            self.pages[i],
        )
    }

    /// The value of the entry of frame `i`.
    pub(crate) fn value(&self, i: usize) -> [u8; FrameValue::LEN] {
        self.values[i].to_bytes()
    }
}

/// What the index says about one frame.
#[derive(Debug, Clone, Copy)]
pub(super) struct FrameAt<'t> {
    /// Its number, counted in the table; on a shell counted in its index page.
    pub no: u32,
    /// Its place in the file.
    pub at: u64,
    /// The place of the next frame, or the end of the frames: where the list of
    /// a cut end value ends. `None` on a shell for the last frame of an index
    /// page: the next page says it.
    pub end: Option<u64>,
    /// The first page of the next frame, or the page behind the frames.
    pub next_page: u32,
    /// Its value blocks, without its end value.
    pub blocks: u8,
    pub rows: u8,
    /// Its entry: the last row.
    leaf: IndexPageView<'t>,
    entry: usize,
}

impl FrameAt<'_> {
    /// Its first page.
    #[inline]
    pub(super) fn page(&self) -> u32 {
        // `Index::load` and `check_page` bounded it.
        (self.at / PAGE) as u32
    }

    /// The order of the key of its last row and `key`.
    #[inline]
    pub(super) fn cmp_last(&self, key: &[u8]) -> Ordering {
        self.leaf.cmp_key(self.entry, key)
    }

    /// The sequence number of its last row.
    #[inline]
    pub(super) fn last_seq(&self) -> Seq {
        self.leaf.seq_at(self.entry)
    }
}

/// Pages of the first `i` frames of a level 0 page with values `values`.
///
/// Scalar; one loop over 5-byte lanes.
#[inline]
fn pages_before(values: &[[u8; FrameValue::LEN]], i: usize) -> u32 {
    let pages = |v| u32::from(FrameValue::of(v).pages);
    values.iter().take(i).map(pages).sum()
}

fn values<'t>(v: &IndexPageView<'t>) -> &'t [[u8; FrameValue::LEN]] {
    v.vheap().as_chunks().0
}

/// Frame `i` of level 0 page `v`, whose first page is `page` and which is number
/// `no`. `after`: the start of the frame behind the last one of `v`, if known.
fn frame_at(
    v: IndexPageView<'_>,
    i: usize,
    page: u32,
    no: u32,
    after: impl FnOnce() -> Option<u8>,
) -> Option<FrameAt<'_>> {
    let all = values(&v);
    let f = FrameValue::of(all.get(i)?);
    let next_page = page + u32::from(f.pages);
    let start = match all.get(i + 1) {
        Some(next) => Some(FrameValue::of(next).start),
        None => after(),
    };
    Some(FrameAt {
        no,
        at: f.place(page),
        end: start.map(|s| u64::from(next_page) * PAGE + u64::from(s) * UNIT as u64),
        next_page,
        blocks: f.blocks,
        rows: f.rows,
        leaf: v,
        entry: i,
    })
}

/// Frame `i` of level 0 page `v` of a table with footer `f` whose index is not in
/// memory.
pub(super) fn frame_of<'t>(f: &Footer, v: IndexPageView<'t>, i: usize) -> Result<FrameAt<'t>> {
    let page = v.aux() + pages_before(values(&v), i);
    let last = v.aux() + pages_before(values(&v), v.len()) == f.frame_pages;
    frame_at(v, i, page, i as u32, || last.then_some(0))
        .ok_or_else(|| corrupt("index: a page out of place"))
}

/// Replaces what `out` holds with the place of each frame of level 0 page `v`, and
/// the start of the page in which the next frame starts. The place of the first is
/// the end of the last frame of the page before `v`.
pub(super) fn starts_of(v: &IndexPageView<'_>, out: &mut Vec<u64>) {
    out.clear();
    let mut page = v.aux();
    for value in values(v) {
        let value = FrameValue::of(value);
        out.push(value.place(page));
        // `check_page` bounded the sum.
        page += u32::from(value.pages);
    }
    out.push(u64::from(page) * PAGE);
}

/// Checks page `no` of the index of the table with footer `f`, which a reader
/// expects at `level`.
pub(super) fn check_page<'p>(
    f: &Footer,
    b: &'p PageBuf,
    no: u32,
    level: u8,
    seed: u64,
    k: &'static Kernels,
) -> Result<IndexPageView<'p>> {
    let v = IndexPageView::parse(b, no, level, f.object_id, seed, k)?;
    if v.is_empty() {
        return Err(corrupt("index: a page without entries"));
    }
    if level == 0 {
        check_values(&v)?;
        // So that no sum of the pages before a frame overflows.
        let pages = u64::from(v.aux()) + u64::from(pages_before(values(&v), v.len()));
        if pages > u64::from(f.frame_pages) {
            return Err(corrupt("index: more frames than the footer says"));
        }
    }
    Ok(v)
}

/// Checks the root page of the index alone.
pub(super) fn check_root(
    f: &Footer,
    b: &PageBuf,
    seed: u64,
    k: &'static Kernels,
) -> Result<ViewMeta> {
    let level = f
        .index_levels
        .checked_sub(1)
        .ok_or_else(|| corrupt("index: no levels"))?;
    let v = check_page(f, b, f.index_root, level, seed, k)?;
    if v.cont_prev() || v.cont_next() {
        return Err(corrupt("index: a root that is not alone in its level"));
    }
    if v.cmp_key(v.len() - 1, &f.largest).is_ne() {
        return Err(corrupt("index: its last key is not the footer's"));
    }
    Ok(v.detach())
}

impl Index {
    /// Checks the whole tree in `pages`, the index of the table with footer `f`.
    pub(super) fn load(
        f: &Footer,
        pages: Vec<PageBuf>,
        seed: u64,
        k: &'static Kernels,
    ) -> Result<Index> {
        let views = |lo: usize, hi: usize, level: u8| -> Result<Vec<IndexPageView<'_>>> {
            let no = |i: usize| f.index_first + i as u32;
            (lo..hi)
                .map(|i| check_page(f, &pages[i], no(i), level, seed, k))
                .collect()
        };
        let mut scratch = PageEntry {
            key: Vec::with_capacity(MAX_KEY_LEN),
            seq: 0,
        };
        let mut metas = Vec::with_capacity(pages.len());
        // From the root down; `lo` is the first page of the level.
        let mut lo = pages.len() - 1;
        let mut level = f.index_levels - 1;
        let mut cur = views(lo, lo + 1, level)?;
        while level > 0 {
            check_level_links(&cur, &mut scratch)?;
            metas.splice(0..0, cur.iter().map(IndexPageView::detach));
            let children: usize = cur.iter().map(IndexPageView::len).sum();
            let child_lo = lo
                .checked_sub(children)
                .ok_or_else(|| corrupt("index: more children than pages"))?;
            let below = views(child_lo, lo, level - 1)?;
            let mut next = child_lo;
            for v in &cur {
                if v.aux() != f.index_first + next as u32 {
                    return Err(corrupt("index: a page names other children"));
                }
                for i in 0..v.len() {
                    v.entry_into(i, &mut scratch);
                    let c = &below[next - child_lo];
                    if !c.entry_is(c.len() - 1, &scratch.key, scratch.seq) {
                        return Err(corrupt("index: a separator is not its page's last key"));
                    }
                    next += 1;
                }
            }
            (cur, lo, level) = (below, child_lo, level - 1);
        }
        if lo != 0 {
            return Err(corrupt("index: pages of no level"));
        }
        check_level_links(&cur, &mut scratch)?;
        metas.splice(0..0, cur.iter().map(IndexPageView::detach));

        let mut frames = Vec::with_capacity(cur.len());
        let mut starts = Vec::with_capacity(f.frames as usize + 1);
        let (mut place, mut all_blocks, mut all_rows) = (0u32, 0u64, 0u64);
        let (mut page, mut n) = (0u64, 0u64);
        for v in &cur {
            if u64::from(v.aux()) != page {
                return Err(corrupt("index: a level 0 page starts at another frame"));
            }
            frames.push(n as u32);
            // The sum below is checked against the file before `starts` is used.
            let mut next = v.aux();
            for value in values(v) {
                let value = FrameValue::of(value);
                if starts.is_empty() && value.start != 0 {
                    return Err(corrupt("index: the first frame is not at the start"));
                }
                starts.push(Start { page: next, place });
                next = next.saturating_add(value.pages.into());
                // The footer bounds the sums, which are checked below.
                let blocks = value.blocks;
                place = place.saturating_add(if blocks > 1 { blocks.into() } else { 0 });
                all_blocks += u64::from(blocks);
                all_rows += u64::from(value.rows);
            }
            page += u64::from(pages_before(values(v), v.len()));
            n += v.len() as u64;
            if page > u64::from(f.frame_pages) || n > u64::from(f.frames) {
                return Err(corrupt("index: more frames than the footer says"));
            }
        }
        if page != u64::from(f.frame_pages) || n != u64::from(f.frames) {
            return Err(corrupt("index: fewer frames than the footer says"));
        }
        if all_blocks != u64::from(f.blocks) {
            return Err(corrupt("index: other value blocks than the footer says"));
        }
        if all_rows != f.entries {
            return Err(corrupt("index: other rows than the footer says"));
        }
        starts.push(Start {
            page: f.frame_pages,
            place,
        });
        let last = cur.last().map(|v| v.cmp_key(v.len() - 1, &f.largest));
        if last != Some(std::cmp::Ordering::Equal) {
            return Err(corrupt("index: its last key is not the footer's"));
        }
        if let Some(v) = cur.first() {
            v.entry_into(0, &mut scratch);
        }
        let heads = Heads::build(n as usize, &scratch.key, &f.largest, |add| {
            let mut e = scratch.clone();
            for v in &cur {
                for i in 0..v.len() {
                    v.entry_into(i, &mut e);
                    add(&e.key);
                }
            }
        });
        drop(cur);
        Ok(Index {
            first: f.index_first,
            pages,
            metas,
            frames,
            starts: starts.into(),
            heads,
            checked: (0..n).map(|_| AtomicU64::new(0)).collect(),
            firsts: (0..place).map(|_| AtomicU32::new(0)).collect(),
        })
    }

    fn view(&self, i: usize, k: &'static Kernels) -> Option<IndexPageView<'_>> {
        let (page, meta) = (self.pages.get(i)?, self.metas.get(i)?);
        Some(IndexPageView::attach(page, k, *meta))
    }

    /// Frame `i` of level 0 page number `at`.
    fn frame(&self, at: usize, i: usize, k: &'static Kernels) -> Option<FrameAt<'_>> {
        let no = *self.frames.get(at)? + i as u32;
        let page = self.starts.get(no as usize)?.page;
        frame_at(self.view(at, k)?, i, page, no, || {
            if at + 1 == self.frames.len() {
                return Some(0);
            }
            let next = self.view(at + 1, k)?;
            values(&next).first().map(|v| FrameValue::of(v).start)
        })
    }

    /// The first page of frame `no`; for the number of frames, the page behind them.
    #[inline]
    pub(super) fn start(&self, no: usize) -> Option<u32> {
        Some(self.starts.get(no)?.page)
    }

    /// Frame `no` of the table.
    pub(super) fn nth(&self, no: usize, k: &'static Kernels) -> Option<FrameAt<'_>> {
        Some(self.nth_near(no, k)?.0)
    }

    /// [`Index::nth`], and its place.
    #[inline]
    fn nth_near(&self, no: usize, k: &'static Kernels) -> Option<(FrameAt<'_>, Near)> {
        let at = self.frames.partition_point(|&f| f as usize <= no);
        let at = at.checked_sub(1)?;
        let first = *self.frames.get(at)?;
        let i = no - first as usize;
        let near = Near {
            page: at as u32,
            entry: i as u32 + 1,
        };
        Some((self.frame(at, i, k)?, near))
    }

    /// The frame at `near`, if `key` lies after the last key of the frame before
    /// it and before its own last key. Then no other frame can hold it, at any
    /// snapshot.
    fn find_near(&self, key: &[u8], k: &'static Kernels, near: Near) -> Option<FrameAt<'_>> {
        let i = (near.entry as usize).checked_sub(1)?;
        let page = near.page as usize;
        self.frames.get(page)?;
        let v = self.view(page, k)?;
        let between =
            (1..v.len()).contains(&i) && v.cmp_key(i, key).is_gt() && v.cmp_key(i - 1, key).is_lt();
        if between {
            self.frame(page, i, k)
        } else {
            None
        }
    }

    /// The first frame whose last row is at or after `key` at `snapshot`: the
    /// only one that can hold the version a reader sees there. Looks at `near`
    /// first, and leaves the place there for the next key.
    pub(super) fn find(
        &self,
        key: &[u8],
        snapshot: Seq,
        k: &'static Kernels,
        near: &mut Near,
    ) -> Result<Option<FrameAt<'_>>> {
        if let Some(at) = self.find_near(key, k, *near) {
            return Ok(Some(at));
        }
        // No frame ends with `key`, at any snapshot.
        if let Some(no) = self.heads.below(key, k) {
            if no + 1 == self.starts.len() {
                return Ok(None);
            }
            if let Some((at, place)) = self.nth_near(no, k) {
                *near = place;
                return Ok(Some(at));
            }
        }
        self.walk(key, snapshot, k, near)
    }

    /// [`Index::find`] by the pages, from the root down.
    fn walk(
        &self,
        key: &[u8],
        snapshot: Seq,
        k: &'static Kernels,
        near: &mut Near,
    ) -> Result<Option<FrameAt<'_>>> {
        let lost = || corrupt("index: a page out of place");
        let Some(mut at) = self.pages.len().checked_sub(1) else {
            return Ok(None);
        };
        // `load` checked the tree, so every step goes to a lower page.
        loop {
            let v = self.view(at, k).ok_or_else(lost)?;
            let i = v.seek_internal(key, snapshot);
            if i == v.len() {
                return Ok(None);
            }
            if at < self.frames.len() {
                *near = Near {
                    page: at as u32,
                    entry: i as u32 + 1,
                };
                return self.frame(at, i, k).map(Some).ok_or_else(lost);
            }
            let child = (v.aux() + i as u32).checked_sub(self.first);
            at = child
                .map(|c| c as usize)
                .filter(|&c| c < at)
                .ok_or_else(lost)?;
        }
    }

    /// The checksum of frame `no` when it last passed every rule. `None` on a
    /// shell, which has no index in memory.
    pub(super) fn checked(&self, no: usize) -> Option<&AtomicU64> {
        self.checked.get(no)
    }

    /// The places of frame `no` in `firsts`.
    #[inline]
    fn firsts(&self, no: usize) -> Option<&[AtomicU32]> {
        let [at, next] = self.starts.get(no..no + 2)? else {
            return None;
        };
        self.firsts.get(at.place as usize..next.place as usize)
    }

    /// Remembers where the blocks of frame `no`, which was checked, start.
    /// `prefix`: bytes that all its keys share; `heads`: for each block but the
    /// first, the [`head`] after that prefix of the key of its first row. So a key
    /// is led to its block by [`Index::blocks`] as long as the table is open.
    pub(super) fn learn(&self, no: usize, prefix: usize, heads: impl Iterator<Item = i32>) {
        // The numbers of blocks are the same: the caller compared them.
        let Some([first, rest @ ..]) = self.firsts(no) else {
            return;
        };
        if first.load(Relaxed) != 0 {
            return;
        }
        for (at, head) in rest.iter().zip(heads) {
            at.store(head as u32, Relaxed);
        }
        // Every thread that comes here stores the same.
        first.store(prefix as u32 + 1, Release);
    }

    /// The value blocks of frame `no` that may hold a version of `key`, or the
    /// place where it would be: nearly always one. More if the first keys of
    /// some start as `key` does, or are `key`. `None`: the frame was not read
    /// yet, or the index is not in memory. `key` lies after the last key of the
    /// frame before, and at or before the last one of this.
    ///
    /// Scalar; one loop over at most 15 heads.
    #[inline]
    pub(super) fn blocks(&self, no: usize, key: &[u8]) -> Option<RangeInclusive<usize>> {
        let Some((prefix, rest)) = self.firsts(no)?.split_first() else {
            return Some(0..=0);
        };
        let cp = (prefix.load(Acquire) as usize).checked_sub(1)?;
        // A key without the prefix is in no block: any will say so.
        let want = head(key.get(cp..).unwrap_or(&[]));
        let (mut lt, mut le) = (0, 0);
        for at in rest {
            let at = at.load(Relaxed) as i32;
            lt += usize::from(at < want);
            le += usize::from(at <= want);
        }
        Some(lt..=le)
    }

    /// Entries that the block cache can hold of frame `no`.
    pub(super) fn entries(&self, no: usize) -> usize {
        self.firsts(no).map_or(1, |f| f.len().max(1))
    }

    /// The root page.
    pub(super) fn root(&self) -> Option<&PageBuf> {
        self.pages.last()
    }

    /// At most the bytes of [`Index::memory_bytes`] for the index
    /// of the table with footer `f`.
    pub(super) fn bytes_of(f: &Footer) -> u64 {
        let page = PAGE_SIZE + size_of::<ViewMeta>() + size_of::<u32>();
        let frame = size_of::<Start>() + size_of::<AtomicU64>();
        let firsts = u64::from(f.blocks) * size_of::<u32>() as u64 + size_of::<Start>() as u64;
        let heads = Heads::bytes_of(f.frames as usize) + f.largest.len();
        u64::from(f.index_pages) * page as u64
            + u64::from(f.frames) * frame as u64
            + firsts
            + heads as u64
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.pages.capacity() * PAGE_SIZE
            + self.metas.capacity() * size_of::<ViewMeta>()
            + self.frames.capacity() * size_of::<u32>()
            + self.starts.len() * size_of::<Start>()
            + self.checked.len() * size_of::<AtomicU64>()
            + self.firsts.len() * size_of::<u32>()
            + self.heads.memory_bytes()
    }
}

/// Every value of a level 0 page has 5 bytes, and says what a frame can be.
fn check_values(v: &IndexPageView<'_>) -> Result<()> {
    let ok = v.vheap().len() == FrameValue::LEN * v.len()
        && (0..v.len()).all(|i| v.slot(i).len() == FrameValue::LEN)
        && values(v)
            .iter()
            .map(FrameValue::of)
            .all(|f| f.pages > 0 && usize::from(f.blocks) <= MAX_BLOCKS && f.rows > 0);
    if ok {
        Ok(())
    } else {
        Err(corrupt("index: the value of a frame"))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::key::MAX_SEQ;
    use crate::page::ObjectIdentity;
    use crate::range_del::FragListBuilder;
    use crate::table::{TableBuilder, TableOptions};
    use crate::table_base::index::write_index;
    use crate::table_base::sink::MemSink;

    const ID: ObjectIdentity = ObjectIdentity {
        store_uuid: *b"frame-index-test",
        origin_shard: 0,
        object_id: 9,
        nonce: 5,
    };

    /// A frame of a table that was never written: where it starts, its last row,
    /// value blocks and rows.
    #[derive(Clone)]
    struct Made {
        at: u64,
        key: Vec<u8>,
        seq: Seq,
        blocks: usize,
        rows: usize,
    }

    fn key(i: u64) -> Vec<u8> {
        let mut k = format!("k{i:06}").into_bytes();
        k.resize(150, b'.');
        k
    }

    /// 1,492 frames whose last keys are every 6th one; every 40th of those is the
    /// last key of 3 frames. Some frames take several pages, and some start behind
    /// the tail of the one before.
    fn frames() -> (Vec<Made>, u32) {
        let mut out = Vec::new();
        let mut at = 0;
        for i in 0..1_420u64 {
            let versions = if i % 40 == 0 { 3 } else { 1 };
            for v in (0..versions).rev() {
                let n = out.len();
                out.push(Made {
                    at,
                    key: key(6 * i),
                    seq: 1 + 10 * v,
                    blocks: n % 17,
                    rows: 1 + n % 255,
                });
                at = (at / PAGE + 1) * PAGE;
                if n % 9 == 0 {
                    at += (n as u64 % 5) * PAGE + 16 * (n as u64 % 190);
                }
            }
        }
        (out, at.div_ceil(PAGE) as u32)
    }

    /// The footer and the index pages of `frames` in a table of `pages` pages of
    /// frames.
    fn written(frames: &[Made], pages: u32) -> (Footer, Vec<PageBuf>) {
        let mut refs = FrameRefs::default();
        for (i, f) in frames.iter().enumerate() {
            let end = u64::from(pages) * PAGE;
            let next = frames.get(i + 1).map_or(end, |n| n.at);
            let last = (&f.key[..], f.seq);
            refs.push((f.at, next), last, f.blocks, f.rows).unwrap();
        }
        // The rest of the footer is that of a table without frames.
        let mut b = TableBuilder::new(MemSink::default(), TableOptions::default(), ID, None);
        let mut list = FragListBuilder::with_capacity(1, 1, 2);
        list.push(b"a", Some(b"c"), &[7]).unwrap();
        b.range_dels(Arc::new(list.finish())).unwrap();
        let mut f = b.finish().unwrap().1.footer;
        let (mut sink, k) = (MemSink::default(), gluon_simd::kernels());
        let done = write_index(&mut sink, &refs, ID, k, pages, &mut |_| ());
        (f.index_pages, f.index_levels) = done.unwrap();
        f.index_first = pages;
        f.index_root = pages + f.index_pages - 1;
        f.frames = frames.len() as u32;
        f.frame_pages = pages;
        f.entries = frames.iter().map(|f| f.rows as u64).sum();
        f.largest = frames[frames.len() - 1].key.clone();
        f.blocks = frames.iter().map(|f| f.blocks as u32).sum();
        (f, sink.pages)
    }

    fn load(f: &Footer, pages: &[PageBuf]) -> Result<Index> {
        let k = gluon_simd::kernels();
        Index::load(f, pages.to_vec(), ID.seed(), k)
    }

    type Place = (u32, u64, Option<u64>, u8, u8, Seq);

    fn place(a: Option<FrameAt<'_>>) -> Option<Place> {
        a.map(|a| (a.no, a.at, a.end, a.blocks, a.rows, a.last_seq()))
    }

    /// Every frame comes back as it was written, from the whole index and from a
    /// page of it alone, which does not know where its last frame ends.
    #[test]
    fn a_frame_has_its_place_end_rows_and_last_row() {
        let k = gluon_simd::kernels();
        let (made, pages) = frames();
        let (f, b) = written(&made, pages);
        let index = load(&f, &b).unwrap();
        assert!(index.frames.len() > 1, "more than one level 0 page");
        assert!(made.iter().any(|m| m.at % PAGE != 0));
        assert_eq!(index.start(made.len()), Some(pages));
        assert!(index.nth(made.len(), k).is_none());
        let (mut starts, mut open) = (Vec::new(), 0);
        for (no, m) in made.iter().enumerate() {
            let end = made.get(no + 1).map_or(u64::from(pages) * PAGE, |n| n.at);
            let at = index.nth(no, k).unwrap();
            let want = (m.blocks as u8, m.rows as u8, m.seq);
            assert_eq!((at.no as usize, at.at, at.end), (no, m.at, Some(end)));
            assert_eq!((at.blocks, at.rows, at.last_seq()), want);
            assert!(at.cmp_last(&m.key).is_eq());
            assert!(at.cmp_last(&key(999_999)).is_lt() && at.cmp_last(b"a").is_gt());
            assert_eq!(index.start(no), Some(at.page()));

            let leaf = index.frames.partition_point(|&f| f as usize <= no) - 1;
            let v = index.view(leaf, k).unwrap();
            let i = no - index.frames[leaf] as usize;
            let alone = frame_of(&f, v, i).unwrap();
            assert_eq!((alone.at, alone.next_page), (at.at, at.next_page));
            if i + 1 < v.len() || no + 1 == made.len() {
                assert_eq!(alone.end, at.end);
            } else {
                assert_eq!(alone.end, None);
                open += 1;
            }
            starts_of(&v, &mut starts);
            assert_eq!((starts.len(), starts[i]), (v.len() + 1, m.at));
            assert_eq!(starts[v.len()] % PAGE, 0);
            if i + 1 == v.len() {
                assert_eq!(starts[v.len()] / PAGE, u64::from(at.next_page));
            }
        }
        assert_eq!(open, index.frames.len() - 1);
    }

    /// From any place before, a key leads where it leads from nowhere.
    #[test]
    fn a_guess_never_changes_the_frame() {
        let k = gluon_simd::kernels();
        let (made, pages) = frames();
        let (f, b) = written(&made, pages);
        let index = &load(&f, &b).unwrap();
        let (mut same, mut led) = (0, 0);
        for i in 0..8_522u64 {
            // The key before, a near one, one far off, one further on.
            for from in [i.saturating_sub(1), i.saturating_sub(5), 1_501, i + 3] {
                for snapshot in [MAX_SEQ, 15, 1] {
                    let mut near = Near::default();
                    index.find(&key(from), 7, k, &mut near).unwrap();
                    same += u32::from(index.find_near(&key(i), k, near).is_some());
                    let got = index.find(&key(i), snapshot, k, &mut near).unwrap();
                    let want = index.walk(&key(i), snapshot, k, &mut Near::default());
                    assert_eq!(place(got), place(want.unwrap()), "{i} from {from}");
                }
            }
            let mut near = Near::default();
            let got = index.find(&key(i), 7, k, &mut near).unwrap();
            let want = index.walk(&key(i), 7, k, &mut Near::default());
            assert_eq!(place(got), place(want.unwrap()), "{i} from nowhere");
            // The first frame whose last row is not before the wanted one.
            let first = made.iter().position(|m| {
                (&m.key, std::cmp::Reverse(m.seq)) >= (&key(i), std::cmp::Reverse(7))
            });
            assert_eq!(got.map(|a| a.no as usize), first, "{i}");
            if got.is_some() {
                let mut there = Near::default();
                index.walk(&key(i), 7, k, &mut there).unwrap();
                assert_eq!((near.page, near.entry), (there.page, there.entry));
            }
            led += u32::from(index.heads.below(&key(i), k).is_some());
        }
        // All but the last keys of frames, whose head is in the tree.
        assert!(led > 500 && led < 8_522, "{led} keys led by their heads");
        for (key, want) in [(&b"a"[..], Some(0)), (b"l", Some(index.starts.len() - 1))] {
            assert_eq!(index.heads.below(key, k), want);
            let got = index.find(key, 7, k, &mut Near::default()).unwrap();
            let by_page = index.walk(key, 7, k, &mut Near::default()).unwrap();
            assert_eq!(place(got), place(by_page));
        }
        assert!(same > 5_000, "{same} guesses were right");
        // A place of another table.
        for (page, entry) in [(0, 9_999), (9_999, 1), (u32::MAX, u32::MAX)] {
            let near = Near { page, entry };
            assert!(index.find_near(&key(10), k, near).is_none());
        }
    }

    /// Entries that break a rule, under checksums that hold.
    #[test]
    fn an_index_that_disagrees_with_the_footer_is_refused() {
        let (made, pages) = frames();
        let refused = |made: &[Made], change: &dyn Fn(&mut Footer), what: &str| {
            let (mut f, b) = written(made, pages);
            change(&mut f);
            match load(&f, &b) {
                Err(Error::Corruption(m)) => assert!(m.contains(what), "{m}, not {what}"),
                other => panic!("{what}: {:?}", other.map(|_| ())),
            }
        };
        refused(&made, &|f| f.entries += 1, "other rows");
        refused(&made, &|f| f.blocks += 1, "other value blocks");
        refused(&made, &|f| f.frame_pages += 1, "fewer frames");
        refused(&made, &|f| f.frame_pages -= 1, "more frames");
        let mut late = made;
        late[0].at = 16;
        refused(&late, &|_| (), "not at the start");
    }

    #[test]
    fn a_place_that_the_index_cannot_hold_is_refused() {
        let mut r = FrameRefs::default();
        let mut push = |at, next, blocks, rows| r.push((at, next), (b"k", 1), blocks, rows);
        push(4096 + 16, 8192 + 2048, 16, 255).unwrap();
        push(8192, 8192 + 65_535 * 4096, 0, 1).unwrap();
        for (at, next, blocks, rows) in [
            // Two frames would start in one page.
            (4096, 4096 + 2048, 1, 1),
            (8192, 4096, 1, 1),
            (8192, 8192 + 65_536 * 4096, 1, 1),
            (8, 4096, 1, 1),
            (0, 4096, 17, 1),
            (0, 4096, 1, 0),
            (0, 4096, 1, 256),
            (4096 << 32, 4097 << 32, 1, 1),
        ] {
            assert!(push(at, next, blocks, rows).is_err(), "{at} {next}");
        }
        assert_eq!(r.rows(), 2);
        assert_eq!(r.value(0), [1, 0, 1, 16, 255]);
        assert_eq!(r.value(1), [255, 255, 0, 0, 1]);
    }
}
