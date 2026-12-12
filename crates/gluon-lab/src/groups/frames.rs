//! Spike P4: a table read from a file through a small page cache, for the
//! cold-ish cells (design 04 §2.3 and §2.4, P3's cold-read model made
//! real).
//!
//! [`FileSrc`] is a [`Src`] over a table file of 4 KiB pages. It keeps a
//! [`FrameCache`] of a fixed number of frames and reads what is missing
//! with `pread` (through `gluon_storage`'s `ReadableFile::read_block`: on
//! `StdFs::uncached`, one aligned OS read with `F_NOCACHE`, into a reused
//! buffer).
//!
//! Read rules (P3's model, design 03 §4.5's coalescing gap `g`):
//!
//! - **Key page.** Cached: no read. Cold: one read. When its group's run
//!   is at most `g + 1` pages, that read takes the whole group (the run
//!   starts right after the key page, so `g + 1` run pages leave at most
//!   `g` pages between the key page and any of them). A whole-group fetch
//!   always reads the whole group.
//! - **Several key pages** (a scan): the cold ones, plus the runs that the
//!   rule above takes, are read as ranges that coalesce through gaps of up
//!   to `g` pages.
//! - **Run values:** the cold pages under the wanted byte spans, coalesced
//!   through gaps of up to `g` pages.
//! - Every page read through a gap is moved but not admitted; every wanted
//!   page is admitted.
//!
//! Every page read is verified before it is admitted: a key page against
//! its checksum and trailer (design 03 §1.2), a run page against `rhash`
//! in its key page (design 04 §1.2). Large-region pages are admitted
//! unverified (no P4 cell has large values).
//!
//! **Decoded views (P4b).** A key page is decoded once, when it is
//! admitted: its [`PageView`] (header and hint line, 128 bytes) is kept
//! beside the frame, and [`Src::view`] builds lookups from it. A run page is
//! verified against `rhash` through its key page's view, without
//! re-parsing. Pages are verified once, at admission, never per access.
//!
//! **Whole-run rule (P4b, design 04 §3.4).** For a scan's values, per group
//! with a run of `r` pages: the wanted run pages minus the resident ones are
//! coalesced at gap `g` into `k` reads covering `p` pages; when
//! `p + g × k >= r` every non-resident page of the run is read instead.
//! [`IoStats::rule_whole`] and [`IoStats::rule_selective`] count the two
//! outcomes. Gets never apply it.
//!
//! **Cache.** Frames are allocated up to the budget. Key pages are
//! protected while they number at most `key_share` frames (P3's
//! recommendation: 100% of the budget); other frames are evicted first, in
//! CLOCK order; then key frames, in CLOCK order. Frames used by the current
//! operation are pinned until the next [`Src::begin`], so a page made
//! resident stays resident while the operation uses it.

use std::ops::Range;
use std::sync::Arc;

use gluon_storage::fs::{BlockBuf, ReadableFile};
use gluon_storage::{Error, Result};
use xxhash_rust::xxh3::xxh3_64_with_seed;

use super::fast::{FastIndex, KeyView, PageView, Src};
use super::layout::{T_CHECKSUM, T_OBJECT_ID, T_PAGE_NO, rd32, rd64};
use super::{PAGE_SIZE, Page, SEED_FILE, TableMeta, object_seed};

fn corrupt(msg: String) -> Error {
    Error::Corruption(format!("P4 file source: {msg}"))
}

const REF: u8 = 1;
const KEY: u8 = 2;

/// A fixed number of 4 KiB frames over one file's pages.
#[derive(Debug)]
pub struct FrameCache {
    budget: usize,
    share: usize,
    frames: Vec<Page>,
    /// Per frame: the decoded view, for frames holding a key page.
    views: Vec<PageView>,
    /// Per file page: frame + 1, or 0 when not cached.
    slot: Vec<u32>,
    /// Per frame: its page, flags and the operation that last used it.
    owner: Vec<u32>,
    flags: Vec<u8>,
    pin: Vec<u64>,
    keys: Vec<u32>,
    others: Vec<u32>,
    key_hand: usize,
    other_hand: usize,
    op: u64,
}

impl FrameCache {
    /// An empty cache of `budget` frames over a file of `pages` pages, key
    /// pages protected while they hold at most `share` frames.
    pub fn new(budget: usize, share: usize, pages: usize) -> FrameCache {
        FrameCache {
            budget,
            share: share.min(budget),
            frames: Vec::with_capacity(budget),
            views: Vec::with_capacity(budget),
            slot: vec![0; pages],
            owner: Vec::with_capacity(budget),
            flags: Vec::with_capacity(budget),
            pin: Vec::with_capacity(budget),
            keys: Vec::new(),
            others: Vec::new(),
            key_hand: 0,
            other_hand: 0,
            op: 1,
        }
    }

    /// Frames held.
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Frames holding key pages.
    pub fn key_frames(&self) -> usize {
        self.keys.len()
    }

    fn begin(&mut self) {
        self.op += 1;
    }

    fn frame_of(&self, p: u32) -> Option<usize> {
        match self.slot.get(p as usize) {
            Some(&s) if s != 0 => Some(s as usize - 1),
            _ => None,
        }
    }

    /// A hit: marks the frame used and pins it for this operation.
    fn touch(&mut self, p: u32) -> bool {
        match self.frame_of(p) {
            Some(f) => {
                self.flags[f] |= REF;
                self.pin[f] = self.op;
                true
            }
            None => false,
        }
    }

    fn get(&self, p: u32) -> Option<&[u8; PAGE_SIZE]> {
        self.frame_of(p).map(|f| self.frames[f].bytes())
    }

    /// Whether page `p` is resident (no pin, no reference bit).
    fn resident(&self, p: u32) -> bool {
        self.frame_of(p).is_some()
    }

    /// Key page `p`'s bytes and decoded view, when resident as a key page.
    fn key_view(&self, p: u32) -> Option<(&[u8; PAGE_SIZE], &PageView)> {
        let f = self.frame_of(p)?;
        (self.flags[f] & KEY != 0).then(|| (self.frames[f].bytes(), &self.views[f]))
    }

    /// Bytes the decoded views hold (one per frame).
    pub fn view_bytes(&self) -> usize {
        self.views.len() * std::mem::size_of::<PageView>()
    }

    /// Admits page `p` with `bytes` (a page just read and verified) and,
    /// for a key page, its decoded view.
    fn admit(&mut self, p: u32, bytes: &[u8], view: Option<PageView>) -> Result<()> {
        let key = view.is_some();
        if (p as usize) >= self.slot.len() || bytes.len() != PAGE_SIZE {
            return Err(corrupt(format!("admit of page {p} out of range")));
        }
        if self.touch(p) {
            return Ok(());
        }
        let f = if self.frames.len() < self.budget {
            self.frames.push(Page::zeroed());
            self.views.push(PageView::default());
            self.owner.push(0);
            self.flags.push(0);
            self.pin.push(0);
            self.frames.len() - 1
        } else {
            self.evict()?
        };
        self.frames[f].bytes_mut().copy_from_slice(bytes);
        if let Some(v) = view {
            self.views[f] = v;
        }
        self.slot[p as usize] = f as u32 + 1;
        self.owner[f] = p;
        self.flags[f] = REF | if key { KEY } else { 0 };
        self.pin[f] = self.op;
        if key {
            self.keys.push(f as u32);
            if self.keys.len() > self.share {
                // Demote one key frame to the unprotected pool.
                if let Some(i) = Self::clock(
                    &mut self.keys,
                    &mut self.key_hand,
                    &mut self.flags,
                    &self.pin,
                    self.op,
                ) {
                    let d = self.keys.swap_remove(i);
                    self.others.push(d);
                }
            }
        } else {
            self.others.push(f as u32);
        }
        Ok(())
    }

    /// A CLOCK victim in `list`: the first unpinned frame from the hand
    /// whose reference bit is clear, clearing bits on the way. Returns its
    /// position in `list`.
    fn clock(
        list: &mut [u32],
        hand: &mut usize,
        flags: &mut [u8],
        pin: &[u64],
        op: u64,
    ) -> Option<usize> {
        let len = list.len();
        if len == 0 {
            return None;
        }
        for _ in 0..2 * len + 1 {
            *hand %= len;
            let f = list[*hand] as usize;
            if pin[f] == op {
                *hand += 1;
                continue;
            }
            if flags[f] & REF != 0 {
                flags[f] &= !REF;
                *hand += 1;
                continue;
            }
            return Some(*hand);
        }
        None
    }

    /// Frees a frame: an unprotected one first, then a key frame.
    fn evict(&mut self) -> Result<usize> {
        let op = self.op;
        let (list, hand) = if let Some(i) = Self::clock(
            &mut self.others,
            &mut self.other_hand,
            &mut self.flags,
            &self.pin,
            op,
        ) {
            (&mut self.others, i)
        } else if let Some(i) = Self::clock(
            &mut self.keys,
            &mut self.key_hand,
            &mut self.flags,
            &self.pin,
            op,
        ) {
            (&mut self.keys, i)
        } else {
            return Err(corrupt(
                "every frame is pinned by one operation: the cache is too small".to_string(),
            ));
        };
        let f = list.swap_remove(hand) as usize;
        self.slot[self.owner[f] as usize] = 0;
        Ok(f)
    }
}

/// I/O counters of a [`FileSrc`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct IoStats {
    /// OS reads.
    pub reads: u64,
    /// Bytes those reads moved.
    pub bytes: u64,
    /// Pages admitted to the cache.
    pub admitted: u64,
    /// Groups whose scan values the whole-run rule read whole.
    pub rule_whole: u64,
    /// Groups whose scan values were read selectively (the rule did not
    /// fire, and some wanted page was not resident).
    pub rule_selective: u64,
}

/// A table file read through a [`FrameCache`]; see the module notes.
#[derive(Debug)]
pub struct FileSrc {
    file: Arc<dyn ReadableFile>,
    cache: FrameCache,
    /// Design 03 §4.5's gap `g`.
    gap: u32,
    object_id: u64,
    seed: u64,
    spare: Option<BlockBuf>,
    need: Vec<u32>,
    pub io: IoStats,
}

impl FileSrc {
    /// A source over `file` (the table `meta` describes, `pages` pages)
    /// with a cache of `budget` frames, `share` of them protected for key
    /// pages, and the device gap `g`.
    pub fn new(
        file: Arc<dyn ReadableFile>,
        meta: &TableMeta,
        pages: usize,
        budget: usize,
        share: usize,
        g: u32,
    ) -> FileSrc {
        FileSrc {
            file,
            cache: FrameCache::new(budget, share, pages),
            gap: g,
            object_id: meta.object_id,
            seed: object_seed(meta.object_id, meta.nonce),
            spare: None,
            need: Vec::new(),
            io: IoStats::default(),
        }
    }

    pub fn cache(&self) -> &FrameCache {
        &self.cache
    }

    /// Adds key page `ord` (and its run, when `whole` or when the run is at
    /// most `g + 1` pages) to `self.need`, unless cached.
    fn plan_key(&mut self, idx: &FastIndex, ord: usize, whole: bool) -> Result<()> {
        let p = idx
            .page(ord)
            .ok_or_else(|| corrupt(format!("key page ordinal {ord}")))?;
        let run = idx.run(ord);
        let take_run = whole || (run > 0 && run <= self.gap + 1);
        let key_cached = self.cache.touch(p);
        if !key_cached {
            self.need.push(p);
        }
        if take_run && (!key_cached || whole) {
            for q in p + 1..=p + run {
                if !self.cache.touch(q) {
                    self.need.push(q);
                }
            }
        }
        Ok(())
    }

    /// Reads the pages in `self.need` (ascending), in ranges that coalesce
    /// through gaps of up to `g` pages; verifies and admits each wanted
    /// page.
    #[inline(never)]
    fn read_needed(&mut self, idx: &FastIndex) -> Result<()> {
        if self.need.is_empty() {
            return Ok(());
        }
        self.need.sort_unstable();
        self.need.dedup();
        let need = std::mem::take(&mut self.need);
        let mut i = 0;
        while i < need.len() {
            let lo = need[i];
            let mut j = i + 1;
            while j < need.len() && need[j] - need[j - 1] - 1 <= self.gap {
                j += 1;
            }
            let hi = need[j - 1];
            self.read_range(idx, lo, hi, &need[i..j])?;
            i = j;
        }
        self.need = need;
        self.need.clear();
        Ok(())
    }

    /// One OS read of pages `lo..=hi`; admits `wanted` (a subset).
    fn read_range(&mut self, idx: &FastIndex, lo: u32, hi: u32, wanted: &[u32]) -> Result<()> {
        let count = (hi - lo + 1) as usize;
        let buf = self
            .file
            .read_block(
                u64::from(lo) * PAGE_SIZE as u64,
                count * PAGE_SIZE,
                self.spare.take(),
            )
            .map_err(Error::Io)?;
        self.io.reads += 1;
        self.io.bytes += (count * PAGE_SIZE) as u64;
        // Key pages first, so that run pages find their key page's rhash.
        for pass in [true, false] {
            for &q in wanted {
                if idx.is_key_page(q) != pass {
                    continue;
                }
                let at = (q - lo) as usize * PAGE_SIZE;
                let page: &[u8; PAGE_SIZE] = buf
                    .get(at..at + PAGE_SIZE)
                    .and_then(|b| b.try_into().ok())
                    .ok_or_else(|| corrupt(format!("short read at page {q}")))?;
                let view = self.verify(idx, q, page, pass)?;
                self.cache.admit(q, page, view)?;
                self.io.admitted += 1;
            }
        }
        self.spare = Some(buf);
        Ok(())
    }

    /// Verifies page `q` before it is admitted, once: a key page by its
    /// checksum and trailer, then decoded into its view and checked against
    /// the index; a run page against `rhash` through its resident key
    /// page's view. Returns the key page's view.
    #[inline(never)]
    fn verify(
        &self,
        idx: &FastIndex,
        q: u32,
        page: &[u8; PAGE_SIZE],
        key: bool,
    ) -> Result<Option<PageView>> {
        if key {
            if xxh3_64_with_seed(&page[..T_CHECKSUM], self.seed) != rd64(page, T_CHECKSUM)
                || rd32(page, T_PAGE_NO) != q
                || rd64(page, T_OBJECT_ID) != self.object_id
            {
                return Err(corrupt(format!("key page {q}: checksum or trailer")));
            }
            let v = PageView::decode(page)?;
            let ord = idx
                .owner(q)
                .ok_or_else(|| corrupt(format!("key page {q} not in the index")))?;
            if idx.page(ord) != Some(q)
                || v.head().run_pages() as u32 != idx.run(ord)
                || v.head().len() != idx.count(ord)
            {
                return Err(corrupt(format!("key page {q} disagrees with the index")));
            }
            return Ok(Some(v));
        }
        if q >= idx.group_pages() {
            // Large region: not verified by the spike (see module notes).
            return Ok(None);
        }
        let ord = idx
            .owner(q)
            .ok_or_else(|| corrupt(format!("page {q} has no key page")))?;
        let p = idx.page(ord).unwrap_or(u32::MAX);
        let (kb, kv) = self
            .cache
            .key_view(p)
            .ok_or_else(|| corrupt(format!("run page {q}: its key page {p} is not resident")))?;
        let want = kv
            .head()
            .rhash(kb, (q - p - 1) as usize)
            .ok_or_else(|| corrupt(format!("run page {q} past its run")))?;
        if xxh3_64_with_seed(page, SEED_FILE) != want {
            return Err(corrupt(format!("run page {q} does not match rhash")));
        }
        Ok(None)
    }

    /// Adds to `self.need` the run pages of the group at key page `p` that
    /// `wanted` (a bitmap over its run pages) names, or, by the whole-run
    /// rule when `rule`, every page of its run; resident pages are pinned
    /// instead.
    fn want_group(&mut self, idx: &FastIndex, p: u32, wanted: u64, rule: bool) -> Result<()> {
        let ord = idx
            .owner(p)
            .filter(|&o| idx.page(o) == Some(p))
            .ok_or_else(|| corrupt(format!("value span of page {p}, not a key page")))?;
        let r = idx.run(ord);
        let full = run_mask(r);
        if wanted & !full != 0 {
            return Err(corrupt(format!("value span passes the run of page {p}")));
        }
        let mut take = wanted;
        if rule {
            let mut need = 0u64;
            let mut bits = wanted;
            while bits != 0 {
                let x = bits.trailing_zeros();
                bits &= bits - 1;
                if !self.cache.resident(p + 1 + x) {
                    need |= 1 << x;
                }
            }
            if need != 0 {
                let (k, pages) = coalesce(need, self.gap);
                if u64::from(pages) + u64::from(self.gap) * u64::from(k) >= u64::from(r) {
                    take = full;
                    self.io.rule_whole += 1;
                } else {
                    self.io.rule_selective += 1;
                }
            }
        }
        let mut bits = take;
        while bits != 0 {
            let q = p + 1 + bits.trailing_zeros();
            bits &= bits - 1;
            if !self.cache.touch(q) {
                self.need.push(q);
            }
        }
        Ok(())
    }
}

/// Bits `0..r` set (`r <= 64`).
fn run_mask(r: u32) -> u64 {
    if r >= 64 { u64::MAX } else { (1u64 << r) - 1 }
}

/// Bits `a..=b` set (`a <= b < 64`).
fn range_mask(a: u32, b: u32) -> u64 {
    run_mask(b + 1) & !run_mask(a)
}

/// The plan for the pages in `need` (a bitmap over a run's pages) after
/// coalescing through gaps of up to `g` pages: `(reads, pages covered)`,
/// gap pages included.
pub fn coalesce(need: u64, g: u32) -> (u32, u32) {
    let (mut k, mut pages) = (0u32, 0u32);
    let mut bits = need;
    let mut cur: Option<(u32, u32)> = None;
    while bits != 0 {
        let x = bits.trailing_zeros();
        bits &= bits - 1;
        cur = match cur {
            Some((lo, hi)) if x - hi - 1 <= g => Some((lo, x)),
            Some((lo, hi)) => {
                k += 1;
                pages += hi - lo + 1;
                Some((x, x))
            }
            None => Some((x, x)),
        };
    }
    if let Some((lo, hi)) = cur {
        k += 1;
        pages += hi - lo + 1;
    }
    (k, pages)
}

impl Src for FileSrc {
    fn begin(&mut self) {
        self.cache.begin();
    }

    fn want_key(&mut self, idx: &FastIndex, ord: usize, whole: bool) -> Result<()> {
        self.plan_key(idx, ord, whole)?;
        self.read_needed(idx)
    }

    fn want_keys(&mut self, idx: &FastIndex, ords: Range<usize>, whole: bool) -> Result<()> {
        for o in ords {
            self.plan_key(idx, o, whole)?;
        }
        self.read_needed(idx)
    }

    fn want_values(
        &mut self,
        idx: &FastIndex,
        spans: &[(u32, u32, u32)],
        rule: bool,
    ) -> Result<()> {
        // Spans come grouped by key page, in page order.
        let mut i = 0;
        while i < spans.len() {
            let p = spans[i].0;
            let mut wanted = 0u64;
            while i < spans.len() && spans[i].0 == p {
                let (_, s, e) = spans[i];
                i += 1;
                if e <= s {
                    continue;
                }
                let (a, b) = (s / PAGE_SIZE as u32, (e - 1) / PAGE_SIZE as u32);
                if b >= 64 {
                    return Err(corrupt(format!("value span passes the run of page {p}")));
                }
                wanted |= range_mask(a, b);
            }
            if wanted != 0 {
                self.want_group(idx, p, wanted, rule)?;
            }
        }
        self.read_needed(idx)
    }

    fn want_pages(&mut self, idx: &FastIndex, first: u32, count: u32) -> Result<()> {
        for q in first..first.saturating_add(count) {
            if !self.cache.touch(q) {
                self.need.push(q);
            }
        }
        self.read_needed(idx)
    }

    fn page(&self, p: u32) -> Result<&[u8; PAGE_SIZE]> {
        self.cache
            .get(p)
            .ok_or_else(|| corrupt(format!("page {p} is not resident")))
    }

    fn view(&self, idx: &FastIndex, ord: usize) -> Result<KeyView<'_>> {
        let p = idx
            .page(ord)
            .ok_or_else(|| corrupt(format!("key page ordinal {ord}")))?;
        let (b, v) = self
            .cache
            .key_view(p)
            .ok_or_else(|| corrupt(format!("key page {p} is not resident")))?;
        Ok(KeyView::of(b, v, &[]))
    }
}
