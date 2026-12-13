//! Slice 041 (scan read-ahead and scan memory): shared helpers for
//! `tests/g3d_*.rs`. Only public API is used, so every target compiles on
//! `main` before the fix.
//!
//! - [`Geometry`]: a table's groups as its public accessors give them
//!   (`Table2::group`, `Table2::group_last`): each group's first page, its
//!   length in pages, and its last `(key, seq)`; which group holds an
//!   entry.
//! - [`ReadAhead`]: the read-ahead rule of slice 041, written from the
//!   slice file (Contents 1), as the reads it implies:
//!   - an iterator's first miss reads one group, the one it needs;
//!   - each further miss, when the scan continues past the last span read,
//!     doubles the read size (in groups), up to `READAHEAD_PAGES` (64)
//!     pages;
//!   - a seek to a position outside the current span resets the size to
//!     one group;
//!   - a group longer than the current size is read whole;
//!   - `Direct` iterators (`Table2::iter`, compaction's inputs) read full
//!     64-page spans from the first read; user scans of a store with no
//!     block cache follow the adaptive rule above (maintainer ruling 6).
//!
//!   A read always starts at the group it needs and holds whole groups:
//!   it takes groups in order while it holds fewer than the size and the
//!   next group still fits in 64 pages (the first is always taken). This
//!   is today's `read_span` with the 64-page cap, plus the size in groups.
//!
//!   **Ruling R1 (the scan's limit as a read-size hint).** An engine
//!   `Db::scan(start, end, limit)` starts each table iterator it seeks at
//!   [`hint_groups`] groups instead of 1 (`ReadAhead::hinted`):
//!
//!   ```text
//!   hint = ceil(limit * key_pages / entries) + 1      (groups)
//!   ```
//!
//!   with `entries` and `key_pages` the table's footer counts (so
//!   `entries / key_pages` is the table's entries per group, and the
//!   first term is `ceil(limit / entries_per_group)` computed exactly in
//!   integers), saturating, and `u64::MAX` (no estimate: 64 pages) for a
//!   table whose footer says 0 entries. The first read then takes groups
//!   as above, at most `hint` of them and at most 64 pages (one group
//!   longer than 64 pages whole); later reads double from `hint` as
//!   before. For `limit = usize::MAX` the first read is 64 pages. Table
//!   level iterators (`iter_cached`, `Table2::iter`) take no hint.
//!
//!   **Ruling R1, amended, and ruling L4** ([`ReadAhead::load_yielded`],
//!   [`source_reads`]). Each engine scan source counts `yielded`: every
//!   entry its table iterators returned, shadowed versions and tombstones
//!   included, counted across a level's tables. A read made when the
//!   source has yielded `yielded` entries holds at most
//!   `hint_groups(entries, key_pages, limit - yielded)` groups while
//!   `limit - yielded > 0`. Once `left = limit - yielded` is 0 and the
//!   source still reads (L4), the hint is spent: the first such read is 1
//!   group, and each read after it doubles (1, 2, 4, ...) up to 64 pages,
//!   with no hint cap. The restart happens once per source: a level
//!   hands its size, its `yielded` and the spent hint from table to table
//!   (ruling L1), so a level whose hint was spent in one table goes on
//!   doubling in the next.
//!
//!   [`ReadAhead::load`], [`ReadAhead::seek`] and [`ReadAhead::run`]
//!   know no `yielded`: on a hinted model they apply neither cap. That is
//!   the rule's read whenever the cap does not bind (every scan of
//!   `g3d_short_scan` and `g3d_scan_hint`'s E-shaped scans makes one read;
//!   `g3d_growth` scans with an unbounded limit).
//! - [`CountCache`]: a `Table2Cache` (an unbounded `PageCache`, or a
//!   FIFO of `cap` pages) that logs every `insert`, and counts hits and
//!   misses.
//! - [`LogFs`]: a wrapper `Fs` that logs every read of a table file
//!   (`*.gtb`) with its file name, offset and length.

#![allow(dead_code)]

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, WritableFile};
use gluon_storage::key::{Seq, cmp_internal};
use gluon_storage::table2::{
    CachedPage, PAGE_SIZE, PageCache, PageClass, READAHEAD_PAGES, Table2, Table2Cache,
};

pub const PS: u64 = PAGE_SIZE as u64;

// ---------------------------------------------------------------------------
// Seeds

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

/// `GLUON_G3D_SEED` replays one seed; otherwise `0..GLUON_G3D_SEEDS`
/// (default `default`). Every failure message names its seed.
pub fn g3d_seeds(default: u64) -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_G3D_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_G3D_SEEDS").unwrap_or(default)).collect()
}

/// A knob from the environment.
pub fn knob(name: &str, default: u64) -> u64 {
    env_u64(name).unwrap_or(default)
}

// ---------------------------------------------------------------------------
// Geometry

/// A table's groups, from its public accessors.
#[derive(Debug, Clone)]
pub struct Geometry {
    /// Each group's key page (its first page).
    pub page: Vec<u32>,
    /// Each group's length in pages: its key page and its run pages.
    pub len: Vec<u64>,
    /// Each group's last `(key, seq)`.
    pub last: Vec<(Vec<u8>, Seq)>,
    /// The group region's length in pages.
    pub group_pages: u32,
    /// The footer's entry count.
    pub entries: u64,
}

impl Geometry {
    pub fn of(t: &Table2) -> Geometry {
        let f = t.footer();
        let mut g = Geometry {
            page: Vec::new(),
            len: Vec::new(),
            last: Vec::new(),
            group_pages: f.group_pages,
            entries: f.entries,
        };
        for o in 0..f.key_pages {
            let loc = t.group(o).expect("group below key_pages");
            g.page.push(loc.page);
            g.len.push(1 + u64::from(loc.run));
            let (k, s) = t.group_last(o).expect("group_last below key_pages");
            g.last.push((k.to_vec(), s));
        }
        g
    }

    pub fn groups(&self) -> u32 {
        self.page.len() as u32
    }

    /// The group that holds the entry `(key, seq)` (the first whose last
    /// entry is not before it in internal order).
    pub fn group_of(&self, key: &[u8], seq: Seq) -> u32 {
        let i = self
            .last
            .partition_point(|(k, s)| cmp_internal(k, *s, key, seq) == std::cmp::Ordering::Less);
        assert!(
            i < self.page.len(),
            "test bug: an entry past the table's last group"
        );
        i as u32
    }

    /// The group a seek to user key `key` lands in (the first whose last
    /// user key is `>= key`), or `None` past the end.
    pub fn seek_group(&self, key: &[u8]) -> Option<u32> {
        let i = self.last.partition_point(|(k, _)| k.as_slice() < key);
        (i < self.page.len()).then_some(i as u32)
    }

    /// The pages of groups `groups`, each with its class: the key page,
    /// then its run pages.
    pub fn pages_of(&self, groups: impl IntoIterator<Item = u32>) -> BTreeSet<(u32, PageClass2)> {
        let mut out = BTreeSet::new();
        for o in groups {
            let p = self.page[o as usize];
            out.insert((p, PageClass2::Key));
            for j in 1..self.len[o as usize] {
                out.insert((p + j as u32, PageClass2::Run));
            }
        }
        out
    }

    /// Pages of groups `groups`.
    pub fn page_count(&self, groups: impl IntoIterator<Item = u32>) -> u64 {
        groups.into_iter().map(|o| self.len[o as usize]).sum()
    }

    /// The group whose key page is `page`, if any.
    pub fn group_at_page(&self, page: u32) -> Option<u32> {
        self.page.binary_search(&page).ok().map(|i| i as u32)
    }

    /// The group that holds page `page` of the group region.
    pub fn group_holding(&self, page: u32) -> u32 {
        let i = self.page.partition_point(|&p| p <= page);
        assert!(i > 0, "test bug: page {page} before the first group");
        (i - 1) as u32
    }
}

/// `PageClass` with an order, for sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PageClass2 {
    Key,
    Run,
}

impl From<PageClass> for PageClass2 {
    fn from(c: PageClass) -> PageClass2 {
        match c {
            PageClass::Key => PageClass2::Key,
            PageClass::Run => PageClass2::Run,
        }
    }
}

// ---------------------------------------------------------------------------
// The read-ahead rule

/// Ruling R1: the first read's size in groups for an engine scan of at
/// most `limit` entries, from the table's footer counts:
/// `ceil(limit * key_pages / entries) + 1`, saturating; `u64::MAX` when
/// `entries` is 0.
pub fn hint_groups(entries: u64, key_pages: u32, limit: usize) -> u64 {
    if entries == 0 {
        return u64::MAX;
    }
    let need = (limit as u128 * u128::from(key_pages)).div_ceil(u128::from(entries));
    u64::try_from(need + 1).unwrap_or(u64::MAX)
}

/// The reads slice 041's read-ahead rule implies for a sequence of group
/// loads and seeks (see the module docs), as `(first page, pages)`.
#[derive(Debug, Clone)]
pub struct ReadAhead<'g> {
    geo: &'g Geometry,
    /// Groups `span.0 .. span.1` are in the read-ahead buffer.
    span: Option<(u32, u32)>,
    /// The next read's size in groups.
    size: u64,
    /// The size a seek outside the span starts again at: 1, or the
    /// scan's hint (ruling R1).
    initial: u64,
    direct: bool,
    /// A hinted scan's limit (ruling R1): bounds the reads made through
    /// [`ReadAhead::load_yielded`].
    limit: Option<u64>,
    /// Ruling L4: the source read with nothing left of its limit, so the
    /// hint is spent: reads restarted at one group and double uncapped.
    exhausted: bool,
    pub reads: Vec<(u32, u64)>,
}

/// What a level hands from one table's iterator to the next (ruling L1).
/// [`Handoff::ENGINE`] is the rule; the others model a level that drops
/// one of them (a mutant), for the tests' own checks that their fixtures
/// tell them apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Handoff {
    /// The count of entries yielded (else the next table counts from 0).
    pub yielded: bool,
    /// The next read's size (else the next table starts at its hint).
    pub size: bool,
}

impl Handoff {
    pub const ENGINE: Handoff = Handoff {
        yielded: true,
        size: true,
    };
    pub const NO_YIELDED: Handoff = Handoff {
        yielded: false,
        size: true,
    };
    pub const NO_SIZE: Handoff = Handoff {
        yielded: true,
        size: false,
    };
}

impl<'g> ReadAhead<'g> {
    /// Through a cache (a user scan): adaptive.
    pub fn cached(geo: &'g Geometry) -> ReadAhead<'g> {
        ReadAhead {
            geo,
            span: None,
            size: 1,
            initial: 1,
            direct: false,
            limit: None,
            exhausted: false,
            reads: Vec::new(),
        }
    }

    /// `Direct` (`Table2::iter`, compaction's inputs): 64 pages from the
    /// start. User scans of a store with no block cache are not `Direct`:
    /// they follow [`ReadAhead::cached`]'s rule (maintainer ruling 6).
    pub fn direct(geo: &'g Geometry) -> ReadAhead<'g> {
        ReadAhead {
            direct: true,
            ..ReadAhead::cached(geo)
        }
    }

    /// An engine scan with `limit` (ruling R1): the first read holds at
    /// most [`hint_groups`] groups (and 64 pages), then doubling.
    pub fn hinted(geo: &'g Geometry, limit: usize) -> ReadAhead<'g> {
        let h = hint_groups(geo.entries, geo.groups(), limit).max(1);
        ReadAhead {
            size: h,
            initial: h,
            limit: Some(limit as u64),
            ..ReadAhead::cached(geo)
        }
    }

    /// The model of the next table of the same level source (ruling L1):
    /// a hinted iterator over `geo`, given the size, the spent hint (L4)
    /// and the limit this one reached, as `h` hands them.
    pub fn next_table<'h>(&self, geo: &'h Geometry, h: Handoff) -> ReadAhead<'h> {
        let mut ra = match self.limit {
            Some(l) => ReadAhead::hinted(geo, usize::try_from(l).unwrap_or(usize::MAX)),
            None => ReadAhead::cached(geo),
        };
        if h.size {
            ra.size = self.size;
        }
        ra.exhausted = self.exhausted;
        ra
    }

    /// Whether the hint is spent (ruling L4).
    pub fn exhausted(&self) -> bool {
        self.exhausted
    }

    /// The iterator loads group `o` after its source yielded `yielded`
    /// entries (ruling R1 amended, and L4): a hinted read holds at most
    /// `hint_groups(entries, key_pages, limit - yielded)` groups while
    /// some of the limit is left; the first read with none left restarts
    /// the size at one group, and that read and every later one double
    /// with no cap. Unhinted: [`ReadAhead::load`].
    pub fn load_yielded(&mut self, o: u32, yielded: u64) {
        if self.in_span(o) {
            return;
        }
        let cap = match self.limit {
            None => u64::MAX,
            Some(l) => {
                let left = l.saturating_sub(yielded);
                if left > 0 {
                    hint_groups(
                        self.geo.entries,
                        self.geo.groups(),
                        usize::try_from(left).unwrap_or(usize::MAX),
                    )
                } else {
                    if !self.exhausted {
                        self.exhausted = true;
                        self.size = 1;
                    }
                    u64::MAX
                }
            }
        };
        self.load_at_most(o, cap);
    }

    /// The iterator seeks to a key in group `o`, its source having yielded
    /// `yielded` entries: [`ReadAhead::seek`] with
    /// [`ReadAhead::load_yielded`]'s caps.
    pub fn seek_yielded(&mut self, o: u32, yielded: u64) {
        if !self.in_span(o) {
            self.size = self.initial;
        }
        self.load_yielded(o, yielded);
    }

    /// The adaptive rule starting at `size` groups (a level's next table
    /// takes the size the table before it reached).
    pub fn with_size(geo: &'g Geometry, size: u64) -> ReadAhead<'g> {
        let size = size.max(1);
        ReadAhead {
            size,
            initial: size,
            ..ReadAhead::cached(geo)
        }
    }

    /// The next read's size in groups.
    pub fn size(&self) -> u64 {
        self.size
    }

    fn in_span(&self, o: u32) -> bool {
        self.span.is_some_and(|(lo, hi)| (lo..hi).contains(&o))
    }

    /// The iterator loads group `o` (a cold cache: every group not in the
    /// span is a miss).
    pub fn load(&mut self, o: u32) {
        self.load_at_most(o, u64::MAX);
    }

    /// [`ReadAhead::load`], the read holding at most `cap` groups (a
    /// diagnostic for rules that bound later reads too; the size still
    /// doubles as before).
    pub fn load_at_most(&mut self, o: u32, cap: u64) {
        if self.in_span(o) {
            return;
        }
        let limit = if self.direct { u64::MAX } else { self.size }.min(cap.max(1));
        let n = self.geo.groups();
        let (mut count, mut pages, mut e) = (0u64, 0u64, o);
        while e < n && count < limit {
            let l = self.geo.len[e as usize];
            if count > 0 && pages + l > READAHEAD_PAGES {
                break;
            }
            count += 1;
            pages += l;
            e += 1;
        }
        self.reads.push((self.geo.page[o as usize], pages));
        self.span = Some((o, e));
        if !self.direct {
            self.size = self.size.saturating_mul(2);
        }
    }

    /// The iterator seeks to a key in group `o`.
    pub fn seek(&mut self, o: u32) {
        if !self.in_span(o) {
            self.size = self.initial;
        }
        self.load(o);
    }

    /// Loads groups `lo..=hi` in order (a scan that runs through them).
    pub fn run(&mut self, lo: u32, hi: u32) {
        for o in lo..=hi {
            self.load(o);
        }
    }

    pub fn pages(&self) -> u64 {
        self.reads.iter().map(|r| r.1).sum()
    }

    /// Each read's length in pages.
    pub fn sizes(&self) -> Vec<u64> {
        self.reads.iter().map(|r| r.1).collect()
    }
}

/// The reads one engine scan source makes on a cold cache (rulings R1,
/// L1 and L4), per table it touches, as `(first page, pages)`:
/// `geos[t]` is the geometry of the `t`-th table it touches (in the
/// order it reads them), and `loads[t]` the groups it loads there, in
/// order, each with the count of entries the source yielded before it
/// ([`source_loads`]). The first load is the source's seek; each later
/// table starts from what the table before hands over (`h`).
pub fn source_reads<'g>(
    geos: &[&'g Geometry],
    loads: &[Vec<(u32, u64)>],
    limit: usize,
    h: Handoff,
) -> Vec<Vec<(u32, u64)>> {
    assert_eq!(geos.len(), loads.len(), "test bug: a geometry per table");
    let mut out = Vec::new();
    let mut prev: Option<ReadAhead<'g>> = None;
    for (t, (&geo, ls)) in geos.iter().zip(loads).enumerate() {
        let mut ra = match &prev {
            None => ReadAhead::hinted(geo, limit),
            Some(p) => p.next_table(geo, h),
        };
        // Without the hand-over of `yielded`, a table counts from 0.
        let base = if h.yielded || t == 0 {
            0
        } else {
            ls.first().map_or(0, |l| l.1)
        };
        for (i, &(o, y)) in ls.iter().enumerate() {
            if t == 0 && i == 0 {
                ra.seek_yielded(o, y - base);
            } else {
                ra.load_yielded(o, y - base);
            }
        }
        out.push(ra.reads.clone());
        prev = Some(ra);
    }
    out
}

/// The groups one scan source loads, in order, with the entries it
/// yielded before each (for [`source_reads`]). `counts[t][g]` is the
/// entry count of group `g` of the `t`-th table of the source, from the
/// table the seek lands in on. The seek lands in group `g0` of table 0,
/// `skip` of whose entries lie before the seek key; the source then
/// yields `pull` entries in all, or all it has. A group is loaded when the
/// source needs an entry past the loaded one (lazily), and a level opens
/// its next table only then. Returns one list per table touched.
pub fn source_loads(counts: &[Vec<u64>], g0: u32, skip: u64, pull: u64) -> Vec<Vec<(u32, u64)>> {
    let mut out: Vec<Vec<(u32, u64)>> = Vec::new();
    let (mut t, mut g, mut y) = (0usize, g0, 0u64);
    let mut first = true;
    while t < counts.len() {
        if g as usize >= counts[t].len() {
            t += 1;
            g = 0;
            continue;
        }
        while out.len() <= t {
            out.push(Vec::new());
        }
        out[t].push((g, y));
        let have = counts[t][g as usize];
        let avail = if first { have - skip.min(have) } else { have };
        first = false;
        y += avail;
        if y >= pull {
            break;
        }
        g += 1;
    }
    out
}

/// Each group's entry count in `t` (every version and tombstone), read
/// with [`Table2::iter`].
pub fn entry_counts(t: &Table2, geo: &Geometry) -> Vec<u64> {
    let mut c = vec![0u64; geo.groups() as usize];
    let mut it = t.iter();
    let mut o = 0usize;
    while let Some(e) = it.next().expect("test bug: iterate a table") {
        while cmp_internal(&geo.last[o].0, geo.last[o].1, e.key, e.seq) == std::cmp::Ordering::Less
        {
            o += 1;
        }
        c[o] += 1;
    }
    assert_eq!(c.iter().sum::<u64>(), geo.entries, "test bug: entry counts");
    c
}

/// The reads in `log` (`(offset, len)` in bytes) that fall in the group
/// region, as `(first page, pages)`. Panics on a read that is not whole
/// pages.
pub fn group_reads(log: &[(u64, u64)], geo: &Geometry, ctx: &str) -> Vec<(u32, u64)> {
    let end = u64::from(geo.group_pages) * PS;
    log.iter()
        .filter(|(off, _)| *off < end)
        .map(|&(off, len)| {
            assert!(
                off % PS == 0 && len % PS == 0,
                "{ctx}: a read of {len} B at {off} is not whole pages"
            );
            ((off / PS) as u32, len / PS)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// A counting cache

/// A `Table2Cache` that logs every insert and counts hits and misses:
/// unbounded, or a FIFO of at most `cap` pages.
#[derive(Default)]
pub struct CountCache {
    pub inner: PageCache,
    /// `Some(n)`: a FIFO of at most `n` pages.
    pub cap: Option<usize>,
    fifo: HashMap<(u64, u32, PageClass2), Arc<CachedPage>>,
    order: VecDeque<(u64, u32, PageClass2)>,
    /// Every insert, in order: `(object, page, class)`.
    pub inserts: Vec<(u64, u32, PageClass2)>,
    pub hits: u64,
    pub misses: u64,
}

impl CountCache {
    pub fn new() -> CountCache {
        CountCache::default()
    }

    pub fn fifo(cap: usize) -> CountCache {
        CountCache {
            cap: Some(cap),
            ..CountCache::default()
        }
    }

    /// The pages inserted, as a set of `(page, class)` (one object).
    pub fn inserted(&self) -> BTreeSet<(u32, PageClass2)> {
        self.inserts.iter().map(|&(_, p, c)| (p, c)).collect()
    }

    /// Forgets the log and the counts (keeps the pages).
    pub fn clear_log(&mut self) {
        self.inserts.clear();
        self.hits = 0;
        self.misses = 0;
    }
}

impl Table2Cache for CountCache {
    fn get(&mut self, object_id: u64, page: u32, class: PageClass) -> Option<Arc<CachedPage>> {
        let r = match self.cap {
            None => self.inner.get(object_id, page, class),
            Some(_) => self.fifo.get(&(object_id, page, class.into())).cloned(),
        };
        if r.is_some() {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        r
    }

    fn insert(&mut self, object_id: u64, page: u32, class: PageClass, value: Arc<CachedPage>) {
        let k = (object_id, page, PageClass2::from(class));
        self.inserts.push(k);
        match self.cap {
            None => self.inner.insert(object_id, page, class, value),
            Some(cap) => {
                if self.fifo.insert(k, value).is_none() {
                    self.order.push_back(k);
                }
                while self.fifo.len() > cap {
                    match self.order.pop_front() {
                        Some(old) => {
                            self.fifo.remove(&old);
                        }
                        None => break,
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// LogFs: logs table reads with their file

/// One read of a table file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Read {
    /// The file's name (`{number:016x}.gtb`).
    pub file: String,
    pub offset: u64,
    pub len: u64,
}

/// A wrapper `Fs` that logs every read (`read_exact_at`, `read_block`) of
/// every table file (`*.gtb`) opened through it, and forwards everything.
#[derive(Debug, Clone)]
pub struct LogFs {
    pub inner: Arc<dyn Fs>,
    pub log: Arc<Mutex<Vec<Read>>>,
}

impl LogFs {
    pub fn over(inner: Arc<dyn Fs>) -> LogFs {
        LogFs {
            inner,
            log: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }

    /// The reads logged so far, emptying the log.
    pub fn take(&self) -> Vec<Read> {
        std::mem::take(&mut *self.log.lock().unwrap())
    }
}

#[derive(Debug)]
struct LogReader {
    inner: Arc<dyn ReadableFile>,
    file: String,
    log: Option<Arc<Mutex<Vec<Read>>>>,
}

impl LogReader {
    fn note(&self, offset: u64, len: usize) {
        if let Some(l) = &self.log {
            l.lock().unwrap().push(Read {
                file: self.file.clone(),
                offset,
                len: len as u64,
            });
        }
    }
}

impl ReadableFile for LogReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.note(offset, buf.len());
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.note(offset, len);
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for LogFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let table = path.extension().is_some_and(|e| e == "gtb");
        let file = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        Ok(Arc::new(LogReader {
            inner: self.inner.open(path)?,
            file,
            log: table.then(|| Arc::clone(&self.log)),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
}

/// The file name of table `number`.
pub fn table_file(number: u64) -> String {
    format!("{number:016x}.gtb")
}

/// `bytes` with byte `at` flipped.
pub fn flip(bytes: &[u8], at: u64, mask: u8) -> Vec<u8> {
    let mut b = bytes.to_vec();
    b[at as usize] ^= mask;
    b
}
