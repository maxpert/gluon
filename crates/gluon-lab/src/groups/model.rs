//! The cold-read model for experiment V2 (design 04 §8): device reads per
//! `get` over a table's real pages, through a page cache of a fixed budget.
//!
//! What the model counts (design 04 §2.3, §2.4, §3.2 "Cold path"):
//!
//! - Fences, index and filters are resident: locating a key page costs no
//!   read. Only key pages and run pages are read.
//! - A `get` reads at the latest sequence number.
//! - **Key page.** Cached: no read. Cold: one read. When the key page is
//!   cold and its `run_pages ≤ gap`, that one read covers the whole group,
//!   and every page of it is admitted. For design 03 §4.5's device gap `g`,
//!   `gap` is `g + 1` ([`CacheConfig::for_device_gap`]).
//! - A key's versions that continue (`CONT_NEXT`) take the next key page,
//!   at `p + 1 + run_pages`, by the same rule.
//! - **Run value.** The pages of the value's interval in the run, from
//!   `rend[i-1]` and `rend[i]` in the key page: one read per maximal stretch
//!   of consecutive pages of that interval that are not cached. An inline
//!   value costs nothing more.
//! - **Admission.** Every page read is admitted. A key page with
//!   `run_pages ≥ 1` (class `Key`) is protected while `Key` frames are within
//!   `key_share_pages`. Other frames (class `Data` key pages and `Run` pages)
//!   share the rest of `budget_pages`; the order in which unprotected frames
//!   leave is the implementation's (S3-FIFO per §2.4, or LRU). At most
//!   `budget_pages` frames are cached at once; a budget of 0 caches nothing.
//! - Large values are outside the model (V2 uses 1.5 KiB values).
//!
//! Choices of this implementation:
//!
//! - **LRU** orders the unprotected frames, and the protected `Key` frames
//!   among themselves. When a `Key` frame joins a full protected share, the
//!   least recently used protected frame is demoted to the unprotected pool
//!   (as its most recent member); a hit on a demoted `Key` frame protects it
//!   again.
//! - Pages moved by a read in the same `get` serve that `get` even if the
//!   cache could not keep them (the bytes are in the read buffer).
//! - A key the table does not hold costs nothing: the resident filter is
//!   taken as exact (its false positives are outside the model). A key whose
//!   newest version is a tombstone costs its key page and is not a hit.
//! - A large value costs one read of its whole extent, never admitted
//!   (`Bypass`, §2.4).
//! - Every key page is parsed and verified once, when the model is made.
//! - At the latest sequence number the newest version is the key's first
//!   entry, which is on the key page the fence names, so a `get` never needs
//!   the `CONT_NEXT` step here; `Reader::get` takes it for older snapshots.

use std::collections::{BTreeMap, HashMap};

use gluon_storage::{Error, Result};

use super::reader::{Reader, parse_key_page};
use super::{GroupTable, PAGE_SIZE, ValueKind, object_seed};

/// The cache the model reads through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheConfig {
    /// Frames the cache may hold.
    pub budget_pages: usize,
    /// Protected share for `Key` frames (`key_page_share`, §2.4), in frames.
    pub key_share_pages: usize,
    /// The most run pages a cold key page brings in the same read: a cold
    /// key page whose group has at most `gap` run pages is read with its
    /// whole group. Under design 03 §4.5's coalescing gap `g` (the pages
    /// strictly between two reads), that is `g + 1`: build it with
    /// [`CacheConfig::for_device_gap`]. (The field keeps the meaning the
    /// slice's red tests give it.)
    pub gap: u32,
}

impl CacheConfig {
    /// A configuration for design 03 §4.5's device gap `g`: the pages
    /// strictly between two ranges that one read still covers. A run of up
    /// to `g + 1` pages leaves at most `g` pages between the key page and
    /// any page of it, so `gap` is `g + 1`.
    pub fn for_device_gap(budget_pages: usize, key_share_pages: usize, g: u32) -> CacheConfig {
        CacheConfig {
            budget_pages,
            key_share_pages,
            gap: g + 1,
        }
    }
}

/// The cost of one `get`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GetCost {
    /// Whether a value (not a tombstone) was found.
    pub found: bool,
    /// Device reads.
    pub reads: u32,
    /// Pages those reads moved.
    pub pages: u32,
}

/// Totals since the model was created.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ModelStats {
    pub gets: u64,
    pub hits: u64,
    pub reads: u64,
    pub pages_read: u64,
}

impl ModelStats {
    /// `reads / hits`; 0 when there was no hit.
    pub fn reads_per_hit(&self) -> f64 {
        if self.hits == 0 {
            0.0
        } else {
            self.reads as f64 / self.hits as f64
        }
    }
}

/// What the model keeps of one entry: enough to cost its value. Its key
/// is `keys[prev key_end..key_end]` of its page.
#[derive(Debug)]
struct ModelEntry {
    key_end: u32,
    kind: ValueKind,
    rstart: u32,
    rend: u32,
    /// Extent pages of a large value.
    large_pages: u32,
}

/// What the model keeps of one key page.
#[derive(Debug)]
struct ModelPage {
    page: u32,
    run_pages: u32,
    /// The entries' keys back to back (one allocation per page).
    keys: Vec<u8>,
    entries: Vec<ModelEntry>,
}

impl ModelPage {
    fn key(&self, i: usize) -> &[u8] {
        let start = if i == 0 {
            0
        } else {
            self.entries[i - 1].key_end as usize
        };
        &self.keys[start..self.entries[i].key_end as usize]
    }
}

/// Frame classes of §2.3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameClass {
    Data,
    Key,
    Run,
}

/// One LRU list: page → (tick, class), and tick → page.
#[derive(Debug, Default)]
struct Lru {
    by_page: HashMap<u32, (u64, FrameClass)>,
    by_tick: BTreeMap<u64, u32>,
}

impl Lru {
    fn len(&self) -> usize {
        self.by_page.len()
    }

    fn insert(&mut self, page: u32, class: FrameClass, tick: u64) {
        if let Some((old, _)) = self.by_page.insert(page, (tick, class)) {
            self.by_tick.remove(&old);
        }
        self.by_tick.insert(tick, page);
    }

    fn remove(&mut self, page: u32) -> Option<FrameClass> {
        let (tick, class) = self.by_page.remove(&page)?;
        self.by_tick.remove(&tick);
        Some(class)
    }

    fn pop_oldest(&mut self) -> Option<(u32, FrameClass)> {
        let (_, page) = self.by_tick.pop_first()?;
        let (_, class) = self.by_page.remove(&page)?;
        Some((page, class))
    }
}

/// The page cache of the model: protected `Key` frames, and everything else,
/// each in LRU order (see the module notes). Public so that `p3` can cost
/// scans through the same cache.
#[derive(Debug)]
pub struct PageCache {
    budget: usize,
    share: usize,
    protected: Lru,
    general: Lru,
    tick: u64,
}

impl PageCache {
    /// An empty cache of `budget` frames, `share` of them protected for
    /// `Key` frames (`share ≤ budget` is the caller's to ensure).
    pub fn new(budget: usize, share: usize) -> PageCache {
        PageCache {
            budget,
            share: share.min(budget),
            protected: Lru::default(),
            general: Lru::default(),
            tick: 0,
        }
    }

    /// Frames held.
    pub fn len(&self) -> usize {
        self.protected.len() + self.general.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    pub fn contains(&self, page: u32) -> bool {
        self.protected.by_page.contains_key(&page) || self.general.by_page.contains_key(&page)
    }

    /// A hit: refresh recency (and re-protect a demoted `Key` frame).
    pub fn touch(&mut self, page: u32) {
        let t = self.next_tick();
        if self.protected.by_page.contains_key(&page) {
            self.protected.insert(page, FrameClass::Key, t);
        } else if let Some(class) = self.general.remove(page) {
            self.place(page, class, t);
        }
    }

    /// Admits a page just read.
    pub fn admit(&mut self, page: u32, class: FrameClass) {
        if self.contains(page) {
            self.touch(page);
            return;
        }
        let t = self.next_tick();
        self.place(page, class, t);
    }

    fn place(&mut self, page: u32, class: FrameClass, t: u64) {
        if class == FrameClass::Key {
            self.protected.insert(page, class, t);
            while self.protected.len() > self.share {
                if let Some((p, c)) = self.protected.pop_oldest() {
                    let t = self.next_tick();
                    self.general.insert(p, c, t);
                }
            }
        } else {
            self.general.insert(page, class, t);
        }
        while self.protected.len() + self.general.len() > self.budget {
            if self.general.pop_oldest().is_none() {
                break;
            }
        }
    }
}

/// A cold-start page cache over one table.
#[derive(Debug)]
pub struct ColdReadModel<'t> {
    table: &'t GroupTable,
    cfg: CacheConfig,
    pages: Vec<ModelPage>,
    cache: PageCache,
    stats: ModelStats,
    /// Gets whose key page was cached (lab instrumentation for P3).
    key_page_cached: u64,
}

impl<'t> ColdReadModel<'t> {
    /// An empty cache over `table`. `InvalidArgument` when
    /// `key_share_pages > budget_pages`.
    pub fn new(table: &'t GroupTable, cfg: CacheConfig) -> Result<ColdReadModel<'t>> {
        if cfg.key_share_pages > cfg.budget_pages {
            return Err(Error::InvalidArgument(format!(
                "key share of {} frames is above the budget of {}",
                cfg.key_share_pages, cfg.budget_pages
            )));
        }
        let reader = Reader::open(&table.pages, table.meta)?;
        let kps = reader.key_page_numbers();
        if kps.len() != table.fence.len() || kps.iter().zip(&table.fence).any(|(p, f)| *p != f.page)
        {
            return Err(Error::Corruption(
                "cold-read model: the fence does not match the key pages".to_string(),
            ));
        }
        let seed = object_seed(table.meta.object_id, table.meta.nonce);
        let mut pages = Vec::with_capacity(kps.len());
        for &p in &kps {
            let kp = parse_key_page(
                table.pages[p as usize].bytes(),
                u64::from(p),
                &table.meta,
                seed,
            )?;
            let mut keys = Vec::new();
            let mut entries = Vec::with_capacity(kp.entries.len());
            for e in kp.entries {
                keys.extend_from_slice(&e.key);
                entries.push(ModelEntry {
                    key_end: keys.len() as u32,
                    kind: e.kind,
                    rstart: e.rstart,
                    rend: e.rend,
                    large_pages: e.large.map_or(0, |r| r.pages() as u32),
                });
            }
            pages.push(ModelPage {
                page: p,
                run_pages: kp.run_pages,
                keys,
                entries,
            });
        }
        Ok(ColdReadModel {
            table,
            cfg,
            pages,
            cache: PageCache::new(cfg.budget_pages, cfg.key_share_pages),
            stats: ModelStats::default(),
            key_page_cached: 0,
        })
    }

    /// One `get` of `key` at the latest sequence number.
    pub fn get(&mut self, key: &[u8]) -> Result<GetCost> {
        self.stats.gets += 1;
        let mut cost = GetCost {
            found: false,
            reads: 0,
            pages: 0,
        };
        // The fence: the first key page whose last key is at or after `key`.
        let k = self
            .table
            .fence
            .partition_point(|f| f.last_key.as_slice() < key);
        let Some(mp) = self.pages.get(k) else {
            return Ok(cost);
        };
        // The newest version is the key's first entry, on this page.
        let (mut lo, mut hi) = (0usize, mp.entries.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if mp.key(mid) < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == mp.entries.len() || mp.key(lo) != key {
            return Ok(cost);
        }
        let e = &mp.entries[lo];
        let (p, run_pages) = (mp.page, mp.run_pages);
        let (kind, rstart, rend, large_pages) = (e.kind, e.rstart, e.rend, e.large_pages);

        // The key page, alone or with its whole group.
        let mut whole_group = false;
        if self.cache.contains(p) {
            self.cache.touch(p);
            self.key_page_cached += 1;
        } else {
            cost.reads += 1;
            let class = if run_pages >= 1 {
                FrameClass::Key
            } else {
                FrameClass::Data
            };
            if run_pages <= self.cfg.gap {
                whole_group = true;
                cost.pages += 1 + run_pages;
                self.cache.admit(p, class);
                for j in 0..run_pages {
                    self.cache.admit(p + 1 + j, FrameClass::Run);
                }
            } else {
                cost.pages += 1;
                self.cache.admit(p, class);
            }
        }

        match kind {
            ValueKind::Run if !whole_group => {
                let first = rstart / PAGE_SIZE as u32;
                let last = (rend - 1) / PAGE_SIZE as u32;
                // Classify first, then read and admit: admitting a page must
                // not evict a later page of the same interval before it is
                // counted.
                let mut missing = Vec::new();
                for j in first..=last {
                    let q = p + 1 + j;
                    if self.cache.contains(q) {
                        self.cache.touch(q);
                    } else {
                        missing.push(q);
                    }
                }
                let mut prev: Option<u32> = None;
                for &q in &missing {
                    if prev.is_none_or(|x| x + 1 != q) {
                        cost.reads += 1;
                    }
                    cost.pages += 1;
                    prev = Some(q);
                }
                for q in missing {
                    self.cache.admit(q, FrameClass::Run);
                }
            }
            ValueKind::Large => {
                cost.reads += 1;
                cost.pages += large_pages;
            }
            _ => {}
        }
        cost.found = kind != ValueKind::Tombstone;
        if cost.found {
            self.stats.hits += 1;
        }
        self.stats.reads += u64::from(cost.reads);
        self.stats.pages_read += u64::from(cost.pages);
        Ok(cost)
    }

    pub fn stats(&self) -> ModelStats {
        self.stats
    }

    /// Admits every key page, in fence order, as if each had been read (lab
    /// aid: the "key pages fully resident" case of P3). Counts no read.
    pub fn preload_key_pages(&mut self) {
        for i in 0..self.pages.len() {
            let (p, run_pages) = (self.pages[i].page, self.pages[i].run_pages);
            let class = if run_pages >= 1 {
                FrameClass::Key
            } else {
                FrameClass::Data
            };
            self.cache.admit(p, class);
        }
    }

    /// Empties the cache and the counters and takes a new configuration,
    /// keeping the parsed key pages (lab aid: one parse per table in `p3`).
    /// `InvalidArgument` as [`ColdReadModel::new`].
    pub fn reset(&mut self, cfg: CacheConfig) -> Result<()> {
        if cfg.key_share_pages > cfg.budget_pages {
            return Err(Error::InvalidArgument(format!(
                "key share of {} frames is above the budget of {}",
                cfg.key_share_pages, cfg.budget_pages
            )));
        }
        self.cfg = cfg;
        self.cache = PageCache::new(cfg.budget_pages, cfg.key_share_pages);
        self.stats = ModelStats::default();
        self.key_page_cached = 0;
        Ok(())
    }

    /// Gets, since the model was created, that found their key in the
    /// table and its key page in the cache.
    pub fn key_page_cached_gets(&self) -> u64 {
        self.key_page_cached
    }
}
