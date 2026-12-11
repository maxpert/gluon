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
//!   and every page of it is admitted.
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

use gluon_storage::Result;

use super::GroupTable;

/// The cache the model reads through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheConfig {
    /// Frames the cache may hold.
    pub budget_pages: usize,
    /// Protected share for `Key` frames (`key_page_share`, §2.4), in frames.
    pub key_share_pages: usize,
    /// The coalescing gap `g` (design 03 §4.5): a cold key page whose group
    /// has at most `gap` run pages is read with its whole group.
    pub gap: u32,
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

/// A cold-start page cache over one table.
#[derive(Debug)]
pub struct ColdReadModel<'t> {
    table: &'t GroupTable,
    cfg: CacheConfig,
}

impl<'t> ColdReadModel<'t> {
    /// An empty cache over `table`. `InvalidArgument` when
    /// `key_share_pages > budget_pages`.
    pub fn new(table: &'t GroupTable, cfg: CacheConfig) -> Result<ColdReadModel<'t>> {
        let _ = (table, cfg);
        todo!("slice 027: ColdReadModel::new")
    }

    /// One `get` of `key` at the latest sequence number.
    pub fn get(&mut self, key: &[u8]) -> Result<GetCost> {
        let _ = (key, self.table, self.cfg);
        todo!("slice 027: ColdReadModel::get")
    }

    pub fn stats(&self) -> ModelStats {
        todo!("slice 027: ColdReadModel::stats")
    }
}
