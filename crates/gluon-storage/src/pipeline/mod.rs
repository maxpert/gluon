//! The point pipeline (slice 044, design 04 §3.1 to §3.3).
//!
//! Slice 044a builds the cold `get`: the reader gap `g`
//! (`point::DEFAULT_READ_GAP_PAGES`, `Options::read_gap_pages`), the
//! whole-group rule, coalesced run-page reads, the per-thread read
//! scratch, and the prefetch points P0, P2 and P3. The walk itself is
//! `Table2::get_value_gap` (it needs the table's private page types); this
//! module holds what it is built from. Slice 044b adds the staged
//! `multi_get` and the queue seam (`io.rs`).

pub(crate) mod point;

pub use point::SPARE_PAGES;

/// Test hooks (hidden): not an API.
#[doc(hidden)]
pub mod testing {
    pub use super::point::Prefetches;

    /// The prefetch hints the v2 point read path issued on this thread so
    /// far, per prefetch point, in debug builds; `None` in release builds
    /// (as slice 024's `testing::debug_prefetches`). Each count is in
    /// hints, one per 64-byte line from the span's first byte. Always 0
    /// more while `GLUON_PREFETCH=0`.
    pub fn prefetches() -> Option<Prefetches> {
        super::point::prefetch_counts()
    }

    /// `burst_cap`, the most bytes of a key page's front P2 prefetches:
    /// `GLUON_BURST_CAP` (read once per process, at most 4,096), default
    /// 2,048.
    pub fn burst_cap() -> usize {
        super::point::burst_cap()
    }

    /// Pages copied into cache frames on this thread so far, in debug
    /// builds; `None` in release builds (slice 045, acceptance 1). A
    /// single-page read admits the frame it read into (no copy); a
    /// multi-page read copies each page it admits once, and its
    /// read-through pages never.
    pub fn page_copies() -> Option<u64> {
        super::point::page_copies()
    }

    /// Whether the read path prefetches in this process (`GLUON_PREFETCH`).
    pub fn prefetch_enabled() -> bool {
        crate::table::prefetch_on()
    }
}
