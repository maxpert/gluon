//! The table cache (slice 029, `the design notes`,
//! MEM-2): bounded open table files and paged table metadata.
//!
//! Red-commit stub: the types the slice's tests name. The implementation
//! lands with the slice.

/// Counters of a store's table cache, for tests and measurement
/// ([`Db::table_cache_stats`](crate::Db::table_cache_stats)).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct TableCacheStats {
    /// The effective `max_open_files`: `Options::max_open_files` if set,
    /// else the value derived from `RLIMIT_NOFILE` at open.
    pub max_open_files: u64,
    /// Tables the cache holds open now.
    pub open: u64,
    /// Tables opened since the store opened: each miss that read a
    /// table's footer, index and filter, counted once.
    pub opened: u64,
    /// Tables the cache closed to stay within a bound since the store
    /// opened.
    pub evicted: u64,
}
