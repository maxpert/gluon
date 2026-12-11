//! The one memory budget, phase 1 (slice 028; `the design notes
//! 028-memory-budget.md`, MEM-1).
//!
//! `Options::memory_budget` is split at open into fixed shares: the
//! memtables, the block cache, a background reserve for flush and
//! compaction working buffers, and table metadata (the rest, at least
//! 16 MiB). [`Db::memory_usage`](crate::Db::memory_usage) reports each
//! share's limit and live bytes.
//!
//! Red-phase stub: the types only. The implementer fills in the ledger.

/// One share of the memory budget: its limit, fixed at open, and the bytes
/// the structures it covers hold now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Share {
    /// The share's size in bytes, fixed at open.
    pub limit: u64,
    /// Live bytes charged to the share now.
    pub live: u64,
}

/// Live memory per share (slice 028).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct MemoryUsage {
    /// `Options::memory_budget`: the sum of every share's limit.
    pub budget: u64,
    /// The memtable and the sealed memtables:
    /// `memtable_bytes × (max_imms + 1)`.
    pub memtables: Share,
    /// The block cache: `block_cache_bytes`.
    pub block_cache: Share,
    /// The reserve for flush and compaction working buffers.
    pub background: Share,
    /// Table metadata (filters, indexes, fences, block handles): the rest
    /// of the budget, at least 16 MiB.
    pub metadata: Share,
    /// Metadata's live bytes exceed its limit. Phase 1 only reports this;
    /// slice 029 pages metadata to enforce the share.
    pub over: bool,
}
