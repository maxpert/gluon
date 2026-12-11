//! The block cache (slice 012): verified data blocks shared by every table
//! of a `Db`, keyed by (table file number, block offset) and charged by
//! bytes.
//!
//! - **Key.** `(file, offset)`. File numbers are never reused, so a deleted
//!   table's entries are never wrong; they age out.
//! - **Value.** An `Arc` of the verified block. A hit returns that `Arc`:
//!   no copy, no checksum, no `Fs` call.
//! - **Charge.** `len + ENTRY_OVERHEAD` per entry, where `len` is the
//!   block's byte length as the caller passes it. The total charge never
//!   exceeds the capacity, except transiently by one entry per shard on
//!   insert. Capacity 0 caches nothing.
//! - **Shards.** [`shard_count`] of the core count and the capacity unless
//!   given (maintainer ruling: RocksDB's rule, so small caches still
//!   cache); a lookup
//!   on one shard does not block lookups on other shards.
//!
//! RED STUB (slice 012 red commit): every body is `todo!()`. The interface
//! is what `tests/cache_unit.rs` and `tests/cache_engine.rs` use.

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

/// Bytes charged per entry on top of the block's length. The implementer
/// states the value and how it was derived (slice 012, requirement 1).
pub const ENTRY_OVERHEAD: u64 = 0;

/// Shard count for `cores` cores and `capacity` bytes: the smaller of the
/// next power of two at or above `4 * cores` (capped at 64) and the largest
/// power of two at or below `capacity / 512 KiB`; at least 1.
pub fn shard_count(cores: usize, capacity: u64) -> usize {
    let _ = (cores, capacity);
    todo!("slice 012: shard_count")
}

/// A sharded, byte-charged cache of `Arc<V>` keyed by `(file, offset)`.
pub struct BlockCache<V> {
    _v: PhantomData<fn() -> Arc<V>>,
}

impl<V> fmt::Debug for BlockCache<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockCache").finish_non_exhaustive()
    }
}

impl<V: Send + Sync> BlockCache<V> {
    /// A cache of `capacity` bytes, with [`shard_count`] of the machine's
    /// available parallelism and `capacity` as its shard count.
    pub fn new(capacity: u64) -> Self {
        let _ = capacity;
        todo!("slice 012: BlockCache::new")
    }

    /// A cache of `capacity` bytes over `shards` shards (a power of two,
    /// at least 1). Tests use one shard to make eviction order observable.
    pub fn with_shards(capacity: u64, shards: usize) -> Self {
        let _ = (capacity, shards);
        todo!("slice 012: BlockCache::with_shards")
    }

    /// The capacity in bytes.
    pub fn capacity(&self) -> u64 {
        todo!("slice 012: BlockCache::capacity")
    }

    /// The number of shards.
    pub fn shards(&self) -> usize {
        todo!("slice 012: BlockCache::shards")
    }

    /// The cached block at `(file, offset)`, if any: the `Arc` that was
    /// inserted, not a copy.
    pub fn get(&self, file: u64, offset: u64) -> Option<Arc<V>> {
        let _ = (file, offset);
        todo!("slice 012: BlockCache::get")
    }

    /// Caches `value`, a block of `len` bytes, at `(file, offset)`,
    /// charging `len + ENTRY_OVERHEAD` and evicting as needed.
    pub fn insert(&self, file: u64, offset: u64, value: Arc<V>, len: u64) {
        let _ = (file, offset, value, len);
        todo!("slice 012: BlockCache::insert")
    }

    /// The total charge of the entries held, in bytes.
    pub fn usage(&self) -> u64 {
        todo!("slice 012: BlockCache::usage")
    }
}
