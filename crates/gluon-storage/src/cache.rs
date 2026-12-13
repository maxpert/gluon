//! The block cache (slice 012): verified data blocks shared by every table
//! of a `Db`, keyed by (table file number, block index) and charged by
//! bytes.
//!
//! **Slice 040 (table v2).** The engine's unit is one verified 4 KiB page of
//! a table v2, a `table2::CachedPage`, keyed by (table file number,
//! logical page, class): the second key word is `page << 1 | class`, class
//! 0 a key page and 1 a run page ([`Pages`], [`CacheRef`]). Each entry is
//! charged [`PAGE_CHARGE`] (the page's one allocation: its bytes, the
//! layout its verification derived and the `Arc` counts) plus
//! [`ENTRY_OVERHEAD`]; charging, CLOCK and sharding are as below. A hit
//! verifies nothing (the table verified the page before inserting it), and
//! the cache's locks are never held across I/O: `Table2` takes a page with
//! `get` (read lock), reads and verifies on a miss with no lock, then
//! `insert`s (write lock). The v1 `CachedBlock` handle below stays for v1
//! tables, test oracles opened outside a store.
//!
//! - **Key.** `(file, index)`: the table's file number and the block's
//!   position in the table's index (slice 024, requirement 1), so a point
//!   read probes the cache with the position the fence search returns and
//!   reads the block's handle (its offset and length) only on a miss. File
//!   numbers are never reused, so a deleted table's entries are never
//!   wrong; they age out.
//! - **Value.** A shared handle to the verified block, `H`: an `Arc<V>` by
//!   default, and for the engine a `table::CachedBlock`, whose one
//!   allocation holds the block's bytes and its reference count (slice
//!   024, requirement 2). A hit returns a clone of the handle: no copy, no
//!   checksum, no `Fs` call, and no parse (the layout was checked when the
//!   block was cached and is read back from the block's header).
//! - **Charge.** `len + ENTRY_OVERHEAD` per entry, where `len` is the
//!   block's byte length as the caller passes it. The total charge never
//!   exceeds the capacity, except transiently by one entry per shard on
//!   insert. Capacity 0 caches nothing.
//! - **Shards.** [`shard_count`] of the core count and the capacity unless
//!   given (maintainer ruling: RocksDB's rule, so small caches still
//!   cache); a lookup on one shard does not block lookups on other shards.
//!
//! # Algorithm: sharded CLOCK
//!
//! Each shard is a CLOCK ring (second chance, an approximation of LRU)
//! under its own `RwLock`, with a hash map from key to the entry: its
//! value and its ring slot. The value lives in the map, not the ring
//! (slice 024), so a hit reads the map's bucket and then, independently,
//! the slot's reference bit and the block: no load waits on the slot. RocksDB's
//! default is sharded LRU under a per-shard mutex, and its newer
//! `HyperClockCache` is CLOCK; CLOCK is chosen here because a hit only sets
//! the slot's reference bit, an atomic store, so it needs no exclusive
//! lock and moves nothing:
//!
//! - `get` takes the shard's read lock, finds the entry in the map, sets
//!   its slot's reference bit and clones its handle. It never allocates, and hits on one shard
//!   run in parallel. The writer thread's compaction iterators probe the
//!   cache through `get` only, so the writer never allocates while it holds
//!   a shard lock (requirement 2; `tests/pin_nolock.rs` stalls the writer
//!   at every allocation).
//! - `insert` takes the write lock. It evicts first, sweeping the hand: a
//!   slot whose bit is set has it cleared and is passed over, the first
//!   slot whose bit is clear is evicted. Then the entry takes a freed slot
//!   (or a new one), bit clear. Only readers insert (point reads and user
//!   scans fill the cache; flush and compaction do not), so the map and
//!   ring growth that `insert` may allocate under the lock never happens on
//!   the writer's path.
//!
//! Eviction happens before the new entry is counted, so a shard's charge
//! never exceeds its share of the capacity, even during an insert; that is
//! tighter than the bound the slice allows. An entry whose charge exceeds
//! the shard's share is not kept.
//!
//! No crate: `quick_cache` and `moka` fit the interface, but neither states
//! that a hit takes no lock in which it allocates, which requirement 2
//! needs on the writer's path. CLOCK over std is about 200 lines and the
//! property is visible in `get`.
//!
//! The map's hasher is a fixed mix of the two key words, not
//! `RandomState`: the engine uses no ambient randomness, and the keys are
//! not chosen by an adversary (file numbers and block indexes).

use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::marker::PhantomData;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::table::CachedBlock;
use crate::table2::{CachedPage, PageClass, Table2Cache};

/// Bytes charged per entry on top of the block's length (slice 012,
/// requirement 1): the cache's own per-entry memory, so that `usage()` is
/// the memory the cache holds. Recomputed in slice 024, when the block's
/// `Arc` header went away: a cached block is now one allocation holding its
/// bytes and its reference count (requirement 2), so the overhead is the
/// cache's ring slot and map bucket only. On a 64-bit target it is
/// 64 + 94 = 158 bytes:
///
/// - **Ring slot**, `2 × size_of::<Slot>()` = 2 × 32: key, charge and
///   reference bit; doubled because the ring `Vec` grows by doubling, so up
///   to half its slots can be spare at the high-water mark.
/// - **Map bucket**, `ceil((b + 1) × 16/7)` = ceil(41 × 16/7) = 94, where
///   `b = size_of::<((u64, u64), MapEntry<CachedBlock>)>()` = 40: a key,
///   the slot index and the block's handle (pointer, length and the two
///   bytes that rebuild its layout), plus the map's one control byte, at
///   the lowest load the map has right after it doubles (7/16 of its
///   buckets in use).
///
/// The derivation is computed below from `size_of`, so it follows the
/// types; a unit test pins the 64-bit figure so a change is noticed. Caches
/// of other handle types (tests use `Arc<V>`) are charged the same
/// constant.
///
/// The block's own allocation is the `len` the engine passes (see
/// `table::CachedBlock`):
///
/// - read into a buffer of exactly its framed length, the block keeps that
///   buffer, its count in the trailer's place, and `len` is the whole
///   allocation (the framed length);
/// - copied out of a larger buffer (the aligned range of an uncached
///   `StdFs` read), `len` is the copy's whole allocation: the payload, its
///   padding to the count's alignment and the count, 8 to 15 bytes past
///   the payload.
pub const ENTRY_OVERHEAD: u64 = {
    let slot = 2 * size_of::<Slot>();
    let bucket = ((size_of::<((u64, u64), MapEntry<CachedBlock>)>() + 1) * 16).div_ceil(7);
    (slot + bucket) as u64
};

/// Each shard gets at least this much capacity (RocksDB's rule).
const MIN_SHARD_BYTES: u64 = 512 << 10;

/// The most shards a cache has.
const MAX_SHARDS: usize = 64;

/// Shard count for `cores` cores and `capacity` bytes: the smaller of the
/// next power of two at or above `4 * cores` (capped at 64) and the largest
/// power of two at or below `capacity / 512 KiB`; at least 1.
pub fn shard_count(cores: usize, capacity: u64) -> usize {
    let by_cores = cores
        .max(1)
        .saturating_mul(4)
        .min(MAX_SHARDS)
        .next_power_of_two();
    let units = capacity / MIN_SHARD_BYTES;
    let by_capacity = if units == 0 {
        1
    } else {
        // The largest power of two at or below `units`, capped first so the
        // conversion cannot fail.
        let p = 1u64 << (63 - units.leading_zeros());
        p.min(MAX_SHARDS as u64) as usize
    };
    by_cores.min(by_capacity).max(1)
}

/// The fixed hash of a key. `seed` separates the shard choice from the
/// map's bucket choice, so the keys of one shard still spread over its map.
fn mix(file: u64, index: u64, seed: u64) -> u64 {
    // The 64-bit finaliser of MurmurHash3 over both words.
    let mut h = file ^ seed ^ index.rotate_left(32).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^ (h >> 33)
}

const SHARD_SEED: u64 = 0x5348_4152_4453_4545;
const MAP_SEED: u64 = 0x4D41_5048_4153_4845;

/// The map's hasher: `(u64, u64)` keys hash as two `write_u64` calls.
#[derive(Default)]
struct KeyHasher {
    words: [u64; 2],
    n: usize,
}

impl Hasher for KeyHasher {
    fn write(&mut self, bytes: &[u8]) {
        // Not used by `(u64, u64)`; kept total for any other input.
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, x: u64) {
        let i = self.n % 2;
        self.words[i] = self.words[i].rotate_left(5) ^ x;
        self.n += 1;
    }

    fn finish(&self) -> u64 {
        mix(self.words[0], self.words[1], MAP_SEED)
    }
}

type Map<H> = HashMap<(u64, u64), MapEntry<H>, BuildHasherDefault<KeyHasher>>;

/// A held entry, as the map stores it: the value and its ring slot.
struct MapEntry<H> {
    value: H,
    slot: usize,
}

/// One ring slot. `charge` is 0, and the key not in the map, while the
/// slot is free.
struct Slot {
    key: (u64, u64),
    charge: u64,
    /// CLOCK's reference bit: set by a hit (under the read lock), cleared
    /// by the hand.
    referenced: AtomicBool,
    /// Whether the slot holds an entry.
    used: bool,
}

struct ShardInner<H> {
    map: Map<H>,
    ring: Vec<Slot>,
    /// Ring slots that are free.
    free: Vec<usize>,
    /// The next slot the hand looks at; `< ring.len()` once the ring is not
    /// empty.
    hand: usize,
    /// The charge held; mirrored into `Shard::usage`.
    usage: u64,
}

/// One shard, on its own cache lines so that shards do not share them.
#[repr(align(128))]
struct Shard<H> {
    inner: RwLock<ShardInner<H>>,
    /// The charge held, stored under the write lock, read with no lock.
    usage: AtomicU64,
    /// This shard's share of the capacity.
    capacity: u64,
}

impl<H> Shard<H> {
    fn read(&self) -> RwLockReadGuard<'_, ShardInner<H>> {
        // Nothing under the lock panics between two consistent states, so
        // a poisoned lock's data is still consistent.
        self.inner.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> RwLockWriteGuard<'_, ShardInner<H>> {
        self.inner.write().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<H> ShardInner<H> {
    /// Frees slot `i`, which holds an entry, and returns its value so the
    /// caller can drop it.
    fn remove_slot(&mut self, i: usize) -> Option<H> {
        let slot = &mut self.ring[i];
        slot.used = false;
        self.usage -= slot.charge;
        slot.charge = 0;
        let key = slot.key;
        let value = self.map.remove(&key).map(|e| e.value);
        self.free.push(i);
        value
    }

    /// Sweeps the hand until `charge` fits in `capacity`. Requires
    /// `charge <= capacity`, so it ends: while anything is held, one sweep
    /// clears every reference bit (hits cannot set them meanwhile, the
    /// write lock is held) and the next finds a slot to evict.
    fn evict_for(&mut self, charge: u64, capacity: u64) {
        while capacity - self.usage < charge {
            let n = self.ring.len();
            let i = self.hand;
            self.hand = if i + 1 == n { 0 } else { i + 1 };
            let slot = &mut self.ring[i];
            if !slot.used {
                continue;
            }
            let referenced = slot.referenced.get_mut();
            if *referenced {
                *referenced = false;
                continue;
            }
            drop(self.remove_slot(i));
        }
    }
}

/// A sharded, byte-charged cache of shared handles `H` (by default
/// `Arc<V>`) keyed by `(file, index)`.
pub struct BlockCache<V: ?Sized, H = Arc<V>> {
    shards: Box<[Shard<H>]>,
    /// `log2(shards.len())`.
    shard_bits: u32,
    capacity: u64,
    _value: PhantomData<fn(&V)>,
}

impl<V: ?Sized, H> fmt::Debug for BlockCache<V, H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockCache")
            .field("capacity", &self.capacity)
            .field("shards", &self.shards.len())
            .finish_non_exhaustive()
    }
}

impl<V: ?Sized, H: Clone + Send + Sync> BlockCache<V, H> {
    /// A cache of `capacity` bytes, with [`shard_count`] of the machine's
    /// available parallelism and `capacity` as its shard count.
    pub fn new(capacity: u64) -> Self {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        Self::with_shards(capacity, shard_count(cores, capacity))
    }

    /// A cache of `capacity` bytes over `shards` shards (a power of two,
    /// at least 1). Tests use one shard to make eviction order observable.
    ///
    /// Another count is rounded up to a power of two. Each shard holds
    /// `capacity / shards` bytes, so the shares never add up to more than
    /// `capacity`.
    pub fn with_shards(capacity: u64, shards: usize) -> Self {
        Self::sized(capacity, shards, 0)
    }

    /// As [`BlockCache::with_shards`]; with `entry_len` > 0, each shard's
    /// map, ring and free list are sized at creation for the most entries
    /// of `entry_len` bytes its share holds, so that an insert of such an
    /// entry never allocates (slice 041).
    ///
    /// The map gets room for twice that many: an evicted entry can leave a
    /// tombstone, and a map that runs out of empty buckets rehashes in
    /// place only while it is at most half full, else it grows. Without
    /// this the maps grew while the cache churned, long after it filled,
    /// under the shard's write lock (and a scan that inserts a few pages
    /// paid for it). The memory is the map's size under churn anyway; it
    /// is now taken at creation instead of while the cache runs.
    fn sized(capacity: u64, shards: usize, entry_len: u64) -> Self {
        let shards = shards.max(1).next_power_of_two();
        let share = capacity / shards as u64;
        let most = if entry_len == 0 {
            0
        } else {
            let n = share / entry_len.saturating_add(ENTRY_OVERHEAD);
            usize::try_from(n).unwrap_or(usize::MAX)
        };
        let shards: Box<[Shard<H>]> = (0..shards)
            .map(|_| Shard {
                inner: RwLock::new(ShardInner {
                    map: Map::with_capacity_and_hasher(
                        most.saturating_add(1).saturating_mul(2),
                        Default::default(),
                    ),
                    ring: Vec::with_capacity(most),
                    free: Vec::with_capacity(most),
                    hand: 0,
                    usage: 0,
                }),
                usage: AtomicU64::new(0),
                capacity: share,
            })
            .collect();
        BlockCache {
            shard_bits: shards.len().trailing_zeros(),
            shards,
            capacity,
            _value: PhantomData,
        }
    }

    /// The capacity in bytes.
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// The number of shards.
    pub fn shards(&self) -> usize {
        self.shards.len()
    }

    fn shard(&self, file: u64, index: u64) -> &Shard<H> {
        let i = if self.shard_bits == 0 {
            0
        } else {
            (mix(file, index, SHARD_SEED) >> (64 - self.shard_bits)) as usize
        };
        &self.shards[i]
    }

    /// The cached block at `(file, index)`, if any: a clone of the handle
    /// that was inserted, not a copy of the block.
    ///
    /// Takes the shard's read lock and allocates nothing.
    pub fn get(&self, file: u64, index: u64) -> Option<H> {
        let shard = self.shard(file, index);
        if shard.capacity == 0 {
            return None;
        }
        let g = shard.read();
        let e = g.map.get(&(file, index))?;
        // The value is cloned from the map's bucket; the slot's line is
        // touched only for its reference bit, which nothing waits on.
        let value = e.value.clone();
        if let Some(slot) = g.ring.get(e.slot)
            // Load first: a hot slot's bit is usually set already, and a
            // plain load leaves its cache line shared between readers.
            && !slot.referenced.load(Ordering::Relaxed)
        {
            slot.referenced.store(true, Ordering::Relaxed);
        }
        Some(value)
    }

    /// Caches `value`, a block of `len` bytes, at `(file, index)`,
    /// charging `len + ENTRY_OVERHEAD` and evicting as needed.
    ///
    /// A key already held keeps its entry, which gets a hit: blocks never
    /// change under a key, as file numbers are never reused. If the charge
    /// differs, which the engine never does, the new entry replaces it.
    pub fn insert(&self, file: u64, index: u64, value: H, len: u64) {
        let shard = self.shard(file, index);
        let charge = len.saturating_add(ENTRY_OVERHEAD);
        if charge > shard.capacity {
            return;
        }
        let key = (file, index);
        // A replaced value is dropped after the lock is released. Evicted
        // ones are dropped under it: a free or a count decrement, never an
        // allocation.
        let mut old: Option<H> = None;
        {
            let mut g = shard.write();
            let g = &mut *g;
            if let Some(i) = g.map.get(&key).map(|e| e.slot) {
                let slot = &mut g.ring[i];
                if slot.charge == charge {
                    *slot.referenced.get_mut() = true;
                    return;
                }
                old = g.remove_slot(i);
            }
            g.evict_for(charge, shard.capacity);
            let slot = Slot {
                key,
                charge,
                referenced: AtomicBool::new(false),
                used: true,
            };
            let i = match g.free.pop() {
                Some(i) => {
                    g.ring[i] = slot;
                    i
                }
                None => {
                    g.ring.push(slot);
                    g.ring.len() - 1
                }
            };
            g.map.insert(key, MapEntry { value, slot: i });
            g.usage += charge;
            shard.usage.store(g.usage, Ordering::Relaxed);
        }
        drop(old);
    }

    /// The number of entries held. Takes each shard's read lock in turn,
    /// so it is a diagnostic (for a benchmark's report), not for a hot
    /// path; under concurrent inserts it is a sum of per-shard snapshots.
    pub fn entries(&self) -> u64 {
        self.shards
            .iter()
            .map(|s| {
                if s.capacity == 0 {
                    0
                } else {
                    s.read().map.len() as u64
                }
            })
            .sum()
    }

    /// The total charge of the entries held, in bytes. Takes no lock.
    pub fn usage(&self) -> u64 {
        self.shards
            .iter()
            .map(|s| s.usage.load(Ordering::Relaxed))
            .fold(0u64, u64::saturating_add)
    }
}

/// The engine's block cache (slice 040): verified table v2 pages, each a
/// shared `CachedPage`, keyed by (table file number, `page << 1 |
/// class`).
pub type Pages = BlockCache<CachedPage, Arc<CachedPage>>;

/// A store's [`Pages`], shared by its tables and readers.
pub(crate) type SharedPages = Arc<Pages>;

impl BlockCache<CachedPage, Arc<CachedPage>> {
    /// The engine's page cache of `capacity` bytes, sharded as
    /// [`BlockCache::new`], with each shard's map and ring sized at
    /// creation for the most pages its share holds (slice 041): inserting
    /// a page never allocates beyond the page itself.
    pub fn for_pages(capacity: u64) -> Pages {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        BlockCache::sized(capacity, shard_count(cores, capacity), PAGE_CHARGE)
    }
}

/// The bytes one cached page holds: its `CachedPage` (4,096 bytes and the
/// derived layout) in one `Arc` allocation with its two counts. Every entry
/// is charged this plus [`ENTRY_OVERHEAD`]: key and run pages alike.
pub const PAGE_CHARGE: u64 = (size_of::<CachedPage>() + 2 * size_of::<usize>()) as u64;

/// The second key word of page `page` of class `class`.
#[inline]
fn page_key(page: u32, class: PageClass) -> u64 {
    let c = match class {
        PageClass::Key => 0,
        PageClass::Run => 1,
    };
    u64::from(page) << 1 | c
}

/// A table v2's view of the store's block cache for one read (slice 040):
/// `get` and `insert` go straight to [`Pages`] (each takes a shard lock for
/// the call only); with no cache, nothing is found and nothing kept. Made
/// per call on the stack.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CacheRef<'a> {
    pages: Option<&'a Pages>,
}

impl<'a> CacheRef<'a> {
    #[inline]
    pub(crate) fn new(pages: Option<&'a Pages>) -> CacheRef<'a> {
        CacheRef { pages }
    }
}

impl Table2Cache for CacheRef<'_> {
    #[inline]
    fn get(&mut self, object_id: u64, page: u32, class: PageClass) -> Option<Arc<CachedPage>> {
        self.pages?.get(object_id, page_key(page, class))
    }

    #[inline]
    fn insert(&mut self, object_id: u64, page: u32, class: PageClass, value: Arc<CachedPage>) {
        if let Some(p) = self.pages {
            p.insert(object_id, page_key(page, class), value, PAGE_CHARGE);
        }
    }
}

/// Pages a [`BatchCache`] keeps for its call.
const BATCH_PAGES: usize = 4;

/// A `multi_get`'s view of the block cache (slice 040, guardrail G3: the
/// keys of one page are read with one page read). It is [`CacheRef`] plus
/// the last [`BATCH_PAGES`] pages the call got or read, so a batch whose
/// keys are visited in key order reads each page once even with the cache
/// off, and takes no shard lock for a page it already holds. The pages are
/// held (by `Arc`) only for the call, in a fixed array: no allocation.
/// With no cache they are not charged: at most four pages, for one call,
/// like the page a single `get` reads.
#[derive(Debug)]
pub(crate) struct BatchCache<'a> {
    shared: CacheRef<'a>,
    memo: [Option<(u64, u64, Arc<CachedPage>)>; BATCH_PAGES],
    next: usize,
}

impl<'a> BatchCache<'a> {
    pub(crate) fn new(pages: Option<&'a Pages>) -> BatchCache<'a> {
        BatchCache {
            shared: CacheRef::new(pages),
            memo: Default::default(),
            next: 0,
        }
    }

    fn keep(&mut self, object_id: u64, key: u64, value: &Arc<CachedPage>) {
        self.memo[self.next] = Some((object_id, key, Arc::clone(value)));
        self.next = (self.next + 1) % BATCH_PAGES;
    }
}

impl Table2Cache for BatchCache<'_> {
    #[inline]
    fn get(&mut self, object_id: u64, page: u32, class: PageClass) -> Option<Arc<CachedPage>> {
        let key = page_key(page, class);
        let held = self
            .memo
            .iter()
            .flatten()
            .find(|(o, k, _)| *o == object_id && *k == key)
            .map(|(_, _, v)| Arc::clone(v));
        if held.is_some() {
            return held;
        }
        let v = self.shared.get(object_id, page, class)?;
        self.keep(object_id, key, &v);
        Some(v)
    }

    #[inline]
    fn insert(&mut self, object_id: u64, page: u32, class: PageClass, value: Arc<CachedPage>) {
        self.keep(object_id, page_key(page, class), &value);
        self.shared.insert(object_id, page, class, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Slice 040: a cached page charges exactly its one allocation (the
    /// `Arc`'s two counts and the `CachedPage`), which is one page plus its
    /// handle, within the 128 bytes the engine tests allow past 4,096
    /// (review L4: the exact sum, not only the bounds).
    #[test]
    fn a_page_charges_one_page_and_its_handle() {
        assert_eq!(
            PAGE_CHARGE,
            (size_of::<CachedPage>() + 2 * size_of::<usize>()) as u64
        );
        const { assert!(PAGE_CHARGE >= 4096) };
        const { assert!(PAGE_CHARGE <= 4096 + 128) };
    }

    #[test]
    fn entry_overhead_matches_its_derivation_on_64_bit() {
        if size_of::<usize>() == 8 {
            assert_eq!(size_of::<Slot>(), 32);
            assert_eq!(size_of::<CachedBlock>(), 16);
            assert_eq!(size_of::<((u64, u64), MapEntry<CachedBlock>)>(), 40);
            assert_eq!(ENTRY_OVERHEAD, 158, "update the derivation comment");
        }
        assert!(ENTRY_OVERHEAD >= (size_of::<Slot>() + size_of::<MapEntry<CachedBlock>>()) as u64);
    }

    /// The hand skips free slots and evicts only what is needed: one big
    /// entry evicts several small ones, then small ones refill the freed
    /// slots.
    #[test]
    fn big_entry_evicts_several_small_ones_and_slots_are_reused() {
        let c: BlockCache<u64> = BlockCache::with_shards(4 * (100 + ENTRY_OVERHEAD), 1);
        for i in 0..4 {
            c.insert(1, i, Arc::new(i), 100);
        }
        c.insert(2, 0, Arc::new(9), 250 + ENTRY_OVERHEAD);
        assert!(c.get(2, 0).is_some());
        let small = (0..4).filter(|&i| c.get(1, i).is_some()).count();
        assert_eq!(small, 1);
        assert!(c.usage() <= c.capacity());
        for i in 10..20 {
            c.insert(3, i, Arc::new(i), 100);
            assert!(c.usage() <= c.capacity());
        }
        let g = c.shards[0].read();
        assert!(
            g.ring.len() <= 4,
            "freed slots are reused: {}",
            g.ring.len()
        );
        assert_eq!(g.map.len() + g.free.len(), g.ring.len());
    }

    /// A re-insert with another charge replaces the entry and its charge.
    #[test]
    fn reinsert_with_another_charge_replaces() {
        let c: BlockCache<u64> = BlockCache::with_shards(1 << 20, 1);
        c.insert(1, 0, Arc::new(1), 100);
        let v = Arc::new(2);
        c.insert(1, 0, Arc::clone(&v), 300);
        assert!(Arc::ptr_eq(&c.get(1, 0).unwrap(), &v));
        assert_eq!(c.usage(), 300 + ENTRY_OVERHEAD);
    }

    /// Slice 041: a cache sized for its entries never grows its maps,
    /// rings or free lists while it churns (an insert allocates nothing
    /// under the shard lock), however long after it filled. Without the
    /// sizing, eviction tombstones made the maps grow again long after.
    #[test]
    fn a_sized_cache_does_not_grow_while_it_churns() {
        let len = PAGE_CHARGE;
        for (cap, shards) in [(2u64 << 20, 4usize), (512 << 10, 1), (8 << 20, 16)] {
            let c: BlockCache<u64> = BlockCache::sized(cap, shards, len);
            let caps = |c: &BlockCache<u64>| -> Vec<(usize, usize, usize)> {
                c.shards
                    .iter()
                    .map(|s| {
                        let g = s.read();
                        (g.map.capacity(), g.ring.capacity(), g.free.capacity())
                    })
                    .collect()
            };
            let before = caps(&c);
            let most = (cap / shards as u64 / (len + ENTRY_OVERHEAD)) as usize;
            // Fill, then churn through 40 times the capacity in new keys.
            for i in 0..(40 * most * shards) as u64 {
                c.insert(i / 977, i % 977, Arc::new(i), len);
                assert!(c.usage() <= c.capacity());
            }
            // `HashMap::capacity` is the entries it holds plus the inserts
            // it takes before it must rehash, which tombstones lower; a
            // map that grew would report more than it started with.
            for (s, (now, was)) in caps(&c).iter().zip(&before).enumerate() {
                assert!(
                    now.0 <= was.0 && now.1 == was.1 && now.2 == was.2,
                    "cap {cap}, {shards} shards: shard {s} grew: {now:?} from {was:?}"
                );
            }
            assert!(
                c.entries() as usize >= shards * most / 2,
                "the cache filled"
            );
        }
    }

    #[test]
    fn shards_spread_keys() {
        let c: BlockCache<u64> = BlockCache::with_shards(64 << 20, 16);
        for f in 0..8u64 {
            for o in 0..64u64 {
                c.insert(f, o * 4096, Arc::new(o), 4096);
            }
        }
        for s in c.shards.iter() {
            assert!(s.usage.load(Ordering::Relaxed) > 0, "a shard got no key");
        }
    }

    /// Slice 041 ruling R2 (ignored microbenchmark): ns per `get` hit with
    /// each shard's map sized up front (`sized`, as `Pages::for_pages`)
    /// against maps grown as the cache filled (`with_shards`), in the
    /// 256 MiB cell's shape: about 31K resident 4 KiB pages, no eviction,
    /// the shard count `BlockCache::new` picks. Interleaved, 5 rounds, each
    /// side 4M uniform random hits per round on one thread; the verdict is
    /// the per-round ratio. Run with `--release --ignored --nocapture
    /// cache::tests::presized_get_hit_bench`.
    #[test]
    #[ignore]
    fn presized_get_hit_bench() {
        use std::hint::black_box;
        use std::time::Instant;
        const CAP: u64 = 256 << 20;
        const PAGES: u64 = 31_251;
        const GETS: usize = 4_000_000;
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let shards = shard_count(cores, CAP);
        let fill = |c: &BlockCache<[u8; 4096]>| {
            for i in 0..PAGES {
                // Two tables, key pages and run pages, as `page_key` makes.
                c.insert(
                    5 + i % 2,
                    (i / 2) << 1 | u64::from(i.is_multiple_of(3)),
                    Arc::new([i as u8; 4096]),
                    PAGE_CHARGE,
                );
            }
        };
        let grown: BlockCache<[u8; 4096]> = BlockCache::with_shards(CAP, shards);
        fill(&grown);
        let sized: BlockCache<[u8; 4096]> = BlockCache::sized(CAP, shards, PAGE_CHARGE);
        fill(&sized);
        assert_eq!(grown.entries(), PAGES);
        assert_eq!(sized.entries(), PAGES);
        let buckets = |c: &BlockCache<[u8; 4096]>| c.shards[0].read().map.capacity();
        println!(
            "presized_get_hit_bench: {shards} shards, {PAGES} pages; shard 0 map capacity grown {} sized {}",
            buckets(&grown),
            buckets(&sized)
        );
        let keys: Vec<(u64, u64)> = {
            let mut x = 0x0041_B3E1_u64;
            (0..GETS)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let i = x % PAGES;
                    (5 + i % 2, (i / 2) << 1 | u64::from(i.is_multiple_of(3)))
                })
                .collect()
        };
        let run = |c: &BlockCache<[u8; 4096]>| {
            let t = Instant::now();
            let mut sum = 0u64;
            for &(f, k) in &keys {
                let v = c.get(f, k).expect("a hit");
                sum = sum.wrapping_add(u64::from(black_box(&v)[0]));
            }
            black_box(sum);
            t.elapsed().as_nanos() as f64 / GETS as f64
        };
        run(&grown);
        run(&sized);
        let mut ratios = Vec::new();
        for round in 1..=5 {
            let (g, z) = if round % 2 == 1 {
                let g = run(&grown);
                (g, run(&sized))
            } else {
                let z = run(&sized);
                (run(&grown), z)
            };
            ratios.push(z / g);
            println!(
                "presized_get_hit_bench round {round}: grown {g:.1} ns/get, sized {z:.1} ns/get, sized/grown {:.3}",
                z / g
            );
        }
        ratios.sort_by(f64::total_cmp);
        println!(
            "presized_get_hit_bench: median sized/grown {:.3}",
            ratios[2]
        );
    }
}
