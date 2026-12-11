//! The block cache (slice 012): verified data blocks shared by every table
//! of a `Db`, keyed by (table file number, block offset) and charged by
//! bytes.
//!
//! - **Key.** `(file, offset)`. File numbers are never reused, so a deleted
//!   table's entries are never wrong; they age out.
//! - **Value.** An `Arc` of the verified block. A hit returns that `Arc`:
//!   no copy, no checksum, no `Fs` call. The engine caches parsed
//!   `table::DataBlock`s (the verified payload plus its checked layout), so
//!   a hit does not re-parse the block either.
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
//! under its own `RwLock`, with a hash map from key to ring slot. RocksDB's
//! default is sharded LRU under a per-shard mutex, and its newer
//! `HyperClockCache` is CLOCK; CLOCK is chosen here because a hit only sets
//! the slot's reference bit, an atomic store, so it needs no exclusive
//! lock and moves nothing:
//!
//! - `get` takes the shard's read lock, finds the slot, sets its reference
//!   bit and clones the `Arc`. It never allocates, and hits on one shard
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
//! not chosen by an adversary (file numbers and index offsets).

use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::table::DataBlock;

/// Bytes charged per entry on top of the block's length (slice 012,
/// requirement 1): the cache's own per-entry memory and the block's `Arc`
/// header, so that `usage()` is the memory the cache holds. On a 64-bit
/// target, as of slice 015, it is 80 + 58 + 160 = 298 bytes:
///
/// - **Ring slot**, `2 × size_of::<Slot>()` = 2 × 40: key, value pointer,
///   charge and reference bit; doubled because the ring `Vec` grows by
///   doubling, so up to half its slots can be spare at the high-water mark.
/// - **Map bucket**, `ceil((size_of::<((u64, u64), usize)>() + 1) × 16/7)`
///   = ceil(25 × 16/7) = 58: a key and slot index plus the map's one
///   control byte, at the lowest load the map has right after it doubles
///   (7/16 of its buckets in use).
/// - **The `Arc<DataBlock>` allocation**, rounded up to the allocator's
///   16-byte quantum: the strong and weak counts (16) and the `DataBlock`
///   header (144: the buffer's pointer, length and alignment, the block's
///   start and length in it, and the parsed layout), 160 in all.
///
/// The derivation is computed below from `size_of`, so it follows the
/// types; a unit test pins the 64-bit figure so a change is noticed.
///
/// The block's buffer itself is the `len` the engine passes: the whole
/// buffer the cached block holds (it is always a fresh one). Blocks are
/// right-sized before they are cached (slice 021), so that is the framed
/// block, payload plus the 16-byte trailer, when it was read into a buffer
/// of exactly that size, and the payload alone when it was copied out of a
/// larger one (the aligned range of an uncached `StdFs` read).
pub const ENTRY_OVERHEAD: u64 = {
    let slot = 2 * size_of::<Slot<DataBlock>>();
    let bucket = ((size_of::<((u64, u64), usize)>() + 1) * 16).div_ceil(7);
    let arc = (2 * size_of::<usize>() + size_of::<DataBlock>()).div_ceil(16) * 16;
    (slot + bucket + arc) as u64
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
fn mix(file: u64, offset: u64, seed: u64) -> u64 {
    // The 64-bit finaliser of MurmurHash3 over both words.
    let mut h = file ^ seed ^ offset.rotate_left(32).wrapping_mul(0x9E37_79B9_7F4A_7C15);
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

type Map = HashMap<(u64, u64), usize, BuildHasherDefault<KeyHasher>>;

/// One ring slot. `value` is `None` while the slot is free.
struct Slot<V> {
    key: (u64, u64),
    value: Option<Arc<V>>,
    charge: u64,
    /// CLOCK's reference bit: set by a hit (under the read lock), cleared
    /// by the hand.
    referenced: AtomicBool,
}

struct ShardInner<V> {
    map: Map,
    ring: Vec<Slot<V>>,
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
struct Shard<V> {
    inner: RwLock<ShardInner<V>>,
    /// The charge held, stored under the write lock, read with no lock.
    usage: AtomicU64,
    /// This shard's share of the capacity.
    capacity: u64,
}

impl<V> Shard<V> {
    fn read(&self) -> RwLockReadGuard<'_, ShardInner<V>> {
        // Nothing under the lock panics between two consistent states, so
        // a poisoned lock's data is still consistent.
        self.inner.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> RwLockWriteGuard<'_, ShardInner<V>> {
        self.inner.write().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<V> ShardInner<V> {
    /// Frees slot `i`, which holds an entry, and returns its value so the
    /// caller can drop it.
    fn remove_slot(&mut self, i: usize) -> Option<Arc<V>> {
        let slot = &mut self.ring[i];
        let value = slot.value.take();
        self.usage -= slot.charge;
        slot.charge = 0;
        let key = slot.key;
        self.map.remove(&key);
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
            if slot.value.is_none() {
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

/// A sharded, byte-charged cache of `Arc<V>` keyed by `(file, offset)`.
pub struct BlockCache<V> {
    shards: Box<[Shard<V>]>,
    /// `log2(shards.len())`.
    shard_bits: u32,
    capacity: u64,
}

impl<V> fmt::Debug for BlockCache<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockCache")
            .field("capacity", &self.capacity)
            .field("shards", &self.shards.len())
            .finish_non_exhaustive()
    }
}

impl<V: Send + Sync> BlockCache<V> {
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
        let shards = shards.max(1).next_power_of_two();
        let share = capacity / shards as u64;
        let shards: Box<[Shard<V>]> = (0..shards)
            .map(|_| Shard {
                inner: RwLock::new(ShardInner {
                    map: Map::default(),
                    ring: Vec::new(),
                    free: Vec::new(),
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

    fn shard(&self, file: u64, offset: u64) -> &Shard<V> {
        let i = if self.shard_bits == 0 {
            0
        } else {
            (mix(file, offset, SHARD_SEED) >> (64 - self.shard_bits)) as usize
        };
        &self.shards[i]
    }

    /// The cached block at `(file, offset)`, if any: the `Arc` that was
    /// inserted, not a copy.
    ///
    /// Takes the shard's read lock and allocates nothing.
    pub fn get(&self, file: u64, offset: u64) -> Option<Arc<V>> {
        let shard = self.shard(file, offset);
        if shard.capacity == 0 {
            return None;
        }
        let g = shard.read();
        let &i = g.map.get(&(file, offset))?;
        let slot = g.ring.get(i)?;
        let value = slot.value.as_ref()?;
        // Load first: a hot slot's bit is usually set already, and a plain
        // load leaves its cache line shared between readers.
        if !slot.referenced.load(Ordering::Relaxed) {
            slot.referenced.store(true, Ordering::Relaxed);
        }
        Some(Arc::clone(value))
    }

    /// Caches `value`, a block of `len` bytes, at `(file, offset)`,
    /// charging `len + ENTRY_OVERHEAD` and evicting as needed.
    ///
    /// A key already held keeps its entry, which gets a hit: blocks never
    /// change under a key, as file numbers are never reused. If the charge
    /// differs, which the engine never does, the new entry replaces it.
    pub fn insert(&self, file: u64, offset: u64, value: Arc<V>, len: u64) {
        let shard = self.shard(file, offset);
        let charge = len.saturating_add(ENTRY_OVERHEAD);
        if charge > shard.capacity {
            return;
        }
        let key = (file, offset);
        // A replaced value is dropped after the lock is released. Evicted
        // ones are dropped under it: a free or a count decrement, never an
        // allocation.
        let mut old: Option<Arc<V>> = None;
        {
            let mut g = shard.write();
            let g = &mut *g;
            if let Some(&i) = g.map.get(&key) {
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
                value: Some(value),
                charge,
                referenced: AtomicBool::new(false),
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
            g.map.insert(key, i);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_overhead_matches_its_derivation_on_64_bit() {
        if size_of::<usize>() == 8 {
            assert_eq!(size_of::<Slot<DataBlock>>(), 40);
            assert_eq!(size_of::<((u64, u64), usize)>(), 24);
            assert_eq!(size_of::<DataBlock>(), 144);
            assert_eq!(ENTRY_OVERHEAD, 298, "update the derivation comment");
        }
        assert!(ENTRY_OVERHEAD >= (size_of::<Slot<DataBlock>>() + size_of::<DataBlock>()) as u64);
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
}
