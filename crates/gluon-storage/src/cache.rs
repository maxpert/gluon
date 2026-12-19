//! The block cache (slice 012): verified data blocks shared by every table
//! of a `Db`, keyed by (table file number, block index) and charged by
//! bytes.
//!
//! **Slice 040 (table v2).** The engine's unit is one verified 4 KiB page of
//! a table v2, a `table2::CachedPage`, keyed by (table file number,
//! logical page, class): the second key word is `page << 2 | class`, class
//! 0 a key page, 1 a run page, and (slice 050) 2 an index page and 3 a
//! filter page ([`Pages`], [`CacheRef`]). Each entry is
//! charged [`PAGE_CHARGE`] (the page's one allocation: its bytes, the
//! layout its verification derived and the `Arc` counts) plus
//! [`ENTRY_OVERHEAD`]; charging, S3-FIFO and sharding are as below. A hit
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
//! # Algorithm: sharded S3-FIFO (slice 055)
//!
//! Each shard is under its own `RwLock`, with a hash map from key to the
//! entry: its value and its ring slot. The value lives in the map, not the
//! ring (slice 024), so a hit reads the map's bucket and then,
//! independently, the slot's frequency and the block: no load waits on
//! the slot. The entries the policy orders live in FIFO lists linked
//! through the ring's slots (`prev`, `next`), so a move between lists is
//! O(1) with no allocation.
//!
//! Entries admitted `Normal` are under S3-FIFO (Yang et al., SOSP 2023),
//! as the replay tool's `s3fifo-1` model (`gluon-bench`'s `cache_replay`,
//! promotion at frequency > 0) runs it:
//!
//! - **Queues.** A small FIFO (about 10% of the shard's room), a main
//!   FIFO (the rest), and a ghost FIFO of the keys the small FIFO evicted
//!   (keys only, no values), holding about main's entry count of them.
//! - **Frequency.** Each slot has a 2-bit frequency (0 to 3) in an
//!   `AtomicU8`. `get` takes the shard's read lock, finds the entry in the
//!   map, raises its frequency (a relaxed load, and a relaxed store only
//!   below 3, so a hot slot's line stays shared between readers; two hits
//!   racing may count once, which the policy tolerates) and clones its
//!   handle. It never allocates, never takes the write lock, and hits on
//!   one shard run in parallel. The writer thread's compaction iterators
//!   probe the cache through `get` only, so the writer never allocates
//!   while it holds a shard lock (`tests/pin_nolock.rs` stalls the writer
//!   at every allocation).
//! - **Insert** (write lock). A key the ghost holds is taken out of the
//!   ghost first (so the evictions below see the ghost without it), and
//!   the entry goes to main's tail; any other goes to small's tail; either
//!   way with frequency 0. Room is made first:
//!   - while small holds no room for one more entry of the insert's
//!     charge (or main is empty), small's head is evicted: an entry with
//!     frequency > 0 moves to main's tail with its frequency (and if main
//!     then has no room for one more, main evicts one), one with frequency
//!     0 is evicted and its key goes to the ghost's tail, which ends the
//!     step;
//!   - otherwise main's head is evicted: an entry with frequency > 0 goes
//!     back to main's tail with its frequency less 1, one with 0 is evicted
//!     (its key does not go to the ghost).
//!
//!   Only readers insert (point reads and user scans fill the cache; flush
//!   and compaction do not), so the map and ring growth that `insert` may
//!   allocate under the lock never happens on the writer's path.
//! - **The ghost** ([`Ghost`]) is a FIFO ring of 64-bit key fingerprints
//!   with an open-addressed index of ring positions: lookup, removal from
//!   the middle and eviction of the oldest are O(1), about 16 bytes a key.
//!   It holds at most main's target bytes over the charge of the entry
//!   whose key it takes (main's entry count, for a shard of like
//!   entries); past that its oldest key is dropped. What it has allocated
//!   is charged against the shard: a shard's entries plus its ghost never
//!   exceed its capacity, so the ghost takes data room (`usage()` stays
//!   the entries' charge; [`S3fifoStats::ghost_bytes`] reports the
//!   ghost's). A sized cache ([`BlockCache::for_pages`]) sizes each ghost
//!   at creation for its pages, so its ghost allocates nothing per insert
//!   either, and its data room is fixed: the h2h shard (512 KiB) still
//!   holds 121 pages.
//!
//! An entry whose charge exceeds the shard's share (or `u32::MAX`) is not
//! kept. Eviction happens before the new entry is counted, so a shard's
//! charge never exceeds its share of the capacity, even during an insert.
//!
//! # Classes (slice 043, design 04 §2.4) on the queues
//!
//! [`BlockCache::insert_with`] admits an entry as a [`Priority`]; `insert`
//! is `Normal`. The shares are applied **per shard**, as the capacity is.
//! The mapping onto the queues:
//!
//! | Class | Where it is held | How it leaves |
//! |---|---|---|
//! | `Meta` | its own FIFO, outside S3-FIFO | demoted to main past `meta_page_share` |
//! | `Protected` | its own FIFO, outside S3-FIFO | demoted to main past `key_page_share` |
//! | `Normal` | S3-FIFO: small, main, ghost | S3-FIFO's evictions |
//! | `Low` | its own FIFO, outside S3-FIFO | evicted before any S3-FIFO entry |
//! | demoted `Protected` or `Meta` | main's tail, frequency 0 | main's evictions |
//!
//! The `Protected`, `Meta` and `Low` FIFOs pick their victim with second
//! chances by frequency, as main does: an entry with frequency > 0 at the
//! head goes back to the tail with it less 1, and the first with 0 is the
//! victim (so the oldest goes first among entries not hit).
//!
//! - **`Protected`** (a key page with runs a point read loaded): admitted while the shard's
//!   protected charge plus the entry stays within `protect`
//!   (`key_page_share` percent of the shard). Past it, the protected
//!   victim is demoted to `Normal`, at main's tail (S3-FIFO's newest
//!   main entry, as SLRU demotes to the most recent end of probation, so
//!   the insert that demoted it does not evict it at once), until the new
//!   one fits: protected entries evict each other from protection, and
//!   above the share key pages compete as `Normal`. An entry larger than
//!   `protect` (a share of 0, or a shard smaller than a page at its share)
//!   is admitted `Normal` (S3-FIFO's small queue, or main from the ghost).
//!   Protected entries are never evicted: room for any insert is made from
//!   `Low` and S3-FIFO entries (and the ghost's keys) only, so a protected
//!   entry leaves the cache only after it is demoted. Unused protection is
//!   ordinary room.
//! - **`Normal`** (a run page a `get` needed, a key page with no run, a
//!   key page a scan read, slice 062):
//!   S3-FIFO as above. Its targets are of the shard's room for it, the
//!   capacity less the `Protected` and `Meta` charges: small is a tenth of
//!   that room, main the rest.
//! - **`Low`** (a run page a scan read): evicted before any S3-FIFO entry
//!   (ruling 3 of slice 043: `Low` entries go before `Normal` entries read
//!   once). A hit raises its frequency (a second chance within `Low`) but
//!   does not move it to `Normal`. Its key does not go to the ghost: a
//!   scan's pages say nothing of what point reads reuse.
//! - **Bypass:** a `Normal` or `Low` entry that would fit only by evicting
//!   protected or `Meta` entries (the shard's capacity less their charge is
//!   below the entry's charge) is not kept; the caller still has its page.
//!   So a shard full of protected entries serves every read, admitting
//!   nothing but key pages, and no insert loops: every pass of the
//!   eviction loop evicts an entry, demotes one or drops a ghost key, or
//!   the loop stops (and the insert bypasses).
//! - **`Meta`** (slice 050: an index or filter page of a table held as a
//!   shell): above `Protected`. Admitted while the shard's `Meta` charge
//!   plus the entry stays within `meta_page_share` percent of the shard;
//!   past it, the `Meta` victim is demoted to main's tail, as a protected
//!   one is. `Protected`, `Normal` and `Low` inserts never evict a `Meta`
//!   entry: the bypass counts it as protected, and a `Protected` insert's
//!   share is capped at the shard less its `Meta` charge. A `Meta` insert
//!   that finds nothing else to evict demotes protected ones to make room.
//!   An entry larger than the `Meta` share (a share of 0 included) is
//!   admitted `Normal`.
//! - **Deleted tables** ([`BlockCache::erase_files`]): once a compaction's
//!   synced edit has dropped its inputs and no reader holds them, their
//!   pages are erased and their charges released. Their keys left in the
//!   ghost (fingerprints, not filterable by file) age out of it.
//! - **Room:** each class is admitted against the shard's capacity less
//!   its ghost's bytes (a sized cache's ghost is allocated at creation, so
//!   that is fixed).
//!
//! The charge stays exact (`len + ENTRY_OVERHEAD` per entry, the slot's
//! size unchanged at 32 bytes: the frequency took CLOCK's reference bit's
//! byte), and an insert into a sized cache still allocates nothing beyond
//! the page: the lists live in the preallocated ring, the ghost in its
//! preallocated slab and index.
//!
//! No crate: `quick_cache` and `moka` fit the interface, but neither states
//! that a hit takes no lock in which it allocates, which requirement 2
//! needs on the writer's path. S3-FIFO over std is a few hundred lines and
//! the property is visible in `get`.
//!
//! The map's hasher is a fixed mix of the two key words, not
//! `RandomState`: the engine uses no ambient randomness, and the keys are
//! not chosen by an adversary (file numbers and block indexes).

use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::marker::PhantomData;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::pipeline::point::FrameArena;
use crate::table::CachedBlock;
use crate::table2::{CachedPage, MetaClass, PAGE_SIZE, PageClass, Table2Cache};

/// Bytes charged per entry on top of the block's length (slice 012,
/// requirement 1): the cache's own per-entry memory, so that `usage()` is
/// the memory the cache holds. Recomputed in slice 024, when the block's
/// `Arc` header went away: a cached block is now one allocation holding its
/// bytes and its reference count (requirement 2), so the overhead is the
/// cache's ring slot and map bucket only. On a 64-bit target it is
/// 64 + 94 = 158 bytes:
///
/// - **Ring slot**, `2 × size_of::<Slot>()` = 2 × 32: key, charge (a
///   `u32`), its list's two links, frequency (slice 055; CLOCK's reference
///   bit before) and list (slice 043);
///   doubled because the ring `Vec` grows by doubling, so up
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
const GHOST_SEED: u64 = 0x4748_4F53_5446_5053;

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

/// A held entry, as the map stores it: the value, its ring slot (below
/// `NIL`), and a prefetch hint ([`NO_HINT`] for none): for a page of
/// [`Pages`], where its frame lies from its `CachedPage`, in 8-byte units
/// (slice 045). The hint takes half of the slot's former word, so the
/// entry is as large as before and [`ENTRY_OVERHEAD`] does not change.
struct MapEntry<H> {
    value: H,
    slot: u32,
    hint: i32,
}

/// No prefetch hint.
const NO_HINT: i32 = i32::MIN;

/// How an insert is admitted (slice 043, design 04 §2.4); see the module
/// documentation, "Priorities".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Priority {
    /// Kept against `Normal` and `Low` inserts while the protected entries
    /// hold at most the cache's `key_page_share`: a key page with runs a
    /// point read loaded.
    Protected,
    /// S3-FIFO (slice 055): a run page a `get` needed, a key page with no
    /// run, a key page a scan read (slice 062), and every entry of
    /// [`BlockCache::insert`].
    Normal,
    /// The first to go: a run page a scan read.
    Low,
    /// Slice 050 (E): an index or filter page of a table held as a shell,
    /// above `Protected`: admitted while the shard's `Meta` charge plus the
    /// entry stays within `meta_page_share` percent of the shard; past it,
    /// the oldest `Meta` entry not hit is demoted to `Normal` (main's tail).
    /// Never evicted by `Protected`, `Normal` or `Low` inserts. An entry
    /// larger than the whole `Meta` share is admitted `Normal`.
    Meta,
}

/// No slot: the end of a list.
const NIL: u32 = u32::MAX;

/// The list a slot is on: `PROTECTED`, `LOW` and `META` (one per
/// [`Priority`] but `Normal`), S3-FIFO's `SMALL` and `MAIN` (`Normal`), and
/// `FREE`.
const PROTECTED: u8 = 0;
const SMALL: u8 = 1;
const LOW: u8 = 2;
const META: u8 = 3;
const MAIN: u8 = 4;
const FREE: u8 = 5;

/// The lists, `FREE` aside.
const LISTS: usize = 5;

/// The highest frequency (2 bits).
const MAX_FREQ: u8 = 3;

/// The `Meta` share of a cache made without one (slice 050): the
/// `Options::meta_page_share` default.
pub const DEFAULT_META_PAGE_SHARE: u8 = 50;

impl Priority {
    /// The list an entry of this priority is admitted to (`Normal`: the
    /// small FIFO, or main when the ghost holds its key).
    #[inline]
    fn list(self) -> u8 {
        match self {
            Priority::Protected => PROTECTED,
            Priority::Normal => SMALL,
            Priority::Low => LOW,
            Priority::Meta => META,
        }
    }
}

/// The priority whose list is `l` (`SMALL`, `MAIN` and `FREE` read as
/// `Normal`).
#[inline]
fn list_priority(l: u8) -> Priority {
    match l {
        PROTECTED => Priority::Protected,
        LOW => Priority::Low,
        META => Priority::Meta,
        _ => Priority::Normal,
    }
}

/// One event of a cache's access record ([`BlockCache::trace_start`]), a
/// diagnostic for the page-cache policy replay: the key `(file, index)`,
/// the shard it lives on and what happened.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceEvent {
    pub file: u64,
    pub index: u64,
    pub shard: u16,
    pub kind: TraceKind,
}

/// What a [`TraceEvent`] records.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceKind {
    /// A `get` that found the key.
    Hit,
    /// A `get` that did not.
    Miss,
    /// An insert as the given priority, and what became of it.
    Insert(Priority, InsertOutcome),
    /// `erase_files` of `file` (index 0). Recorded before the erase takes
    /// the shard locks: see [`BlockCache::trace_start`] for the replay
    /// mismatch this allows when an erase races inserts of the same file.
    EraseFile,
    /// A phase boundary ([`BlockCache::trace_mark`]); key `(0, 0)`.
    Mark,
}

/// What became of a recorded insert.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InsertOutcome {
    /// Kept, on the list of the given priority (a `Protected` or `Meta`
    /// insert larger than its share is kept `Normal`).
    Admitted(Priority),
    /// The key was already held with that charge: it got a hit.
    Held,
    /// Not kept: only protected or `Meta` entries could have made room.
    Bypassed,
    /// Not kept: larger than a shard (or `u32::MAX`).
    TooLarge,
}

/// Slice 055: the S3-FIFO queue an entry admitted `Normal` is on (a
/// diagnostic, [`BlockCache::s3fifo_place`]).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum S3Queue {
    /// The small FIFO, about 10% of the shard: where a new entry starts.
    Small,
    /// The main FIFO: entries hit while on the small FIFO, and entries
    /// whose key the ghost held when they were inserted.
    Main,
}

/// Slice 055: one shard's S3-FIFO state (a diagnostic,
/// [`BlockCache::s3fifo_stats`]).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct S3fifoStats {
    /// Entries on the small FIFO.
    pub small_entries: u64,
    /// Their charge (`len + ENTRY_OVERHEAD` each).
    pub small_bytes: u64,
    /// Entries on the main FIFO.
    pub main_entries: u64,
    /// Their charge.
    pub main_bytes: u64,
    /// Keys the ghost FIFO holds.
    pub ghost_entries: u64,
    /// The bytes the ghost is charged against the shard's capacity: the
    /// shard's entries are charged at most its capacity less this.
    pub ghost_bytes: u64,
}

/// Slice 055: one shard's charge by the class each entry is held as now
/// (a diagnostic, [`BlockCache::shard_charges`]). An entry demoted from
/// `Protected` or `Meta` counts as `Normal`; a `Low` entry hit is still
/// `Low`.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShardCharges {
    /// Entries held.
    pub entries: u64,
    /// Their charge (`len + ENTRY_OVERHEAD` each): the shard's part of
    /// `usage()`.
    pub usage: u64,
    /// The charge of the entries held `Protected`.
    pub protected: u64,
    /// Held `Normal`.
    pub normal: u64,
    /// Held `Low`.
    pub low: u64,
    /// Held `Meta`.
    pub meta: u64,
}

/// The recorder behind [`BlockCache::trace_start`].
#[derive(Default)]
struct Tracer {
    on: AtomicBool,
    events: Mutex<Vec<TraceEvent>>,
}

impl Tracer {
    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<TraceEvent>> {
        self.events.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One ring slot. `charge` is 0, and the key not in the map, while the
/// slot is free.
struct Slot {
    key: (u64, u64),
    /// The entry's charge: an entry charged more than `u32::MAX` bytes is
    /// not kept.
    charge: u32,
    /// The slot's neighbours on its list, `NIL` at the ends.
    prev: u32,
    next: u32,
    /// The entry's frequency, 0 to [`MAX_FREQ`]: raised by a hit (under the
    /// read lock), lowered when the slot reaches its list's head and is
    /// passed over (under the write lock).
    freq: AtomicU8,
    /// The list the slot is on: `PROTECTED`, `SMALL`, `LOW`, `META`,
    /// `MAIN`, or `FREE`.
    list: u8,
}

/// A FIFO of used slots, doubly linked through the ring, and the entries
/// and charge it holds.
#[derive(Debug, Clone, Copy)]
struct List {
    head: u32,
    tail: u32,
    len: u64,
    bytes: u64,
}

const EMPTY: List = List {
    head: NIL,
    tail: NIL,
    len: 0,
    bytes: 0,
};

/// No key in a ghost ring slot (a fingerprint is never 0, [`ghost_fp`]).
const HOLE: u64 = 0;

/// S3-FIFO's ghost FIFO (slice 055): the keys the small FIFO evicted,
/// oldest first, as 64-bit fingerprints ([`ghost_fp`]). Two keys share a
/// fingerprint with probability about 2⁻⁶³ per pair; the ghost would then
/// answer for both, which only sends an insert to main instead of small.
///
/// - **`ring`**: the fingerprints in FIFO order from `head`, `used` slots
///   of it in use. A key taken out from the middle (a readmission) leaves
///   a [`HOLE`]; holes at the head are skipped at once, so the oldest slot
///   in use always holds a key. When the ring is full of keys and holes,
///   it is compacted in place (the holes squeezed out, O(slots), no
///   allocation), so the ghost holds exactly the keys the model's ghost
///   holds: holes take no key's place.
/// - **`index`**: an open-addressed table of ring positions by
///   fingerprint (linear probing, deletion by backward shift: no
///   tombstones), so a lookup and a removal are O(1).
///
/// Sized for `keys` keys, the ring has `keys + keys / 4 + 1` slots (8
/// bytes each) and the index `keys + keys / 2 + 2` (4 bytes each, at most
/// two thirds full, and always longer than the ring, so a probe always
/// meets an empty slot): about 16 bytes a key and never less, "keys only,
/// about 16 B each" (slice §2.3). The ghost is charged against its shard what it has
/// allocated ([`Ghost::bytes`]), so a sized cache's ghost, allocated once
/// at creation for the most keys it holds, takes a fixed part of the data
/// room (1,756 bytes of the h2h shard's 524,288, which still holds 121
/// pages); an unsized cache's ghost grows by doubling, as its ring does.
/// Nothing allocates while the ghost holds at most the keys it was sized
/// for.
struct Ghost {
    /// The keys the ghost is sized for: it holds at most this many.
    keys: usize,
    ring: Vec<u64>,
    /// The oldest slot in use (a key, when `used > 0`).
    head: usize,
    /// Slots in use from `head`: keys and holes.
    used: usize,
    /// Keys held.
    len: u32,
    /// Ring positions by fingerprint, `NIL` for an empty slot.
    index: Vec<u32>,
}

impl Ghost {
    /// A ghost with room for `keys` keys before it allocates (none for 0).
    fn with_capacity(keys: usize) -> Ghost {
        let mut g = Ghost {
            keys: 0,
            ring: Vec::new(),
            head: 0,
            used: 0,
            len: 0,
            index: Vec::new(),
        };
        if keys > 0 {
            g.resize(keys);
        }
        g
    }

    /// The bytes the ghost is charged: its ring and index as allocated.
    #[inline]
    fn bytes(&self) -> u64 {
        (self.ring.len() * size_of::<u64>() + self.index.len() * size_of::<u32>()) as u64
    }

    /// The index slot `fp`'s probe sequence starts at (`fp`'s high bits
    /// scaled to the index's length; `fp` is a finalised hash).
    #[inline]
    fn home(&self, fp: u64) -> usize {
        ((u128::from(fp) * self.index.len() as u128) >> 64) as usize
    }

    /// The index slot after `i`.
    #[inline]
    fn after(&self, i: usize) -> usize {
        if i + 1 == self.index.len() { 0 } else { i + 1 }
    }

    /// The index slot holding `fp`, if the ghost holds it. Ends: the index
    /// is longer than the ring, so a probe meets an empty slot.
    fn find(&self, fp: u64) -> Option<usize> {
        if self.index.is_empty() || fp == HOLE {
            return None;
        }
        let mut i = self.home(fp);
        loop {
            let p = self.index[i];
            if p == NIL {
                return None;
            }
            if self.ring.get(p as usize) == Some(&fp) {
                return Some(i);
            }
            i = self.after(i);
        }
    }

    fn contains(&self, fp: u64) -> bool {
        self.find(fp).is_some()
    }

    /// Takes `fp` out of the ghost; `false` if it did not hold it.
    fn remove(&mut self, fp: u64) -> bool {
        match self.find(fp) {
            Some(at) => {
                self.remove_at(at);
                true
            }
            None => false,
        }
    }

    /// Drops the oldest key; `false` when the ghost is empty.
    fn pop_oldest(&mut self) -> bool {
        if self.len == 0 {
            return false;
        }
        // The head slot holds a key (holes at the head are skipped).
        let fp = self.ring[self.head];
        self.remove(fp)
    }

    /// Takes the key at index slot `at` out: a hole in the ring (and the
    /// holes at the head skipped), its index slot emptied by backward
    /// shift.
    fn remove_at(&mut self, at: usize) {
        let p = self.index[at] as usize;
        self.ring[p] = HOLE;
        self.len -= 1;
        while self.used > 0 && self.ring[self.head] == HOLE {
            self.head = (self.head + 1) % self.ring.len();
            self.used -= 1;
        }
        // Backward-shift deletion: move each later member of the probe run
        // into the hole unless its home is cyclically in (hole, j].
        let mut hole = at;
        let mut j = at;
        loop {
            j = self.after(j);
            let m = self.index[j];
            if m == NIL {
                break;
            }
            let home = self.home(self.ring[m as usize]);
            let stays = if hole <= j {
                hole < home && home <= j
            } else {
                hole < home || home <= j
            };
            if !stays {
                self.index[hole] = m;
                hole = j;
            }
        }
        self.index[hole] = NIL;
    }

    /// Puts ring position `p` (holding a key) into the index.
    fn index_insert(&mut self, p: usize) {
        let mut i = self.home(self.ring[p]);
        while self.index[i] != NIL {
            i = self.after(i);
        }
        // Below `NIL` (`resize` caps the ring).
        self.index[i] = p as u32;
    }

    /// Puts `fp` at the newest end: first dropping the oldest keys while
    /// the ghost holds `most` or more (and `fp` itself if it held it).
    /// Holds nothing when `most` is 0.
    fn push(&mut self, fp: u64, most: u64) {
        self.remove(fp);
        while u64::from(self.len) >= most && self.pop_oldest() {}
        if most == 0 || fp == HOLE {
            return;
        }
        let len = self.len as usize;
        if len + 1 > self.keys {
            // More keys than it was sized for (an unsized cache's ghost
            // filling, or smaller entries than a sized one's): double, up
            // to `most`.
            let most = usize::try_from(most).unwrap_or(usize::MAX);
            self.resize((2 * self.keys).max(4).min(most).max(len + 1));
        } else if self.used == self.ring.len() {
            // Full of keys and holes: at most `keys - 1` keys, so at least
            // `keys / 4 + 2` holes to squeeze out (amortised O(1)).
            self.compact();
        }
        let p = (self.head + self.used) % self.ring.len();
        self.ring[p] = fp;
        self.used += 1;
        self.len += 1;
        self.index_insert(p);
    }

    /// Squeezes the ring's holes out in place, from the head on, and
    /// rebuilds the index.
    fn compact(&mut self) {
        let n = self.ring.len();
        let mut w = 0;
        for r in 0..self.used {
            let fp = self.ring[(self.head + r) % n];
            if fp != HOLE {
                // `w <= r`: the slot written was read already.
                self.ring[(self.head + w) % n] = fp;
                w += 1;
            }
        }
        for r in w..self.used {
            self.ring[(self.head + r) % n] = HOLE;
        }
        self.used = w;
        self.rebuild_index();
    }

    /// Empties the index and puts every key's position back in.
    fn rebuild_index(&mut self) {
        self.index.fill(NIL);
        let n = self.ring.len();
        for r in 0..self.used {
            let p = (self.head + r) % n;
            if self.ring[p] != HOLE {
                self.index_insert(p);
            }
        }
    }

    /// Reallocates for `keys` keys (at least the keys held), keeping them
    /// in order: an allocation, only when the ghost holds more keys than
    /// it was sized for.
    fn resize(&mut self, keys: usize) {
        let keys = keys.max(self.len as usize).min(NIL as usize / 2);
        let slots = keys + keys / 4 + 1;
        let n = self.ring.len();
        let mut ring = vec![HOLE; slots];
        let mut w = 0;
        for r in 0..self.used {
            let fp = self.ring[(self.head + r) % n];
            if fp != HOLE {
                ring[w] = fp;
                w += 1;
            }
        }
        self.keys = keys;
        self.ring = ring;
        self.head = 0;
        self.used = w;
        self.index = vec![NIL; keys + keys / 2 + 2];
        self.rebuild_index();
    }
}

/// The ghost's fingerprint of `(file, index)`: never [`HOLE`].
#[inline]
fn ghost_fp(file: u64, index: u64) -> u64 {
    mix(file, index, GHOST_SEED) | 1
}

/// Where an evicted value goes: the first is kept for the caller (slice
/// 045: the reader reuses its frame), the others are dropped under the
/// lock (a free or a count decrement, never an allocation).
struct Evicted<H> {
    first: Option<H>,
}

impl<H> Evicted<H> {
    #[inline]
    fn take(&mut self, v: Option<H>) {
        if self.first.is_none() {
            self.first = v;
        } else {
            drop(v);
        }
    }
}

/// S3-FIFO's targets for one insert: the bytes small and main hold before
/// they evict, of the shard's room for `Normal` entries.
#[derive(Debug, Clone, Copy)]
struct Targets {
    small: u64,
    main: u64,
}

struct ShardInner<H> {
    map: Map<H>,
    /// Every slot, used or free; the lists link through it.
    ring: Vec<Slot>,
    /// Ring slots that are free.
    free: Vec<usize>,
    /// The `PROTECTED`, `SMALL`, `LOW`, `META` and `MAIN` lists, oldest
    /// first.
    lists: [List; LISTS],
    /// S3-FIFO's ghost.
    ghost: Ghost,
    /// The charge held; mirrored into `Shard::usage`.
    usage: u64,
}

/// One shard, on its own cache lines so that shards do not share them.
#[repr(align(128))]
struct Shard<H> {
    inner: RwLock<ShardInner<H>>,
    /// The charge held, stored under the write lock, read with no lock.
    usage: AtomicU64,
    /// The times the write lock was taken (slice 055's seam for "a hit
    /// takes no write lock", [`BlockCache::write_locks`]): counted by the
    /// writer, on the line the lock's own write already holds.
    write_locks: AtomicU64,
    /// This shard's share of the capacity.
    capacity: u64,
    /// The most charge `Protected` entries hold: `key_page_share` percent
    /// of `capacity`, rounded down.
    protect: u64,
    /// The most charge `Meta` entries hold: `meta_page_share` percent of
    /// `capacity`, rounded down (slice 050).
    meta_cap: u64,
}

impl<H> Shard<H> {
    fn read(&self) -> RwLockReadGuard<'_, ShardInner<H>> {
        // Nothing under the lock panics between two consistent states, so
        // a poisoned lock's data is still consistent.
        self.inner.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> RwLockWriteGuard<'_, ShardInner<H>> {
        let g = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        self.write_locks.fetch_add(1, Ordering::Relaxed);
        g
    }

    /// S3-FIFO's targets with `kept` bytes held `Protected` or `Meta`.
    #[inline]
    fn targets(&self, kept: u64) -> Targets {
        let room = self.capacity.saturating_sub(kept);
        let small = room / 10;
        Targets {
            small,
            main: room - small,
        }
    }
}

impl<H> ShardInner<H> {
    /// Appends used slot `i`, on no list, to the tail of list `l`.
    fn push_tail(&mut self, i: usize, l: u8) {
        let tail = self.lists[l as usize].tail;
        // The ring never holds `u32::MAX` slots (`insert` refuses to grow
        // it that far), so `i` fits and is not `NIL`.
        let iu = i as u32;
        let slot = &mut self.ring[i];
        slot.list = l;
        slot.prev = tail;
        slot.next = NIL;
        let charge = u64::from(slot.charge);
        match tail {
            NIL => self.lists[l as usize].head = iu,
            t => self.ring[t as usize].next = iu,
        }
        let list = &mut self.lists[l as usize];
        list.tail = iu;
        list.len += 1;
        list.bytes += charge;
    }

    /// Takes used slot `i` off its list.
    fn unlink(&mut self, i: usize) {
        let (l, prev, next, charge) = {
            let s = &self.ring[i];
            (s.list as usize, s.prev, s.next, u64::from(s.charge))
        };
        match prev {
            NIL => self.lists[l].head = next,
            p => self.ring[p as usize].next = next,
        }
        match next {
            NIL => self.lists[l].tail = prev,
            n => self.ring[n as usize].prev = prev,
        }
        self.lists[l].len -= 1;
        self.lists[l].bytes -= charge;
    }

    /// Moves used slot `i` to the tail of list `l`.
    #[inline]
    fn move_tail(&mut self, i: usize, l: u8) {
        self.unlink(i);
        self.push_tail(i, l);
    }

    /// Frees slot `i`, which holds an entry, and returns its value so the
    /// caller can drop it.
    fn remove_slot(&mut self, i: usize) -> Option<H> {
        self.unlink(i);
        let slot = &mut self.ring[i];
        slot.list = FREE;
        self.usage -= u64::from(slot.charge);
        slot.charge = 0;
        let key = slot.key;
        let value = self.map.remove(&key).map(|e| e.value);
        self.free.push(i);
        value
    }

    /// The oldest slot of list `l` after second chances by frequency: a
    /// head whose frequency is above 0 has it lowered by 1 and goes to the
    /// tail; the first head at 0 is returned, still on the list. `None`
    /// when the list is empty. Ends: hits cannot raise frequencies
    /// meanwhile (the write lock is held), so at most [`MAX_FREQ`] + 1
    /// passes.
    fn victim(&mut self, l: u8) -> Option<usize> {
        loop {
            let h = self.lists[l as usize].head;
            if h == NIL {
                return None;
            }
            let i = h as usize;
            let freq = self.ring[i].freq.get_mut();
            if *freq == 0 {
                return Some(i);
            }
            *freq -= 1;
            self.move_tail(i, l);
        }
    }

    /// Evicts the `Low` victim into `out`; `false` when `Low` is empty.
    fn evict_low(&mut self, out: &mut Evicted<H>) -> bool {
        match self.victim(LOW) {
            Some(i) => {
                out.take(self.remove_slot(i));
                true
            }
            None => false,
        }
    }

    /// S3-FIFO's main eviction: main's victim ([`ShardInner::victim`]:
    /// reinsertion with frequency − 1) is evicted, its key not going to
    /// the ghost. `false` when main is empty.
    fn evict_main(&mut self, out: &mut Evicted<H>) -> bool {
        match self.victim(MAIN) {
            Some(i) => {
                out.take(self.remove_slot(i));
                true
            }
            None => false,
        }
    }

    /// S3-FIFO's small eviction (the paper's `evictS`): small's head moves
    /// to main's tail when its frequency is above 0 (and main, then without
    /// room for one more entry of `charge`, evicts one), until a head at 0
    /// is evicted, its key to the ghost. Returns whether an entry was
    /// evicted; `false` only when small emptied into main.
    ///
    /// Unlike the paper (and the replay tool's model), it stops at the
    /// first eviction, from main or small: an insert evicts only the
    /// entries it needs room for (slice 012's contract,
    /// `tests/cache_unit.rs`), where the paper's loop would go on promoting
    /// and evict a second entry. The small entries it did not reach are
    /// reached by the next eviction. `never_promote` is the canary
    /// `S3fifoNeverPromotes`.
    fn evict_small(
        &mut self,
        t: Targets,
        charge: u64,
        never_promote: bool,
        out: &mut Evicted<H>,
    ) -> bool {
        loop {
            let h = self.lists[SMALL as usize].head;
            if h == NIL {
                return false;
            }
            let i = h as usize;
            if *self.ring[i].freq.get_mut() > 0 && !never_promote {
                self.move_tail(i, MAIN);
                if self.lists[MAIN as usize].bytes + charge > t.main && self.evict_main(out) {
                    return true;
                }
            } else {
                let (key, c) = (self.ring[i].key, u64::from(self.ring[i].charge));
                out.take(self.remove_slot(i));
                // About main's entry count of keys: main's target over the
                // charge of this entry (at least 1: an entry is charged at
                // least `ENTRY_OVERHEAD`).
                self.ghost.push(ghost_fp(key.0, key.1), t.main / c.max(1));
                return true;
            }
        }
    }

    /// One S3-FIFO eviction for an insert of `charge` (the paper's
    /// `evict`): from small while small has no room for the entry (or main
    /// is empty), else from main. `false` when neither holds an entry.
    fn evict_s3fifo(
        &mut self,
        t: Targets,
        charge: u64,
        never_promote: bool,
        out: &mut Evicted<H>,
    ) -> bool {
        loop {
            let (small, main) = (self.lists[SMALL as usize], self.lists[MAIN as usize]);
            if small.len == 0 && main.len == 0 {
                return false;
            }
            if small.len > 0 && (small.bytes + charge > t.small || main.len == 0) {
                if self.evict_small(t, charge, never_promote, out) {
                    return true;
                }
                // Small emptied into main: main is not empty now.
            } else {
                return self.evict_main(out);
            }
        }
    }

    /// Moves the victim of list `l` (`PROTECTED` or `META`) to main's tail,
    /// frequency 0: from now on it competes as `Normal`, entering as main's
    /// newest (SLRU's demotion to the most recent end of probation), so
    /// the insert that demoted it does not evict it at once. `false` when
    /// `l` is empty.
    fn demote(&mut self, l: u8) -> bool {
        match self.victim(l) {
            Some(i) => {
                self.move_tail(i, MAIN);
                true
            }
            None => false,
        }
    }

    /// The charge that `Normal` and `Low` inserts never evict: the
    /// `Protected` and `Meta` entries (slice 050: 043's bypass counts
    /// `Meta` as protected).
    #[inline]
    fn kept(&self) -> u64 {
        self.lists[PROTECTED as usize].bytes + self.lists[META as usize].bytes
    }
}

/// A sharded, byte-charged cache of shared handles `H` (by default
/// `Arc<V>`) keyed by `(file, index)`.
pub struct BlockCache<V: ?Sized, H = Arc<V>> {
    shards: Box<[Shard<H>]>,
    /// `log2(shards.len())`.
    shard_bits: u32,
    capacity: u64,
    /// Slice 054: the frame arena of a page cache ([`Pages`]) whose frames
    /// come from one (`Options::wire_frames`); `None` for any other cache.
    frames: Option<FrameArena>,
    /// The access recorder ([`BlockCache::trace_start`]); off unless a
    /// diagnostic turns it on.
    trace: Tracer,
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
    /// Its `key_page_share` is 100; the engine's default is 50, set via
    /// `Options::key_page_share` (slice 061).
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
    ///
    /// Its `key_page_share` is 100; the engine's default is 50, set via
    /// `Options::key_page_share` (slice 061).
    pub fn with_shards(capacity: u64, shards: usize) -> Self {
        Self::sized(capacity, shards, 0, 100, DEFAULT_META_PAGE_SHARE)
    }

    /// As [`BlockCache::with_shards`], with `Protected` entries (see
    /// [`BlockCache::insert_with`]) kept within `key_page_share` percent
    /// (at most 100) of each shard's capacity.
    pub fn with_key_page_share(capacity: u64, shards: usize, key_page_share: u8) -> Self {
        Self::sized(capacity, shards, 0, key_page_share, DEFAULT_META_PAGE_SHARE)
    }

    /// Slice 050 (E): as [`BlockCache::with_key_page_share`], with `Meta`
    /// entries kept within `meta_page_share` percent (at most 100) of each
    /// shard's capacity.
    pub fn with_shares(
        capacity: u64,
        shards: usize,
        key_page_share: u8,
        meta_page_share: u8,
    ) -> Self {
        Self::sized(capacity, shards, 0, key_page_share, meta_page_share)
    }

    /// As [`BlockCache::with_shares`], sized at creation for entries of
    /// `entry_len` bytes as the engine's page cache is
    /// ([`BlockCache::for_pages`]: map, ring and S3-FIFO ghost), over
    /// `shards` shards. A diagnostic: the page-cache policy replay makes
    /// the engine's cache with it, ghost and all, without its pages.
    #[doc(hidden)]
    pub fn sized_for(
        capacity: u64,
        shards: usize,
        entry_len: u64,
        key_page_share: u8,
        meta_page_share: u8,
    ) -> Self {
        Self::sized(capacity, shards, entry_len, key_page_share, meta_page_share)
    }

    /// Slice 050 (E): the charge of the `Meta` entries held, per shard. A
    /// diagnostic: takes each shard's read lock in turn.
    pub fn meta_usage(&self) -> Vec<u64> {
        self.shards
            .iter()
            .map(|s| {
                if s.capacity == 0 {
                    0
                } else {
                    s.read().lists[META as usize].bytes
                }
            })
            .collect()
    }

    /// Slice 050 (E): each shard's `Meta` cap, `meta_page_share` percent of
    /// its capacity.
    pub fn meta_caps(&self) -> Vec<u64> {
        self.shards.iter().map(|s| s.meta_cap).collect()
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
    ///
    /// `key_page_share` (percent, above 100 read as 100) bounds each
    /// shard's `Protected` charge (slice 043), and `meta_page_share` its
    /// `Meta` charge (slice 050).
    fn sized(
        capacity: u64,
        shards: usize,
        entry_len: u64,
        key_page_share: u8,
        meta_page_share: u8,
    ) -> Self {
        let shards = shards.max(1).next_power_of_two();
        let share = capacity / shards as u64;
        let pct = |p: u8| (u128::from(share) * u128::from(p.min(100)) / 100) as u64;
        let protect = pct(key_page_share);
        let meta_cap = pct(meta_page_share);
        let (most, ghost) = if entry_len == 0 {
            (0, 0)
        } else {
            let charge = entry_len.saturating_add(ENTRY_OVERHEAD);
            let n = share / charge;
            // The most keys the ghost holds: main's largest target (no
            // `Protected` or `Meta` entry) over the entry's charge.
            let g = (share - share / 10) / charge;
            (
                usize::try_from(n).unwrap_or(usize::MAX),
                usize::try_from(g).unwrap_or(usize::MAX),
            )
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
                    lists: [EMPTY; LISTS],
                    ghost: Ghost::with_capacity(ghost),
                    usage: 0,
                }),
                usage: AtomicU64::new(0),
                write_locks: AtomicU64::new(0),
                capacity: share,
                protect,
                meta_cap,
            })
            .collect();
        BlockCache {
            shard_bits: shards.len().trailing_zeros(),
            shards,
            capacity,
            frames: None,
            trace: Tracer::default(),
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
        &self.shards[self.shard_of(file, index)]
    }

    /// The shard `(file, index)` lives on, `0..shards()`. A diagnostic
    /// (the policy replay shards its simulated caches the same way).
    #[doc(hidden)]
    pub fn shard_of(&self, file: u64, index: u64) -> usize {
        if self.shard_bits == 0 {
            0
        } else {
            (mix(file, index, SHARD_SEED) >> (64 - self.shard_bits)) as usize
        }
    }

    /// Each shard's capacity in bytes (the capacity over the shard count,
    /// rounded down). A diagnostic.
    #[doc(hidden)]
    pub fn shard_capacity(&self) -> u64 {
        self.shards.first().map_or(0, |s| s.capacity)
    }

    /// Starts recording every `get` (hit or miss), `insert` (its priority
    /// and what became of it) and `erase_files` of this cache, in the
    /// order the shard locks were taken, dropping any earlier record. A
    /// diagnostic for the page-cache policy replay: while it is off (the
    /// default) each call pays one relaxed load of a flag in this struct
    /// and a branch not taken; while it is on, each event takes a mutex and
    /// may grow a `Vec`, under the shard's lock.
    ///
    /// One exception to that order: `erase_files` records its
    /// [`TraceKind::EraseFile`] events before it takes any shard lock (it
    /// takes them one at a time, after). An insert of the same file that
    /// races the erase can be recorded after the `EraseFile` yet land in
    /// its shard before the erase walks it: the live cache erases the
    /// entry, a replay of the record keeps it. So a replay can mismatch the
    /// live cache when an erase races inserts of the same file; a record
    /// with no such race replays in order.
    #[doc(hidden)]
    pub fn trace_start(&self) {
        self.trace.lock().clear();
        self.trace.on.store(true, Ordering::Relaxed);
    }

    /// Records a [`TraceKind::Mark`] (a phase boundary, such as the end of
    /// a warm-up), if recording.
    #[doc(hidden)]
    pub fn trace_mark(&self) {
        self.traced(0, 0, TraceKind::Mark);
    }

    /// Stops recording and returns the events recorded since
    /// [`BlockCache::trace_start`].
    #[doc(hidden)]
    pub fn trace_take(&self) -> Vec<TraceEvent> {
        self.trace.on.store(false, Ordering::Relaxed);
        std::mem::take(&mut *self.trace.lock())
    }

    /// Records `kind` for `(file, index)` if recording.
    #[inline(always)]
    fn traced(&self, file: u64, index: u64, kind: TraceKind) {
        if self.trace.on.load(Ordering::Relaxed) {
            self.trace_push(file, index, kind);
        }
    }

    #[cold]
    #[inline(never)]
    fn trace_push(&self, file: u64, index: u64, kind: TraceKind) {
        let shard = if kind == TraceKind::Mark {
            0
        } else {
            self.shard_of(file, index) as u16
        };
        self.trace.lock().push(TraceEvent {
            file,
            index,
            shard,
            kind,
        });
    }

    /// The cached block at `(file, index)`, if any: a clone of the handle
    /// that was inserted, not a copy of the block.
    ///
    /// Takes the shard's read lock and allocates nothing.
    pub fn get(&self, file: u64, index: u64) -> Option<H> {
        self.get_then(file, index, |_, _| {})
    }

    /// [`BlockCache::get`], calling `before` with the held value and its
    /// hint under the read lock, before the value is cloned.
    #[inline]
    fn get_then(&self, file: u64, index: u64, before: impl FnOnce(&H, i32)) -> Option<H> {
        let shard = self.shard(file, index);
        if shard.capacity == 0 {
            return None;
        }
        let g = shard.read();
        let Some(e) = g.map.get(&(file, index)) else {
            self.traced(file, index, TraceKind::Miss);
            return None;
        };
        self.traced(file, index, TraceKind::Hit);
        // The value is cloned from the map's bucket; the slot's line is
        // touched only for its reference bit, which nothing waits on.
        before(&e.value, e.hint);
        let value = e.value.clone();
        if let Some(slot) = g.ring.get(e.slot as usize) {
            // Load first: a hot slot's frequency is usually saturated
            // already, and a plain load leaves its cache line shared
            // between readers. Two hits racing may raise it once: S3-FIFO
            // needs only "hit or not, and about how often".
            let f = slot.freq.load(Ordering::Relaxed);
            if f < MAX_FREQ {
                slot.freq.store(f + 1, Ordering::Relaxed);
            }
        }
        Some(value)
    }

    /// Caches `value`, a block of `len` bytes, at `(file, index)`,
    /// charging `len + ENTRY_OVERHEAD` and evicting as needed.
    ///
    /// A key already held keeps its entry, which gets a hit: blocks never
    /// change under a key, as file numbers are never reused. If the charge
    /// differs, which the engine never does, the new entry replaces it.
    ///
    /// The entry is [`Priority::Normal`].
    pub fn insert(&self, file: u64, index: u64, value: H, len: u64) {
        self.insert_with(file, index, value, len, Priority::Normal);
    }

    /// As [`BlockCache::insert`], admitted as `priority` (slice 043; the
    /// module documentation, "Classes"). A `Normal` or `Low` entry that
    /// only evicting protected entries would make room for is not kept
    /// (bypassed); a `Protected` one past the share is admitted after the
    /// oldest protected entry not hit is demoted to `Normal`, or as
    /// `Normal` when it alone is larger than the share.
    pub fn insert_with(&self, file: u64, index: u64, value: H, len: u64, priority: Priority) {
        drop(self.insert_evicting(file, index, value, len, priority));
    }

    /// As [`BlockCache::insert_with`], returning the first value the
    /// insert evicted instead of dropping it (slice 045: the reader reuses
    /// its frame when no one else holds it), or else the value itself
    /// when it was not kept (bypassed, or larger than the shard). Other
    /// evicted values are dropped under the lock, as `insert_with` drops
    /// them; a replaced one after it.
    pub fn insert_evicting(
        &self,
        file: u64,
        index: u64,
        value: H,
        len: u64,
        priority: Priority,
    ) -> Option<H> {
        self.insert_hinted(file, index, value, len, priority, NO_HINT)
    }

    /// [`BlockCache::insert_evicting`], the entry keeping `hint`.
    fn insert_hinted(
        &self,
        file: u64,
        index: u64,
        value: H,
        len: u64,
        priority: Priority,
        hint: i32,
    ) -> Option<H> {
        let shard = self.shard(file, index);
        let charge = len.saturating_add(ENTRY_OVERHEAD);
        if charge > shard.capacity || charge > u64::from(u32::MAX) {
            self.traced(
                file,
                index,
                TraceKind::Insert(priority, InsertOutcome::TooLarge),
            );
            return Some(value);
        }
        let key = (file, index);
        // A replaced value is dropped after the lock is released. Evicted
        // ones are dropped under it (a free or a count decrement, never an
        // allocation), but for the first, which is returned.
        let mut old: Option<H> = None;
        let mut evicted = Evicted { first: None };
        let mut bypassed: Option<H> = None;
        // Slice 055's canary, read once per insert (on the inserting
        // thread, where it is planted).
        let never_promote = crate::page::planted(crate::page::Canary::S3fifoNeverPromotes);
        {
            let mut g = shard.write();
            let g = &mut *g;
            // Slice 047's canary `CacheInsertSkipsExisting` skips this
            // existing-key check (C itself was dropped; the check is main's).
            let held = if crate::page::planted(crate::page::Canary::CacheInsertSkipsExisting) {
                None
            } else {
                g.map.get(&key).map(|e| e.slot as usize)
            };
            if let Some(i) = held {
                let slot = &mut g.ring[i];
                if u64::from(slot.charge) == charge {
                    // A hit (S3-FIFO's access of a held key).
                    let f = slot.freq.get_mut();
                    *f = (*f + 1).min(MAX_FREQ);
                    self.traced(
                        file,
                        index,
                        TraceKind::Insert(priority, InsertOutcome::Held),
                    );
                    return Some(value);
                }
                old = g.remove_slot(i);
            }
            // The shard's room for entries: its capacity less what its
            // ghost has allocated (slice 055: the ghost is charged).
            let room = shard.capacity.saturating_sub(g.ghost.bytes());
            let mut list = priority.list();
            if list == PROTECTED && charge > shard.protect {
                list = SMALL;
            }
            // Slice 050: a `Meta` entry larger than the whole `Meta` share
            // (a share of 0 included) is admitted `Normal`, as 043 admits
            // such a `Protected` one.
            if list == META && charge > shard.meta_cap {
                list = SMALL;
            }
            let mut admit = match list {
                META => {
                    // Room within the `Meta` share and beside the ghost:
                    // `Meta` entries demoted to main, oldest not hit first.
                    // The bound is also capped by `room` (ruling F1): at a
                    // share of 100 a full shard's `Meta` list could
                    // otherwise hold the whole capacity, leaving no room
                    // for the ghost's bytes, and every later insert would
                    // bypass. Ends: the list empties at the latest.
                    let bound = shard.meta_cap.min(room);
                    while g.lists[META as usize].bytes + charge > bound {
                        if !g.demote(META) {
                            break;
                        }
                    }
                    true
                }
                PROTECTED => {
                    // Room within the share, and beside the `Meta` entries
                    // (which a `Protected` insert never evicts): protected
                    // entries demoted, oldest not hit first. Ends: the list
                    // empties at the latest.
                    let bound = shard
                        .protect
                        .min(room.saturating_sub(g.lists[META as usize].bytes));
                    while g.lists[PROTECTED as usize].bytes + charge > bound {
                        if !g.demote(PROTECTED) {
                            break;
                        }
                    }
                    true
                }
                // Bypass when only protected or `Meta` entries could make
                // room.
                _ => room.saturating_sub(g.kept()) >= charge,
            };
            // S3-FIFO: a key the ghost holds goes straight to main. It
            // leaves the ghost before the evictions below (ruling R6), so
            // they see the ghost's charge without it.
            if admit && list == SMALL && g.ghost.remove(ghost_fp(file, index)) {
                list = MAIN;
            }
            if admit {
                // Room in the shard for the entry beside the ghost: `Low`
                // entries first, then S3-FIFO's; then (a `Meta` insert, above
                // `Protected`) protected entries demoted to main, where the
                // next pass evicts them. Each pass evicts or demotes an
                // entry, or the loop stops, so this ends; the kept charge
                // plus `charge` fits the room (above), so it ends with room,
                // unless an unsized cache's ghost grew meanwhile (then the
                // insert bypasses).
                loop {
                    if g.usage + g.ghost.bytes() + charge <= shard.capacity {
                        break;
                    }
                    if g.evict_low(&mut evicted) {
                        continue;
                    }
                    let t = shard.targets(g.kept());
                    if g.evict_s3fifo(t, charge, never_promote, &mut evicted) {
                        continue;
                    }
                    if list == META && g.demote(PROTECTED) {
                        continue;
                    }
                    break;
                }
                // True but for a grown ghost (see above); kept total, so
                // that a broken invariant bypasses instead of overfilling
                // or hanging.
                admit = g.usage + g.ghost.bytes() + charge <= shard.capacity
                    && (!g.free.is_empty() || g.ring.len() < NIL as usize);
            }
            if admit {
                let slot = Slot {
                    key,
                    // At most `u32::MAX` (checked above).
                    charge: charge as u32,
                    prev: NIL,
                    next: NIL,
                    freq: AtomicU8::new(0),
                    list: FREE,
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
                g.push_tail(i, list);
                // Below `NIL` (checked above): fits.
                g.map.insert(
                    key,
                    MapEntry {
                        value,
                        slot: i as u32,
                        hint,
                    },
                );
                g.usage += charge;
                self.traced(
                    file,
                    index,
                    TraceKind::Insert(priority, InsertOutcome::Admitted(list_priority(list))),
                );
            } else {
                self.traced(
                    file,
                    index,
                    TraceKind::Insert(priority, InsertOutcome::Bypassed),
                );
                bypassed = Some(value);
            }
            shard.usage.store(g.usage, Ordering::Relaxed);
        }
        drop(old);
        evicted.first.or(bypassed)
    }

    /// Removes every entry whose first key word is one of `files` (slice
    /// 043: the pages of tables just deleted), releasing their charges, and
    /// returns how many it removed.
    ///
    /// Takes each shard's write lock in turn and walks its slots: O(slots),
    /// for a rare event (a compaction's deletion). Allocates nothing in a
    /// sized cache ([`BlockCache::for_pages`]): the freed slots go to a free
    /// list that already has room for every slot; the removed values are
    /// dropped under the lock, as evicted ones are (a free, never an
    /// allocation).
    ///
    /// An insert of such a key racing the erase (a reader that read the
    /// page before the table was dropped) may leave that entry; it is an
    /// ordinary entry, charged, that ages out. Nothing is lost but bytes.
    pub fn erase_files(&self, files: &[u64]) -> u64 {
        if files.is_empty() {
            return 0;
        }
        let mut n = 0;
        for &f in files {
            self.traced(f, 0, TraceKind::EraseFile);
        }
        for shard in self.shards.iter() {
            if shard.capacity == 0 {
                continue;
            }
            let mut g = shard.write();
            let g = &mut *g;
            for i in 0..g.ring.len() {
                let dead = {
                    let s = &g.ring[i];
                    s.list != FREE && files.contains(&s.key.0)
                };
                if dead {
                    drop(g.remove_slot(i));
                    n += 1;
                }
            }
            shard.usage.store(g.usage, Ordering::Relaxed);
        }
        n
    }

    /// The entries held whose first key word is `file`, and the charge of
    /// those of them that are protected. A diagnostic: walks every slot
    /// under each shard's read lock in turn.
    pub fn file_usage(&self, file: u64) -> (u64, u64) {
        let (mut entries, mut protected) = (0, 0);
        for shard in self.shards.iter() {
            if shard.capacity == 0 {
                continue;
            }
            let g = shard.read();
            for s in g.ring.iter() {
                if s.list != FREE && s.key.0 == file {
                    entries += 1;
                    if s.list == PROTECTED {
                        protected += u64::from(s.charge);
                    }
                }
            }
        }
        (entries, protected)
    }

    /// The charge of the protected entries held. Takes each shard's read
    /// lock in turn: a diagnostic.
    pub fn protected_usage(&self) -> u64 {
        self.shards
            .iter()
            .filter(|s| s.capacity > 0)
            .map(|s| s.read().lists[PROTECTED as usize].bytes)
            .sum()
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

    /// Slice 055: where `(file, index)` is held: its S3-FIFO queue and its
    /// frequency (0 to 3). `None` when the key is not held, or is held
    /// outside the S3-FIFO queues (a class the implementation keeps
    /// apart; entries admitted `Normal` are always on them). A diagnostic:
    /// takes the shard's read lock.
    #[doc(hidden)]
    pub fn s3fifo_place(&self, file: u64, index: u64) -> Option<(S3Queue, u8)> {
        let shard = self.shard(file, index);
        let g = shard.read();
        let e = g.map.get(&(file, index))?;
        let slot = g.ring.get(e.slot as usize)?;
        let queue = match slot.list {
            SMALL => S3Queue::Small,
            MAIN => S3Queue::Main,
            _ => return None,
        };
        Some((queue, slot.freq.load(Ordering::Relaxed)))
    }

    /// Slice 055: whether the ghost FIFO of `(file, index)`'s shard holds
    /// the key. A diagnostic: takes the shard's read lock.
    #[doc(hidden)]
    pub fn s3fifo_ghost_holds(&self, file: u64, index: u64) -> bool {
        self.shard(file, index)
            .read()
            .ghost
            .contains(ghost_fp(file, index))
    }

    /// Slice 055: shard `shard`'s S3-FIFO state (`0..shards()`; another
    /// index reads as empty). A diagnostic: takes the shard's read lock.
    #[doc(hidden)]
    pub fn s3fifo_stats(&self, shard: usize) -> S3fifoStats {
        let Some(s) = self.shards.get(shard) else {
            return S3fifoStats::default();
        };
        let g = s.read();
        let (small, main) = (g.lists[SMALL as usize], g.lists[MAIN as usize]);
        S3fifoStats {
            small_entries: small.len,
            small_bytes: small.bytes,
            main_entries: main.len,
            main_bytes: main.bytes,
            ghost_entries: u64::from(g.ghost.len),
            ghost_bytes: g.ghost.bytes(),
        }
    }

    /// Slice 055: shard `shard`'s charge by class (`0..shards()`; another
    /// index reads as empty), read under its read lock in one snapshot. A
    /// diagnostic: the unit tests' charge checks, which no longer walk
    /// CLOCK's lists.
    #[doc(hidden)]
    pub fn shard_charges(&self, shard: usize) -> ShardCharges {
        let Some(s) = self.shards.get(shard) else {
            return ShardCharges::default();
        };
        let g = s.read();
        let bytes = |l: u8| g.lists[l as usize].bytes;
        ShardCharges {
            entries: g.map.len() as u64,
            usage: g.usage,
            protected: bytes(PROTECTED),
            normal: bytes(SMALL) + bytes(MAIN),
            low: bytes(LOW),
            meta: bytes(META),
        }
    }

    /// Slice 055: how many times any shard's write lock has been taken
    /// since the cache was made (the test seam for "a hit takes no write
    /// lock"). A diagnostic.
    #[doc(hidden)]
    pub fn write_locks(&self) -> u64 {
        self.shards
            .iter()
            .map(|s| s.write_locks.load(Ordering::Relaxed))
            .fold(0u64, u64::saturating_add)
    }
}

/// The engine's block cache (slice 040): verified table v2 pages, each a
/// shared `CachedPage`, keyed by (table file number, `page << 2 |
/// class`).
pub type Pages = BlockCache<CachedPage, Arc<CachedPage>>;

/// A store's [`Pages`], shared by its tables and readers.
pub(crate) type SharedPages = Arc<Pages>;

impl BlockCache<CachedPage, Arc<CachedPage>> {
    /// The engine's page cache of `capacity` bytes, sharded as
    /// [`BlockCache::new`], with each shard's map and ring sized at
    /// creation for the most pages its share holds (slice 041): inserting
    /// a page never allocates beyond the page itself.
    /// Its `key_page_share` is 100; the engine's default is 50, set via
    /// `Options::key_page_share` (slice 061).
    pub fn for_pages(capacity: u64) -> Pages {
        Self::for_pages_with_share(capacity, 100)
    }

    /// As [`BlockCache::for_pages`], with `Protected` pages (key pages with
    /// runs) kept within `key_page_share` percent of each shard (slice
    /// 043, `Options::key_page_share`).
    pub fn for_pages_with_share(capacity: u64, key_page_share: u8) -> Pages {
        Self::for_pages_with_shares(capacity, key_page_share, DEFAULT_META_PAGE_SHARE)
    }

    /// Slice 054: this page cache with its frames from a frame arena sized
    /// to its capacity ([`FrameArena::for_cache`]), wired slab by slab as
    /// it fills when `wire` (macOS). The charge per page is unchanged.
    pub(crate) fn with_frame_arena(mut self, wire: bool) -> Pages {
        self.frames = Some(FrameArena::for_cache(self.capacity, wire));
        self
    }

    /// Slice 054: the frame arena, if the cache has one.
    #[inline]
    pub(crate) fn frame_arena(&self) -> Option<&FrameArena> {
        self.frames.as_ref()
    }

    /// As [`BlockCache::for_pages_with_share`], with `Meta` pages (a
    /// shell's index and filter pages) kept within `meta_page_share`
    /// percent of each shard (slice 050, `Options::meta_page_share`).
    pub fn for_pages_with_shares(capacity: u64, key_page_share: u8, meta_page_share: u8) -> Pages {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        BlockCache::sized(
            capacity,
            shard_count(cores, capacity),
            PAGE_CHARGE,
            key_page_share,
            meta_page_share,
        )
    }

    /// [`BlockCache::get`] of a page that, on a hit and when the read path
    /// prefetches, first hints the CPU to fetch the frame's bytes `[from,
    /// from + len)` (clamped to the page; slice 045). The frame's address
    /// comes from the entry's hint and the handle's address, both in the
    /// map's bucket, so its lines are fetched alongside the `CachedPage`'s
    /// rather than after it (the handle's frame pointer is not waited for,
    /// as a page inline in its handle was not). Not counted: the P2 and P3
    /// hints stay where they are.
    #[inline]
    pub(crate) fn get_page(
        &self,
        file: u64,
        index: u64,
        from: usize,
        len: usize,
    ) -> Option<Arc<CachedPage>> {
        if len == 0 || !crate::table::prefetch_on() {
            return self.get(file, index);
        }
        self.get_then(file, index, |p, hint| {
            if hint != NO_HINT {
                let handle = Arc::as_ptr(p).cast::<u8>();
                // The frame's address, as a pointer derived from the handle
                // (only ever prefetched, never read through).
                let frame = handle
                    .wrapping_add(frame_at(handle as usize, hint).wrapping_sub(handle as usize));
                prefetch_frame(frame, from, len);
            }
        })
    }

    /// [`BlockCache::insert_evicting`] of a page at [`PAGE_CHARGE`], the
    /// entry keeping the frame's prefetch hint ([`BlockCache::get_page`]).
    #[inline]
    pub(crate) fn insert_page_evicting(
        &self,
        file: u64,
        index: u64,
        value: Arc<CachedPage>,
        priority: Priority,
    ) -> Option<Arc<CachedPage>> {
        let hint = frame_hint(&value);
        self.insert_hinted(file, index, value, PAGE_CHARGE, priority, hint)
    }
}

/// Where `p`'s frame lies from its `CachedPage`: the 4 KiB page of the
/// frame (4,096-aligned) less the page of the handle, or [`NO_HINT`] when
/// that does not fit an `i32` (more than 8 TiB apart). The allocator may
/// put the two far apart (macOS: hundreds of GiB), so the hint counts
/// pages. Only addresses are compared; nothing is read through them.
fn frame_hint(p: &Arc<CachedPage>) -> i32 {
    let frame = p.bytes().as_ptr() as usize;
    let handle = Arc::as_ptr(p) as usize;
    if !frame.is_multiple_of(PAGE_SIZE) {
        return NO_HINT;
    }
    let d = ((frame / PAGE_SIZE) as i64).wrapping_sub((handle / PAGE_SIZE) as i64);
    i32::try_from(d)
        .ok()
        .filter(|&h| h != NO_HINT)
        .unwrap_or(NO_HINT)
}

/// The frame address `hint` ([`frame_hint`]) gives for the handle at
/// `handle`.
#[inline]
fn frame_at(handle: usize, hint: i32) -> usize {
    (handle / PAGE_SIZE)
        .wrapping_add_signed(hint as isize)
        .wrapping_mul(PAGE_SIZE)
}

/// Hints the CPU to fetch bytes `[from, from + len)` of the 4 KiB frame at
/// `frame` (clamped to it), one hint per 64 bytes. A hint never faults and
/// nothing depends on it (`gluon_simd::prefetch_read`).
#[inline]
fn prefetch_frame(frame: *const u8, from: usize, len: usize) {
    let end = from.saturating_add(len).min(PAGE_SIZE);
    let mut at = from;
    while at < end {
        gluon_simd::prefetch_read(frame.wrapping_add(at));
        at += 64;
    }
}

/// The bytes one cached page holds (slice 045): its 4,096-byte frame,
/// and its `CachedPage` handle (the derived layout and the frame's box) in
/// one `Arc` allocation with its two counts. Every entry is charged this
/// plus [`ENTRY_OVERHEAD`]: key and run pages alike.
pub const PAGE_CHARGE: u64 = (PAGE_SIZE + size_of::<CachedPage>() + 2 * size_of::<usize>()) as u64;

/// The second key word of page `page` of class `class` (slice 050: `page
/// << 2 | class`, in memory only).
#[inline]
fn page_key(page: u32, class: PageClass) -> u64 {
    u64::from(page) << 2 | class.code()
}

/// The second key word of metadata page `page` of class `class` (slice
/// 050): `page << 2 | 2` (index) or `| 3` (filter).
#[inline]
fn meta_key(page: u32, class: MetaClass) -> u64 {
    u64::from(page) << 2 | class.code()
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
    fn frames(&self) -> Option<&FrameArena> {
        self.pages?.frame_arena()
    }

    #[inline]
    fn get(&mut self, object_id: u64, page: u32, class: PageClass) -> Option<Arc<CachedPage>> {
        self.pages?.get(object_id, page_key(page, class))
    }

    /// Slice 045: the frame's `[from, from + len)` hinted from the entry
    /// ([`BlockCache::get_page`]).
    #[inline]
    fn get_at(
        &mut self,
        object_id: u64,
        page: u32,
        class: PageClass,
        from: usize,
        len: usize,
    ) -> Option<Arc<CachedPage>> {
        self.pages?
            .get_page(object_id, page_key(page, class), from, len)
    }

    #[inline]
    fn insert(&mut self, object_id: u64, page: u32, class: PageClass, value: Arc<CachedPage>) {
        self.insert_with(object_id, page, class, value, Priority::Normal);
    }

    #[inline]
    fn insert_with(
        &mut self,
        object_id: u64,
        page: u32,
        class: PageClass,
        value: Arc<CachedPage>,
        priority: Priority,
    ) {
        if let Some(p) = self.pages {
            drop(p.insert_page_evicting(object_id, page_key(page, class), value, priority));
        }
    }

    /// Slice 045: the page the insert evicted (or did not keep), for the
    /// reader to reuse its frame when no one else holds it.
    #[inline]
    fn insert_recycling(
        &mut self,
        object_id: u64,
        page: u32,
        class: PageClass,
        value: Arc<CachedPage>,
        priority: Priority,
    ) -> Option<Arc<CachedPage>> {
        self.pages?
            .insert_page_evicting(object_id, page_key(page, class), value, priority)
    }

    #[inline]
    fn get_meta(&mut self, object_id: u64, page: u32, class: MetaClass) -> Option<Arc<CachedPage>> {
        self.pages?.get(object_id, meta_key(page, class))
    }

    #[inline]
    fn insert_meta(
        &mut self,
        object_id: u64,
        page: u32,
        class: MetaClass,
        value: Arc<CachedPage>,
        priority: Priority,
    ) -> Option<Arc<CachedPage>> {
        match self.pages {
            Some(p) => p.insert_page_evicting(object_id, meta_key(page, class), value, priority),
            None => Some(value),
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
    fn frames(&self) -> Option<&FrameArena> {
        self.shared.frames()
    }

    #[inline]
    fn get(&mut self, object_id: u64, page: u32, class: PageClass) -> Option<Arc<CachedPage>> {
        self.get_at(object_id, page, class, 0, 0)
    }

    /// A held page as it is; else [`CacheRef::get_at`] (slice 045).
    #[inline]
    fn get_at(
        &mut self,
        object_id: u64,
        page: u32,
        class: PageClass,
        from: usize,
        len: usize,
    ) -> Option<Arc<CachedPage>> {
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
        let v = self.shared.get_at(object_id, page, class, from, len)?;
        self.keep(object_id, key, &v);
        Some(v)
    }

    #[inline]
    fn insert(&mut self, object_id: u64, page: u32, class: PageClass, value: Arc<CachedPage>) {
        self.insert_with(object_id, page, class, value, Priority::Normal);
    }

    #[inline]
    fn insert_with(
        &mut self,
        object_id: u64,
        page: u32,
        class: PageClass,
        value: Arc<CachedPage>,
        priority: Priority,
    ) {
        self.keep(object_id, page_key(page, class), &value);
        self.shared
            .insert_with(object_id, page, class, value, priority);
    }

    #[inline]
    fn insert_recycling(
        &mut self,
        object_id: u64,
        page: u32,
        class: PageClass,
        value: Arc<CachedPage>,
        priority: Priority,
    ) -> Option<Arc<CachedPage>> {
        self.keep(object_id, page_key(page, class), &value);
        self.shared
            .insert_recycling(object_id, page, class, value, priority)
    }

    /// The shared cache's (a batch's memo holds key and run pages only).
    #[inline]
    fn get_meta(&mut self, object_id: u64, page: u32, class: MetaClass) -> Option<Arc<CachedPage>> {
        self.shared.get_meta(object_id, page, class)
    }

    #[inline]
    fn insert_meta(
        &mut self,
        object_id: u64,
        page: u32,
        class: MetaClass,
        value: Arc<CachedPage>,
        priority: Priority,
    ) -> Option<Arc<CachedPage>> {
        self.shared
            .insert_meta(object_id, page, class, value, priority)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Slice 040: a cached page charges exactly its allocations, which are
    /// one page plus its handle, within the 128 bytes the engine tests
    /// allow past 4,096 (review L4: the exact sum, not only the bounds).
    /// Slice 045: the page is a frame of its own, beside the `Arc` (its two
    /// counts and the `CachedPage` handle); the 1,936-page floor at 8 MiB
    /// holds `PAGE_CHARGE` at 4,175 or below.
    #[test]
    fn a_page_charges_one_page_and_its_handle() {
        assert_eq!(
            PAGE_CHARGE,
            (4096 + size_of::<CachedPage>() + 2 * size_of::<usize>()) as u64
        );
        if size_of::<usize>() == 8 {
            assert_eq!(size_of::<CachedPage>(), 48);
            assert_eq!(PAGE_CHARGE, 4160);
        }
        const { assert!(PAGE_CHARGE <= 4175) };
        const { assert!(PAGE_CHARGE >= 4096) };
        const { assert!(PAGE_CHARGE <= 4096 + 128) };
    }

    /// Slice 045: a page's entry keeps where its frame lies (in 8-byte
    /// units from its `CachedPage`), and a hinted hit returns the page
    /// inserted; a block inserted without a page has no hint. The entry
    /// stays 16 bytes, as before the hint.
    #[test]
    fn a_page_entry_hints_its_frame_and_stays_16_bytes() {
        if size_of::<usize>() == 8 {
            assert_eq!(size_of::<MapEntry<Arc<CachedPage>>>(), 16);
        }
        let pages = BlockCache::for_pages(1 << 20);
        let p = CachedPage::blank();
        let at = p.bytes().as_ptr() as usize;
        assert!(
            pages
                .insert_page_evicting(7, 3, Arc::clone(&p), Priority::Normal)
                .is_none()
        );
        let mut seen = None;
        let got = pages.get_then(7, 3, |v, hint| {
            seen = Some((Arc::as_ptr(v) as usize, hint));
        });
        assert!(got.is_some_and(|g| Arc::ptr_eq(&g, &p)));
        let (handle, hint) = seen.expect("a hit");
        assert_ne!(hint, NO_HINT);
        assert_eq!(frame_at(handle, hint), at);
        // Hinted hits and misses at any range, past the page included.
        for (from, len) in [(0, 0), (0, 4096), (4000, 4096), (9000, 64)] {
            assert!(
                pages
                    .get_page(7, 3, from, len)
                    .is_some_and(|g| Arc::ptr_eq(&g, &p))
            );
            assert!(pages.get_page(7, 4, from, len).is_none());
        }
        // `insert_evicting` keeps no hint.
        assert!(
            pages
                .insert_evicting(8, 3, Arc::clone(&p), PAGE_CHARGE, Priority::Normal)
                .is_none()
        );
        let mut hint = 0;
        assert!(pages.get_then(8, 3, |_, h| hint = h).is_some());
        assert_eq!(hint, NO_HINT);
    }

    /// [`ENTRY_OVERHEAD`] is derived: twice the ring slot, and the map
    /// bucket at its lowest load. Slice 055 (ruling 5 on its red tests):
    /// the slot's size is whatever the S3-FIFO slot is (CLOCK's was 32
    /// bytes, so 158 in all); the bucket's derivation and its 64-bit
    /// figures are unchanged.
    #[test]
    fn entry_overhead_matches_its_derivation_on_64_bit() {
        let bucket = ((size_of::<((u64, u64), MapEntry<CachedBlock>)>() + 1) * 16).div_ceil(7);
        assert_eq!(ENTRY_OVERHEAD, (2 * size_of::<Slot>() + bucket) as u64);
        if size_of::<usize>() == 8 {
            assert_eq!(size_of::<CachedBlock>(), 16);
            assert_eq!(size_of::<((u64, u64), MapEntry<CachedBlock>)>(), 40);
            assert_eq!(bucket, 94, "update the derivation comment");
            assert_eq!(
                ENTRY_OVERHEAD,
                2 * size_of::<Slot>() as u64 + 94,
                "update the derivation comment"
            );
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
            let c: BlockCache<u64> = BlockCache::sized(cap, shards, len, 100, 50);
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

    /// Slice 055 (ruling 5 on its red tests): `check_lists` walked CLOCK's
    /// lists; this checks the contract they kept through diagnostics only,
    /// whatever S3-FIFO's internals are. Every shard ([`check_shard`],
    /// `quiet`), then the totals: the shards' entries, charges and
    /// protected charges are `entries()`, `usage()` and
    /// `protected_usage()`. Not under concurrent inserts (the totals are
    /// read shard by shard). `share` is the cache's `key_page_share`.
    fn check_charges<V: ?Sized, H: Clone + Send + Sync>(c: &BlockCache<V, H>, share: u8) {
        let (mut entries, mut usage, mut protected) = (0, 0, 0);
        let meta = c.meta_usage();
        for (s, &m) in meta.iter().enumerate() {
            let ch = check_shard(c, s, share, true);
            assert_eq!(ch.meta, m, "shard {s}: Meta charge: {ch:?}");
            entries += ch.entries;
            usage += ch.usage;
            protected += ch.protected;
        }
        assert_eq!(entries, c.entries(), "the shards' entries");
        assert_eq!(usage, c.usage(), "the shards' charges");
        assert_eq!(
            protected,
            c.protected_usage(),
            "the shards' protected charges"
        );
    }

    /// Shard `s`'s contract, from one snapshot of each diagnostic: its
    /// classes' charges add up to its charge, which is within its
    /// capacity; the protected charge is within `share` percent of the
    /// shard, the `Meta` charge within its cap; the S3-FIFO queues and the
    /// ghost fit the shard. With `quiet` (no concurrent insert, so the two
    /// snapshots agree), also: the queues hold at most the shard's entries
    /// and charge, and the entries plus the ghost's charge fit the shard
    /// (slice 055, ruling 3).
    fn check_shard<V: ?Sized, H: Clone + Send + Sync>(
        c: &BlockCache<V, H>,
        s: usize,
        share: u8,
        quiet: bool,
    ) -> ShardCharges {
        let cap = c.shard_capacity();
        let protect = (u128::from(cap) * u128::from(share.min(100)) / 100) as u64;
        let ch = c.shard_charges(s);
        let st = c.s3fifo_stats(s);
        assert_eq!(
            ch.usage,
            ch.protected + ch.normal + ch.low + ch.meta,
            "shard {s}: the classes' charges: {ch:?}"
        );
        assert!(ch.usage <= cap, "shard {s}: past its {cap} B: {ch:?}");
        assert!(
            ch.protected <= protect,
            "shard {s}: protected past {protect} B: {ch:?}"
        );
        assert!(
            ch.meta <= c.meta_caps()[s],
            "shard {s}: Meta past its cap: {ch:?}"
        );
        assert!(
            ch.entries * ENTRY_OVERHEAD <= ch.usage,
            "shard {s}: entries charged less than their overhead: {ch:?}"
        );
        assert!(
            st.small_bytes + st.main_bytes + st.ghost_bytes <= cap,
            "shard {s}: the queues and the ghost past {cap} B: {st:?}"
        );
        if quiet {
            assert!(
                st.small_entries + st.main_entries <= ch.entries
                    && st.small_bytes + st.main_bytes <= ch.usage,
                "shard {s}: the queues hold more than the shard: {st:?}, {ch:?}"
            );
            assert!(
                ch.usage + st.ghost_bytes <= cap,
                "shard {s}: entries {} B and ghost {} B past {cap} B",
                ch.usage,
                st.ghost_bytes
            );
        }
        ch
    }

    /// Whether `(file, 0)`, the one entry of `file`, is held, read without
    /// counting as a hit.
    fn holds<V: ?Sized, H: Clone + Send + Sync>(c: &BlockCache<V, H>, file: u64) -> bool {
        let (n, _) = c.file_usage(file);
        assert!(n <= 1, "file {file} holds {n} entries");
        n == 1
    }

    const E: u64 = 100;
    const C: u64 = E + ENTRY_OVERHEAD;

    /// Slice 043: protected entries are never evicted by a stream of
    /// `Normal` and `Low` entries while they fit the share; unused
    /// protection is ordinary room. Slice 055 (ruling 5): the ghost's
    /// charge takes room, so once the cache is full it holds its capacity
    /// less the ghost's charge, in whole entries.
    #[test]
    fn protected_entries_outlive_a_stream_of_other_entries() {
        let c: BlockCache<u64> = BlockCache::with_key_page_share(10 * C, 1, 100);
        for f in 10..13 {
            c.insert_with(f, 0, Arc::new(f), E, Priority::Protected);
        }
        for i in 0..1_000 {
            let p = if i % 3 == 0 {
                Priority::Low
            } else {
                Priority::Normal
            };
            c.insert_with(2, i, Arc::new(i), E, p);
            check_charges(&c, 100);
            let ghost = c.s3fifo_stats(0).ghost_bytes;
            let room = (10 * C - ghost) / C;
            assert_eq!(
                c.entries(),
                (i + 4).min(room),
                "insert {i}: {room} entries fit beside a ghost of {ghost} B"
            );
            assert_eq!(c.usage(), c.entries() * C);
        }
        for f in 10..13 {
            assert_eq!(c.file_usage(f), (1, C), "protected entry {f}");
        }
    }

    /// Slice 043: at a share of 0 a `Protected` insert is `Normal`. Slice
    /// 055 (ruling 5): it is a new entry on S3-FIFO's small queue, and,
    /// never hit, the first to go, its key to the ghost.
    #[test]
    fn share_zero_protects_nothing() {
        let c: BlockCache<u64> = BlockCache::with_key_page_share(4 * C, 1, 0);
        c.insert_with(1, 0, Arc::new(0), E, Priority::Protected);
        assert_eq!(c.file_usage(1), (1, 0), "held, and not protected");
        assert_eq!(
            c.s3fifo_place(1, 0),
            Some((S3Queue::Small, 0)),
            "admitted Normal: a new entry on the small queue"
        );
        for i in 0..4 {
            c.insert_with(2, i, Arc::new(i), E, Priority::Normal);
        }
        assert!(
            c.s3fifo_ghost_holds(1, 0),
            "the oldest entry on the small queue, never hit, goes first, its key to the ghost"
        );
        assert!(c.get(1, 0).is_none());
        check_charges(&c, 0);
    }

    /// Slice 043: past the share, a protected entry is demoted to
    /// `Normal`, and then competes as `Normal`. Slice 055 (ruling 5): "the
    /// share demotes the oldest first" (none was hit; CLOCK's second
    /// chance for a hit one is no longer pinned). Each entry has a file of
    /// its own, so `file_usage` tells whether it is held and protected
    /// without counting as a hit.
    #[test]
    fn past_the_share_the_oldest_protected_entry_is_demoted() {
        // 10 entries, 4 of them protected at most (40%).
        let c: BlockCache<u64> = BlockCache::with_key_page_share(10 * C, 1, 40);
        for f in 10..14 {
            c.insert_with(f, 0, Arc::new(f), E, Priority::Protected);
        }
        c.insert_with(14, 0, Arc::new(14), E, Priority::Protected);
        check_charges(&c, 40);
        assert_eq!(c.file_usage(10), (1, 0), "the oldest demoted, still held");
        for f in 11..15 {
            assert_eq!(c.file_usage(f), (1, C), "entry {f} protected");
        }
        assert_eq!(c.entries(), 5, "a demotion evicts nothing");
        c.insert_with(15, 0, Arc::new(15), E, Priority::Protected);
        check_charges(&c, 40);
        assert_eq!(c.file_usage(11), (1, 0), "the next oldest demoted");
        for f in 12..16 {
            assert_eq!(c.file_usage(f), (1, C), "entry {f} protected");
        }
        assert_eq!(c.entries(), 6, "a demotion evicts nothing");
        // The demoted entries compete as `Normal`: a stream of `Normal`
        // entries, each hit twice (so they reach S3-FIFO's main queue and
        // churn it), evicts them, and never a protected one.
        for i in 0..200 {
            c.insert_with(2, i, Arc::new(i), E, Priority::Normal);
            for _ in 0..2 {
                let _ = c.get(2, i);
            }
            check_charges(&c, 40);
            for f in 12..16 {
                assert_eq!(c.file_usage(f), (1, C), "after Normal {i}: entry {f}");
            }
        }
        assert!(
            !holds(&c, 10) && !holds(&c, 11),
            "a demoted entry outlived 200 Normal entries, each hit twice"
        );
    }

    /// Slice 043, ruling 3: `Low` entries go before `Normal` entries read
    /// once, and a hit does not make a `Low` entry `Normal`. Slice 055
    /// (ruling 5): restated as that contract, with no order among `Low`
    /// entries (CLOCK's second chance within `Low` is no longer pinned).
    /// Entries of 4,000 B, so that the ghost's keys take at most one
    /// entry's room.
    #[test]
    fn low_entries_go_before_normal_ones() {
        const BIG: u64 = 4_000;
        const CB: u64 = BIG + ENTRY_OVERHEAD;
        let c: BlockCache<u64> = BlockCache::with_key_page_share(10 * CB, 1, 100);
        let low: Vec<u64> = (200..206).collect();
        let mut normal: Vec<u64> = (100..104).collect();
        for &f in &normal {
            c.insert_with(f, 0, Arc::new(f), BIG, Priority::Normal);
        }
        for &f in &low {
            c.insert_with(f, 0, Arc::new(f), BIG, Priority::Low);
        }
        for _ in 0..2 {
            assert!(c.get(200, 0).is_some(), "a Low entry hit");
        }
        check_charges(&c, 100);
        for f in 300..312u64 {
            c.insert_with(f, 0, Arc::new(f), BIG, Priority::Normal);
            normal.push(f);
            check_charges(&c, 100);
            assert!(holds(&c, f), "Normal entry {f} was not admitted");
            let lows = low.iter().filter(|&&l| holds(&c, l)).count();
            let kept = normal.iter().filter(|&&n| holds(&c, n)).count();
            assert!(
                lows == 0 || kept == normal.len(),
                "after Normal entry {f}: {} Normal entries were evicted while {lows} Low ones \
                 were held",
                normal.len() - kept
            );
        }
        assert!(
            low.iter().all(|&l| !holds(&c, l)),
            "a Low entry (200 was hit twice) outlived 12 Normal inserts into 10 entries"
        );
        assert_eq!(c.usage(), c.entries() * CB);
    }

    /// Slice 043: a shard full of protected entries bypasses `Normal` and
    /// `Low` inserts (no hang, nothing past the capacity), and a new
    /// protected entry demotes one, the oldest (slice 055, ruling 5).
    #[test]
    fn a_shard_full_of_protected_entries_bypasses_others() {
        let c: BlockCache<u64> = BlockCache::with_key_page_share(3 * C + C / 2, 1, 100);
        for f in 10..13 {
            c.insert_with(f, 0, Arc::new(f), E, Priority::Protected);
        }
        for p in [Priority::Normal, Priority::Low] {
            c.insert_with(2, 0, Arc::new(0), E, p);
            assert!(c.get(2, 0).is_none(), "{p:?} bypassed");
            check_charges(&c, 100);
        }
        c.insert_with(13, 0, Arc::new(13), E, Priority::Protected);
        assert_eq!(c.entries(), 3);
        assert_eq!(c.file_usage(13), (1, C), "the new entry protected");
        assert_eq!(c.file_usage(10), (0, 0), "the oldest demoted, then evicted");
        for f in 11..13 {
            assert_eq!(c.file_usage(f), (1, C), "entry {f} protected");
        }
        check_charges(&c, 100);
    }

    /// Slice 043: random inserts and hits of every priority, several
    /// shares, shard counts and entry sizes; the charge stays exact after
    /// every step. Slice 055 (ruling 5): checked against a model of what
    /// each held entry is charged (its last insert's length plus
    /// `ENTRY_OVERHEAD`) instead of CLOCK's lists. Each key is the one
    /// entry of its file, so `file_usage` reads it without a hit.
    #[test]
    fn the_charge_stays_exact_under_random_priorities() {
        let mut x = 0x0043_0043_u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for (share, shards, cap) in [
            (100u8, 1usize, 20 * C),
            (50, 2, 40 * C),
            (0, 1, 7 * C),
            (1, 4, 64 * C),
            (73, 1, 3 * C),
        ] {
            let ctx = format!("share {share}, {shards} shards, {cap} B");
            let c: BlockCache<u64> = BlockCache::with_key_page_share(cap, shards, share);
            // The last length each file was inserted with, by file.
            let mut len_of = [0u64; 181];
            for step in 0..5_000 {
                let r = next();
                let file = 1 + (r % 3) * 60 + (r >> 8) % 60;
                match (r >> 20) % 5 {
                    0 => {
                        let _ = c.get(file, 0);
                    }
                    k => {
                        let p = [Priority::Protected, Priority::Normal, Priority::Low]
                            [(k - 1) as usize % 3];
                        let len = if (r >> 30) % 8 == 0 { 3 * E } else { E };
                        c.insert_with(file, 0, Arc::new(file), len, p);
                        len_of[file as usize] = len;
                    }
                }
                check_charges(&c, share);
                if step % 10 == 0 || step == 4_999 {
                    let (mut entries, mut usage) = (0, 0);
                    for (f, &len) in len_of.iter().enumerate().skip(1) {
                        let (n, protected) = c.file_usage(f as u64);
                        let charge = len + ENTRY_OVERHEAD;
                        assert!(n <= 1, "{ctx}: step {step}: file {f} holds {n}");
                        assert!(
                            protected == 0 || (n == 1 && protected == charge),
                            "{ctx}: step {step}: file {f}: protected {protected} B"
                        );
                        if n == 1 {
                            entries += 1;
                            usage += charge;
                        }
                    }
                    assert_eq!(c.entries(), entries, "{ctx}: step {step}");
                    assert_eq!(c.usage(), usage, "{ctx}: step {step}: the charge");
                }
            }
        }
    }

    /// Slice 043 (ruling 2): `erase_files` removes exactly the entries of
    /// the files named, of every priority, and releases their charges.
    #[test]
    fn erase_files_removes_only_those_files() {
        let c: BlockCache<u64> = BlockCache::with_key_page_share(40 * C, 1, 50);
        let prios = [Priority::Protected, Priority::Normal, Priority::Low];
        for f in 1..=3u64 {
            for i in 0..10u64 {
                c.insert_with(f, i, Arc::new(i), E, prios[(i % 3) as usize]);
            }
        }
        check_charges(&c, 50);
        let (e2, _) = c.file_usage(2);
        assert_eq!(c.erase_files(&[2, 9]), e2);
        assert_eq!(c.file_usage(2), (0, 0));
        assert_eq!(c.erase_files(&[2]), 0);
        assert_eq!(c.erase_files(&[]), 0);
        check_charges(&c, 50);
        let (e1, p1) = c.file_usage(1);
        let (e3, p3) = c.file_usage(3);
        assert_eq!(c.entries(), e1 + e3);
        assert_eq!(c.usage(), c.entries() * C);
        assert_eq!(c.protected_usage(), p1 + p3);
        // The freed slots are reused.
        let ring =
            |c: &BlockCache<u64>| -> usize { c.shards.iter().map(|s| s.read().ring.len()).sum() };
        let before = ring(&c);
        for i in 0..e2 {
            c.insert_with(4, i, Arc::new(i), E, Priority::Normal);
        }
        assert_eq!(ring(&c), before);
        check_charges(&c, 50);
    }

    /// Slice 043 (ruling 2): an erase racing inserts and hits of the same
    /// file (a reader that read a page before its table was dropped) may
    /// leave entries, but the charge stays exact. Slice 055 (ruling 5):
    /// during the race each shard is checked from its own snapshots
    /// ([`check_shard`]), after it the totals too.
    #[test]
    fn erase_racing_inserts_keeps_the_charge() {
        use std::sync::atomic::AtomicBool;
        /// Stops the inserting threads when dropped: a failed check in the
        /// scope then fails the test instead of waiting on them forever.
        struct StopOnDrop<'a>(&'a AtomicBool);
        impl Drop for StopOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let c: BlockCache<u64> = BlockCache::with_key_page_share(30 * C, 2, 60);
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            for t in 0..4u64 {
                let (c, stop) = (&c, &stop);
                s.spawn(move || {
                    let mut x = 0x0043_E4A5 ^ t;
                    while !stop.load(Ordering::Relaxed) {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let (f, i) = (x % 4, (x >> 8) % 50);
                        if (x >> 20) % 3 == 0 {
                            let _ = c.get(f, i);
                        } else {
                            let p = [Priority::Protected, Priority::Normal, Priority::Low]
                                [((x >> 24) % 3) as usize];
                            c.insert_with(f, i, Arc::new(i), E, p);
                        }
                    }
                });
            }
            let _stop = StopOnDrop(&stop);
            for round in 0..2_000u64 {
                c.erase_files(&[round % 4, (round + 1) % 4]);
                if round % 100 == 0 {
                    for sh in 0..c.shards() {
                        check_shard(&c, sh, 60, false);
                    }
                }
            }
        });
        check_charges(&c, 60);
        assert_eq!(c.usage(), c.entries() * C);
        c.erase_files(&[0, 1, 2, 3]);
        assert_eq!((c.entries(), c.usage(), c.protected_usage()), (0, 0, 0));
        check_charges(&c, 60);
    }

    /// Slice 043: a sized cache does not grow while it churns with every
    /// priority (an insert allocates nothing beyond the page).
    #[test]
    fn a_sized_cache_does_not_grow_under_priorities() {
        let len = PAGE_CHARGE;
        let c: BlockCache<u64> = BlockCache::sized(2 << 20, 4, len, 50, DEFAULT_META_PAGE_SHARE);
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
        for i in 0..20_000u64 {
            let p = [Priority::Protected, Priority::Normal, Priority::Low][(i % 3) as usize];
            c.insert_with(i / 977, i % 977, Arc::new(i), len, p);
            if i % 5 == 0 {
                let _ = c.get(i / 977, (i * 7) % 977);
            }
        }
        check_charges(&c, 50);
        for (now, was) in caps(&c).iter().zip(&before) {
            assert!(now.0 <= was.0 && now.1 == was.1 && now.2 == was.2);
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
        let sized: BlockCache<[u8; 4096]> =
            BlockCache::sized(CAP, shards, PAGE_CHARGE, 100, DEFAULT_META_PAGE_SHARE);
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

    /// Slice 055: the ghost against a model FIFO (a `VecDeque` of
    /// fingerprints): random pushes under random bounds, removals from the
    /// middle and drops of the oldest, over a small key space so that
    /// pushes of held keys, probe runs, backward shifts, compactions and
    /// growth all happen. After every step the ghost holds exactly the
    /// model's keys, in its order, its index holds one slot per key, and
    /// its charge is its allocation, at least 16 bytes a key.
    #[test]
    fn the_ghost_matches_a_fifo_model() {
        use std::collections::VecDeque;
        let mut x = 0x0055_6405_u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for sized in [0usize, 7, 40] {
            let mut g = Ghost::with_capacity(sized);
            let mut m: VecDeque<u64> = VecDeque::new();
            for step in 0..20_000 {
                let r = next();
                // Nonzero fingerprints whose high bits collide: long probe
                // runs.
                let fp = (((r >> 8) % 48) << 58) | ((r >> 60) << 1) | 1;
                match r % 4 {
                    0 | 1 => {
                        let most = 1 + (r >> 20) % 30;
                        g.push(fp, most);
                        if let Some(at) = m.iter().position(|&k| k == fp) {
                            m.remove(at);
                        }
                        while m.len() as u64 >= most {
                            m.pop_front();
                        }
                        m.push_back(fp);
                    }
                    2 => {
                        let had = m.iter().position(|&k| k == fp).map(|at| m.remove(at));
                        assert_eq!(g.remove(fp), had.is_some(), "step {step}: remove {fp}");
                    }
                    _ => {
                        assert_eq!(g.pop_oldest(), m.pop_front().is_some(), "step {step}");
                    }
                }
                assert_eq!(g.len as usize, m.len(), "step {step}");
                assert_eq!(
                    g.bytes(),
                    (8 * g.ring.len() + 4 * g.index.len()) as u64,
                    "step {step}"
                );
                assert!(g.bytes() >= 16 * m.len() as u64, "step {step}");
                let order: Vec<u64> = (0..g.used)
                    .map(|r| g.ring[(g.head + r) % g.ring.len()])
                    .filter(|&fp| fp != HOLE)
                    .collect();
                assert_eq!(order, Vec::from(m.clone()), "step {step}: the FIFO order");
                assert!(
                    g.used == 0 || g.ring[g.head] != HOLE,
                    "step {step}: a hole at the head"
                );
                for hi in 0..48u64 {
                    for lo in 0..16u64 {
                        let k = (hi << 58) | (lo << 1) | 1;
                        assert_eq!(g.contains(k), m.contains(&k), "step {step}: key {k:#x}");
                    }
                }
                let used = g.index.iter().filter(|&&n| n != NIL).count();
                assert_eq!(used, m.len(), "step {step}: index slots");
            }
        }
    }

    /// Slice 055: a sized cache's ghost is sized at creation for its
    /// entries, and neither its slab nor its index grows while the cache
    /// churns with hits and ghost readmissions, however long after it
    /// filled; the ghost does fill.
    #[test]
    fn a_sized_cache_ghost_does_not_grow_while_it_churns() {
        let len = PAGE_CHARGE;
        for (cap, shards) in [(8u64 << 20, 16usize), (512 << 10, 1), (2 << 20, 4)] {
            let c: BlockCache<u64> = BlockCache::sized(cap, shards, len, 100, 50);
            let sizes = |c: &BlockCache<u64>| -> Vec<(usize, usize)> {
                c.shards
                    .iter()
                    .map(|s| {
                        let g = s.read();
                        (g.ghost.ring.len(), g.ghost.index.len())
                    })
                    .collect()
            };
            let before = sizes(&c);
            let most = cap / shards as u64 / (len + ENTRY_OVERHEAD);
            let keys = 4 * most * shards as u64;
            let mut x = 0x0055_A110_u64;
            for _ in 0..40 * most * shards as u64 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                // Skewed: the smaller of two draws.
                let k = (x % keys).min((x >> 32) % keys);
                if c.get(k / 977, k % 977).is_none() {
                    c.insert(k / 977, k % 977, Arc::new(k), len);
                }
            }
            assert_eq!(
                sizes(&c),
                before,
                "cap {cap}, {shards} shards: a ghost grew"
            );
            // About 16 bytes a key: the h2h shard (512 KiB) still holds
            // its 121 pages beside its ghost.
            if cap / shards as u64 == 512 << 10 {
                let st = c.s3fifo_stats(0);
                assert_eq!(st.ghost_bytes, 1_756, "{st:?}");
                assert_eq!(
                    (c.shard_capacity() - st.ghost_bytes) / (len + ENTRY_OVERHEAD),
                    121
                );
            }
            for s in 0..shards {
                let st = c.s3fifo_stats(s);
                assert!(st.ghost_entries > 0, "cap {cap}: shard {s}: {st:?}");
                assert!(
                    st.small_bytes + st.main_bytes + st.ghost_bytes <= c.shard_capacity(),
                    "cap {cap}: shard {s}: {st:?}"
                );
            }
        }
    }

    /// Slice 055, the class mapping: a demoted `Protected` or `Meta` entry
    /// goes to main's tail with frequency 0; a `Low` entry is on no
    /// S3-FIFO queue and its key never goes to the ghost; an entry the
    /// small queue evicts does.
    #[test]
    fn demoted_entries_go_to_main_and_low_keys_skip_the_ghost() {
        let c: BlockCache<u64> = BlockCache::with_shares(10 * C, 1, 20, 20);
        // Protected share 2C: a third protected insert demotes the oldest.
        for f in 10..13 {
            c.insert_with(f, 0, Arc::new(f), E, Priority::Protected);
        }
        assert_eq!(c.s3fifo_place(10, 0), Some((S3Queue::Main, 0)));
        assert_eq!(c.s3fifo_place(11, 0), None, "protected: on no queue");
        for f in 20..23 {
            c.insert_with(f, 0, Arc::new(f), E, Priority::Meta);
        }
        assert_eq!(c.s3fifo_place(20, 0), Some((S3Queue::Main, 0)));
        assert_eq!(c.meta_usage(), vec![2 * C]);
        c.insert_with(30, 0, Arc::new(30), E, Priority::Low);
        assert_eq!(c.s3fifo_place(30, 0), None, "Low: on no queue");
        // Fill and churn with Normal entries: the Low entry goes first,
        // and not to the ghost; small's evictions do go there.
        let mut first_gone = false;
        for i in 0..40 {
            c.insert_with(2, i, Arc::new(i), E, Priority::Normal);
            check_charges(&c, 20);
            if !first_gone && c.s3fifo_place(2, 0).is_none() {
                first_gone = true;
                assert!(!holds(&c, 30), "Normal (2, 0) evicted before the Low entry");
                assert!(
                    c.s3fifo_ghost_holds(2, 0),
                    "small's eviction of (2, 0) is not in the ghost"
                );
            }
        }
        assert!(first_gone, "(2, 0) outlived 40 Normal inserts");
        assert!(!c.s3fifo_ghost_holds(30, 0), "a Low key went to the ghost");
        assert_eq!(c.protected_usage(), 2 * C);
        assert_eq!(c.meta_usage(), vec![2 * C]);
    }

    /// The access recorder: off by default (nothing recorded), then every
    /// get, insert, erase and mark in order, with the key's shard; taking
    /// the record turns it off.
    #[test]
    fn the_trace_records_gets_inserts_and_marks_in_order() {
        let c: BlockCache<(), Arc<()>> = BlockCache::with_shares(1 << 20, 2, 100, 50);
        let v = Arc::new(());
        assert!(c.get(1, 4).is_none());
        c.insert(1, 4, Arc::clone(&v), 4000);
        assert!(c.trace_take().is_empty());
        c.trace_start();
        assert!(c.get(1, 4).is_some());
        assert!(c.get(1, 8).is_none());
        c.trace_mark();
        c.insert_with(1, 8, Arc::clone(&v), 4000, Priority::Low);
        c.insert(1, 4, Arc::clone(&v), 4000);
        c.insert(1, 12, Arc::clone(&v), 1 << 30);
        c.erase_files(&[1]);
        let t = c.trace_take();
        let kinds: Vec<_> = t.iter().map(|e| e.kind).collect();
        assert_eq!(
            kinds,
            [
                TraceKind::Hit,
                TraceKind::Miss,
                TraceKind::Mark,
                TraceKind::Insert(Priority::Low, InsertOutcome::Admitted(Priority::Low)),
                TraceKind::Insert(Priority::Normal, InsertOutcome::Held),
                TraceKind::Insert(Priority::Normal, InsertOutcome::TooLarge),
                TraceKind::EraseFile,
            ]
        );
        assert_eq!(t[1].shard as usize, c.shard_of(1, 8));
        assert_eq!((t[3].file, t[3].index), (1, 8));
        assert!(c.get(2, 0).is_none());
        assert!(c.trace_take().is_empty());
    }
}
