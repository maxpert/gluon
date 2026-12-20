//! The entry (hot-key) cache: design 04 §4, slice 025.
//!
//! It caches the store's whole answer for a user key: the value, or the
//! fact that the key is absent. In memory only; nothing here is a format.
//!
//! # Shape (§4.2)
//!
//! - **Stripes.** M0's cache is split into stripes by hash (the low bits),
//!   each with its own buckets, ghost set and two byte rings behind a
//!   `RwLock` (§4.4, "Concurrency in the two engines"). The stamp table is
//!   shared and lock-free.
//! - **Buckets** of 16 ways, 128 bytes each: tags, `meta` (frequency bits,
//!   atomic, and the ring bit), checks and slots. The probe is one
//!   `match16_u8` over the tags, then the check lanes of the set bits.
//! - **Rings.** Entries are `align8(32 + klen + vlen)` bytes in ring S
//!   (probation, 10% of the ring bytes) or ring M (main). FIFO eviction
//!   frees contiguous bytes, so the charge is exact and nothing
//!   fragments. An entry that does not fit before the end of its ring
//!   starts at 0, and the bytes it skipped are reclaimed with the tail.
//! - **Ghost set.** 64-byte lines of 31 16-bit fingerprints and a cursor,
//!   stored as low and high byte planes so that one line is probed with
//!   four `match16_u8` passes.
//!
//! # Protocol (§4.4)
//!
//! - [`EntryCache::fill`] is the reader's whole protocol: insert `PENDING`
//!   under the stripe's write lock, run the `FillInserted` hook, load the
//!   stamp, then go `LIVE` or `DEAD`, all under that lock (M0 holds it from
//!   the insert to the end of step 3).
//! - [`EntryCache::stamp`] and [`EntryCache::kill`] are the writer's steps
//!   1 and 2 for one key; the `Db` stores every stamp of a batch, then
//!   kills every key, then publishes.
//! - A hit ([`EntryCache::get`]) takes the read lock, copies the value out
//!   and raises the entry's frequency bits; it writes nothing else.
//!
//! # Interface notes
//!
//! - `hash` arguments are the `get`'s one hash, `key::key_hash(key)`
//!   (XXH3-64 with `SEED_TABLE`, §4.1). The unit API takes it as an
//!   argument so tests can place keys in one bucket on purpose.
//! - [`Hook`] and [`Point`] are the test seam of §4.8, installed with
//!   [`EntryCache::set_hook`] (`Db::set_entry_cache_hook`).
//!
//! # Decisions the design leaves open (see the slice report)
//!
//! - The stripe of a hash is its low bits; the bucket its multiply-high;
//!   the ghost line the multiply-high too. A fingerprint is bits 17-31
//!   of the hash (0 maps to 1, as 0 marks an empty lane) and, in its bit
//!   15, its origin: set for an absent first miss (B2), clear for a
//!   probation eviction (slice 051 review ruling).
//! - A ghost hit removes the fingerprint. Probation evictions and absent
//!   first misses (B2) enter the ghost set; an entry evicted from ring M,
//!   borrowed or not, does not.
//! - Slice 051 (§4.5 amendments of 2026-12-14):
//!   - **Borrow (A).** A fill goes to M when it is a ghost hit, or when S
//!     cannot place it without evicting and M can place it without
//!     evicting (`ByteRing::place`: contiguous free bytes, so a wrap gap
//!     can send a fill to S while M still has scattered room). A borrowed
//!     entry enters M at frequency 0 and is not counted in `ghost_hits`.
//!     The borrow is checked after the ghost set (a ghost hit consumes its
//!     fingerprint either way).
//!   - **Absent on ghost (B2).** Every `None` answer (no version or a
//!     tombstone) whose fingerprint is not in the ghost set records the
//!     fingerprint and returns [`Fill::Ghosted`], under the stripe's write
//!     lock, before any way is chosen: it links, evicts and counts nothing
//!     (no [`Stats`] field moves). The key's next miss is a ghost hit and
//!     fills into M. A ghost-hit absent fill that finds its bucket full of
//!     M entries is dropped and leaves its fingerprint in place.
//!   - **Origin (review ruling).** An absent fill is a ghost hit on a
//!     fingerprint of either origin (an untagged one is taken first). A
//!     value fill is a ghost hit only on an untagged one (a probation
//!     eviction); an absent-tagged one is removed, and the value goes to
//!     S (or borrows M) with no ghost hit counted, so a check-then-insert
//!     (`get` absent, `put`, `get`) does not skip probation.
//! - An entry promoted from S to M restarts at frequency 0 (ruling 9).
//! - A fill whose entry is larger than ring S (it cannot pass probation)
//!   is [`Fill::TooLarge`] (ruling 6).
//! - The M ring walk moves at most [`MAX_MOVES`] entries per allocation;
//!   past that it evicts the tail entry whatever its frequency, so one
//!   fill's work stays bounded.
//! - When a bucket is full, a fill replaces the key's own older entry if
//!   it has one, else the probation entry of lowest frequency.
//! - A fill that goes live unlinks any older entry for its key; a killed
//!   fill leaves it in place.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use gluon_simd::Kernels;

use crate::error::{Error, Result};
use crate::key::Seq;

/// Ways per bucket (§4.2).
pub const WAYS: usize = 16;
/// Bytes per bucket, and its alignment (§4.2).
pub const BUCKET_BYTES: u64 = 128;
/// Bytes of an entry's header before the key (§4.2).
pub const ENTRY_HEADER_BYTES: u64 = 32;
/// Slots in the stamp table, `M = 2^16` (§4.2).
pub const STAMP_SLOTS: usize = 1 << 16;
/// Bytes of the stamp table: `M` atomic `u64` (§4.6: 512 KiB).
pub const STAMP_TABLE_BYTES: u64 = (STAMP_SLOTS as u64) * 8;
/// The smallest share when the cache is on (§4.6).
pub const MIN_SHARE_BYTES: u64 = 4 << 20;
/// The largest share, in percent of the cache pool (§4.6).
pub const MAX_SHARE_PERCENT: u8 = 50;
/// The default `entry_cache_max_entry_bytes` (§4.2, §7): a quarter page.
pub const DEFAULT_MAX_ENTRY_BYTES: u32 = 1024;
/// Frequency saturates here (§4.5).
pub const MAX_FREQ: u8 = 3;
/// Bytes per ghost-set line (§4.5).
pub const GHOST_LINE_BYTES: u64 = 64;
/// Fingerprints per ghost-set line; the 32nd lane holds the cursor.
const GHOST_LANES: usize = 31;
/// The most entries one allocation in ring M moves from its tail to its
/// head before it evicts the tail whatever its frequency.
pub const MAX_MOVES: usize = 256;

const _: () = assert!(size_of::<Bucket>() == BUCKET_BYTES as usize);
const _: () = assert!(align_of::<Bucket>() == BUCKET_BYTES as usize);
const _: () = assert!(size_of::<GhostLine>() == GHOST_LINE_BYTES as usize);

// Entry states (§4.2), in the header's `state` byte.
const PENDING: u8 = 1;
const LIVE: u8 = 2;
const DEAD: u8 = 3;
// Entry kinds.
const KIND_VALUE: u8 = 1;
const KIND_ABSENT: u8 = 2;
// `meta` bits.
const META_FREQ: u8 = 0b011;
const META_M: u8 = 0b100;

/// The bucket tag of `hash`: `1 + (hash >> 56) mod 255`; never 0, which
/// marks an empty way (§4.2).
#[inline]
pub fn tag_of(hash: u64) -> u8 {
    (1 + (hash >> 56) % 255) as u8
}

/// The bucket check of `hash`: bits 32-47 (§4.2).
#[inline]
pub fn check_of(hash: u64) -> u16 {
    (hash >> 32) as u16
}

/// The bucket of `hash` among `buckets`: `(hash × buckets) >> 64`, a
/// multiply-high (§4.2).
#[inline]
pub fn bucket_of(hash: u64, buckets: u64) -> u64 {
    ((u128::from(hash) * u128::from(buckets)) >> 64) as u64
}

/// The stamp-table slot of `hash`: `(hash >> 16) mod M` (§4.2).
#[inline]
pub fn stamp_slot(hash: u64) -> usize {
    ((hash >> 16) % STAMP_SLOTS as u64) as usize
}

/// Bytes an entry occupies in its ring: `align8(32 + klen + vlen)` (§4.2).
/// An `Absent` entry has `vlen = 0`.
#[inline]
pub fn entry_bytes(klen: usize, vlen: usize) -> u64 {
    (ENTRY_HEADER_BYTES + klen as u64 + vlen as u64 + 7) & !7
}

/// The ways of one bucket whose tag and check both match `hash`'s: the
/// SIMD probe of §4.2 (`match16_u8` over the tags, then the check lanes
/// of the set bits), with `k`'s kernels. Bit `i` set means way `i`.
#[inline]
pub fn probe_mask(k: &Kernels, tags: &[u8; WAYS], checks: &[u16; WAYS], hash: u64) -> u16 {
    let mut m = k.match16_u8(tags, tag_of(hash));
    let c = check_of(hash);
    let mut out = 0u16;
    while m != 0 {
        let i = m.trailing_zeros() as usize;
        m &= m - 1;
        if checks[i] == c {
            out |= 1 << i;
        }
    }
    out
}

/// The scalar oracle of [`probe_mask`]: a loop over the 16 ways.
pub fn probe_mask_scalar(tags: &[u8; WAYS], checks: &[u16; WAYS], hash: u64) -> u16 {
    let (t, c) = (tag_of(hash), check_of(hash));
    let mut out = 0u16;
    for i in 0..WAYS {
        if tags[i] == t && checks[i] == c {
            out |= 1 << i;
        }
    }
    out
}

/// An entry's state (§4.2). `DEAD` entries are unlinked from their bucket,
/// so a probe or a peek never returns one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Pending,
    Live,
}

/// Which ring an entry is in (§4.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ring {
    /// Probation.
    S,
    /// Main.
    M,
}

/// An entry as [`EntryCache::peek`] sees it, without counting a hit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryView {
    pub state: State,
    /// `Some(value)` for a `Value` entry, `None` for an `Absent` one.
    pub value: Option<Vec<u8>>,
    /// The read sequence at which the filling `get` resolved.
    pub as_of: Seq,
    /// The sequence of the version found; a tombstone's; 0 if none.
    pub vseq: Seq,
    pub ring: Ring,
    /// The frequency bits, 0 to [`MAX_FREQ`].
    pub freq: u8,
}

/// What [`EntryCache::fill`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fill {
    /// The entry is `LIVE`.
    Live,
    /// The stamp was above `as_of`, or a writer killed it while `PENDING`:
    /// the entry is `DEAD` and was never `LIVE`.
    Killed,
    /// The bucket's 16 ways were all live and all in ring M (§4.5).
    Dropped,
    /// `entry_bytes(klen, vlen)` is above `max_entry_bytes` (§4.2), the
    /// key is longer than a `u16` can say, or the entry is larger than
    /// ring S, so it could never pass probation (ruling 6).
    TooLarge,
    /// An absent answer's first miss (§4.5 amendment of 2026-12-14, B2):
    /// only the key's ghost fingerprint was recorded; nothing was linked
    /// and nothing evicted. The key's next miss, a ghost hit, fills it
    /// into ring M.
    Ghosted,
}

/// How the share is split (§4.6). Totals over every stripe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub stripes: u32,
    pub stamp_bytes: u64,
    pub buckets: u64,
    pub bucket_bytes: u64,
    pub ghost_bytes: u64,
    pub ring_s_bytes: u64,
    pub ring_m_bytes: u64,
}

impl Layout {
    /// Everything the layout allocates.
    pub fn total(&self) -> u64 {
        self.stamp_bytes
            + self.bucket_bytes
            + self.ghost_bytes
            + self.ring_s_bytes
            + self.ring_m_bytes
    }
}

/// Counters and the charge. None of them is touched by a hit (§4.4: a hit
/// writes nothing but the frequency bits).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    /// `block_cache_bytes × share / 100`, or the unit constructor's share.
    pub share_bytes: u64,
    /// Heap bytes the cache holds: every allocation it made, live.
    pub allocated_bytes: u64,
    /// Entries linked in buckets (`PENDING` or `LIVE`).
    pub entries: u64,
    /// Fills that ended `LIVE`.
    pub fills: u64,
    /// Fills that ended [`Fill::Killed`].
    pub killed_fills: u64,
    /// Fills that ended [`Fill::Dropped`].
    pub dropped_fills: u64,
    /// Entries a writer's kill set `DEAD` (§4.4 step 2).
    pub kills: u64,
    /// Stamp stores (§4.4 step 1), one per written key.
    pub stamp_stores: u64,
    /// Entries copied from S to M because their frequency was above 0.
    pub promotions: u64,
    /// Fills that went straight to M on a ghost hit.
    pub ghost_hits: u64,
    /// Entries evicted from either ring.
    pub evictions: u64,
}

/// Points on the fill and write paths where the test hook runs (§4.8).
///
/// The hook may block (a test parks the thread there). So no entry cache
/// lock is held at `FillResolved`, `WriteStamped` or `WriteKilled`; at
/// `FillInserted` the stripe's write lock is held (M0 holds it from the
/// insert to the end of step 3, §4.4). The writer holds the writer mutex
/// at its two points, as it does across the whole write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Point {
    /// A filling reader resolved its `get` and is about to insert
    /// `PENDING` (between the get and the insert).
    FillResolved,
    /// A filling reader inserted `PENDING` and is about to load the stamp.
    FillInserted,
    /// The writer stored the stamps of its batch (§4.4 step 1) and is
    /// about to kill (step 2). Reached only with the cache on.
    WriteStamped,
    /// The writer finished the kill step, probing or not, and is about to
    /// publish (step 3). Reached only with the cache on.
    WriteKilled,
    /// Slice 048a (review R1): a compaction found its inputs not
    /// unreferenced (a long-lived pin was live at its first load of the
    /// pin count, or the store is poisoned or stopping) and is about to
    /// decide whether to defer their deletion. Reached only with the cache
    /// on, on the thread that runs the compaction.
    CompactionPinsChecked,
    /// Slice 060 (§4.2.3, a hook point for the stalled reader): a `get`
    /// with the cache on loaded its read sequence `S` (after `Core::pin`)
    /// and is about to probe the cache. Reached by every cached `get`, on
    /// its own thread, in every build.
    ///
    /// Red-commit stub: declared, never reached.
    GetSeqLoaded,
    /// Canary builds only: a `get` with `Canary::ProbeBeforeLoad` planted
    /// probed the cache and is about to load `S`.
    #[cfg(gluon_canary)]
    CanaryProbed,
    /// Canary builds only: a writer with `Canary::PublishBeforeKill`
    /// planted published its batch and is about to kill (then it reaches
    /// `WriteKilled`).
    #[cfg(gluon_canary)]
    CanaryPublished,
    /// Canary builds only: a `get` with the cache on loaded the current
    /// version and is about to load `S` (between `Core::pin`'s two
    /// loads). Reached only on a thread that opted in with
    /// [`canary::stop_at_pin`], so the hook schedules of other tests do
    /// not see it.
    #[cfg(gluon_canary)]
    CanaryPinned,
    /// Canary builds only: a `get` with the cache on loaded `S` and is
    /// about to probe. Reached only on a thread that opted in with
    /// [`canary::stop_at_pin`], as [`Point::CanaryPinned`] is.
    #[cfg(gluon_canary)]
    CanarySeqLoaded,
    /// Canary builds only: a fill loaded the stamp and is about to decide
    /// `LIVE` or `DEAD`, its entry `PENDING` and the stripe's write lock
    /// held. Reached only on a thread that opted in with
    /// [`canary::stop_at_stamp`].
    #[cfg(gluon_canary)]
    CanaryStampLoaded,
}

/// The test hook: called on the thread at each [`Point`] it reaches.
pub type Hook = Arc<dyn Fn(Point) + Send + Sync>;

// ---------------------------------------------------------------------------
// Canaries

/// Planted bugs for the canary tests (design 04 §4.8, ruling 1), compiled
/// only with `RUSTFLAGS='--cfg gluon_canary'`, as `page::canary`. A planted
/// bug applies to the calling thread only: plant the writer's bugs on the
/// writing thread and the reader's on the reading thread.
#[cfg(gluon_canary)]
#[doc(hidden)]
pub mod canary {
    use std::cell::Cell;

    /// One planted bug of §4.8's canary list.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Canary {
        /// A fill inserts its entry `LIVE`, releases the stripe lock, runs
        /// the `FillInserted` hook, and only then checks the stamp and
        /// kills its entry (HC §3.3's protocol, without `PENDING`).
        LiveInsert,
        /// The writer skips the stamp stores when the cache holds no entry.
        SkipStampWhenEmpty,
        /// The writer publishes its batch before the kill step.
        PublishBeforeKill,
        /// A `get` probes the cache before it loads `S`, and checks the
        /// entry it copied against the `S` it loads after.
        ProbeBeforeLoad,
        /// A snapshot read (`Db::get_at`) fills, with the latest sequence
        /// as `as_of`, as a shared fill path that does not know the read
        /// was a snapshot's would.
        FillFromSnapshot,
        /// A fill raises its stripe's linked count after its stamp load
        /// (after `Point::CanaryStampLoaded`), not before it: a writer
        /// that stores the stamp in between can find the stripe empty and
        /// skip the kill (§4.4).
        LinkAfterStamp,
        /// Slice 051 (§4.5 amendment, A): a fill never borrows ring M's
        /// free bytes; only a ghost hit goes to M (the rule before slice
        /// 051). Must fail `entry_cache_policy`'s tests 1 and 4.
        NoBorrow,
        /// Slice 051 (§4.5 amendment, B2): an absent key's first miss
        /// fills an `Absent` entry in ring S (the rule before slice 051).
        /// Must fail `entry_cache_policy`'s test 6.
        FillAbsentOnFirstMiss,
        /// Slice 051 (B1): the default filter density, the one
        /// `Table2Options::default()` gives and so every table a flush or
        /// compaction writes, is 10,000 millibits per key (the value
        /// before slice 051). Must fail `filter_density`'s test 5.
        Density10Bits,
        /// Slice 051 review: a value fill that finds a fingerprint an
        /// absent first miss stored is a ghost hit and goes to M (the
        /// fingerprint's origin is ignored). Must fail
        /// `entry_cache_policy`'s
        /// `a_value_fill_after_an_absent_miss_goes_to_probation`.
        AbsentGhostPassesValue,
        /// Slice 060 (§2.2 row 2, §4.5): a fill whose found version has
        /// seq 0 (zeroed at the bottom) keeps `vseq = 0` instead of
        /// `vseq = as_of`. Planted on the filling (reading) thread. Must
        /// fail `seq0_race` 4.2.3 and `seq0_compaction` 4.1.7.
        Seq0FillsZero,
    }

    thread_local! {
        static PLANTED: Cell<Option<Canary>> = const { Cell::new(None) };
        static STOP_AT_PIN: Cell<bool> = const { Cell::new(false) };
        static STOP_AT_STAMP: Cell<bool> = const { Cell::new(false) };
    }

    /// Makes this thread's fills run the hook at
    /// `Point::CanaryStampLoaded`. Not a planted bug: the engine is
    /// unchanged.
    pub fn stop_at_stamp(on: bool) {
        STOP_AT_STAMP.with(|p| p.set(on));
    }

    /// Whether this thread opted in with [`stop_at_stamp`].
    pub fn stops_at_stamp() -> bool {
        STOP_AT_STAMP.with(|p| p.get())
    }

    /// Makes this thread's cached `get`s run the hook at
    /// `Point::CanaryPinned`, between the version load and the `S` load.
    /// Not a planted bug: the engine is unchanged.
    pub fn stop_at_pin(on: bool) {
        STOP_AT_PIN.with(|p| p.set(on));
    }

    /// Whether this thread opted in with [`stop_at_pin`].
    pub fn stops_at_pin() -> bool {
        STOP_AT_PIN.with(|p| p.get())
    }

    /// Plants `c` on this thread (`None` clears it).
    pub fn plant(c: Option<Canary>) {
        PLANTED.with(|p| p.set(c));
    }

    /// The bug planted on this thread.
    pub fn planted() -> Option<Canary> {
        PLANTED.with(|p| p.get())
    }
}

/// Without `--cfg gluon_canary` nothing is ever planted, and every check
/// folds to `false`.
#[cfg(not(gluon_canary))]
mod canary {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Canary {
        LiveInsert,
        SkipStampWhenEmpty,
        PublishBeforeKill,
        ProbeBeforeLoad,
        FillFromSnapshot,
        LinkAfterStamp,
        NoBorrow,
        FillAbsentOnFirstMiss,
        Density10Bits,
        AbsentGhostPassesValue,
        // Slice 060 (red-commit stub; the implementation plants it).
        #[allow(dead_code)]
        Seq0FillsZero,
    }

    #[inline(always)]
    pub(crate) fn planted() -> Option<Canary> {
        None
    }
}

#[cfg(gluon_canary)]
#[doc(hidden)]
pub use canary::Canary;
#[cfg(not(gluon_canary))]
pub(crate) use canary::Canary;

/// Whether the canary bug `c` is planted on this thread.
#[inline(always)]
pub(crate) fn planted(c: Canary) -> bool {
    canary::planted() == Some(c)
}

// ---------------------------------------------------------------------------
// Structures

/// One bucket (§4.2). `tag`, `check` and `slot` change only under the
/// stripe's write lock; `meta`'s frequency bits are raised by hits under
/// the read lock, its ring bit changes only under the write lock.
#[repr(C, align(128))]
struct Bucket {
    tag: [u8; WAYS],
    meta: [AtomicU8; WAYS],
    check: [u16; WAYS],
    slot: [u32; WAYS],
}

impl Bucket {
    fn empty() -> Bucket {
        Bucket {
            tag: [0; WAYS],
            meta: [const { AtomicU8::new(0) }; WAYS],
            check: [0; WAYS],
            slot: [0; WAYS],
        }
    }

    /// The first empty way.
    fn free_way(&self) -> Option<usize> {
        self.tag.iter().position(|&t| t == 0)
    }
}

/// One ghost-set line (§4.5): 31 fingerprints in two byte planes, `lo`
/// and `hi`, lanes 0..31; lane 31 of `lo` holds the FIFO cursor.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct GhostLine {
    lo: [[u8; 16]; 2],
    hi: [[u8; 16]; 2],
}

impl GhostLine {
    const EMPTY: GhostLine = GhostLine {
        lo: [[0; 16]; 2],
        hi: [[0; 16]; 2],
    };

    fn lane(&self, i: usize) -> u16 {
        u16::from_le_bytes([self.lo[i / 16][i % 16], self.hi[i / 16][i % 16]])
    }

    fn set_lane(&mut self, i: usize, fp: u16) {
        let [lo, hi] = fp.to_le_bytes();
        self.lo[i / 16][i % 16] = lo;
        self.hi[i / 16][i % 16] = hi;
    }

    fn cursor(&self) -> usize {
        usize::from(self.lo[1][15]) % GHOST_LANES
    }

    fn set_cursor(&mut self, c: usize) {
        self.lo[1][15] = (c % GHOST_LANES) as u8;
    }
}

/// The origin bit of a fingerprint: set when an absent first miss (B2)
/// stored it, clear when a probation eviction did.
const GHOST_ABSENT: u16 = 1 << 15;

/// The ghost fingerprint of `hash` without its origin bit: bits 17-31,
/// with 0 (an empty lane) mapped to 1.
#[inline]
fn ghost_fp(hash: u64) -> u16 {
    match (hash >> 17) as u16 & !GHOST_ABSENT {
        0 => 1,
        f => f,
    }
}

/// The lanes of `line` holding `fp` (never lane 31, the cursor): one SIMD
/// equality pass, four `match16_u8` over the byte planes.
#[inline]
fn ghost_mask(k: &Kernels, line: &GhostLine, fp: u16) -> u32 {
    let [lo, hi] = fp.to_le_bytes();
    let a = k.match16_u8(&line.lo[0], lo) & k.match16_u8(&line.hi[0], hi);
    let b = k.match16_u8(&line.lo[1], lo) & k.match16_u8(&line.hi[1], hi) & 0x7FFF;
    u32::from(a) | u32::from(b) << 16
}

/// The scalar oracle of [`ghost_mask`].
fn ghost_mask_scalar(line: &GhostLine, fp: u16) -> u32 {
    let mut m = 0u32;
    for i in 0..GHOST_LANES {
        if line.lane(i) == fp {
            m |= 1 << i;
        }
    }
    m
}

/// No skipped bytes at the end of a ring.
const NO_GAP: usize = usize::MAX;

/// A byte ring of entries (§4.2): FIFO, entries contiguous, 8-byte
/// granular. `used` counts the bytes from `tail` to `head`, with the bytes
/// skipped at the end when an entry wrapped to 0 (`gap..cap`).
struct ByteRing {
    buf: Box<[u8]>,
    head: usize,
    tail: usize,
    used: usize,
    gap: usize,
}

impl ByteRing {
    fn new(bytes: usize) -> ByteRing {
        ByteRing {
            buf: vec![0u8; bytes].into_boxed_slice(),
            head: 0,
            tail: 0,
            used: 0,
            gap: NO_GAP,
        }
    }

    fn cap(&self) -> usize {
        self.buf.len()
    }

    /// Where `n` bytes would go at the head, if they fit without evicting.
    fn place(&self, n: usize) -> Option<usize> {
        let cap = self.cap();
        if self.used == 0 {
            return (n <= cap).then_some(0);
        }
        if self.head == self.tail {
            return None;
        }
        if self.head > self.tail {
            if n <= cap - self.head {
                Some(self.head)
            } else if n <= self.tail {
                Some(0)
            } else {
                None
            }
        } else {
            (n <= self.tail - self.head).then_some(self.head)
        }
    }

    /// Takes `n` bytes at `at`, which [`ByteRing::place`] returned.
    fn push(&mut self, at: usize, n: usize) -> usize {
        if self.used == 0 {
            self.head = 0;
            self.tail = 0;
            self.gap = NO_GAP;
        } else if at != self.head {
            // Wrapped to 0: the end of the ring is skipped.
            self.gap = self.head;
            self.used += self.cap() - self.head;
        }
        self.head = at + n;
        self.used += n;
        if self.head == self.cap() {
            self.head = 0;
        }
        at
    }

    /// Drops the oldest entry, `n` bytes at the tail.
    fn pop(&mut self, n: usize) {
        self.tail += n;
        self.used -= n;
        if self.tail == self.gap {
            self.used -= self.cap() - self.gap;
            self.tail = 0;
            self.gap = NO_GAP;
        } else if self.tail == self.cap() {
            self.tail = 0;
        }
        if self.used == 0 {
            self.head = 0;
            self.tail = 0;
            self.gap = NO_GAP;
        }
    }
}

/// An entry's header (§4.2).
#[derive(Debug, Clone, Copy)]
struct Header {
    hash: u64,
    as_of: Seq,
    vseq: Seq,
    vlen: u32,
    klen: u16,
    kind: u8,
    state: u8,
}

impl Header {
    fn bytes(&self) -> usize {
        entry_bytes(usize::from(self.klen), self.vlen as usize) as usize
    }

    /// Whether a reader at `s` may use the entry (§4.3).
    fn usable(&self, s: Seq) -> bool {
        s >= self.as_of || (self.vseq <= s && s < self.as_of)
    }
}

fn le64(b: &[u8], at: usize) -> u64 {
    let mut x = [0u8; 8];
    x.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(x)
}

fn header(buf: &[u8], at: usize) -> Header {
    let mut v = [0u8; 4];
    v.copy_from_slice(&buf[at + 24..at + 28]);
    Header {
        hash: le64(buf, at),
        as_of: le64(buf, at + 8),
        vseq: le64(buf, at + 16),
        vlen: u32::from_le_bytes(v),
        klen: u16::from_le_bytes([buf[at + 28], buf[at + 29]]),
        kind: buf[at + 30],
        state: buf[at + 31],
    }
}

/// Writes an entry at `at` (its bytes were allocated).
fn write_entry(buf: &mut [u8], at: usize, h: &Header, key: &[u8], value: &[u8]) {
    buf[at..at + 8].copy_from_slice(&h.hash.to_le_bytes());
    buf[at + 8..at + 16].copy_from_slice(&h.as_of.to_le_bytes());
    buf[at + 16..at + 24].copy_from_slice(&h.vseq.to_le_bytes());
    buf[at + 24..at + 28].copy_from_slice(&h.vlen.to_le_bytes());
    buf[at + 28..at + 30].copy_from_slice(&h.klen.to_le_bytes());
    buf[at + 30] = h.kind;
    buf[at + 31] = h.state;
    let k = at + ENTRY_HEADER_BYTES as usize;
    buf[k..k + key.len()].copy_from_slice(key);
    buf[k + key.len()..k + key.len() + value.len()].copy_from_slice(value);
}

/// Per-stripe counters, under the stripe's write lock.
#[derive(Debug, Default, Clone, Copy)]
struct Counters {
    fills: u64,
    killed_fills: u64,
    dropped_fills: u64,
    kills: u64,
    promotions: u64,
    ghost_hits: u64,
    evictions: u64,
}

/// One stripe: its buckets, ghost set and rings.
struct Stripe {
    buckets: Box<[Bucket]>,
    ghost: Box<[GhostLine]>,
    s: ByteRing,
    m: ByteRing,
    c: Counters,
}

/// A stripe and its count of linked entries, which the writer reads with
/// no lock to skip the kill probe of an empty stripe (§4.4 step 2).
#[repr(align(128))]
struct StripeSlot {
    /// Entries linked in the stripe's buckets, `PENDING` ones included.
    /// Changed only under the write lock, `SeqCst`: a fill's increment
    /// precedes its stamp load, a writer's stamp store precedes its load
    /// of this count, so one of the two sees the other.
    linked: AtomicU64,
    lock: RwLock<Stripe>,
}

/// Where an entry is linked: bucket and way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Way {
    bucket: usize,
    way: usize,
}

impl Stripe {
    fn ring(&self, m: bool) -> &ByteRing {
        if m { &self.m } else { &self.s }
    }

    fn ring_mut(&mut self, m: bool) -> &mut ByteRing {
        if m { &mut self.m } else { &mut self.s }
    }

    fn bucket_index(&self, hash: u64) -> usize {
        bucket_of(hash, self.buckets.len() as u64) as usize
    }

    /// The ring and offset of the entry linked at `w`.
    fn loc(&self, w: Way) -> (bool, usize) {
        let b = &self.buckets[w.bucket];
        let m = b.meta[w.way].load(Ordering::Relaxed) & META_M != 0;
        (m, b.slot[w.way] as usize * 8)
    }

    /// The linked entries of `key`, `PENDING` or `LIVE`, from way `from`
    /// on: the first one, if any.
    fn find_from(&self, k: &Kernels, hash: u64, key: &[u8], from: usize) -> Option<Way> {
        let bi = self.bucket_index(hash);
        let b = &self.buckets[bi];
        let mut mask = probe_mask(k, &b.tag, &b.check, hash) & (u16::MAX << from.min(15));
        if from >= WAYS {
            mask = 0;
        }
        while mask != 0 {
            let way = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let w = Way { bucket: bi, way };
            let (m, off) = self.loc(w);
            let buf = &self.ring(m).buf;
            let h = header(buf, off);
            if h.hash != hash || usize::from(h.klen) != key.len() || h.state == DEAD {
                continue;
            }
            let ks = off + ENTRY_HEADER_BYTES as usize;
            let ek = &buf[ks..ks + key.len()];
            if k.mismatch(ek, key) == key.len() {
                return Some(w);
            }
        }
        None
    }

    fn find(&self, k: &Kernels, hash: u64, key: &[u8]) -> Option<Way> {
        self.find_from(k, hash, key, 0)
    }

    /// The way linking the entry at `off` of ring `m`, whose hash is `hash`.
    fn way_of(&self, hash: u64, m: bool, off: usize) -> Option<Way> {
        let bi = self.bucket_index(hash);
        let b = &self.buckets[bi];
        (0..WAYS)
            .find(|&i| {
                b.tag[i] != 0
                    && b.slot[i] as usize * 8 == off
                    && (b.meta[i].load(Ordering::Relaxed) & META_M != 0) == m
            })
            .map(|way| Way { bucket: bi, way })
    }

    /// Sets the entry at `w` `DEAD` and unlinks it.
    fn unlink(&mut self, w: Way, linked: &AtomicU64) {
        let (m, off) = self.loc(w);
        self.ring_mut(m).buf[off + 31] = DEAD;
        let b = &mut self.buckets[w.bucket];
        b.tag[w.way] = 0;
        b.check[w.way] = 0;
        b.slot[w.way] = 0;
        *b.meta[w.way].get_mut() = 0;
        linked.fetch_sub(1, Ordering::SeqCst);
    }

    fn ghost_line(&self, hash: u64) -> usize {
        bucket_of(hash, self.ghost.len() as u64) as usize
    }

    /// The lanes of `hash`'s line holding its fingerprint: `(untagged,
    /// absent-tagged)`.
    fn ghost_lanes(&self, k: &Kernels, hash: u64) -> (u32, u32) {
        let line = &self.ghost[self.ghost_line(hash)];
        let fp = ghost_fp(hash);
        (
            ghost_mask(k, line, fp),
            ghost_mask(k, line, fp | GHOST_ABSENT),
        )
    }

    /// Whether `hash`'s fingerprint, of either origin, is in the ghost
    /// set, leaving it there.
    fn ghost_has(&self, k: &Kernels, hash: u64) -> bool {
        let (u, t) = self.ghost_lanes(k, hash);
        u | t != 0
    }

    /// Whether a fill of `hash` is a ghost hit; a hit removes the
    /// fingerprint it used. An absent fill (`absent`) hits a fingerprint
    /// of either origin, untagged first. A value fill hits only an
    /// untagged one, and removes an absent-tagged one without a hit (the
    /// review ruling; the `AbsentGhostPassesValue` canary lets it hit).
    fn ghost_take_for(&mut self, k: &Kernels, hash: u64, absent: bool) -> bool {
        let (u, t) = self.ghost_lanes(k, hash);
        let pass = absent || planted(Canary::AbsentGhostPassesValue);
        let line = self.ghost_line(hash);
        let line = &mut self.ghost[line];
        if !pass && t != 0 {
            // A stale hint: the key now has a value.
            line.set_lane(t.trailing_zeros() as usize, 0);
        }
        let m = if u != 0 {
            u
        } else if pass {
            t
        } else {
            0
        };
        if m == 0 {
            return false;
        }
        line.set_lane(m.trailing_zeros() as usize, 0);
        true
    }

    /// Whether `hash`'s untagged fingerprint is in the ghost set; a hit
    /// removes it (a value fill's [`Stripe::ghost_take_for`]).
    #[cfg(test)]
    fn ghost_take(&mut self, k: &Kernels, hash: u64) -> bool {
        self.ghost_take_for(k, hash, false)
    }

    /// Stores `hash`'s fingerprint, untagged (a probation eviction).
    fn ghost_put(&mut self, hash: u64) {
        self.ghost_store(ghost_fp(hash), hash);
    }

    /// Stores `hash`'s fingerprint tagged absent (B2's first miss).
    fn ghost_put_absent(&mut self, hash: u64) {
        self.ghost_store(ghost_fp(hash) | GHOST_ABSENT, hash);
    }

    fn ghost_store(&mut self, fp: u16, hash: u64) {
        let li = self.ghost_line(hash);
        let line = &mut self.ghost[li];
        let c = line.cursor();
        line.set_lane(c, fp);
        line.set_cursor(c + 1);
    }

    /// Room for `n` bytes at ring M's head: walks M's tail, moving entries
    /// with frequency above 0 to the head one lower and evicting the rest
    /// (§4.5). `None` only if `n` is above the ring.
    fn alloc_m(&mut self, n: usize, linked: &AtomicU64) -> Option<usize> {
        if n > self.m.cap() {
            return None;
        }
        let mut moves = 0;
        loop {
            if let Some(at) = self.m.place(n) {
                return Some(self.m.push(at, n));
            }
            let off = self.m.tail;
            let h = header(&self.m.buf, off);
            let sz = h.bytes();
            let w = if h.state == DEAD {
                None
            } else {
                self.way_of(h.hash, true, off)
            };
            let Some(w) = w else {
                self.m.pop(sz);
                continue;
            };
            let meta = self.buckets[w.bucket].meta[w.way].load(Ordering::Relaxed);
            let freq = meta & META_FREQ;
            if freq > 0 && moves < MAX_MOVES {
                moves += 1;
                self.m.pop(sz);
                // The bytes just freed hold the entry: it fits at the head.
                match self.m.place(sz) {
                    Some(at) => {
                        let dst = self.m.push(at, sz);
                        self.m.buf.copy_within(off..off + sz, dst);
                        let b = &mut self.buckets[w.bucket];
                        b.slot[w.way] = (dst / 8) as u32;
                        *b.meta[w.way].get_mut() = META_M | (freq - 1);
                    }
                    None => {
                        self.unlink_popped(w, linked);
                    }
                }
            } else {
                self.unlink(w, linked);
                self.m.pop(sz);
                self.c.evictions += 1;
            }
        }
    }

    /// Unlinks way `w` whose entry was already popped from its ring.
    fn unlink_popped(&mut self, w: Way, linked: &AtomicU64) {
        let b = &mut self.buckets[w.bucket];
        b.tag[w.way] = 0;
        b.check[w.way] = 0;
        b.slot[w.way] = 0;
        *b.meta[w.way].get_mut() = 0;
        linked.fetch_sub(1, Ordering::SeqCst);
        self.c.evictions += 1;
    }

    /// Room for `n` bytes at ring S's head: walks S's tail, copying entries
    /// with frequency above 0 to M's head and evicting the rest into the
    /// ghost set (§4.5). `None` only if `n` is above the ring.
    fn alloc_s(&mut self, n: usize, linked: &AtomicU64) -> Option<usize> {
        if n > self.s.cap() {
            return None;
        }
        loop {
            if let Some(at) = self.s.place(n) {
                return Some(self.s.push(at, n));
            }
            let off = self.s.tail;
            let h = header(&self.s.buf, off);
            let sz = h.bytes();
            let w = if h.state == DEAD {
                None
            } else {
                self.way_of(h.hash, false, off)
            };
            if let Some(w) = w {
                let meta = self.buckets[w.bucket].meta[w.way].load(Ordering::Relaxed);
                if meta & META_FREQ > 0 {
                    match self.alloc_m(sz, linked) {
                        Some(dst) => {
                            self.m.buf[dst..dst + sz].copy_from_slice(&self.s.buf[off..off + sz]);
                            let b = &mut self.buckets[w.bucket];
                            b.slot[w.way] = (dst / 8) as u32;
                            // Ruling 9: the frequency restarts at 0 in M.
                            *b.meta[w.way].get_mut() = META_M;
                            self.c.promotions += 1;
                        }
                        None => {
                            self.unlink(w, linked);
                            self.c.evictions += 1;
                        }
                    }
                } else {
                    self.unlink(w, linked);
                    self.ghost_put(h.hash);
                    self.c.evictions += 1;
                }
            }
            self.s.pop(sz);
        }
    }
}

/// The per-stripe sizes of a share (§4.6).
#[derive(Debug, Clone, Copy)]
struct Plan {
    buckets: u64,
    ghost_lines: u64,
    ring_s: u64,
    ring_m: u64,
}

/// Splits `share` over `stripes` (§4.6): the stamp table, then 1/8 of the
/// share for buckets, then per stripe its slot, the ghost set (1/128 of
/// the ring bytes) and the rings (S 10%, M the rest).
fn plan(share: u64, stripes: u32) -> Result<(Layout, Plan, u64)> {
    let bad = |m: String| Err(Error::InvalidArgument(m));
    if share < MIN_SHARE_BYTES {
        return bad(format!(
            "entry cache share {share} B below the minimum {MIN_SHARE_BYTES} B (4 MiB)"
        ));
    }
    if stripes == 0 || !stripes.is_power_of_two() {
        return bad(format!("entry cache stripes {stripes}: not a power of two"));
    }
    let n = u64::from(stripes);
    let buckets = share / 8 / n / BUCKET_BYTES;
    if buckets == 0 {
        return bad(format!(
            "entry cache share {share} B too small for {stripes} stripes"
        ));
    }
    let slots = n * size_of::<StripeSlot>() as u64;
    let Some(rest) = share
        .checked_sub(STAMP_TABLE_BYTES + n * buckets * BUCKET_BYTES)
        .and_then(|r| r.checked_sub(slots))
    else {
        return bad(format!(
            "entry cache share {share} B too small for {stripes} stripes"
        ));
    };
    let r = rest / n;
    let ghost_lines = (r / (129 * GHOST_LINE_BYTES)).max(1);
    let Some(rings) = r.checked_sub(ghost_lines * GHOST_LINE_BYTES) else {
        return bad(format!("entry cache share {share} B leaves no ring"));
    };
    let rings = rings & !7;
    let ring_s = (rings / 10) & !7;
    let ring_m = rings - ring_s;
    // Slots name offsets in units of 8 bytes as a u32.
    if ring_s < 64 || ring_m / 8 > u64::from(u32::MAX) || usize::try_from(ring_m).is_err() {
        return bad(format!(
            "entry cache share {share} B over {stripes} stripes: rings of {ring_m} B"
        ));
    }
    let p = Plan {
        buckets,
        ghost_lines,
        ring_s,
        ring_m,
    };
    let layout = Layout {
        stripes,
        stamp_bytes: STAMP_TABLE_BYTES,
        buckets: n * buckets,
        bucket_bytes: n * buckets * BUCKET_BYTES,
        ghost_bytes: n * ghost_lines * GHOST_LINE_BYTES,
        ring_s_bytes: n * ring_s,
        ring_m_bytes: n * ring_m,
    };
    let allocated = layout.total() + slots;
    Ok((layout, p, allocated))
}

/// One entry cache: buckets, rings, ghost set and stamp table, all inside
/// its share (§4.2, §4.6). `Send + Sync`.
///
/// `repr(C)` (slice 049d, speed proof P1): the fields every probe reads
/// come first, together, so a probe touches one line of the struct.
#[repr(C)]
pub struct EntryCache {
    stripes: Box<[StripeSlot]>,
    stripe_mask: u64,
    kernels: &'static Kernels,
    /// Slice 049d (design 05 §4.2): the largest sequence of the last range
    /// delete, stored before it is published. An entry filled before it
    /// (`as_of < range_epoch`) is not used, and a fill below it dies.
    /// Beside the fields every probe reads (speed proof, P1): only range
    /// deletes write it, so the line stays shared in every reader's cache
    /// and the probe's load costs no extra line.
    range_epoch: AtomicU64,
    stamps: Box<[AtomicU64]>,
    max_entry_bytes: u32,
    /// Ring S's bytes per stripe: the largest entry that can pass
    /// probation.
    ring_s_cap: u64,
    share: u64,
    layout: Layout,
    allocated: u64,
    hooked: AtomicBool,
    hook: Mutex<Option<Hook>>,
    /// Written by every stamp store: last, away from the probe's fields.
    stamp_stores: AtomicU64,
}

impl std::fmt::Debug for EntryCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EntryCache")
            .field("layout", &self.layout)
            .field("max_entry_bytes", &self.max_entry_bytes)
            .finish_non_exhaustive()
    }
}

fn read(s: &StripeSlot) -> RwLockReadGuard<'_, Stripe> {
    s.lock.read().unwrap_or_else(PoisonError::into_inner)
}

fn write(s: &StripeSlot) -> RwLockWriteGuard<'_, Stripe> {
    s.lock.write().unwrap_or_else(PoisonError::into_inner)
}

/// The stripe count [`EntryCache::new`] uses for `share_bytes`: the block
/// cache's rule (`cache::shard_count`) over the machine's cores.
fn default_stripes(share_bytes: u64) -> u32 {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    crate::cache::shard_count(cores, share_bytes) as u32
}

/// Checks that [`EntryCache::new`] accepts `share_bytes`, allocating
/// nothing: `Options::check` calls it, so a bad share is refused before
/// open does any work.
pub(crate) fn check_share(share_bytes: u64) -> Result<()> {
    plan(share_bytes, default_stripes(share_bytes)).map(|_| ())
}

/// [`EntryCache::get`]'s miss for an entry filled before the last range
/// delete (design 05 §4.2). Rare, and `#[cold]` says so (slice 049d, speed
/// proof P1): as a plain `return None` the extra branch halved the hit
/// path's static frequency, and LLVM then left the hit's
/// `RawVecInner::try_allocate_in` (the `to_vec`) and the stripe's
/// `RwLockReadGuard` drop out of line in `Db::get`, two calls per hit that
/// `main` inlines. `inline(never)` keeps the call, and so the hint, until
/// the branch weights are set. (`std::hint::cold_path` needs Rust 1.95;
/// the MSRV is 1.91.)
#[cold]
#[inline(never)]
fn refused_by_epoch() -> Option<Option<Vec<u8>>> {
    None
}

impl EntryCache {
    /// A cache of `share_bytes`, striped by the block cache's rule (cores
    /// and capacity, `cache::shard_count`). Below [`MIN_SHARE_BYTES`] is
    /// `InvalidArgument`.
    pub fn new(share_bytes: u64, max_entry_bytes: u32) -> Result<EntryCache> {
        Self::with_stripes(share_bytes, max_entry_bytes, default_stripes(share_bytes))
    }

    /// As [`EntryCache::new`] with `stripes` stripes (a power of two).
    pub fn with_stripes(
        share_bytes: u64,
        max_entry_bytes: u32,
        stripes: u32,
    ) -> Result<EntryCache> {
        let (layout, p, allocated) = plan(share_bytes, stripes)?;
        let stamps: Box<[AtomicU64]> = (0..STAMP_SLOTS).map(|_| AtomicU64::new(0)).collect();
        let slots: Box<[StripeSlot]> = (0..stripes)
            .map(|_| StripeSlot {
                linked: AtomicU64::new(0),
                lock: RwLock::new(Stripe {
                    buckets: (0..p.buckets).map(|_| Bucket::empty()).collect(),
                    ghost: vec![GhostLine::EMPTY; p.ghost_lines as usize].into_boxed_slice(),
                    s: ByteRing::new(p.ring_s as usize),
                    m: ByteRing::new(p.ring_m as usize),
                    c: Counters::default(),
                }),
            })
            .collect();
        Ok(EntryCache {
            stripes: slots,
            stripe_mask: u64::from(stripes) - 1,
            stamps,
            stamp_stores: AtomicU64::new(0),
            kernels: gluon_simd::kernels(),
            max_entry_bytes,
            ring_s_cap: p.ring_s,
            share: share_bytes,
            layout,
            allocated,
            hooked: AtomicBool::new(false),
            hook: Mutex::new(None),
            range_epoch: AtomicU64::new(0),
        })
    }

    /// Slice 049d (design 05 §4.2), the writer's store: `r` is the largest
    /// sequence of a range delete batch, stored (sequentially consistent)
    /// before the batch is published. Monotonic: writes are serialised and
    /// sequences rise.
    #[inline]
    pub(crate) fn store_range_epoch(&self, r: Seq) {
        self.range_epoch.store(r, Ordering::SeqCst);
    }

    /// The range epoch (design 05 §4.2), for a fill: sequentially
    /// consistent, with the stamp loads beside it.
    #[inline]
    fn range_epoch(&self) -> Seq {
        self.range_epoch.load(Ordering::SeqCst)
    }

    /// The range epoch for a probe (speed proof, P1): an acquire load
    /// (`ldapr` on arm64, a plain load on x86), not a sequentially
    /// consistent one (`ldar`, which waits for the thread's earlier
    /// release stores, such as the last probe's stripe unlock, to drain).
    ///
    /// Enough for D2: the writer stores the epoch before it publishes
    /// `visible` (a release store), and the reader loaded its `s` from
    /// `visible` with acquire before this load, in program order. So a
    /// reader whose `s` includes a range delete sees its epoch here, and
    /// refuses an entry filled before it. A reader whose `s` is below the
    /// delete may see either epoch; both answers are right at `s`.
    #[inline]
    fn range_epoch_probe(&self) -> Seq {
        self.range_epoch.load(Ordering::Acquire)
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Heap bytes the cache holds; never above the share.
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated
    }

    /// The largest entry this cache keeps, in ring bytes.
    pub fn max_entry_bytes(&self) -> u32 {
        self.max_entry_bytes
    }

    /// Whether an entry of a `klen`-byte key and a `vlen`-byte value (0 for
    /// an absent one) may be cached: the checks [`EntryCache::fill`] makes
    /// before it locks anything.
    #[inline]
    pub fn admits(&self, klen: usize, vlen: usize) -> bool {
        let n = entry_bytes(klen, vlen);
        klen <= usize::from(u16::MAX)
            && vlen <= u32::MAX as usize
            && n <= u64::from(self.max_entry_bytes)
            && n <= self.ring_s_cap
    }

    fn slot(&self, hash: u64) -> &StripeSlot {
        &self.stripes[(hash & self.stripe_mask) as usize]
    }

    /// Installs (`Some`) or removes (`None`) the test hook (§4.8).
    #[doc(hidden)]
    pub fn set_hook(&self, hook: Option<Hook>) {
        let mut g = self.hook.lock().unwrap_or_else(PoisonError::into_inner);
        self.hooked.store(hook.is_some(), Ordering::Release);
        *g = hook;
    }

    /// Runs the test hook at `p`, if one is installed.
    #[inline]
    pub(crate) fn hook(&self, p: Point) {
        if !self.hooked.load(Ordering::Acquire) {
            return;
        }
        let h = self
            .hook
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        if let Some(h) = h {
            h(p);
        }
    }

    /// A reader at `s` probes for `key`: `Some(Some(v))` a value hit,
    /// `Some(None)` an absent hit, `None` a miss (no entry, or none usable
    /// at `s` by §4.3). A hit raises the entry's frequency, saturating.
    pub fn get(&self, hash: u64, key: &[u8], s: Seq) -> Option<Option<Vec<u8>>> {
        let slot = self.slot(hash);
        // A miss is always safe: a stripe that looks empty needs no lock.
        if slot.linked.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let st = read(slot);
        let w = st.find(self.kernels, hash, key)?;
        let (m, off) = st.loc(w);
        let buf = &st.ring(m).buf;
        let h = header(buf, off);
        if h.state != LIVE || !h.usable(s) {
            return None;
        }
        // Slice 049d (design 05 §4.2): an entry filled before the last
        // range delete may be covered by it; the writer names no key, so
        // the epoch refuses it.
        if h.as_of < self.range_epoch_probe()
            && !crate::page::planted(crate::page::Canary::ProbeIgnoresEpoch)
        {
            return refused_by_epoch();
        }
        let meta = &st.buckets[w.bucket].meta[w.way];
        let x = meta.load(Ordering::Relaxed);
        if x & META_FREQ < MAX_FREQ {
            // One attempt: a hit that loses the race to another hit has
            // raised the frequency anyway.
            let _ = meta.compare_exchange(x, x + 1, Ordering::Relaxed, Ordering::Relaxed);
        }
        if h.kind == KIND_ABSENT {
            return Some(None);
        }
        let v = off + ENTRY_HEADER_BYTES as usize + key.len();
        Some(Some(buf[v..v + h.vlen as usize].to_vec()))
    }

    /// The `ProbeBeforeLoad` canary's probe: a copy of the `LIVE` entry for
    /// `key`, `(as_of, vseq, answer)`, without the validity check.
    #[cfg(gluon_canary)]
    pub(crate) fn probe_unchecked(
        &self,
        hash: u64,
        key: &[u8],
    ) -> Option<(Seq, Seq, Option<Vec<u8>>)> {
        let st = read(self.slot(hash));
        let w = st.find(self.kernels, hash, key)?;
        let (m, off) = st.loc(w);
        let buf = &st.ring(m).buf;
        let h = header(buf, off);
        if h.state != LIVE {
            return None;
        }
        let v = off + ENTRY_HEADER_BYTES as usize + key.len();
        let ans = (h.kind == KIND_VALUE).then(|| buf[v..v + h.vlen as usize].to_vec());
        Some((h.as_of, h.vseq, ans))
    }

    /// The reader's fill (§4.4): the answer of a full `get` at `as_of`
    /// (`Some(value)`, or `None` for absent), whose version is `vseq`.
    pub fn fill(
        &self,
        hash: u64,
        key: &[u8],
        answer: Option<&[u8]>,
        as_of: Seq,
        vseq: Seq,
    ) -> Fill {
        let value = answer.unwrap_or(&[]);
        if !self.admits(key.len(), value.len()) {
            return Fill::TooLarge;
        }
        let n = entry_bytes(key.len(), value.len()) as usize;
        let k = self.kernels;
        let slot = self.slot(hash);
        let linked = &slot.linked;
        let mut st = write(slot);

        // B2 (§4.5 amendment): an absent answer's first miss records only
        // its ghost fingerprint, tagged absent. Checked before the way is
        // chosen, so it evicts nothing; a ghost hit leaves the fingerprint
        // for the `ghost_take_for` below, which sends the entry to M.
        if answer.is_none() && !planted(Canary::FillAbsentOnFirstMiss) && !st.ghost_has(k, hash) {
            st.ghost_put_absent(hash);
            return Fill::Ghosted;
        }

        // A way: an empty one, else the key's own older entry, else the
        // probation entry of lowest frequency (§4.5).
        let bi = st.bucket_index(hash);
        if st.buckets[bi].free_way().is_none() {
            let victim = st.find(k, hash, key).or_else(|| {
                let b = &st.buckets[bi];
                (0..WAYS)
                    .filter(|&i| b.meta[i].load(Ordering::Relaxed) & META_M == 0)
                    .min_by_key(|&i| b.meta[i].load(Ordering::Relaxed) & META_FREQ)
                    .map(|way| Way { bucket: bi, way })
            });
            let Some(v) = victim else {
                st.c.dropped_fills += 1;
                return Fill::Dropped;
            };
            st.unlink(v, linked);
            st.c.evictions += 1;
        }

        // Its bytes: in M on a ghost hit; in M too, at frequency 0, when S
        // cannot place them without evicting and M can (the borrow, §4.5
        // amendment A: nothing is evicted while M has free bytes); else in
        // S. A borrow is not a ghost hit and is not counted as one.
        let ghost = st.ghost_take_for(k, hash, answer.is_none());
        let to_m = ghost
            || (!planted(Canary::NoBorrow) && st.s.place(n).is_none() && st.m.place(n).is_some());
        let at = if to_m {
            st.alloc_m(n, linked)
        } else {
            st.alloc_s(n, linked)
        };
        let Some(at) = at else {
            return Fill::TooLarge;
        };
        if ghost {
            st.c.ghost_hits += 1;
        }

        // 1. Insert PENDING (the canary: LIVE).
        let live_insert = planted(Canary::LiveInsert);
        let h = Header {
            hash,
            as_of,
            vseq,
            vlen: value.len() as u32,
            klen: key.len() as u16,
            kind: if answer.is_some() {
                KIND_VALUE
            } else {
                KIND_ABSENT
            },
            state: if live_insert { LIVE } else { PENDING },
        };
        write_entry(st.ring_mut(to_m).buf.as_mut(), at, &h, key, value);
        // Evictions above only freed ways.
        let Some(way) = st.buckets[bi].free_way() else {
            st.ring_mut(to_m).buf[at + 31] = DEAD;
            st.c.dropped_fills += 1;
            return Fill::Dropped;
        };
        {
            let b = &mut st.buckets[bi];
            b.tag[way] = tag_of(hash);
            b.check[way] = check_of(hash);
            b.slot[way] = (at / 8) as u32;
            *b.meta[way].get_mut() = if to_m { META_M } else { 0 };
        }
        // The linked count rises before the stamp load (§4.4): a writer
        // stores its stamp, then loads this count, so either it sees the
        // entry and kills it, or this fill sees its stamp.
        let link_late = planted(Canary::LinkAfterStamp);
        if !link_late {
            linked.fetch_add(1, Ordering::SeqCst);
        }
        let me = Way { bucket: bi, way };

        if live_insert {
            return self.finish_live_insert(slot, st, hash, key, as_of, vseq);
        }

        self.hook(Point::FillInserted);

        // 2-3. The stamp: above `as_of`, a write the fill did not see.
        let stamp = self.stamps[stamp_slot(hash)].load(Ordering::SeqCst);
        #[cfg(gluon_canary)]
        if canary::stops_at_stamp() {
            self.hook(Point::CanaryStampLoaded);
        }
        if link_late {
            linked.fetch_add(1, Ordering::SeqCst);
        }
        // Slice 049d (design 05 §4.2): or a range delete the fill did not
        // see.
        if stamp.max(self.range_epoch()) > as_of {
            st.unlink(me, linked);
            st.c.killed_fills += 1;
            return Fill::Killed;
        }
        let (m, off) = st.loc(me);
        st.ring_mut(m).buf[off + 31] = LIVE;
        // The key's older entries, if any, give way to this one.
        let mut from = 0;
        while let Some(w) = st.find_from(k, hash, key, from) {
            if w != me {
                st.unlink(w, linked);
            }
            from = w.way + 1;
        }
        st.c.fills += 1;
        Fill::Live
    }

    /// The `LiveInsert` canary's end of a fill: the entry went in `LIVE`;
    /// the stripe lock is released before the hook and the stamp check,
    /// as HC §3.3's protocol has it.
    fn finish_live_insert(
        &self,
        slot: &StripeSlot,
        st: RwLockWriteGuard<'_, Stripe>,
        hash: u64,
        key: &[u8],
        as_of: Seq,
        vseq: Seq,
    ) -> Fill {
        drop(st);
        self.hook(Point::FillInserted);
        let stale = self.stamps[stamp_slot(hash)]
            .load(Ordering::SeqCst)
            .max(self.range_epoch())
            > as_of;
        let mut st = write(slot);
        let mut from = 0;
        while let Some(w) = st.find_from(self.kernels, hash, key, from) {
            from = w.way + 1;
            let (m, off) = st.loc(w);
            let h = header(&st.ring(m).buf, off);
            if stale && h.as_of == as_of && h.vseq == vseq {
                st.unlink(w, &slot.linked);
                st.c.killed_fills += 1;
                return Fill::Killed;
            }
        }
        if stale {
            // A writer killed it first.
            st.c.killed_fills += 1;
            return Fill::Killed;
        }
        st.c.fills += 1;
        Fill::Live
    }

    /// The writer's step 1 for one key: `stamp[slot] = seq`.
    #[inline]
    pub fn stamp(&self, hash: u64, seq: Seq) {
        self.stamps[stamp_slot(hash)].store(seq, Ordering::SeqCst);
        self.stamp_stores.fetch_add(1, Ordering::Relaxed);
    }

    /// The writer's step 2 for one key: any `PENDING` or `LIVE` entry for
    /// it becomes `DEAD` and is unlinked. Skipped when the key's stripe
    /// holds no entry, pending ones counted (§4.4).
    pub fn kill(&self, hash: u64, key: &[u8]) {
        let slot = self.slot(hash);
        if slot.linked.load(Ordering::SeqCst) == 0 {
            return;
        }
        // Probe under the read lock; a fill holding the write lock (its
        // entry `PENDING`) is waited for, and then seen `LIVE` or gone.
        if read(slot).find(self.kernels, hash, key).is_none() {
            return;
        }
        let mut st = write(slot);
        while let Some(w) = st.find(self.kernels, hash, key) {
            st.unlink(w, &slot.linked);
            st.c.kills += 1;
        }
    }

    /// Whether no stripe holds an entry, pending ones counted.
    pub fn is_empty(&self) -> bool {
        self.stripes
            .iter()
            .all(|s| s.linked.load(Ordering::SeqCst) == 0)
    }

    /// The linked entry for `key`, if any, without counting a hit.
    pub fn peek(&self, hash: u64, key: &[u8]) -> Option<EntryView> {
        let st = read(self.slot(hash));
        let w = st.find(self.kernels, hash, key)?;
        let (m, off) = st.loc(w);
        let buf = &st.ring(m).buf;
        let h = header(buf, off);
        let v = off + ENTRY_HEADER_BYTES as usize + key.len();
        Some(EntryView {
            state: if h.state == PENDING {
                State::Pending
            } else {
                State::Live
            },
            value: (h.kind == KIND_VALUE).then(|| buf[v..v + h.vlen as usize].to_vec()),
            as_of: h.as_of,
            vseq: h.vseq,
            ring: if m { Ring::M } else { Ring::S },
            freq: st.buckets[w.bucket].meta[w.way].load(Ordering::Relaxed) & META_FREQ,
        })
    }

    pub fn stats(&self) -> Stats {
        let mut s = Stats {
            share_bytes: self.share,
            allocated_bytes: self.allocated,
            stamp_stores: self.stamp_stores.load(Ordering::Relaxed),
            ..Stats::default()
        };
        for slot in self.stripes.iter() {
            let c = read(slot).c;
            s.entries += slot.linked.load(Ordering::SeqCst);
            s.fills += c.fills;
            s.killed_fills += c.killed_fills;
            s.dropped_fills += c.dropped_fills;
            s.kills += c.kills;
            s.promotions += c.promotions;
            s.ghost_hits += c.ghost_hits;
            s.evictions += c.evictions;
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::SimRng;
    use gluon_simd::SimdLevel;

    #[test]
    fn ghost_mask_matches_the_scalar_oracle_at_every_level() {
        let mut rng = SimRng::new(0x6405);
        for l in SimdLevel::ALL.into_iter().filter(|l| l.is_available()) {
            let k = Kernels::for_level(l).unwrap();
            for _ in 0..5_000 {
                let mut line = GhostLine::EMPTY;
                let pool = 1 + rng.below(6) as u16;
                for i in 0..GHOST_LANES {
                    let fp = if rng.chance(1, 4) {
                        0
                    } else {
                        // Few distinct values, and both bytes vary.
                        (rng.below(u64::from(pool)) as u16 + 1).wrapping_mul(0x0101 + i as u16 % 3)
                    };
                    line.set_lane(i, fp);
                }
                line.set_cursor(rng.below(GHOST_LANES as u64) as usize);
                let fp = (rng.below(u64::from(pool)) as u16 + 1).wrapping_mul(0x0101);
                for f in [fp, line.lane(rng.below(GHOST_LANES as u64) as usize).max(1)] {
                    assert_eq!(
                        ghost_mask(k, &line, f),
                        ghost_mask_scalar(&line, f),
                        "{} fp {f:#06x}",
                        l.name()
                    );
                }
                // The cursor lane never matches.
                let c = u16::from(line.lo[1][15]);
                assert_eq!(ghost_mask(k, &line, c) >> 31, 0);
            }
        }
    }

    #[test]
    fn ghost_set_is_fifo_within_a_line() {
        let k = gluon_simd::kernels();
        let mut c = EntryCache::with_stripes(MIN_SHARE_BYTES, 1024, 1).unwrap();
        let st = c.stripes[0].lock.get_mut().unwrap();
        // 32 hashes in line 0 (top bits 0), distinct fingerprints (bits
        // 17-31 since the slice 051 review; were bits 16-31).
        let hs: Vec<u64> = (1..=32u64).map(|i| i << 17).collect();
        for &h in &hs {
            st.ghost_put(h);
        }
        // The first was overwritten by the 32nd (31 lanes).
        assert!(!st.ghost_take(k, hs[0]));
        for &h in &hs[1..] {
            assert!(st.ghost_take(k, h), "{h:#x}");
            assert!(!st.ghost_take(k, h), "a ghost hit removes it");
        }
    }

    /// Slice 051, B2: an absent first miss is `Ghosted` and moves no
    /// counter; a ghost-hit absent fill that finds its bucket full of M
    /// entries is dropped and keeps its fingerprint for the next miss.
    #[test]
    fn a_dropped_absent_ghost_hit_keeps_its_fingerprint() {
        let k = gluon_simd::kernels();
        let c = EntryCache::with_stripes(MIN_SHARE_BYTES, 1024, 1).unwrap();
        // 17 hashes in bucket 0 (top bits 0), distinct fingerprints.
        let hs: Vec<u64> = (1..=17u64).map(|i| i << 17).collect();
        let key = |i: usize| format!("key-{i:02}").into_bytes();
        // 16 value fills that are ghost hits: a bucket full of M entries.
        for (i, &h) in hs[..16].iter().enumerate() {
            write(&c.stripes[0]).ghost_put(h);
            assert_eq!(c.fill(h, &key(i), Some(b"v"), 5, 5), Fill::Live);
            assert_eq!(c.peek(h, &key(i)).unwrap().ring, Ring::M);
        }
        let before = c.stats();
        let (h, kk) = (hs[16], key(16));
        assert_eq!(c.fill(h, &kk, None, 5, 5), Fill::Ghosted);
        assert_eq!(c.stats(), before, "a first absent miss counts nothing");
        assert!(read(&c.stripes[0]).ghost_has(k, h));
        assert_eq!(c.fill(h, &kk, None, 5, 5), Fill::Dropped);
        assert!(
            read(&c.stripes[0]).ghost_has(k, h),
            "a dropped fill leaves the fingerprint"
        );
        assert_eq!(c.peek(h, &kk), None);
    }

    /// Slice 051 review ruling: a fingerprint's origin decides who may hit
    /// it. Absent fills hit either origin; value fills only an untagged
    /// one, and drop an absent-tagged one without a hit.
    #[test]
    fn a_fingerprints_origin_decides_who_hits_it() {
        let k = gluon_simd::kernels();
        let mut c = EntryCache::with_stripes(MIN_SHARE_BYTES, 1024, 1).unwrap();
        let st = c.stripes[0].lock.get_mut().unwrap();
        // Bits 17-31 of the hash; bit 16 and bit 32 do not change it.
        let (a, b) = (5u64 << 17, (5u64 << 17) | 1 << 16 | 1 << 32);
        assert_eq!(ghost_fp(a), ghost_fp(b));
        assert_eq!(ghost_fp(a), 5);
        assert_eq!(ghost_fp(1 << 16), 1, "0 maps to 1");
        assert_eq!(ghost_fp(1 << 31), 1 << 14);
        // Absent-tagged: a value fill removes it without a hit.
        st.ghost_put_absent(a);
        assert!(st.ghost_has(k, a));
        assert!(!st.ghost_take_for(k, a, false));
        assert!(!st.ghost_has(k, a), "the stale hint is gone");
        // Absent-tagged: an absent fill hits it.
        st.ghost_put_absent(a);
        assert!(st.ghost_take_for(k, a, true));
        assert!(!st.ghost_has(k, a));
        // Untagged: both kinds of fill hit it.
        st.ghost_put(a);
        assert!(st.ghost_take_for(k, a, true));
        st.ghost_put(a);
        assert!(st.ghost_take_for(k, a, false));
        assert!(!st.ghost_has(k, a));
        // Both stored: a value fill takes the untagged one and drops the
        // tagged one.
        st.ghost_put_absent(a);
        st.ghost_put(a);
        assert!(st.ghost_take_for(k, a, false));
        assert!(!st.ghost_has(k, a));
    }

    #[test]
    fn byte_ring_wraps_and_skips_the_end() {
        let mut r = ByteRing::new(100 * 8);
        // Fill with 3 entries of 256 bytes: 768 of 800.
        let a = r.push(r.place(256).unwrap(), 256);
        let b = r.push(r.place(256).unwrap(), 256);
        let c = r.push(r.place(256).unwrap(), 256);
        assert_eq!((a, b, c), (0, 256, 512));
        assert_eq!(r.place(256), None, "32 bytes at the end, none at the start");
        r.pop(256);
        // Wraps to 0, skipping 32 bytes.
        assert_eq!(r.place(256), Some(0));
        r.push(0, 256);
        assert_eq!(r.used, 800);
        assert_eq!(r.place(8), None);
        r.pop(256);
        r.pop(256);
        // The tail passed the gap and is at 0.
        assert_eq!(r.tail, 0);
        assert_eq!(r.used, 256);
        r.pop(256);
        assert_eq!((r.used, r.head, r.tail), (0, 0, 0));
    }

    #[test]
    fn a_full_ring_moves_its_tail_entry_to_its_head() {
        let mut r = ByteRing::new(64);
        r.push(r.place(32).unwrap(), 32);
        r.push(r.place(32).unwrap(), 32);
        assert_eq!(r.place(32), None);
        r.pop(32);
        assert_eq!(r.place(32), Some(0));
    }
}
