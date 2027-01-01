//! The memtable: an in-memory sorted buffer of recent writes.
//!
//! Entries are kept in internal order (user key ascending, sequence number
//! descending; see [`crate::key::cmp_internal`]). Reads take a snapshot
//! sequence number and see the newest version at or below it. Tombstones are
//! entries like any other; the memtable does not hide them.
//!
//! A concurrent skiplist keyed by [`InternalKey`], as in LevelDB, RocksDB and
//! Pebble. One writer inserts (the engine's writer mutex serialises writers);
//! readers seek and walk without locks. Entries are never modified or removed
//! after insert.
//!
//! - **No reference counts on reads.** The map is
//!   [`crossbeam_skiplist::base::SkipList`] on the default epoch collector.
//!   Every call pins its own epoch guard and drops it before returning, so no
//!   guard outlives a call. Reads use the guard-scoped `lower_bound` and
//!   `range`, which write no per-node count. Only `insert` touches a count, on
//!   the writer's own new node, and releases it at once.
//!
//! - **Comparator.** [`InternalKey`]'s `Ord` is the hot operation of every
//!   seek. Each key carries an inline `u64` prefix (its first 8 bytes,
//!   big-endian, zero-padded; [`key_prefix`]), compared first. Only on a
//!   prefix tie does it read the boxed key: the length decides when either key
//!   is at most 8 bytes long, otherwise the SIMD `mismatch` kernel finds the
//!   first differing byte after the prefix, and the seq (descending) breaks a
//!   full tie.
//! - **Lookups do not allocate.** The map key borrows as `dyn LookupKey`,
//!   so `get` and the iterators seek with a stack-held `(key, seq)` probe.
//! - **Iterators stream.** [`Memtable::range`] and [`Memtable::iter`] hold
//!   an `Arc` of the map and refill a small bounded buffer (at most
//!   `REFILL` entries, and `REFILL_BYTES` before the last of them) by
//!   seeking strictly past the last entry they read. A flush's cursor
//!   (`Memtable::flush_range`) does not copy large values.
//!   A step is amortised O(1); nothing copies the map.
//! - **Accounting.** `approximate_bytes` and `max_seq` are atomics.

use std::borrow::Borrow;
use std::cmp::Ordering;
use std::fmt;
use std::mem::size_of;
use std::ops::Bound;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};

use arc_swap::{ArcSwap, ArcSwapOption, Guard};

use crossbeam_epoch as epoch;
use crossbeam_skiplist::base::{self, SkipList};

use crate::budget::{Ledger, ReaderCharge};
use crate::db::seam::{Point, seam};
use crate::error::{Error, Result};
use crate::key::{Kind, Seq, key_hash};
use crate::planted::{Canary, planted};
use crate::range_del::MemFrags;
use crate::table_cache::{TableCache, TableHandle};

/// Estimated bookkeeping bytes per entry on top of its key and value bytes,
/// derived from the current types: the map's key and value structs (the key
/// includes the 8-byte inline prefix) plus the skiplist node's own fields
/// ([`NODE_OVERHEAD`]). 80 bytes on 64-bit targets. An estimate only; it is
/// used to decide when to flush, never persisted.
///
/// Allocator rounding (size classes) is left out: it depends on the
/// allocator. With 16-byte keys and 100-byte values the charge matches the
/// bytes the memtable requests from the allocator
/// (`tests/memtable_prefix_heap.rs`).
pub(crate) const ENTRY_OVERHEAD: usize =
    size_of::<InternalKey>() + size_of::<Entry>() + NODE_OVERHEAD;

/// A flush's cursor copies values up to this length and leaves longer ones in the
/// memtable.
const COPIED_VALUE_MAX: usize = 65_536;

/// Skiplist node bytes besides the key and value it embeds: the node's
/// reference-count-and-height word, and its tower of next pointers.
/// `crossbeam_skiplist` draws a tower height of `k` with probability
/// `2^-k` (one plus the trailing zeros of a random word), so a tower holds
/// [`AVG_TOWER_POINTERS`] pointers on average.
const NODE_OVERHEAD: usize = size_of::<AtomicUsize>() + AVG_TOWER_POINTERS * size_of::<usize>();

/// Mean tower height of a `crossbeam_skiplist` node (see [`NODE_OVERHEAD`]).
const AVG_TOWER_POINTERS: usize = 2;

/// Largest number of entries one refill of an iterator's buffer reads.
pub(crate) const REFILL: usize = 64;

/// Key and value bytes a refill copies before it stops, having read at least
/// one entry: it holds less than this and one more entry.
const REFILL_BYTES: usize = 256 << 10;

/// Entries the first refill reads; each later refill reads twice as many
/// as the one before, up to [`REFILL`]. A scan over several sources often
/// takes only a few entries from the memtable (a 32-entry first refill cost
/// YCSB E about a third of its time, mostly for entries it did not use), so
/// the first is small; one that reads on pays about one extra seek per
/// doubling.
const FIRST_REFILL: usize = 8;

type Map = SkipList<InternalKey, Entry>;

/// One item of [`MemRange`] and [`MemIter`]: `(key, seq, kind, value)`.
type Item = (Vec<u8>, Seq, Kind, Vec<u8>);

/// An in-memory sorted buffer of entries. `Send + Sync`: one writer inserts
/// while readers on other threads call `get`, `iter` and `range`.
pub struct Memtable {
    /// Shared with the cursors over it, which keep it alive. A `DbIter`'s does
    /// not ([`MemCell`]).
    map: Arc<Map>,
    /// Sum of key, value and [`ENTRY_OVERHEAD`] bytes over every insert.
    bytes: AtomicUsize,
    /// Largest seq inserted; 0 (reserved, never a write's seq) when empty.
    /// Stored (release) after the entry is in the map, so a reader that
    /// loads it (acquire) finds every entry up to it in the map.
    max_seq: AtomicU64,
    /// The store's memory ledger, if this memtable is charged to one: every
    /// insert adds its charge, and the drop releases the total, so a sealed
    /// memtable counts until it is flushed.
    ledger: Option<Arc<Ledger>>,
    /// Set once the flush that dropped this memtable from the version retired
    /// it: its charge moved from the memtables share to the reader-held
    /// charge, released when the memtable drops.
    retired: OnceLock<Retired>,
    /// The range tombstone list, `None` until the first range delete. Replaced
    /// whole by the one writer ([`Memtable::swap_range_dels`]); readers load
    /// it without a lock.
    frags: ArcSwapOption<MemFrags>,
    /// Set (release) before the first list is swapped in, never cleared:
    /// a reader that loads it set (acquire) finds the list.
    has_range_dels: AtomicBool,
}

/// What an iterator holds in place of a memtable: the memtable, until its flush
/// puts the table it wrote there instead ([`MemCell::hand_over`]). The iterator
/// then holds no byte of the memtable, whether it is called again or not.
///
/// One swap: the flush never waits for a reader, and a refill in progress keeps
/// what it loaded. A super version has one beside each of its memtables. The
/// memtable must not lead to its cell: whoever held it across its flush would
/// hold the table too, and in `Inline` mode that is the writer, whose own
/// compaction then waits for the table to be let go.
///
/// Aligned so that a refill does not read the cache line of the `Arc`'s count,
/// which every iterator opened or dropped writes.
#[derive(Debug)]
#[repr(align(128))]
pub(crate) struct MemCell(ArcSwap<Place>);

/// Where the entries of a [`MemCell`] are.
#[derive(Debug)]
pub(crate) enum Place {
    Mem(Arc<Memtable>),
    Table(Arc<TableHandle>),
}

impl MemCell {
    pub(crate) fn new(mem: &Arc<Memtable>) -> Arc<MemCell> {
        Arc::new(MemCell(ArcSwap::from_pointee(Place::Mem(Arc::clone(mem)))))
    }

    /// For a short read: a guard kept across calls would keep the memtable.
    pub(crate) fn place(&self) -> Guard<Arc<Place>> {
        self.0.load()
    }

    /// The memtable's flush wrote and installed `table`, which holds every
    /// version a holder of the cell may read.
    pub(crate) fn hand_over(&self, table: &Arc<TableHandle>) {
        self.0.store(Arc::new(Place::Table(Arc::clone(table))));
    }
}

/// Where a [`Cursor`]'s map is.
enum MapRef {
    Own(Arc<Map>),
    /// An iterator's: looked up at each refill.
    Cell(Arc<MemCell>),
}

/// The position of a cursor whose memtable was handed over to a table
/// ([`MemRange::moved`]): where the refill that found it gone would have read
/// on. The fields are the cursor's own.
pub(crate) struct Moved<'c> {
    pub table: Arc<TableHandle>,
    pub key: &'c [u8],
    pub after: Option<Seq>,
    pub rev: bool,
    pub from_end: bool,
}

/// A retired memtable's charge.
#[derive(Debug)]
struct Retired {
    /// The reader-held charge, released as the memtable drops.
    _charge: ReaderCharge,
    /// The `RetireKeepsMemtableCharge` canary: the memtables share still
    /// counts the bytes, so the drop releases them there too.
    kept: Option<u64>,
}

impl fmt::Debug for Memtable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Memtable")
            .field("entries", &self.map.len())
            .field("bytes", &self.approximate_bytes())
            .field("max_seq", &self.max_seq())
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Keys and the comparator
// ---------------------------------------------------------------------------

/// Internal-key order, SIMD first: user key ascending by unsigned bytes (a
/// proper prefix first), then seq descending.
///
/// The SIMD `mismatch` kernel finds the first differing byte; that byte
/// decides. When the shorter key is a prefix of the other, the length
/// decides, then the seq. The kernel table is resolved once per process
/// (`gluon_simd::kernels` caches it); each call costs one predictable
/// indirect call into the kernel (`gluon_simd` has no static entry point
/// for `mismatch`).
#[inline]
pub(crate) fn cmp_internal_simd(a: &[u8], aseq: Seq, b: &[u8], bseq: Seq) -> Ordering {
    let i = gluon_simd::kernels().mismatch(a, b);
    // `get` keeps a wrong kernel result from panicking; the kernel's
    // differential tests are what keep it correct.
    match (a.get(i), b.get(i)) {
        (Some(x), Some(y)) => x.cmp(y),
        _ => a.len().cmp(&b.len()).then_with(|| bseq.cmp(&aseq)),
    }
}

/// Bytes of the user key the inline prefix holds.
const PREFIX_LEN: usize = 8;

/// The inline prefix of a user key: its first 8 bytes read as a big-endian
/// `u64`, zero-padded on the right when the key is shorter than 8 bytes.
///
/// Prefix order never contradicts user-key order: if `key_prefix(a) <
/// key_prefix(b)` then `a < b`. Equal prefixes decide nothing (`b"ab"` and
/// `b"ab\0"` share one), so the comparator falls back to the key length or
/// the full key on a tie.
#[inline]
pub fn key_prefix(key: &[u8]) -> u64 {
    if let Some(head) = key.first_chunk::<PREFIX_LEN>() {
        return u64::from_be_bytes(*head);
    }
    let mut b = [0u8; PREFIX_LEN];
    // `key.len() < PREFIX_LEN` here, so the copy is in bounds.
    b[..key.len()].copy_from_slice(key);
    u64::from_be_bytes(b)
}

/// Internal-key order with the inline prefix compared first; equal to
/// [`cmp_internal_simd`] (and so to [`crate::key::cmp_internal`]) whenever `ap
/// == key_prefix(a)` and `bp == key_prefix(b)`.
///
/// - Different prefixes decide: big-endian `u64` order is unsigned byte
///   order over the first 8 bytes, and zero padding never reverses it (a
///   padded byte is 0, the smallest real byte).
/// - Equal prefixes and both keys longer than 8 bytes: bytes `0..8` are
///   equal, so the SIMD compare starts at byte 8.
/// - Equal prefixes and one key at most 8 bytes long: every byte of the
///   shorter key is a real byte equal to the other key's byte at the same
///   position, so the shorter key is a prefix of the longer (or they are
///   equal) and the length decides, then the seq. This is how padding is
///   told from a real `0x00`: `b"ab"` and `b"ab\0"` tie on the prefix and
///   the shorter sorts first.
#[inline]
fn cmp_prefixed(ap: u64, a: &[u8], aseq: Seq, bp: u64, b: &[u8], bseq: Seq) -> Ordering {
    if ap != bp {
        return ap.cmp(&bp);
    }
    match (a.get(PREFIX_LEN..), b.get(PREFIX_LEN..)) {
        (Some(ra), Some(rb)) if !ra.is_empty() && !rb.is_empty() => {
            cmp_internal_simd(ra, aseq, rb, bseq)
        }
        _ => a.len().cmp(&b.len()).then_with(|| bseq.cmp(&aseq)),
    }
}

/// Owned map key: the inline prefix, a user key and the version's sequence
/// number, ordered by `cmp_prefixed` (user key ascending, then seq
/// descending).
///
/// The prefix comes first so that a seek's compare reads it from the
/// skiplist node itself; the boxed key bytes (a dependent load) are read
/// only on a prefix tie.
#[derive(Debug)]
pub struct InternalKey {
    prefix: u64,
    seq: Seq,
    key: Box<[u8]>,
}

impl InternalKey {
    /// An internal key owning a copy of `key`.
    pub fn new(key: &[u8], seq: Seq) -> Self {
        InternalKey {
            prefix: key_prefix(key),
            seq,
            key: key.into(),
        }
    }

    /// The user key.
    pub fn user_key(&self) -> &[u8] {
        &self.key
    }

    /// The version's sequence number.
    pub fn seq(&self) -> Seq {
        self.seq
    }

    /// The inline prefix this key carries: [`key_prefix`] of its user key.
    pub fn prefix(&self) -> u64 {
        self.prefix
    }
}

/// Map value. Tombstones store an empty value.
#[derive(Debug)]
struct Entry {
    kind: Kind,
    value: Box<[u8]>,
}

/// A `(user key, seq)` pair in internal order, owned or borrowed. The map's
/// key type borrows as `dyn LookupKey`, which lets reads seek with a
/// [`Probe`] that borrows the caller's key instead of copying it.
trait LookupKey {
    /// `(prefix, user key, seq)`, where `prefix` is `key_prefix(user key)`.
    fn parts(&self) -> (u64, &[u8], Seq);
}

/// Borrowed lookup key for seeks. Its prefix is computed once, when it is
/// built, not on every compare of the seek.
struct Probe<'k> {
    prefix: u64,
    key: &'k [u8],
    seq: Seq,
}

impl<'k> Probe<'k> {
    fn new(key: &'k [u8], seq: Seq) -> Self {
        Probe {
            prefix: key_prefix(key),
            key,
            seq,
        }
    }
}

impl LookupKey for InternalKey {
    #[inline]
    fn parts(&self) -> (u64, &[u8], Seq) {
        (self.prefix, &self.key, self.seq)
    }
}

impl LookupKey for Probe<'_> {
    #[inline]
    fn parts(&self) -> (u64, &[u8], Seq) {
        (self.prefix, self.key, self.seq)
    }
}

impl PartialEq for dyn LookupKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for dyn LookupKey + '_ {}

impl PartialOrd for dyn LookupKey + '_ {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for dyn LookupKey + '_ {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        let (ap, a, aseq) = self.parts();
        let (bp, b, bseq) = other.parts();
        cmp_prefixed(ap, a, aseq, bp, b, bseq)
    }
}

// `InternalKey`'s own order must agree with its borrowed form's (the
// `Borrow` contract); both are `cmp_prefixed`.
impl PartialEq for InternalKey {
    fn eq(&self, other: &Self) -> bool {
        self.seq == other.seq && self.key == other.key
    }
}

impl Eq for InternalKey {}

impl PartialOrd for InternalKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for InternalKey {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_prefixed(
            self.prefix,
            &self.key,
            self.seq,
            other.prefix,
            &other.key,
            other.seq,
        )
    }
}

impl<'a> Borrow<dyn LookupKey + 'a> for InternalKey {
    fn borrow(&self) -> &(dyn LookupKey + 'a) {
        self
    }
}

// ---------------------------------------------------------------------------
// Memtable
// ---------------------------------------------------------------------------

impl Default for Memtable {
    fn default() -> Self {
        Memtable::new()
    }
}

impl Memtable {
    /// An empty memtable.
    pub fn new() -> Self {
        Memtable::with_ledger(None)
    }

    /// An empty memtable charged to `ledger`'s memtables share.
    pub(crate) fn charged(ledger: Arc<Ledger>) -> Self {
        Memtable::with_ledger(Some(ledger))
    }

    fn with_ledger(ledger: Option<Arc<Ledger>>) -> Self {
        Memtable {
            // `epoch::pin` pins on the default collector, so the map must
            // use it too (the skiplist asserts that a guard's collector is
            // its own).
            map: Arc::new(SkipList::new(epoch::default_collector().clone())),
            bytes: AtomicUsize::new(0),
            max_seq: AtomicU64::new(0),
            ledger,
            retired: OnceLock::new(),
            frags: ArcSwapOption::empty(),
            has_range_dels: AtomicBool::new(false),
        }
    }

    /// The flush that wrote this memtable has installed the version that drops
    /// it, and still holds it. Moves its charge from the memtables share to
    /// the reader-held charge (the metadata share), then wakes writers waiting
    /// for memtable room: a writer never waits on a memtable that only readers
    /// hold. If a long-lived reader may hold it (`long_lived`), the table cache
    /// `room` makes room for the charge; if only calls in progress can, it
    /// evicts nothing ([`ReaderCharge::set_passing`]). The drop releases the
    /// reader-held charge instead. Once; later calls, and a memtable charged
    /// to no ledger, do nothing. The memtable takes no inserts after its seal,
    /// so its charge no longer changes.
    pub(crate) fn retire(&self, room: Option<&Arc<TableCache>>, long_lived: bool) {
        let Some(l) = &self.ledger else {
            return;
        };
        if planted(Canary::RetireSkipped) || self.retired.get().is_some() {
            return;
        }
        let bytes = self.approximate_bytes() as u64;
        let mut charge = ReaderCharge::new(l, room);
        if long_lived {
            charge.set(bytes);
        } else {
            charge.set_passing(bytes);
        }
        let keep = planted(Canary::RetireKeepsMemtableCharge);
        let retired = Retired {
            _charge: charge,
            kept: keep.then_some(bytes),
        };
        if self.retired.set(retired).is_ok() && !keep {
            l.release_memtable(bytes);
        }
    }

    /// Adds one version of `key`. Tombstones carry an empty `value`; a
    /// tombstone's `value` argument is ignored and stored empty.
    ///
    /// Inserting the same `(key, seq)` twice is a caller bug (seqs are
    /// unique per write); debug builds assert against it before touching
    /// the map, so the memtable stays usable after that panic.
    ///
    /// One writer at a time: the engine's writer mutex serialises callers.
    /// Concurrent readers see the entry once this returns.
    pub fn insert(&self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) {
        let value: &[u8] = match kind {
            Kind::Value => value,
            Kind::Tombstone => &[],
        };
        let ikey = InternalKey::new(key, seq);
        let guard = &epoch::pin();
        debug_assert!(
            !self.map.contains_key(&ikey, guard),
            "memtable: duplicate insert of (key, seq {seq})"
        );
        let added = entry_charge(key.len(), value.len());
        // `insert` hands back a counted entry for the new node; release it
        // at once so the node's count returns to its installed levels.
        self.map
            .insert(
                ikey,
                Entry {
                    kind,
                    value: value.into(),
                },
                guard,
            )
            .release(guard);
        self.charge(added as u64);
        // After the map insert, so that `max_seq` never names an entry a
        // reader cannot find yet (`iter` relies on this).
        self.max_seq.fetch_max(seq, AtomicOrdering::Release);
    }

    /// The newest version of `key` whose seq is `<= snapshot`, as
    /// `(seq, kind, value)`.
    pub fn get(&self, key: &[u8], snapshot: Seq) -> Option<(Seq, Kind, Vec<u8>)> {
        let probe = Probe::new(key, snapshot);
        let probe: &dyn LookupKey = &probe;
        // In internal order, the first entry at or after `(key, snapshot)`
        // is either the newest version of `key` with seq <= snapshot, or an
        // entry of a larger key (no such version exists).
        // The guard lives until this call returns; the result is copied out
        // under it.
        let guard = &epoch::pin();
        let e = self.map.lower_bound(Bound::Included(probe), guard)?;
        let (ikey, entry) = (e.key(), e.value());
        if *ikey.key != *key {
            return None;
        }
        debug_assert!(ikey.seq <= snapshot);
        Some((ikey.seq, entry.kind, entry.value.to_vec()))
    }

    /// Estimated memory use in bytes; at least the total key and value bytes
    /// inserted, and never decreasing.
    pub fn approximate_bytes(&self) -> usize {
        self.bytes.load(AtomicOrdering::Relaxed)
    }

    /// Adds `bytes` to the memtable's count and to its ledger's memtables
    /// share. Saturating: a CAS loop rather than `fetch_add` so the count
    /// never wraps; with one writer the first attempt succeeds.
    fn charge(&self, bytes: u64) {
        let added = usize::try_from(bytes).unwrap_or(usize::MAX);
        let mut cur = self.bytes.load(AtomicOrdering::Relaxed);
        while let Err(now) = self.bytes.compare_exchange_weak(
            cur,
            cur.saturating_add(added),
            AtomicOrdering::Relaxed,
            AtomicOrdering::Relaxed,
        ) {
            cur = now;
        }
        if let Some(l) = &self.ledger {
            l.charge_memtable(bytes);
        }
    }

    /// Whether nothing has been inserted: no entry and no range tombstone
    /// (a memtable holding only range deletes is not empty, so it seals and
    /// flushes).
    pub fn is_empty(&self) -> bool {
        self.map.is_empty() && !self.has_range_dels()
    }

    /// The memtable's range tombstone list, `None` while it holds none. An
    /// owned `Arc`, for a holder that keeps it (an iterator's span cursor,
    /// flush, the writer): it writes the list's shared count, so a point read
    /// uses [`Memtable::range_cover`] or [`Memtable::range_dels_guard`].
    pub fn range_dels(&self) -> Option<Arc<MemFrags>> {
        self.frags.load_full()
    }

    /// The newest covering sequence of `key` at `snapshot` in the list, 0
    /// without one. The list is read under an `ArcSwapOption::load` guard held
    /// only for the lookup: no shared reference count is written, so
    /// concurrent readers of one list do not contend on its `Arc`.
    #[inline]
    pub(crate) fn range_cover(&self, key: &[u8], snapshot: Seq) -> Seq {
        self.frags
            .load()
            .as_ref()
            .map_or(0, |f| f.cover(key, snapshot))
    }

    /// The list under an `ArcSwapOption` guard, for a short read that looks up
    /// several keys (`multi_get`'s pass over one memtable, a bounded scan's
    /// span cursor). No shared reference count is written while a per-thread
    /// slot is free; hold it only for the read.
    #[inline]
    pub(crate) fn range_dels_guard(&self) -> arc_swap::Guard<Option<Arc<MemFrags>>> {
        self.frags.load()
    }

    /// Whether a range tombstone was inserted (set before the list is swapped
    /// in; never cleared).
    #[inline]
    pub fn has_range_dels(&self) -> bool {
        self.has_range_dels.load(AtomicOrdering::Acquire)
    }

    /// `MemFrags::bytes()` of the list, 0 without one.
    pub(crate) fn range_del_bytes(&self) -> u64 {
        self.frags.load().as_ref().map_or(0, |f| f.bytes())
    }

    /// Charges a range batch's growth before its list is swapped in: the
    /// list's `bytes()` growth plus each range op's entry charge (its two
    /// bounds as key and value). The writer calls it under the writer mutex
    /// before the WAL append; the charge joins the memtable's count, released
    /// with it.
    pub(crate) fn charge_range_dels(&self, bytes: u64) {
        self.charge(bytes);
    }

    /// Installs `list`, built by the one writer from the current one with
    /// sequences above every one in it, and charged
    /// ([`Memtable::charge_range_dels`]). The flag is set first, then the list
    /// swapped in.
    pub(crate) fn swap_range_dels(&self, list: Arc<MemFrags>) {
        if !self.has_range_dels.load(AtomicOrdering::Relaxed) {
            self.has_range_dels.store(true, AtomicOrdering::Release);
        }
        self.frags.store(Some(list));
    }

    /// Adds `[start, end) @ seq` to the list and charges it, as the WAL replay
    /// does op by op (one writer, no reader yet).
    pub(crate) fn insert_range(&self, start: &[u8], end: Option<&[u8]>, seq: Seq) -> Result<()> {
        let cur = self.range_dels();
        let before = cur.as_ref().map_or(0, |f| f.bytes());
        let next = match &cur {
            Some(f) => f.insert(start, end, seq)?,
            None => MemFrags::new().insert(start, end, seq)?,
        };
        let added = next
            .bytes()
            .saturating_sub(before)
            .saturating_add(entry_charge(start.len(), end.map_or(0, <[u8]>::len)) as u64);
        self.charge(added);
        self.swap_range_dels(Arc::new(next));
        Ok(())
    }

    /// The largest seq inserted, or 0 when empty.
    pub fn max_seq(&self) -> Seq {
        self.max_seq.load(AtomicOrdering::Acquire)
    }

    /// Calls `f` with the `key_hash` of each distinct user key that has a
    /// version at or below [`Memtable::max_seq`], in key order. A flush builds
    /// its table's filter from this rather than keep a hash per key while it
    /// writes: every user key of the memtable keeps a version in the table, so
    /// these are the table's keys. Walks the map under one epoch guard and
    /// copies nothing but the previous key.
    pub(crate) fn for_each_key_hash(&self, f: &mut dyn FnMut(u64)) {
        let max_seq = self.max_seq();
        let guard = &epoch::pin();
        let mut prev: Option<Vec<u8>> = None;
        for e in self.map.iter(guard) {
            let k = e.key();
            if k.seq > max_seq || prev.as_deref() == Some(&*k.key) {
                continue;
            }
            f(key_hash(&k.key));
            let p = prev.get_or_insert_with(Vec::new);
            p.clear();
            p.extend_from_slice(&k.key);
        }
    }

    /// A point-in-time iterator over `(key, seq, kind, value)` in internal
    /// order: exactly the entries present when it was called.
    ///
    /// It does not copy the map. It captures [`Memtable::max_seq`] now and
    /// streams the entries with `seq <=` that value. Writers are serialised
    /// and assign increasing seqs, so those are exactly the entries present
    /// at the call, and later inserts never appear. It holds its own `Arc`
    /// of the map, so it may outlive the memtable.
    pub fn iter(&self) -> MemIter {
        let max_seq = self.max_seq();
        MemIter(Cursor::new(Arc::clone(&self.map), b"", max_seq))
    }

    /// The entries of [`Memtable::iter`], lent, for a flush. A large value
    /// (over 64 KiB) is not copied: [`MemRange::value`] is empty for it, and
    /// [`MemRange::left_value`] says where it is.
    pub(crate) fn flush_range(&self) -> MemRange {
        let mut c = Cursor::new(Arc::clone(&self.map), b"", self.max_seq());
        c.leave_over = COPIED_VALUE_MAX;
        MemRange(c)
    }
}

impl Drop for Memtable {
    /// Releases the memtable's charge: from the memtables share, or, once
    /// retired, from the reader-held charge, which the `retired` field
    /// releases as it drops. Cursors that still hold the map keep its entries
    /// alive a little longer; a long-lived reader holds the memtable itself
    /// (`VersionPin`), so its entries stay charged while it lives, or none of
    /// it (`DbIter`).
    fn drop(&mut self) {
        let Some(l) = &self.ledger else {
            return;
        };
        match self.retired.get() {
            None => l.release_memtable(self.approximate_bytes() as u64),
            Some(Retired {
                kept: Some(bytes), ..
            }) => l.release_memtable(*bytes),
            Some(_) => {}
        }
    }
}

/// What [`Memtable::insert`] charges one version: its key and value bytes
/// (a tombstone's value is empty) and [`ENTRY_OVERHEAD`]. The write path
/// sums it over a batch before inserting.
pub(crate) fn entry_charge(key_len: usize, value_len: usize) -> usize {
    key_len
        .saturating_add(value_len)
        .saturating_add(ENTRY_OVERHEAD)
}

impl Memtable {
    /// An iterator over `(key, seq, kind, value)` in internal order, from
    /// the first entry whose user key is `>= start`, streaming forward
    /// without copying the map. It holds its own `Arc` of the map, so it
    /// keeps the entries alive after the caller's `Arc` is dropped.
    ///
    /// Every version is yielded, tombstones included; visibility is the
    /// caller's seq filter. Entries inserted after it was created may or
    /// may not appear, and output stays in strictly increasing internal
    /// order either way.
    pub fn range(self: &Arc<Self>, start: &[u8]) -> MemRange {
        MemRange(Cursor::new(Arc::clone(&self.map), start, Seq::MAX))
    }
}

impl MemCell {
    /// As [`Memtable::range`] from the first entry, of the memtable in `cell`,
    /// which it does not keep between refills. Once the memtable is handed
    /// over, the next refill finds nothing, and [`MemRange::moved`] says where
    /// to read on.
    pub(crate) fn range(cell: &Arc<MemCell>) -> MemRange {
        MemRange(Cursor::over(MapRef::Cell(Arc::clone(cell)), b"", Seq::MAX))
    }
}

// ---------------------------------------------------------------------------
// Iterators
// ---------------------------------------------------------------------------

/// The shared iterator: a position in the map and a bounded buffer of
/// entries copied out of it.
///
/// The skiplist's own iterators borrow the map and an epoch guard, and an
/// iterator that owns its `Arc` cannot also hold a borrow of it without
/// `unsafe`; holding a guard across calls would also stall reclamation and
/// tie the iterator to its thread. So the cursor re-seeks under a fresh
/// guard on each refill, and drops the guard before returning: each refill
/// finds the first entry past its position (one O(log n) seek), copies up
/// to [`REFILL`] entries into the buffer by walking level 0, and moves its
/// position to the last entry read.
///
/// The buffer is flat: the keys and values of a refill are copied end to end
/// into two byte vectors, with one [`Slot`] per entry. All three are cleared,
/// not freed, on each refill, so once they have grown to a refill's size,
/// refilling allocates nothing. The current entry is lent out of them
/// ([`MemRange::key`] and the like) until the next step.
///
/// Reverse: a reverse refill re-seeks the same way, to the last entry strictly
/// before its position (or at or before a seek key, or the map's last entry),
/// walks back from there through `Range::next_back` (one O(log n) search per
/// entry: crossbeam's skiplist has no back links), and copies up to the same
/// number of entries, doubling from [`FIRST_REFILL`] to [`REFILL`] as forward.
/// Its buffers grow by the refill's mean entry size rather than
/// [`reserve_for`]'s, so they stay about a refill's bytes whatever the
/// refill's alignment.
struct Cursor {
    map: MapRef,
    /// A refill found the memtable handed over to a table. `done` is set too;
    /// the position is untouched.
    gone: bool,
    /// Key bytes of the buffered entries, end to end.
    keys: Vec<u8>,
    /// Value bytes of the buffered entries, end to end.
    vals: Vec<u8>,
    /// The buffered entries, in order.
    slots: Vec<Slot>,
    /// The next slot to step to; the current entry is slot `pos - 1` when
    /// `valid`.
    pos: usize,
    /// Whether slot `pos - 1` is the current entry.
    valid: bool,
    /// Position: the user key of the last entry read, or the start key
    /// before the first refill.
    key: Vec<u8>,
    /// `None` before the first refill: the next refill starts at the first
    /// entry whose user key is `>= key`. `Some(seq)` after: it starts
    /// strictly after `(key, seq)`.
    after: Option<Seq>,
    /// Entries with a larger seq are skipped; `Seq::MAX` skips none.
    max_seq: Seq,
    /// Entries the next refill reads at most.
    refill: usize,
    /// A forward refill leaves a value longer than this in the map ([`LEFT`]);
    /// `usize::MAX`, but for a flush's cursor.
    leave_over: usize,
    /// A refill reached the end of the map (in reverse: its start).
    done: bool,
    /// The cursor walks backwards. The buffer then holds a reverse refill's
    /// entries in the order they are yielded (internal order descending), so
    /// stepping through it is the same as forward; only the refill differs
    /// ([`Cursor::fill_rev`]). Set by the reverse seeks, cleared by
    /// [`Cursor::seek`]. `prev` on a forward cursor turns it round by a
    /// reverse seek strictly before its current entry (`turn_back`); the merge
    /// above never steps a cursor the other way, it re-seeks.
    rev: bool,
    /// Reverse only, before the first refill: start from the map's last
    /// entry (`seek_to_last`) rather than from `key`.
    from_end: bool,
}

/// One buffered entry: where its key and value lie in the cursor's flat
/// buffers, its seq and kind, and its key's inline prefix, copied from the
/// map key.
#[derive(Debug, Clone, Copy)]
struct Slot {
    prefix: u64,
    key_start: usize,
    key_end: usize,
    val_start: usize,
    val_end: usize,
    seq: Seq,
    kind: Kind,
}

/// The `val_start` of a value left in the map, whose slot's `val_end` is its
/// length. No range starts there, so the slot's bytes in the value buffer are
/// none.
const LEFT: usize = usize::MAX;

impl fmt::Debug for Cursor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cursor")
            .field("buffered", &self.slots.len())
            .field("pos", &self.pos)
            .field("key_len", &self.key.len())
            .field("after", &self.after)
            .field("max_seq", &self.max_seq)
            .field("done", &self.done)
            .finish()
    }
}

impl Cursor {
    /// A cursor at `start`. Reads nothing until the first step.
    fn new(map: Arc<Map>, start: &[u8], max_seq: Seq) -> Self {
        Cursor::over(MapRef::Own(map), start, max_seq)
    }

    fn over(map: MapRef, start: &[u8], max_seq: Seq) -> Self {
        Cursor {
            map,
            gone: false,
            keys: Vec::new(),
            vals: Vec::new(),
            slots: Vec::new(),
            pos: 0,
            valid: false,
            key: start.to_vec(),
            after: None,
            max_seq,
            refill: FIRST_REFILL,
            leave_over: usize::MAX,
            done: false,
            rev: false,
            from_end: false,
        }
    }

    /// Moves back to `start`, as [`Cursor::new`] would, keeping the
    /// buffers' capacity.
    fn seek(&mut self, start: &[u8]) {
        self.clear();
        self.key.clear();
        self.key.extend_from_slice(start);
        self.after = None;
        self.refill = FIRST_REFILL;
        self.done = false;
        self.gone = false;
        self.rev = false;
        self.from_end = false;
    }

    /// Empties the buffer; no entry is current.
    fn clear(&mut self) {
        self.keys.clear();
        self.vals.clear();
        self.slots.clear();
        self.pos = 0;
        self.valid = false;
    }

    /// The current slot, if any.
    #[inline]
    fn slot(&self) -> Option<&Slot> {
        if !self.valid {
            return None;
        }
        self.slots.get(self.pos.wrapping_sub(1))
    }

    /// Steps to the next entry; false at the end.
    fn advance(&mut self) -> bool {
        loop {
            if self.pos < self.slots.len() {
                self.pos += 1;
                self.valid = true;
                return true;
            }
            if self.done {
                self.valid = false;
                return false;
            }
            self.fill();
        }
    }

    /// Steps past every remaining version of the current entry's user key
    /// to the first entry with a larger one; false at the end. From no
    /// current entry it is a plain step.
    fn skip_user_key(&mut self) -> bool {
        let Some(&cur) = self.slot() else {
            return self.advance();
        };
        while self.pos < self.slots.len() {
            let s = self.slots[self.pos];
            self.pos += 1;
            if s.prefix != cur.prefix
                || self.keys.get(s.key_start..s.key_end)
                    != self.keys.get(cur.key_start..cur.key_end)
            {
                return true;
            }
        }
        if self.done {
            self.valid = false;
            return false;
        }
        // Every buffered entry from the current one on has its user key.
        // Refill from strictly after `(key, 0)`: past every version of
        // `key`, whatever its seq, without reading them. The position is
        // normally that key already (the last entry read); it differs only
        // when the last entries read were above `max_seq`.
        if self.keys.get(cur.key_start..cur.key_end) != Some(self.key.as_slice()) {
            let k = self
                .keys
                .get(cur.key_start..cur.key_end)
                .unwrap_or_default();
            self.key.clear();
            self.key.extend_from_slice(k);
        }
        self.after = Some(0);
        self.clear();
        self.advance()
    }

    /// Turns the cursor to reverse; the next [`Cursor::prev`] reaches the last
    /// entry whose user key is `<= key` (the oldest version of the greatest
    /// such key). Keeps the buffers' capacity.
    fn seek_rev(&mut self, key: &[u8]) {
        self.seek_back(key, None);
    }

    /// As [`Cursor::seek_rev`], with `< key`: the refill starts strictly
    /// before `(key, Seq::MAX)`, which sorts before every version of `key`.
    fn seek_rev_before(&mut self, key: &[u8]) {
        self.seek_back(key, Some(Seq::MAX));
    }

    /// Turns the cursor to reverse; the next [`Cursor::prev`] reaches the
    /// map's last entry.
    fn seek_to_last(&mut self) {
        self.seek_back(&[], None);
        self.from_end = true;
    }

    /// The reverse seeks: the next reverse refill reads back from
    /// `(key, 0)` inclusive (`after` `None`: every version of `key`, the
    /// greatest position a version of it can have) or from strictly
    /// before `(key, seq)`.
    fn seek_back(&mut self, key: &[u8], after: Option<Seq>) {
        self.clear();
        self.key.clear();
        self.key.extend_from_slice(key);
        self.after = after;
        self.refill = FIRST_REFILL;
        self.done = false;
        self.gone = false;
        self.rev = true;
        self.from_end = false;
    }

    /// Steps to the previous entry in internal order (skipping those above
    /// `max_seq`); false before the first. On a forward cursor it first
    /// turns around ([`Cursor::turn_back`]).
    fn prev(&mut self) -> bool {
        if !self.rev {
            self.turn_back();
        }
        loop {
            if self.pos < self.slots.len() {
                self.pos += 1;
                self.valid = true;
                return true;
            }
            if self.done {
                self.valid = false;
                return false;
            }
            self.fill_rev();
        }
    }

    /// Turns a forward cursor to reverse in place: the next step back
    /// reaches the entry before the current one, or, with none current,
    /// the entry before the start (if the cursor has read nothing) or the
    /// last entry (if it ran off the end). The merge never needs this (it
    /// seeks to turn); it keeps `prev` total.
    #[cold]
    fn turn_back(&mut self) {
        match self.slot().copied() {
            Some(cur) => {
                let k = self
                    .keys
                    .get(cur.key_start..cur.key_end)
                    .unwrap_or_default()
                    .to_vec();
                self.seek_back(&k, Some(cur.seq));
            }
            None if self.after.is_none() && !self.done => {
                let k = std::mem::take(&mut self.key);
                self.seek_back(&k, Some(Seq::MAX));
            }
            None => self.seek_to_last(),
        }
    }

    /// Steps back past every version of the current entry's user key, to
    /// the last entry (its oldest version) of the greatest smaller user
    /// key; false before the first. From no current entry it is a plain
    /// step back.
    fn skip_user_key_back(&mut self) -> bool {
        let Some(&cur) = self.slot() else {
            return self.prev();
        };
        if !self.rev {
            // A forward cursor: back from before every version of its key.
            let k = self
                .keys
                .get(cur.key_start..cur.key_end)
                .unwrap_or_default()
                .to_vec();
            self.seek_back(&k, Some(Seq::MAX));
            return self.prev();
        }
        while self.pos < self.slots.len() {
            let s = self.slots[self.pos];
            self.pos += 1;
            if s.prefix != cur.prefix
                || self.keys.get(s.key_start..s.key_end)
                    != self.keys.get(cur.key_start..cur.key_end)
            {
                return true;
            }
        }
        if self.done {
            self.valid = false;
            return false;
        }
        // Every buffered entry from the current one on has its user key.
        // Refill from strictly before `(key, Seq::MAX)`: past every version
        // of `key`, whatever its seq, without reading them. The position
        // (the last entry read) is normally that key; it is a smaller one
        // when the last entries read were above `max_seq`, and then the
        // hidden entries between are read again (and skipped again).
        if self.keys.get(cur.key_start..cur.key_end) != Some(self.key.as_slice()) {
            let k = self
                .keys
                .get(cur.key_start..cur.key_end)
                .unwrap_or_default();
            self.key.clear();
            self.key.extend_from_slice(k);
        }
        self.after = Some(Seq::MAX);
        self.from_end = false;
        self.clear();
        self.prev()
    }

    /// The current entry's user key (empty if there is none).
    #[inline]
    fn cur_key(&self) -> &[u8] {
        self.slot()
            .and_then(|s| self.keys.get(s.key_start..s.key_end))
            .unwrap_or_default()
    }

    /// The current entry's value (empty if there is none).
    #[inline]
    fn cur_value(&self) -> &[u8] {
        self.slot()
            .and_then(|s| self.vals.get(s.val_start..s.val_end))
            .unwrap_or_default()
    }

    /// Steps and copies the entry out, for the owning iterators.
    fn next(&mut self) -> Option<Item> {
        if !self.advance() {
            return None;
        }
        let s = *self.slot()?;
        Some((
            self.cur_key().to_vec(),
            s.seq,
            s.kind,
            self.cur_value().to_vec(),
        ))
    }

    /// Reads up to `self.refill` entries past the position into the buffer
    /// (skipping those above `max_seq`; fewer once [`REFILL_BYTES`] are
    /// copied), replacing what it held, and moves
    /// the position to the last one read; sets `done` if the map ended
    /// first.
    fn fill(&mut self) {
        let limit = self.refill;
        self.refill = (limit * 2).min(REFILL);
        self.clear();
        let place;
        let map: &Map = match &self.map {
            MapRef::Own(m) => m,
            MapRef::Cell(c) => {
                place = c.place();
                let Place::Mem(m) = &**place else {
                    (self.gone, self.done) = (true, true);
                    return;
                };
                seam(Point::CellRefill);
                &m.map
            }
        };
        // Seq::MAX sorts before every version of `key`, so `Included` takes
        // them all, including one at `MAX_SEQ`.
        let probe = Probe::new(&self.key, self.after.unwrap_or(Seq::MAX));
        let probe: &dyn LookupKey = &probe;
        let lo = match self.after {
            None => Bound::Included(probe),
            Some(_) => Bound::Excluded(probe),
        };
        let mut read = 0;
        let guard = &epoch::pin();
        let mut last: Option<base::Entry<'_, '_, InternalKey, Entry>> = None;
        for e in map.range::<dyn LookupKey, _>((lo, Bound::Unbounded), guard) {
            let (k, v) = (e.key(), e.value());
            if k.seq <= self.max_seq {
                // Room for a full refill at the first entry (a memtable with
                // none costs nothing), so the buffers do not grow again as the
                // refills double: the slots', and the bytes'.
                // Grow for the rest of a full refill at this entry's sizes,
                // not byte by byte: a buffer grows about once per refill
                // size, and not at all once it holds a full refill.
                let left = REFILL.saturating_sub(read);
                reserve_for(&mut self.keys, k.key.len(), left);
                let key_start = self.keys.len();
                self.keys.extend_from_slice(&k.key);
                let len = v.value.len();
                let (val_start, val_end) = if len > self.leave_over {
                    (LEFT, len)
                } else {
                    reserve_for(&mut self.vals, len, left);
                    let start = self.vals.len();
                    self.vals.extend_from_slice(&v.value);
                    (start, self.vals.len())
                };
                if self.slots.capacity() < REFILL {
                    self.slots.reserve(REFILL);
                }
                self.slots.push(Slot {
                    prefix: k.prefix,
                    key_start,
                    key_end: self.keys.len(),
                    val_start,
                    val_end,
                    seq: k.seq,
                    kind: v.kind,
                });
            }
            read += 1;
            if read == limit || self.keys.len() + self.vals.len() >= REFILL_BYTES {
                last = Some(e);
                break;
            }
        }
        match last {
            Some(e) => {
                let k = e.key();
                self.key.clear();
                self.key.extend_from_slice(&k.key);
                self.after = Some(k.seq);
            }
            None => self.done = true,
        }
    }

    /// The reverse refill. Reads up to `self.refill` entries backwards from
    /// the position (skipping those above `max_seq`; fewer once
    /// [`REFILL_BYTES`] are copied) into the buffer, in the order read
    /// (internal order descending), and moves the position to the last one
    /// read; sets `done` if the map's start came first. The position is `(key,
    /// 0)` inclusive before the first refill of a `seek_rev` (every version of
    /// `key`), the map's end for `seek_to_last`, and else strictly before
    /// `(key, after)`. The skiplist has no back links: each step back is one
    /// search from the top (crossbeam's `next_back`), `O(log n)`. The guard is
    /// dropped before returning, as forward.
    fn fill_rev(&mut self) {
        let limit = self.refill;
        self.refill = (limit * 2).min(REFILL);
        self.clear();
        let place;
        let map: &Map = match &self.map {
            MapRef::Own(m) => m,
            MapRef::Cell(c) => {
                place = c.place();
                let Place::Mem(m) = &**place else {
                    (self.gone, self.done) = (true, true);
                    return;
                };
                seam(Point::CellRefill);
                &m.map
            }
        };
        let probe = Probe::new(&self.key, self.after.unwrap_or(0));
        let probe: &dyn LookupKey = &probe;
        let hi = match self.after {
            _ if self.from_end => Bound::Unbounded,
            None => Bound::Included(probe),
            Some(_) if planted(Canary::MemRevInclusive) => Bound::Included(probe),
            Some(_) => Bound::Excluded(probe),
        };
        let mut read = 0;
        let guard = &epoch::pin();
        let mut last: Option<base::Entry<'_, '_, InternalKey, Entry>> = None;
        for e in map
            .range::<dyn LookupKey, _>((Bound::Unbounded, hi), guard)
            .rev()
        {
            let (k, v) = (e.key(), e.value());
            if k.seq <= self.max_seq {
                // Room for this entry and the rest of a full refill at the
                // refill's mean sizes so far: one large value does not
                // reserve a refill of large values (see `reserve_mean`).
                let (copied, left) = (self.slots.len(), REFILL.saturating_sub(read + 1));
                reserve_mean(&mut self.keys, k.key.len(), copied, left);
                reserve_mean(&mut self.vals, v.value.len(), copied, left);
                let key_start = self.keys.len();
                self.keys.extend_from_slice(&k.key);
                let val_start = self.vals.len();
                self.vals.extend_from_slice(&v.value);
                if self.slots.capacity() < REFILL {
                    self.slots.reserve(REFILL);
                }
                self.slots.push(Slot {
                    prefix: k.prefix,
                    key_start,
                    key_end: self.keys.len(),
                    val_start,
                    val_end: self.vals.len(),
                    seq: k.seq,
                    kind: v.kind,
                });
            }
            read += 1;
            if read == limit || self.keys.len() + self.vals.len() >= REFILL_BYTES {
                last = Some(e);
                break;
            }
        }
        self.from_end = false;
        match last {
            Some(e) => {
                let k = e.key();
                self.key.clear();
                self.key.extend_from_slice(&k.key);
                self.after = Some(k.seq);
            }
            None => self.done = true,
        }
    }
}

/// Makes room in `buf` for `len` more bytes; if it must grow, for `len`
/// bytes for each of `entries` entries, up to [`RESERVE_AHEAD`] bytes (so
/// one large value does not reserve a refill's worth of large values).
#[inline]
fn reserve_for(buf: &mut Vec<u8>, len: usize, entries: usize) {
    if buf.capacity() - buf.len() < len {
        buf.reserve(len.saturating_mul(entries).min(RESERVE_AHEAD).max(len));
    }
}

/// Most bytes a cursor buffer reserves ahead of need: see [`reserve_for`].
const RESERVE_AHEAD: usize = REFILL_BYTES;

/// The reverse refill's growth. Makes room in `buf` for `len` more bytes; if
/// it must grow, for those and for `left` more entries at the mean size of
/// this refill's `copied` entries and this one, up to [`RESERVE_AHEAD`] bytes.
/// Unlike [`reserve_for`], where a large value falls in a refill does not
/// decide how much it reserves (`len` × the entries left would reserve a
/// refill of large values for one met early in it), so a reverse walk's
/// buffers grow to about a refill's bytes, whatever the refills' alignment.
/// Once grown to the largest refill passed, refilling allocates nothing, as
/// forward.
#[inline]
fn reserve_mean(buf: &mut Vec<u8>, len: usize, copied: usize, left: usize) {
    if buf.capacity() - buf.len() < len {
        let mean = (buf.len() + len) / (copied + 1);
        buf.reserve(
            len.saturating_add(mean.saturating_mul(left))
                .min(RESERVE_AHEAD)
                .max(len),
        );
    }
}

/// Iterator returned by [`Memtable::range`].
///
/// Besides `Iterator`, which copies each entry out, it is a lending cursor
/// for the scan merge: `MemRange::advance` steps, and the
/// accessors borrow the current entry from the cursor's buffer until the
/// next step.
#[derive(Debug)]
pub struct MemRange(Cursor);

impl MemRange {
    /// Moves to the first entry whose user key is `>= start`, as a new
    /// `range(start)` would, keeping the buffer. No entry is current until
    /// the next step.
    pub(crate) fn seek(&mut self, start: &[u8]) {
        self.0.seek(start);
    }

    /// Steps to the next entry; false at the end.
    #[inline]
    pub(crate) fn advance(&mut self) -> bool {
        self.0.advance()
    }

    /// Steps to the first entry whose user key is above the current one's;
    /// false at the end.
    pub(crate) fn skip_user_key(&mut self) -> bool {
        self.0.skip_user_key()
    }

    /// The next [`MemRange::prev`] reaches the last entry whose user key is
    /// `<= key`. No entry is current until then.
    pub(crate) fn seek_rev(&mut self, key: &[u8]) {
        self.0.seek_rev(key);
    }

    /// As [`MemRange::seek_rev`], with `< key`.
    pub(crate) fn seek_rev_before(&mut self, key: &[u8]) {
        self.0.seek_rev_before(key);
    }

    /// The next [`MemRange::prev`] reaches the last entry.
    pub(crate) fn seek_to_last(&mut self) {
        self.0.seek_to_last();
    }

    /// Steps to the previous entry; false before the first.
    pub(crate) fn prev(&mut self) -> bool {
        self.0.prev()
    }

    /// Steps back to the last entry of the greatest user key below the current
    /// one's; false before the first.
    pub(crate) fn skip_user_key_back(&mut self) -> bool {
        self.0.skip_user_key_back()
    }

    /// The current entry's user key.
    #[inline]
    pub(crate) fn key(&self) -> &[u8] {
        self.0.cur_key()
    }

    /// [`key_prefix`] of the current entry's user key, kept from the map.
    #[inline]
    pub(crate) fn prefix(&self) -> u64 {
        self.0.slot().map_or(0, |s| s.prefix)
    }

    /// The current entry's seq.
    #[inline]
    pub(crate) fn seq(&self) -> Seq {
        self.0.slot().map_or(0, |s| s.seq)
    }

    /// The current entry's kind.
    #[inline]
    pub(crate) fn kind(&self) -> Kind {
        self.0.slot().map_or(Kind::Value, |s| s.kind)
    }

    /// The current entry's value (empty for a tombstone).
    #[inline]
    pub(crate) fn value(&self) -> &[u8] {
        self.0.cur_value()
    }

    /// The current entry's value, if the cursor left it in the map (only a
    /// [`Memtable::flush_range`] does).
    pub(crate) fn left_value(&self) -> Option<MemValue> {
        let s = self.0.slot().filter(|s| s.val_start == LEFT)?;
        let MapRef::Own(map) = &self.0.map else {
            return None; // only a flush's cursor leaves values
        };
        Some(MemValue {
            map: Arc::clone(map),
            key: self.key().into(),
            seq: s.seq,
            len: s.val_end,
        })
    }

    /// After a step, either way, that returned false: whether that is because
    /// the memtable was handed over ([`MemCell`]), and then where to read on.
    #[cold]
    pub(crate) fn moved(&self) -> Option<Moved<'_>> {
        let c = &self.0;
        let MapRef::Cell(cell) = &c.map else {
            return None;
        };
        if !c.gone {
            return None;
        }
        match &**cell.place() {
            Place::Mem(_) => None,
            Place::Table(t) => Some(Moved {
                table: Arc::clone(t),
                key: &c.key,
                after: c.after,
                rev: c.rev,
                from_end: c.from_end,
            }),
        }
    }

    /// Bytes of buffers the cursor holds (a long-lived iterator charges them):
    /// its flat key, value and slot buffers and its position key.
    pub(crate) fn buffer_bytes(&self) -> usize {
        let c = &self.0;
        c.keys.capacity()
            + c.vals.capacity()
            + c.slots.capacity() * size_of::<Slot>()
            + c.key.capacity()
    }
}

impl Iterator for MemRange {
    type Item = (Vec<u8>, Seq, Kind, Vec<u8>);

    fn next(&mut self) -> Option<Self::Item> {
        self.0.next()
    }
}

/// A value left in its memtable, by its key and seq. Each read looks it up
/// again, so nothing borrows the map or holds an epoch guard in between. Its
/// `Arc` of the map keeps the entry alive, whatever happens to the memtable,
/// and an entry never changes once inserted.
#[derive(Clone)]
pub(crate) struct MemValue {
    map: Arc<Map>,
    key: Box<[u8]>,
    seq: Seq,
    len: usize,
}

impl fmt::Debug for MemValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemValue")
            .field("key_len", &self.key.len())
            .field("seq", &self.seq)
            .field("len", &self.len)
            .finish()
    }
}

impl MemValue {
    /// The value's length.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Calls `f` with the value (of [`MemValue::len`] bytes), in place under
    /// an epoch guard: `f` must be short, and do no I/O.
    pub(crate) fn read<R>(&self, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
        let probe = Probe::new(&self.key, self.seq);
        let probe: &dyn LookupKey = &probe;
        let guard = &epoch::pin();
        self.map
            .lower_bound(Bound::Included(probe), guard)
            .filter(|e| e.key().seq == self.seq && *e.key().key == *self.key)
            .map(|e| &e.value().value)
            .filter(|v| v.len() == self.len)
            .map(|v| f(v))
            .ok_or_else(|| {
                // Unreachable: see the type's docs.
                Error::InvalidArgument(format!(
                    "memtable: the value of {} B at seq {} is not where a flush left it",
                    self.len, self.seq
                ))
            })
    }
}

/// Iterator returned by [`Memtable::iter`].
#[derive(Debug)]
pub struct MemIter(Cursor);

impl Iterator for MemIter {
    type Item = (Vec<u8>, Seq, Kind, Vec<u8>);

    fn next(&mut self) -> Option<Self::Item> {
        self.0.next()
    }
}

#[cfg(test)]
mod tests;

/// Tests of the reverse cursor.
#[cfg(test)]
mod rev_tests;

/// Tests for rules that `tests.rs` does not cover.
#[cfg(test)]
mod edge_tests {
    use super::Memtable;
    use crate::key::{Kind, MAX_SEQ};

    /// A tombstone's value argument is ignored and stored empty.
    #[test]
    fn tombstone_value_argument_is_ignored() {
        let m = Memtable::new();
        m.insert(b"k", 4, Kind::Tombstone, b"ignored");
        assert_eq!(m.get(b"k", MAX_SEQ), Some((4, Kind::Tombstone, vec![])));
        let all: Vec<_> = m.iter().collect();
        assert_eq!(all, vec![(b"k".to_vec(), 4, Kind::Tombstone, vec![])]);
        assert!(m.approximate_bytes() >= 1);
    }

    /// Inserting the same (key, seq) twice is a caller bug.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "duplicate insert")]
    fn duplicate_key_and_seq_panics_in_debug() {
        let m = Memtable::new();
        m.insert(b"k", 1, Kind::Value, b"a");
        m.insert(b"k", 1, Kind::Value, b"b");
    }

    /// Snapshot reads across refills: `iter()` streams through a bounded
    /// buffer, and inserts made between refills (before, inside and after the
    /// cursor) never appear, because it filters by the `max_seq` captured at
    /// the call.
    #[test]
    fn iter_ignores_inserts_made_between_refills() {
        use super::REFILL;
        let m = Memtable::new();
        let n = 5 * REFILL as u64;
        let key = |i: u64| format!("k{i:06}").into_bytes();
        for i in 0..n {
            m.insert(&key(2 * i), i + 1, Kind::Value, &i.to_le_bytes());
        }
        let mut it = m.iter();
        let mut got = Vec::new();
        let mut seq = n;
        for step in 0..n {
            got.extend(it.next());
            // Odd keys interleave with the even ones; also a newer version
            // of an even key and a key past the end.
            for k in [
                key(2 * step + 1),
                key(2 * (n - 1 - step)),
                key(4 * n + step),
            ] {
                seq += 1;
                m.insert(&k, seq, Kind::Value, b"late");
            }
        }
        got.extend(it);
        let want: Vec<_> = (0..n)
            .map(|i| (key(2 * i), i + 1, Kind::Value, i.to_le_bytes().to_vec()))
            .collect();
        assert_eq!(got, want);
    }

    /// The lending range cursor skips every version of a key, across refills
    /// (more versions than a refill holds), lends the same entries as the
    /// owning iterator, and reuses its buffers on `seek`.
    #[test]
    fn range_cursor_skips_versions_across_refills() {
        use super::REFILL;
        use std::sync::Arc;
        let m = Arc::new(Memtable::new());
        let mut seq = 0;
        for (k, versions) in [(&b"a"[..], 3), (b"b", 3 * REFILL + 5), (b"c", 1), (b"d", 2)] {
            for _ in 0..versions {
                seq += 1;
                m.insert(k, seq, Kind::Value, &seq.to_le_bytes());
            }
        }
        let mut r = m.range(b"");
        let mut firsts = Vec::new();
        let mut more = r.advance();
        while more {
            firsts.push((r.key().to_vec(), r.seq(), r.value().to_vec()));
            more = r.skip_user_key();
        }
        let newest = |k: &[u8]| {
            let (_, s, _, v) = m.range(k).next().unwrap();
            (k.to_vec(), s, v)
        };
        assert_eq!(
            firsts,
            vec![newest(b"a"), newest(b"b"), newest(b"c"), newest(b"d")]
        );
        // From the middle of a long run: the next key, wherever the refill
        // boundary falls.
        for skip in [0, 1, REFILL - 1, REFILL, 2 * REFILL + 3] {
            r.seek(b"b");
            assert!(r.advance());
            for _ in 0..skip {
                assert!(r.advance());
            }
            assert_eq!(r.key(), b"b");
            assert!(r.skip_user_key());
            assert_eq!(r.key(), b"c", "after {skip} steps");
        }
        // Lending and owning agree entry for entry.
        r.seek(b"");
        let owned: Vec<_> = m.range(b"").collect();
        for e in &owned {
            assert!(r.advance());
            assert_eq!(
                (r.key(), r.seq(), r.kind(), r.value()),
                (&e.0[..], e.1, e.2, &e.3[..])
            );
        }
        assert!(!r.advance());
        assert!(!r.skip_user_key());
    }

    /// `skip_user_key` on a cursor with a `max_seq` (as `iter()` makes), where
    /// the last entry a refill reads is above `max_seq`, so its position is a
    /// different key from the current one. The skip must restart after the
    /// current key, not after the position, or it would also skip the position
    /// key's visible versions.
    #[test]
    fn skip_user_key_with_max_seq_restarts_after_the_current_key() {
        use super::{Cursor, FIRST_REFILL};
        use std::sync::Arc;
        let m = Memtable::new();
        // FIRST_REFILL - 1 versions of `a`, then `b`'s hidden version, so
        // the first refill ends on `b@1000`, which it does not buffer.
        let hidden = 1000;
        let a_versions = FIRST_REFILL as u64 - 1;
        for seq in 1..=a_versions {
            m.insert(b"a", seq, Kind::Value, b"a");
        }
        m.insert(b"b", hidden, Kind::Value, b"hidden");
        m.insert(b"b", 50, Kind::Value, b"b");
        m.insert(b"c", 60, Kind::Value, b"c");
        let mut c = Cursor::new(Arc::clone(&m.map), b"", 100);
        assert!(c.advance());
        assert_eq!(
            (c.cur_key(), c.slot().unwrap().seq),
            (&b"a"[..], a_versions)
        );
        // The refill's position is past the current key.
        assert_eq!(c.key, b"b");
        assert!(c.skip_user_key());
        assert_eq!(
            (c.cur_key(), c.slot().unwrap().seq, c.cur_value()),
            (&b"b"[..], 50, &b"b"[..])
        );
        assert!(c.skip_user_key());
        assert_eq!(c.cur_key(), b"c");
        assert!(!c.skip_user_key());
    }

    /// A refill stops at its byte limit in both directions, at every size of
    /// value around it, and loses or repeats no entry.
    #[test]
    fn refills_stop_at_the_byte_limit_both_ways() {
        use super::REFILL_BYTES;
        use std::sync::Arc;
        let m = Arc::new(Memtable::new());
        let longest = REFILL_BYTES + 1;
        let lens = [
            60 << 10,
            0,
            REFILL_BYTES,
            1,
            longest,
            REFILL_BYTES - 1,
            100 << 10,
        ];
        for i in 0..150u64 {
            let len = lens[i as usize % lens.len()];
            m.insert(
                format!("k{i:04}").as_bytes(),
                i + 1,
                Kind::Value,
                &vec![i as u8; len],
            );
        }
        let mut c = m.range(b"");
        let (mut seen, mut most) = (0, 0);
        while c.advance() {
            seen += 1;
            assert_eq!(c.seq(), seen);
            assert_eq!(c.value().len(), lens[(seen as usize - 1) % lens.len()]);
            assert!(c.value().iter().all(|&b| b == (seen - 1) as u8));
            most = most.max(c.0.vals.len());
        }
        assert_eq!(seen, 150);
        c.seek_to_last();
        while c.prev() {
            assert_eq!(c.seq(), seen);
            assert_eq!(c.value().len(), lens[(seen as usize - 1) % lens.len()]);
            seen -= 1;
            most = most.max(c.0.vals.len());
        }
        assert_eq!(seen, 0);
        assert!(most < REFILL_BYTES + longest, "{most} B in one refill");
    }

    /// A flush's cursor copies values up to 64 KiB and leaves longer ones,
    /// each found again at its own version, also once the memtable is gone.
    #[test]
    fn a_flush_range_leaves_large_values() {
        use super::COPIED_VALUE_MAX;
        let m = Memtable::new();
        let want = [
            (&b"a"[..], 4, COPIED_VALUE_MAX + 1),
            (b"a", 2, COPIED_VALUE_MAX + 2),
            (b"b", 3, COPIED_VALUE_MAX),
            (b"c", 1, 10),
        ];
        for &(k, seq, len) in &want {
            m.insert(k, seq, Kind::Value, &vec![seq as u8; len]);
        }
        let mut c = m.flush_range();
        let mut left = Vec::new();
        for &(k, seq, len) in &want {
            assert!(c.advance());
            assert_eq!((c.key(), c.seq()), (k, seq));
            match c.left_value() {
                Some(v) => {
                    assert_eq!((v.len(), c.value()), (len, &b""[..]));
                    left.push((v, seq));
                }
                None => assert_eq!(c.value(), vec![seq as u8; len]),
            }
        }
        assert!(!c.advance());
        assert!(c.left_value().is_none());
        assert!(c.buffer_bytes() < 512 << 10, "{} B", c.buffer_bytes());
        drop((c, m));
        assert_eq!(left.len(), 2);
        for (v, seq) in left {
            assert!(v.read(|b| b == vec![seq as u8; v.len()]).unwrap());
        }
    }

    /// The charge is derived from the current types (the key with its inline
    /// prefix, the value, and the skiplist node's count word and average
    /// two-pointer tower), so it does not undercount them.
    #[test]
    fn entry_overhead_matches_the_size_formula_on_current_types() {
        use std::mem::size_of;
        use std::sync::atomic::AtomicUsize;
        let want = size_of::<super::InternalKey>()
            + size_of::<super::Entry>()
            + size_of::<AtomicUsize>()
            + 2 * size_of::<usize>();
        assert_eq!(super::ENTRY_OVERHEAD, want);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<super::InternalKey>(), 32);
            assert_eq!(super::ENTRY_OVERHEAD, 80);
        }
    }

    /// Every entry costs at least one byte, so a flood of empty-key,
    /// empty-value entries still grows the estimate and triggers a flush.
    #[test]
    fn empty_entries_still_count_toward_approximate_bytes() {
        const N: u64 = 1000;
        let m = Memtable::new();
        for seq in 1..=N {
            m.insert(b"", seq, Kind::Value, b"");
        }
        assert!(
            m.approximate_bytes() >= N as usize,
            "approximate_bytes {} below {N} empty entries",
            m.approximate_bytes()
        );
    }

    /// A panic while the write lock is held (the duplicate-insert
    /// `debug_assert`) poisons the lock; the memtable recovers the guard,
    /// keeps the original entry and accepts new inserts.
    #[cfg(debug_assertions)]
    #[test]
    fn duplicate_insert_panic_leaves_memtable_usable() {
        let m = Memtable::new();
        m.insert(b"k", 1, Kind::Value, b"a");

        let joined =
            std::thread::scope(|s| s.spawn(|| m.insert(b"k", 1, Kind::Value, b"b")).join());
        assert!(joined.is_err(), "duplicate insert should have panicked");

        assert_eq!(m.get(b"k", MAX_SEQ), Some((1, Kind::Value, b"a".to_vec())));
        let all: Vec<_> = m.iter().collect();
        assert_eq!(all, vec![(b"k".to_vec(), 1, Kind::Value, b"a".to_vec())]);
        assert_eq!(m.max_seq(), 1);

        m.insert(b"k", 2, Kind::Value, b"c");
        assert_eq!(m.get(b"k", MAX_SEQ), Some((2, Kind::Value, b"c".to_vec())));
        assert_eq!(m.get(b"k", 1), Some((1, Kind::Value, b"a".to_vec())));
        assert_eq!(m.max_seq(), 2);
    }
}
