//! The memtable: an in-memory sorted buffer of recent writes.
//!
//! Entries are kept in internal order (user key ascending, sequence number
//! descending; see [`crate::key::cmp_internal`]). Reads take a snapshot
//! sequence number and see the newest version at or below it. Tombstones are
//! entries like any other; the memtable does not hide them.
//!
//! Slice F1: a concurrent skiplist keyed by [`InternalKey`], as in LevelDB,
//! RocksDB and Pebble. One writer inserts (the engine's writer mutex
//! serialises writers); readers seek and walk without locks. Entries are
//! never modified or removed after insert.
//!
//! - **No reference counts on reads (slice 016).** The map is
//!   [`crossbeam_skiplist::base::SkipList`] on the default epoch collector.
//!   Every call pins its own epoch guard and drops it before returning, so
//!   no guard outlives a call. Reads use the guard-scoped `lower_bound` and
//!   `range`, which write no per-node count. Only `insert` touches a count,
//!   on the writer's own new node, and releases it at once.
//!
//! - **Comparator.** [`InternalKey`]'s `Ord` is the hot operation of every
//!   seek. Slice 016: each key carries an inline `u64` prefix (its first 8
//!   bytes, big-endian, zero-padded; [`key_prefix`]), compared first. Only
//!   on a prefix tie does it read the boxed key: the length decides when
//!   either key is at most 8 bytes long, otherwise the SIMD `mismatch`
//!   kernel finds the first differing byte after the prefix, and the seq
//!   (descending) breaks a full tie.
//! - **Lookups do not allocate.** The map key borrows as `dyn LookupKey`,
//!   so `get` and the iterators seek with a stack-held `(key, seq)` probe.
//! - **Iterators stream.** [`Memtable::range`] and [`Memtable::iter`] hold
//!   an `Arc` of the map and refill a small bounded buffer (at most
//!   [`REFILL`] entries) by seeking strictly past the last entry they read.
//!   A step is amortised O(1); nothing copies the map.
//! - **Accounting.** `approximate_bytes` and `max_seq` are atomics.

use std::borrow::Borrow;
use std::cmp::Ordering;
use std::collections::VecDeque;
use std::fmt;
use std::mem::size_of;
use std::ops::Bound;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

use crossbeam_epoch as epoch;
use crossbeam_skiplist::base::{self, SkipList};

use crate::key::{Kind, Seq};

/// Estimated bookkeeping bytes per entry on top of its key and value bytes,
/// derived from the current types: the map's key and value structs (the key
/// includes slice 016's 8-byte inline prefix) plus the skiplist node's own
/// fields ([`NODE_OVERHEAD`]). 80 bytes on 64-bit targets. An estimate only;
/// it is used to decide when to flush, never persisted.
///
/// Allocator rounding (size classes) is left out: it depends on the
/// allocator. With 16-byte keys and 100-byte values the charge matches the
/// bytes the memtable requests from the allocator
/// (`tests/memtable_prefix_heap.rs`).
const ENTRY_OVERHEAD: usize = size_of::<InternalKey>() + size_of::<Entry>() + NODE_OVERHEAD;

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

/// Entries the first refill reads. Short scans (YCSB E's are 1..=100 keys)
/// often stop within it, so it is smaller than [`REFILL`] to waste fewer
/// copies; later refills read [`REFILL`].
const FIRST_REFILL: usize = 32;

type Map = SkipList<InternalKey, Entry>;

/// One item of [`MemRange`] and [`MemIter`]: `(key, seq, kind, value)`.
type Item = (Vec<u8>, Seq, Kind, Vec<u8>);

/// An in-memory sorted buffer of entries. `Send + Sync`: one writer inserts
/// while readers on other threads call `get`, `iter` and `range`.
pub struct Memtable {
    /// Shared with every open iterator, which keeps it alive.
    map: Arc<Map>,
    /// Sum of key, value and [`ENTRY_OVERHEAD`] bytes over every insert.
    bytes: AtomicUsize,
    /// Largest seq inserted; 0 (reserved, never a write's seq) when empty.
    /// Stored (release) after the entry is in the map, so a reader that
    /// loads it (acquire) finds every entry up to it in the map.
    max_seq: AtomicU64,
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
/// for `mismatch`; see requirement 3 in the slice 016 notes below).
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

/// The inline prefix of a user key (slice 016, requirement 1): its first 8
/// bytes read as a big-endian `u64`, zero-padded on the right when the key
/// is shorter than 8 bytes.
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

/// Internal-key order with the inline prefix compared first (slice 016,
/// requirement 1); equal to [`cmp_internal_simd`] (and so to
/// [`crate::key::cmp_internal`]) whenever `ap == key_prefix(a)` and `bp ==
/// key_prefix(b)`.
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
/// number, ordered by [`cmp_prefixed`] (user key ascending, then seq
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
        Memtable {
            // `epoch::pin` pins on the default collector, so the map must
            // use it too (the skiplist asserts that a guard's collector is
            // its own).
            map: Arc::new(SkipList::new(epoch::default_collector().clone())),
            bytes: AtomicUsize::new(0),
            max_seq: AtomicU64::new(0),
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
        let added = key
            .len()
            .saturating_add(value.len())
            .saturating_add(ENTRY_OVERHEAD);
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
        // Saturating add. A CAS loop rather than `fetch_add` so the count
        // never wraps; with one writer the first attempt succeeds.
        let mut cur = self.bytes.load(AtomicOrdering::Relaxed);
        while let Err(now) = self.bytes.compare_exchange_weak(
            cur,
            cur.saturating_add(added),
            AtomicOrdering::Relaxed,
            AtomicOrdering::Relaxed,
        ) {
            cur = now;
        }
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

    /// Whether nothing has been inserted.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// The largest seq inserted, or 0 when empty.
    pub fn max_seq(&self) -> Seq {
        self.max_seq.load(AtomicOrdering::Acquire)
    }

    /// A point-in-time iterator over `(key, seq, kind, value)` in internal
    /// order: exactly the entries present when it was called.
    ///
    /// It does not copy the map. It captures [`Memtable::max_seq`] now and
    /// streams the entries with `seq <=` that value. Writers are serialised
    /// and assign increasing seqs, so those are exactly the entries present
    /// at the call, and later inserts never appear. It holds its own `Arc`
    /// of the map, so it may outlive the memtable. Flush reads through it.
    pub fn iter(&self) -> MemIter {
        let max_seq = self.max_seq();
        MemIter(Cursor::new(Arc::clone(&self.map), b"", max_seq))
    }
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
/// guard on each refill, and drops the guard before returning: each refill finds the first entry past its position (one
/// O(log n) seek), copies up to [`REFILL`] entries into the buffer by
/// walking level 0, and moves its position to the last entry read.
struct Cursor {
    map: Arc<Map>,
    /// Entries read, not yet yielded.
    buf: VecDeque<Item>,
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
    /// A refill reached the end of the map.
    done: bool,
}

impl fmt::Debug for Cursor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cursor")
            .field("buffered", &self.buf.len())
            .field("key_len", &self.key.len())
            .field("after", &self.after)
            .field("max_seq", &self.max_seq)
            .field("done", &self.done)
            .finish()
    }
}

impl Cursor {
    /// A cursor at `start`. Reads nothing until the first `next`.
    fn new(map: Arc<Map>, start: &[u8], max_seq: Seq) -> Self {
        Cursor {
            map,
            buf: VecDeque::new(),
            key: start.to_vec(),
            after: None,
            max_seq,
            refill: FIRST_REFILL,
            done: false,
        }
    }

    fn next(&mut self) -> Option<Item> {
        loop {
            if let Some(e) = self.buf.pop_front() {
                return Some(e);
            }
            if self.done {
                return None;
            }
            self.fill();
        }
    }

    /// Reads up to `self.refill` entries past the position into the buffer
    /// (skipping those above `max_seq`) and moves the position to the last
    /// one read; sets `done` if the map ended first.
    fn fill(&mut self) {
        let limit = self.refill;
        self.refill = REFILL;
        if self.buf.capacity() < limit {
            self.buf.reserve(limit);
        }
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
        for e in self
            .map
            .range::<dyn LookupKey, _>((lo, Bound::Unbounded), guard)
        {
            let (k, v) = (e.key(), e.value());
            if k.seq <= self.max_seq {
                self.buf
                    .push_back((k.key.to_vec(), k.seq, v.kind, v.value.to_vec()));
            }
            read += 1;
            if read == limit {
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
}

/// Iterator returned by [`Memtable::range`].
#[derive(Debug)]
pub struct MemRange(Cursor);

impl Iterator for MemRange {
    type Item = (Vec<u8>, Seq, Kind, Vec<u8>);

    fn next(&mut self) -> Option<Self::Item> {
        self.0.next()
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

/// Implementer tests for maintainer rulings not covered by `tests.rs`.
#[cfg(test)]
mod ruling_tests {
    use super::Memtable;
    use crate::key::{Kind, MAX_SEQ};

    /// Ruling: a tombstone's value argument is ignored and stored empty.
    #[test]
    fn tombstone_value_argument_is_ignored() {
        let m = Memtable::new();
        m.insert(b"k", 4, Kind::Tombstone, b"ignored");
        assert_eq!(m.get(b"k", MAX_SEQ), Some((4, Kind::Tombstone, vec![])));
        let all: Vec<_> = m.iter().collect();
        assert_eq!(all, vec![(b"k".to_vec(), 4, Kind::Tombstone, vec![])]);
        assert!(m.approximate_bytes() >= 1);
    }

    /// Ruling: inserting the same (key, seq) twice is a caller bug.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "duplicate insert")]
    fn duplicate_key_and_seq_panics_in_debug() {
        let m = Memtable::new();
        m.insert(b"k", 1, Kind::Value, b"a");
        m.insert(b"k", 1, Kind::Value, b"b");
    }

    /// Ruling 3 across refills: `iter()` streams through a bounded buffer,
    /// and inserts made between refills (before, inside and after the
    /// cursor) never appear, because it filters by the `max_seq` captured
    /// at the call.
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

    /// maintainer ruling (slice 016): the charge is derived from the
    /// current types (the key with its inline prefix, the value, and the
    /// skiplist node's count word and average two-pointer tower), so it
    /// does not undercount them.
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

    /// Review finding 1: every entry costs at least one byte, so a flood of
    /// empty-key, empty-value entries still grows the estimate and triggers
    /// a flush.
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

    /// Review finding 2: a panic while the write lock is held (the
    /// duplicate-insert `debug_assert`) poisons the lock; the memtable
    /// recovers the guard, keeps the original entry and accepts new inserts.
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
