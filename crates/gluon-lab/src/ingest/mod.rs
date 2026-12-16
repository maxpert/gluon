//! Spike P2: active buffer, SIMD-assisted seal and flush (`the design notes`).
//!
//! Design reference: design 03 §2 (active buffer, frozen runs, seal, flush).
//! This is a spike: correct, as `tests/ingest_*.rs` show against a
//! `BTreeMap` model and against M0, but not durable. No WAL, no recovery.
//!
//! # Seams (fixed by the red tests)
//!
//! - [`ActiveBuffer`]: a fixed-capacity append arena with an index for point
//!   reads. Capacity is a constructor parameter, in arena bytes.
//! - [`ActiveBuffer::seal`]: sorts the records by `(key ascending, seq
//!   descending)` with the sort named by [`SealSort`], and emits design 03
//!   §1.3 `GB2` data pages into a [`FrozenRun`] held in memory.
//! - [`FrozenRun::iter`]: the run's entries in page order.
//! - [`flush`]: writes a run's pages to a file through `Fs`, with one
//!   append and one sync.
//! - [`Ingest`]: the active buffer plus the frozen runs, newest first.
//!   `get` checks the active buffer, then the frozen runs newest to oldest.
//!
//! P1 owns the `GB2` page builder in `crate::page`. Until it is merged, this
//! module carries its own minimal page writer (slice file, "Reads").

mod buffer;
mod flush;
mod page;
mod run;
mod sort;

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use gluon_simd::SimdLevel;
use gluon_storage::key::Kind;

pub use buffer::ActiveBuffer;
pub use flush::{flush, flush_many, read_runs};
pub use run::{FrozenRun, RunEntry, RunIter};

/// Bytes in a page (design 03 §1.1).
pub const PAGE_SIZE: usize = 4096;

/// Largest key, in bytes (design 03 §0.1, format constant).
pub const MAX_KEY_LEN: usize = 1024;

/// Largest value this spike accepts, in bytes: the inline limit of design
/// 03 §1.3. Overflow values (§1.4) are out of scope for P2, so a longer
/// value is rejected rather than moved to an overflow extent.
pub const MAX_VALUE_LEN: usize = 2048;

/// Why a write was refused. A refused write changes nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IngestError {
    /// The record does not fit in the active buffer's remaining capacity.
    /// [`Ingest`] answers this by sealing; only [`ActiveBuffer`] returns it.
    Full,
    /// The key is longer than [`MAX_KEY_LEN`]; carries the length.
    KeyTooLong(usize),
    /// The value is longer than [`MAX_VALUE_LEN`]; carries the length.
    ValueTooLong(usize),
}

/// The newest version of a key in one source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lookup<'a> {
    /// The key holds this value (possibly empty).
    Value(&'a [u8]),
    /// The key is deleted.
    Deleted,
}

/// How [`ActiveBuffer::seal`] orders records.
///
/// Every variant except the canary must produce byte-identical runs for the
/// same buffer contents (acceptance 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SealSort {
    /// A plain comparison sort on full keys, then seq descending. No SIMD,
    /// no prefixes: the oracle.
    Scalar,
    /// The sort on fixed-width key prefixes, falling back to a full-key
    /// comparison on prefix ties. Since slice 057 the column is sorted by
    /// `slice::sort_unstable` at every level (the `gluon-simd` sort kernel
    /// was deleted), so this is [`SealSort::PrefixStd`]; the level is kept
    /// so existing callers and saved spike results keep their names.
    Simd(SimdLevel),
    /// **Canary only** (acceptance 3). Exactly [`SealSort::Simd`] with the
    /// full-key fallback removed: records whose prefixes tie stay in
    /// whatever order the prefix pass leaves them. It must still build a
    /// run without panicking; the differential test must then catch the
    /// misordered run on key shape 3.
    #[doc(hidden)]
    PrefixOnlyCanary(SimdLevel),
    /// **Benchmark comparator.** The prefix sort with the column sorted by
    /// `slice::sort_unstable`; the full-key fallback is kept, so the run is
    /// byte-identical.
    #[doc(hidden)]
    PrefixStd,
    /// **Benchmark comparator.** The prefix sort with the column sorted by
    /// an LSD radix sort; the full-key fallback is kept.
    #[doc(hidden)]
    PrefixRadix,
}

pub use sort::radix_sort_u64;

/// The ingest path of one store: an active buffer and frozen runs.
///
/// Sequence numbers start at 1 and rise by one per write. Frozen runs get
/// object ids 1, 2, 3, ... in seal order.
#[derive(Debug)]
pub struct Ingest {
    active: ActiveBuffer,
    /// Newest first.
    frozen: Vec<FrozenRun>,
    sort: SealSort,
    next_seq: u64,
    next_object: u64,
}

impl Ingest {
    /// An empty ingest path whose active buffers hold `capacity` arena
    /// bytes, sealed with `sort`. Any capacity of at least 8 KiB accepts
    /// every record within the key and value limits.
    pub fn new(capacity: usize, sort: SealSort) -> Ingest {
        Ingest {
            active: ActiveBuffer::with_capacity(capacity),
            frozen: Vec::new(),
            sort,
            next_seq: 1,
            next_object: 1,
        }
    }

    /// Sets `key` to `value` and returns the write's seq. Seals first when
    /// the record does not fit in the active buffer.
    pub fn put(&mut self, key: &[u8], value: &[u8]) -> Result<u64, IngestError> {
        self.write(key, Some(value))
    }

    /// Deletes `key` and returns the write's seq. Seals first when the
    /// record does not fit in the active buffer.
    pub fn delete(&mut self, key: &[u8]) -> Result<u64, IngestError> {
        self.write(key, None)
    }

    fn write(&mut self, key: &[u8], value: Option<&[u8]>) -> Result<u64, IngestError> {
        let seq = self.next_seq;
        let apply = |b: &mut ActiveBuffer| match value {
            Some(v) => b.put(seq, key, v),
            None => b.delete(seq, key),
        };
        match apply(&mut self.active) {
            Err(IngestError::Full) if !self.active.is_empty() => {
                self.seal();
                apply(&mut self.active)?;
            }
            r => r?,
        }
        self.next_seq += 1;
        Ok(seq)
    }

    /// The newest live value of `key`: the active buffer first, then the
    /// frozen runs newest to oldest. A tombstone ends the search with `None`.
    pub fn get(&self, key: &[u8]) -> Option<&[u8]> {
        let found = self
            .active
            .get(key)
            .or_else(|| self.frozen.iter().find_map(|r| r.get(key)))?;
        match found {
            Lookup::Value(v) => Some(v),
            Lookup::Deleted => None,
        }
    }

    /// Seals the active buffer into a frozen run, which becomes the newest,
    /// and starts an empty buffer. Returns the new run, or `None` (and
    /// changes nothing) when the active buffer is empty.
    pub fn seal(&mut self) -> Option<&FrozenRun> {
        if self.active.is_empty() {
            return None;
        }
        let run = self.active.seal(self.next_object, self.sort);
        self.next_object += 1;
        self.active.clear();
        self.frozen.insert(0, run);
        self.frozen.first()
    }

    /// The active buffer.
    pub fn active(&self) -> &ActiveBuffer {
        &self.active
    }

    /// The frozen runs, newest first.
    pub fn frozen(&self) -> &[FrozenRun] {
        &self.frozen
    }

    /// Removes every frozen run and returns them oldest first: the order a
    /// flush writes them in. After this, reads no longer see their entries.
    ///
    /// For the P2 benchmark, which flushes runs and then drops them. The
    /// engine would install each flushed run as a table instead.
    #[doc(hidden)]
    pub fn take_frozen(&mut self) -> Vec<FrozenRun> {
        let mut runs = std::mem::take(&mut self.frozen);
        runs.reverse();
        runs
    }

    /// Every live `(key, value)` pair over the active buffer and all
    /// frozen runs, in ascending key order; the newest version of each key
    /// wins and tombstones hide the key.
    ///
    /// A k-way merge that trusts each source's order: the active buffer
    /// sorted with this store's [`SealSort`], then every run in page order.
    /// Not a hot path in P2 (P3 measures scans).
    pub fn iter(&self) -> IngestIter<'_> {
        let active: Vec<RunEntry> = sort::seal_order(&self.active, self.sort)
            .into_iter()
            .map(|off| {
                let r = self.active.record(off as usize);
                RunEntry {
                    key: r.key.to_vec(),
                    seq: r.seq,
                    kind: r.kind,
                    value: r.value.to_vec(),
                }
            })
            .collect();
        let mut sources: Vec<Box<dyn Iterator<Item = RunEntry> + '_>> = Vec::new();
        sources.push(Box::new(active.into_iter()));
        for run in &self.frozen {
            sources.push(Box::new(run.iter()));
        }
        let mut heap = BinaryHeap::new();
        for (rank, src) in sources.iter_mut().enumerate() {
            if let Some(e) = src.next() {
                heap.push(Reverse(Head::new(e, rank)));
            }
        }
        IngestIter {
            sources,
            heap,
            last: None,
        }
    }
}

/// The next entry of one merge source. Orders by key ascending, then
/// source rank ascending (0 is the active buffer, then runs newest first),
/// then seq descending.
#[derive(Debug, PartialEq, Eq)]
struct Head {
    key: Vec<u8>,
    rank: usize,
    seq_desc: u64,
    kind: Kind,
    value: Vec<u8>,
}

impl Head {
    fn new(e: RunEntry, rank: usize) -> Head {
        Head {
            key: e.key,
            rank,
            seq_desc: u64::MAX - e.seq,
            kind: e.kind,
            value: e.value,
        }
    }
}

impl PartialOrd for Head {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Head {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (&self.key, self.rank, self.seq_desc).cmp(&(&other.key, other.rank, other.seq_desc))
    }
}

/// Iterator of [`Ingest::iter`].
pub struct IngestIter<'a> {
    sources: Vec<Box<dyn Iterator<Item = RunEntry> + 'a>>,
    heap: BinaryHeap<Reverse<Head>>,
    /// The last key decided (emitted or hidden by a tombstone).
    last: Option<Vec<u8>>,
}

impl std::fmt::Debug for IngestIter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IngestIter")
            .field("sources", &self.sources.len())
            .field("pending", &self.heap.len())
            .finish()
    }
}

impl Iterator for IngestIter<'_> {
    type Item = (Vec<u8>, Vec<u8>);

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(Reverse(h)) = self.heap.pop() {
            if let Some(e) = self.sources[h.rank].next() {
                self.heap.push(Reverse(Head::new(e, h.rank)));
            }
            if self.last.as_deref() == Some(&h.key[..]) {
                continue;
            }
            self.last = Some(h.key.clone());
            if h.kind == Kind::Value {
                return Some((h.key, h.value));
            }
        }
        None
    }
}
