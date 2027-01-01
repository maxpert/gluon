//! The read counters of a store, and the counters of checks on a thread.

use std::sync::atomic::Ordering as AtomicOrdering;

/// One of a store's read counters ([`ReadCounters`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum ReadCounter {
    /// `Options::count_reads`: keys a point get found.
    GetFound,
    /// Keys a point get did not find.
    GetMissed,
    /// Iterators opened, and scans.
    Iterators,
    /// Packed values decoded for a get, a scan, an iterator or a compaction.
    Decodes,
}

/// The number of [`ReadCounter`]s.
pub(crate) const READ_COUNTERS: usize = 4;

/// Shards of a [`ReadCounters`]: each reader thread writes one of its own
/// (round robin), so no line is shared by readers up to this many.
const READ_SHARDS: usize = 16;

/// One shard of a [`ReadCounters`], on cache lines of its own.
#[repr(align(128))]
#[derive(Debug, Default)]
struct ReadShard([std::sync::atomic::AtomicU64; READ_COUNTERS]);

const _: () = assert!(std::mem::size_of::<ReadShard>() == 128);

/// A store's read counters since its open, one shard per reader thread
/// (relaxed adds on a line only that thread writes), summed by `Db::stats`.
/// Touched off the hot paths, by the decode of a packed value; by every get,
/// iterator and scan too, but only with `Options::count_reads`.
///
/// Memory: 2 KiB (16 shards of 128 B), fixed, not charged to the budget.
#[derive(Debug)]
pub(crate) struct ReadCounters {
    shards: Box<[ReadShard]>,
    /// Threads given a shard so far.
    next: std::sync::atomic::AtomicUsize,
}

thread_local! {
    /// This thread's [`ReadCounters`] shard, `usize::MAX` until its first
    /// count.
    static READ_SHARD: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

impl Default for ReadCounters {
    fn default() -> Self {
        ReadCounters {
            shards: (0..READ_SHARDS).map(|_| ReadShard::default()).collect(),
            next: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl ReadCounters {
    /// Adds `n` to counter `c` on this thread's shard.
    #[inline]
    pub(crate) fn add(&self, c: ReadCounter, n: u64) {
        if n == 0 {
            return;
        }
        let s = READ_SHARD
            .try_with(|x| {
                let s = x.get();
                if s != usize::MAX {
                    return s;
                }
                let s = self.next.fetch_add(1, AtomicOrdering::Relaxed);
                x.set(s);
                s
            })
            .unwrap_or(0)
            % READ_SHARDS;
        self.shards[s].0[c as usize].fetch_add(n, AtomicOrdering::Relaxed);
    }

    /// Every counter, summed over the shards, indexed by [`ReadCounter`].
    pub(crate) fn totals(&self) -> [u64; READ_COUNTERS] {
        let mut t = [0u64; READ_COUNTERS];
        for sh in self.shards.iter() {
            for (a, c) in t.iter_mut().zip(&sh.0) {
                *a = a.saturating_add(c.load(AtomicOrdering::Relaxed));
            }
        }
        t
    }
}

/// For tests. Page verifications run on this thread so far, by the table reader
/// and `IndexPageView`: one per page. A cache hit adds nothing.
#[doc(hidden)]
pub fn page_checks() -> u64 {
    super::pages::checks()
}

/// Verifications of frames run on this thread, split by kind. Index pages are not
/// counted here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameChecks {
    /// Full checks: the checksum, every rule of the frame and its entry in the
    /// index, on a read whose bytes were not recorded as verified.
    pub full: u64,
    /// Identity checks: the checksum and the header only, on a read whose
    /// checksum equals the one recorded when the frame last passed a full check.
    pub identity: u64,
}

/// For tests. [`FrameChecks`] so far on this thread. Both kinds also count in
/// [`page_checks`].
#[doc(hidden)]
pub fn frame_checks() -> FrameChecks {
    FRAME_CHECKS.with(std::cell::Cell::get)
}

thread_local! {
    /// [`frame_checks`] of this thread.
    static FRAME_CHECKS: std::cell::Cell<FrameChecks> =
        const { std::cell::Cell::new(FrameChecks { full: 0, identity: 0 }) };
}

/// Counts one check of a frame on this thread: a full one, or an
/// identity one.
#[inline]
pub(crate) fn count_frame_check(full: bool) {
    FRAME_CHECKS.with(|c| {
        let mut k = c.get();
        if full {
            k.full += 1;
        } else {
            k.identity += 1;
        }
        c.set(k);
    });
}
