//! The counters behind [`Db::stats`](super::Db::stats) that the write path and
//! the background work keep, and the public types they are reported in. The
//! read counters are per reader thread ([`crate::table_base::counters::ReadCounters`]).
//!
//! # Where each is counted
//!
//! - [`OpStats`]' writes and the log bytes: by the writer, which holds the
//!   writer mutex, once per write. Atomics, so that `stats` takes no writer
//!   mutex: a stalled writer holds it, which is when `stats` matters most.
//! - Stalls and background work: rare events, under one small lock
//!   ([`Counters::rare`]). It is a leaf of the lock order: nothing is taken
//!   under it, and no I/O or wait runs under it.
//! - A flush or compaction counts once its manifest edit is synced and its
//!   version installed, in the same hold of the state lock. A step that
//!   failed, or that was refused and is picked again, counts nothing.
//!
//! Times come from [`Fs::io_clock`](crate::fs::Fs::io_clock) and are 0
//! without one.
//!
//! Memory: one [`Counters`] per store, below 1.5 KiB, of a fixed size and
//! not charged to the budget.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::{DbStats, lock};
use crate::compaction::MAX_LEVELS;
use crate::fs::IoClock;
use crate::key::Seq;

/// What the store was asked to do since the open ([`DbStats::ops`]).
///
/// The first three are `None` unless [`Options::count_reads`] is set.
///
/// [`Options::count_reads`]: super::Options::count_reads
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct OpStats {
    /// Keys looked up by `Db::get`, `Db::get_at` and `Db::multi_get` (one per
    /// key). A call that failed is not counted.
    pub gets: Option<u64>,
    /// Those of `gets` that found a value.
    pub gets_found: Option<u64>,
    /// Iterators opened (`Db::iter`) and scans that succeeded (`Db::scan`,
    /// `Db::scan_at`).
    pub iterators: Option<u64>,
    /// Values set, alone or in a batch. This and the counts below hold only
    /// writes that were applied, not those that were refused or failed.
    pub puts: u64,
    /// Keys deleted, alone or in a batch.
    pub deletes: u64,
    /// Range deletes, alone or in a batch.
    pub range_deletes: u64,
    /// Batches applied. `Db::put`, `Db::delete` and `Db::delete_range` are
    /// batches of one.
    pub batches: u64,
    /// The bytes of the keys, values and range bounds in those writes.
    pub user_bytes_written: u64,
}

/// One cause of writer stalls ([`StallStats`]), since the open.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct StallCount {
    /// How often a writer stopped for this cause, the one waiting now
    /// included.
    pub count: u64,
    /// How long they waited in all, in nanoseconds, the wait going on now
    /// included. 0 if the file system has no clock.
    pub time_ns: u64,
    /// 1 while a writer waits for this cause, else 0. The writers queued
    /// behind it are not counted.
    pub waiting: u64,
}

/// Why, how often and how long writers were stopped, since the open
/// ([`DbStats::stalls`]).
///
/// One writer waits at a time, with the writer mutex held; the writers that
/// queue on that mutex behind it are not counted, here or anywhere. A
/// `Db::flush`, `Db::compact_all` or `Db::checkpoint` that waits while it
/// holds the mutex counts as a writer does. One write can stop for several
/// causes in turn and counts under each. A write that is refused at once
/// instead of waiting is no stall.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct StallStats {
    /// L0 holds `l0_stop_trigger` tables: compaction is behind.
    pub l0_stop: StallCount,
    /// `max_imms` sealed memtables await their flush: flushes are behind.
    pub sealed_memtables: StallCount,
    /// The write does not fit the memtables' share of the memory budget
    /// until a flush ends (`Background::Threads` only).
    pub memtable_bytes: StallCount,
    /// `Background::Inline` only: a write that found the memtable full and
    /// ran the flush, and the compactions due after it, itself.
    pub inline_work: StallCount,
}

impl StallStats {
    /// The causes added up. `count` is of waits, not of writes.
    pub fn total(&self) -> StallCount {
        let mut t = StallCount::default();
        for s in [
            self.l0_stop,
            self.sealed_memtables,
            self.memtable_bytes,
            self.inline_work,
        ] {
            t.count += s.count;
            t.time_ns = t.time_ns.saturating_add(s.time_ns);
            t.waiting += s.waiting;
        }
        t
    }
}

/// Flushes, or compactions into one level, since the open. Only finished
/// ones: those whose result is durable and in use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct WorkStats {
    /// How many.
    pub count: u64,
    /// The size of the table files they read; 0 for flushes. A table that a
    /// compaction dropped without reading it is not counted.
    pub bytes_read: u64,
    /// The size of the table files they wrote.
    pub bytes_written: u64,
    /// How long they took in all, in nanoseconds, up to the moment the
    /// result was in use. 0 if the file system has no clock.
    pub time_ns: u64,
}

/// Background work since the open ([`DbStats::background`]), whichever
/// thread ran it. The work of the open itself is not counted.
///
/// Compactions refused are counted elsewhere: `Db::bad_tables` lists the
/// tables found damaged, and `Db::memory_usage` counts the picks refused
/// because of them (`corrupt_refusals`) or for lack of memory
/// (`carry_refusals`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct BackgroundStats {
    /// Flushes of a memtable into L0.
    pub flushes: WorkStats,
    /// Compactions by output level (index = level, so index 0 stays all
    /// zeros), up to the deepest level one wrote to.
    pub compactions: Vec<WorkStats>,
    /// Tables that compactions moved one level down without rewriting them,
    /// because a rewrite would have cleaned up nothing. Each such compaction is
    /// also counted in `compactions`, with no bytes read or written.
    pub tables_moved: u64,
    /// Bytes of the records written to the log, their headers included.
    pub log_bytes: u64,
    /// Tables that a compaction found written by a newer version of Gluon.
    /// They are not damaged, but this version cannot compact them.
    pub newer_tables: u64,
}

impl BackgroundStats {
    /// The compactions into every level, added up.
    pub fn compactions_total(&self) -> WorkStats {
        let mut t = WorkStats::default();
        for w in &self.compactions {
            t.count += w.count;
            t.bytes_read = t.bytes_read.saturating_add(w.bytes_read);
            t.bytes_written = t.bytes_written.saturating_add(w.bytes_written);
            t.time_ns = t.time_ns.saturating_add(w.time_ns);
        }
        t
    }
}

/// What keeps old data on disk now ([`DbStats::retention`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RetentionStats {
    /// Live [`Snapshot`](super::Snapshot)s. Compactions keep every version
    /// one of them can read.
    pub snapshots: u64,
    /// The sequence number the oldest one reads at.
    pub oldest_snapshot: Option<Seq>,
    /// How many operations were written after the oldest one was taken; 0
    /// without a snapshot.
    pub oldest_snapshot_behind: u64,
    /// The size of the tables that a compaction replaced and could not
    /// delete, because a `DbIter` (or a running `Db::verify` or
    /// `Db::checkpoint`) was using them. The files go once it ends: at once
    /// with `Background::Threads`, else at the next flush or compaction.
    pub obsolete_table_bytes: u64,
}

impl DbStats {
    /// How many bytes the store wrote for each byte the user wrote, since
    /// the open: the log's, the flushes' and the compactions' bytes, divided
    /// by [`OpStats::user_bytes_written`]. The manifest and the checkpoints
    /// are left out. `None` before the first write.
    ///
    /// Compression lowers it. Work still to come (the memtables, the
    /// compaction backlog) is not in it, so read it over a long run.
    pub fn write_amplification(&self) -> Option<f64> {
        let user = self.ops.user_bytes_written;
        let written = self
            .background
            .log_bytes
            .saturating_add(self.background.flushes.bytes_written)
            .saturating_add(self.background.compactions_total().bytes_written);
        (user > 0).then_some(written as f64 / user as f64)
    }
}

/// Why a writer waits: the index of its [`StallCount`] in [`Rare::stalls`].
#[derive(Debug, Clone, Copy)]
pub(super) enum StallCause {
    L0Stop,
    SealedMemtables,
    MemtableBytes,
    InlineWork,
}

/// The number of [`StallCause`]s.
const CAUSES: usize = 4;

/// What one write adds to [`OpStats`].
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct WriteCount {
    pub puts: u64,
    pub deletes: u64,
    pub range_deletes: u64,
    pub user_bytes: u64,
}

/// A store's counters (see the module docs). On cache lines of its own: the
/// writer's counts must not slow the readers of a neighbouring field.
#[repr(align(128))]
#[derive(Debug)]
pub(super) struct Counters {
    // Stored only with the writer mutex held.
    puts: AtomicU64,
    deletes: AtomicU64,
    range_deletes: AtomicU64,
    batches: AtomicU64,
    user_bytes: AtomicU64,
    log_bytes: AtomicU64,
    clock: Option<Arc<dyn IoClock>>,
    rare: Mutex<Rare>,
}

const _: () = assert!(std::mem::size_of::<Counters>() < 1_536);

#[derive(Debug, Default)]
struct Rare {
    /// By [`StallCause`]; `time_ns` holds the waits that ended.
    stalls: [StallCount; CAUSES],
    /// When the wait going on now began.
    since: [u64; CAUSES],
    flushes: WorkStats,
    /// By output level.
    compactions: [WorkStats; MAX_LEVELS],
    tables_moved: u64,
    newer_tables: u64,
}

/// Adds `n` to a counter that only the holder of the writer mutex stores,
/// so without a locked read-modify-write.
fn bump(c: &AtomicU64, n: u64) {
    c.store(
        c.load(Ordering::Relaxed).saturating_add(n),
        Ordering::Relaxed,
    );
}

impl Counters {
    pub(super) fn new(clock: Option<Arc<dyn IoClock>>) -> Counters {
        Counters {
            puts: AtomicU64::new(0),
            deletes: AtomicU64::new(0),
            range_deletes: AtomicU64::new(0),
            batches: AtomicU64::new(0),
            user_bytes: AtomicU64::new(0),
            log_bytes: AtomicU64::new(0),
            clock,
            rare: Mutex::new(Rare::default()),
        }
    }

    /// The clock now; 0 without one.
    pub(super) fn now(&self) -> u64 {
        self.clock.as_ref().map_or(0, |c| c.now_ns())
    }

    /// One batch applied. Writer mutex held.
    pub(super) fn wrote(&self, w: WriteCount) {
        bump(&self.puts, w.puts);
        bump(&self.deletes, w.deletes);
        bump(&self.range_deletes, w.range_deletes);
        bump(&self.batches, 1);
        bump(&self.user_bytes, w.user_bytes);
    }

    /// `n` bytes appended to the log. Writer mutex held.
    pub(super) fn logged(&self, n: u64) {
        bump(&self.log_bytes, n);
    }

    /// A writer waits for `cause` from now until the guard drops. Writer
    /// mutex held, so there is one at a time.
    pub(super) fn stall(&self, cause: StallCause) -> StallTimer<'_> {
        let mut r = lock(&self.rare);
        r.since[cause as usize] = self.now();
        let s = &mut r.stalls[cause as usize];
        s.count += 1;
        s.waiting = 1;
        StallTimer {
            counters: self,
            cause,
        }
    }

    /// A flush that began at `started` is installed: its table's size.
    pub(super) fn flushed(&self, bytes: u64, started: u64) {
        let mut r = lock(&self.rare);
        r.flushes.add(0, bytes, self.now().saturating_sub(started));
    }

    /// A compaction into `level` that began at `started` is installed.
    pub(super) fn compacted(&self, level: usize, read: u64, written: u64, started: u64) {
        let mut r = lock(&self.rare);
        let ns = self.now().saturating_sub(started);
        if let Some(w) = r.compactions.get_mut(level) {
            w.add(read, written, ns);
        }
    }

    /// A compaction that began at `started` moved `tables` into `level`.
    pub(super) fn moved(&self, level: usize, tables: u64, started: u64) {
        self.compacted(level, 0, 0, started);
        lock(&self.rare).tables_moved += tables;
    }

    /// A compaction found one more table that a newer build wrote.
    pub(super) fn found_newer(&self) {
        lock(&self.rare).newer_tables += 1;
    }

    /// [`OpStats`], without the reads.
    pub(super) fn ops(&self) -> OpStats {
        let at = |c: &AtomicU64| c.load(Ordering::Relaxed);
        OpStats {
            puts: at(&self.puts),
            deletes: at(&self.deletes),
            range_deletes: at(&self.range_deletes),
            batches: at(&self.batches),
            user_bytes_written: at(&self.user_bytes),
            ..OpStats::default()
        }
    }

    pub(super) fn stalls_and_background(&self) -> (StallStats, BackgroundStats) {
        let r = lock(&self.rare);
        // Read under the lock, so that a wait's time never goes back.
        let now = self.now();
        let stall = |c: StallCause| {
            let mut s = r.stalls[c as usize];
            if s.waiting > 0 {
                let ns = now.saturating_sub(r.since[c as usize]);
                s.time_ns = s.time_ns.saturating_add(ns);
            }
            s
        };
        let deepest = r.compactions.iter().rposition(|w| w.count > 0);
        (
            StallStats {
                l0_stop: stall(StallCause::L0Stop),
                sealed_memtables: stall(StallCause::SealedMemtables),
                memtable_bytes: stall(StallCause::MemtableBytes),
                inline_work: stall(StallCause::InlineWork),
            },
            BackgroundStats {
                flushes: r.flushes,
                compactions: r.compactions[..deepest.map_or(0, |d| d + 1)].to_vec(),
                tables_moved: r.tables_moved,
                log_bytes: self.log_bytes.load(Ordering::Relaxed),
                newer_tables: r.newer_tables,
            },
        )
    }
}

impl WorkStats {
    fn add(&mut self, read: u64, written: u64, ns: u64) {
        self.count += 1;
        self.bytes_read = self.bytes_read.saturating_add(read);
        self.bytes_written = self.bytes_written.saturating_add(written);
        self.time_ns = self.time_ns.saturating_add(ns);
    }
}

/// A writer's wait, ended when this drops, on an error or unwind too.
#[derive(Debug)]
pub(super) struct StallTimer<'a> {
    counters: &'a Counters,
    cause: StallCause,
}

impl Drop for StallTimer<'_> {
    fn drop(&mut self) {
        let i = self.cause as usize;
        let mut r = lock(&self.counters.rare);
        let ns = self.counters.now().saturating_sub(r.since[i]);
        let s = &mut r.stalls[i];
        s.time_ns = s.time_ns.saturating_add(ns);
        s.waiting = 0;
    }
}
