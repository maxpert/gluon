//! The engine: open, write, read, flush and compact one store
//! (`the design notes` §P5, slice 005).
//!
//! # Store layout
//!
//! ```text
//! <dir>/CURRENT             names the manifest (manifest.rs)
//! <dir>/MANIFEST-{n:016x}   the manifest (manifest.rs)
//! <dir>/{n:016x}.gtb        tables (table2.rs)
//! <dir>/build-{n:016x}.gtb  a table a flush or a compaction is writing
//!                           (slice RPR-1), renamed right before the
//!                           manifest edit that lists it; a leftover one is
//!                           removed by open
//! <dir>/wal/{n:016x}.log    WAL segments (wal.rs)
//! <dir>/LOCK                the store lock (slice 026); empty, never deleted
//! <dir>/RESERVE             zeros kept free for a full disk (slice 032);
//!                           not part of any format
//! <dir>/LOST.tmp            a copy on its way into lost/ (slice 032
//!                           follow-up); a leftover one is removed by open
//! <dir>/lost/              lost files: unreferenced tables open could not
//!                           prove dead (slice 026; since RPR-1 a process
//!                           kill leaves one only between a step's first
//!                           rename and its edit), kept as LevelDB's and
//!                           RocksDB's `RepairDB` keep `<db>/lost/`, and WAL
//!                           segments open found damaged (slice 030); never
//!                           deleted or changed by the engine, only read to
//!                           keep one copy of each table (slice 030, F6). A
//!                           plain `lost+found` (fsck's, on a mount root) is
//!                           never touched.
//! ```
//!
//! Every number comes from one `next_file` counter.
//!
//! # Concurrency
//!
//! Readers take no lock (fix F2, `the design notes`):
//! they load the current [`SuperVersion`] (memtable, sealed memtables,
//! version) from an [`ArcSwap`], then the visible seq from an atomic, and
//! read through the pinned `Arc`s. A table a compaction removed stays
//! readable through its handle until the last reader drops it. Only
//! `snapshot()` and a snapshot's drop take a lock: the snapshot list's.
//!
//! Writers and background work (slice 018) use two locks:
//!
//! - **The writer mutex** covers only the write: seq assignment, the WAL
//!   append (and its sync if asked), the memtable insert, the `visible`
//!   publish, and the memtable switch (seal into the sealed list, roll the
//!   WAL to a new segment, signal the flush worker). A write that must
//!   stall (`max_imms` sealed memtables, or L0 at its stop trigger) waits
//!   on a condition variable with the writer mutex held, so writes stay in
//!   seq order and later writers queue behind it.
//! - **The state lock** (`Core::state`, the manifest/version lock) covers
//!   the manifest edit and its sync (and a manifest roll, slice 036),
//!   every install of a new super version, and the bookkeeping of
//!   background work (sealed memtables awaiting flush, live WAL segments,
//!   compaction pointers, which step runs). Table builds, compaction
//!   merges, table and directory syncs and file deletions run outside it.
//!
//! **Lock order:** `Core::manual` (held only by `Db::compact_all`, across
//! the whole call), then the writer mutex, then the state lock, then the
//! snapshot list's lock (a leaf; nothing is taken under it). The lock of the
//! rare counters (slice OPS-2, `db/stats.rs`) is a leaf too. Background
//! work never takes `Core::manual` or the writer mutex. In `Threads` and
//! `Manual` modes no thread holds both the writer mutex and the state lock
//! across I/O: the writer takes the state lock only to install the
//! switched memtable or to record a WAL segment, after the WAL I/O.
//! `Inline` mode is the exception by design: it runs flushes and
//! compactions on the writer's thread with the writer mutex held (the
//! pre-018 behaviour), so its manifest edits are written with both held.
//!
//! **Background modes** ([`Background`]): `Inline` runs every flush and
//! compaction a write triggers before the write; `Threads` runs them on two
//! threads the `Db` owns, one for flushes and one for compactions, joined
//! by [`Db::close`] or `Drop`; `Manual` runs none until
//! [`Db::run_background_once`]. One flush and one compaction run at a time
//! at most; flushes go oldest sealed memtable first.
//!
//! The ordering arguments are on `Core::pin`, `Core::install`,
//! `Core::write`, `Core::compaction_oldest` and [`Db::snapshot`].
//!
//! Data blocks are read through one block cache shared by every table
//! (slice 012, `cache.rs`), which takes per-shard locks only, never a
//! global one. Point reads and user scans fill it; flush and compaction
//! only probe it, and a probe allocates nothing under a shard lock.
//!
//! # Durability orderings
//!
//! - Write: the WAL append, and its sync if asked, come before the memtable
//!   insert and the publish. The append hands the record to the OS in one
//!   write (slice 014), so a process crash never loses an acknowledged
//!   write, synced or not. A failed append, flush or sync poisons the store
//!   and the write is never published.
//! - Memtable switch: roll the WAL to segment R (syncing the old one), then
//!   seal the memtable, recording R and the last seq it holds.
//! - Flush, oldest sealed memtable first: build and sync the table (only
//!   the versions some reader can still see, slice 022), sync
//!   the directory, append and sync the manifest edit (log number R and the
//!   sealed memtable's last seq, not the current ones), and only then
//!   delete the WAL segments below R.
//! - Compaction: outputs synced, directory synced, one manifest edit that
//!   adds the outputs and removes the inputs synced, and only then the
//!   inputs deleted.
//! - Manifest roll (slice 036): after a flush's or compaction's edit and
//!   its install, still under the state lock, a manifest past
//!   `max_manifest_bytes` (and past twice its length at creation, carry
//!   record included) is replaced:
//!   the new manifest (a snapshot of the installed version, plus the proof
//!   of compaction inputs not yet durably deleted) synced, directory
//!   synced, `CURRENT` switched and the directory synced, and only then
//!   the old manifest removed (`ManifestWriter::roll`). A failure poisons.
//! - Checkpoint (slice OPS-4, `db/checkpoint.rs`): the tables, then the log
//!   segment and the manifest, then `CURRENT`, then the parent directory,
//!   each synced before the next. A failure never poisons.
//! - Open: see [`Db::open`]. The store lock is held from before open reads
//!   anything until the `Db` and its workers are gone.
//! - Close: the workers are joined, then the WAL is synced if it holds
//!   unsynced records, so `close` returning `Ok` means every acknowledged
//!   write is durable. `Drop` does not sync. A store a background step
//!   poisoned still has its healthy WAL synced (slice 030, F5).
//!
//! Any I/O error on the write, flush or compaction path, in the foreground
//! or on a worker thread, poisons the store: every later write, flush,
//! compaction, background step or `sync_wal` returns [`Error::Poisoned`]
//! ([`Db::background_error`] has the cause),
//! writers stalled on background work wake with it, and [`Db::close`]
//! returns it. Reads keep working. Slice 032: an error of kind
//! `StorageFull` is [`Error::NoSpace`] for the call that hit it, and
//! `close` returns `NoSpace` too (rather than `Poisoned`) when the disk
//! filled; the store does not release `RESERVE` while it runs, that is for
//! the next open.
//!
//! A store opened with [`Options::read_only`] (slice 032) has no WAL or
//! manifest writer and no worker: every call that would write returns
//! [`Error::ReadOnly`].

pub use crate::page::ValueLayout;
use std::cell::OnceCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::{self, JoinHandle};

use arc_swap::{ArcSwap, Guard};

use crate::batch::{BatchIter, BatchOp, WriteBatch};
use crate::bounds::{self, Bounds, TableBounds, handle_bounds};
use crate::budget::{self, Ledger, Limits, MemoryUsage, Share};
use crate::cache::{BatchCache, CacheRef, Pages, SharedPages};
use crate::compaction::{self, DropRule, Job, MAX_LEVELS, Output, Pick};
use crate::entry_cache::{self, Canary, EntryCache, Point, planted};
use crate::error::{Error, Result, Unknown};
use crate::fs::control::CONTROL_CHARGE;
use crate::fs::gate::{ControlConfig, GatedFs, IoClass, with_class};
use crate::fs::{FileLock, Fs, ReadableFile, WritableFile};
use crate::iter::{self, ReadSet};
use crate::key::{Kind, MAX_SEQ, Seq, key_hash};
use crate::manifest::{self, ManifestWriter, TableMeta, VersionEdit, VersionState};
use crate::memtable::{self, Memtable};
use crate::page::{Canary as PageCanary, LargeSource, MemLarge, planted as planted_page};
use crate::pipeline::point::STAGING_CHARGE;
use crate::range_del::{MemHeld, SpanCursor};
use crate::table::{self, table_path};
use crate::table_cache::{self, DeferredTables, LoadedTable, TableCache};
use crate::table2::{ObjectIdentity, Table2Options, ValueKind};
use crate::wal::{self, StoreKey, WalWriter};

// `db/iter.rs` (slice 048a), named apart from `crate::iter`.
mod checkpoint;
#[path = "db/iter.rs"]
mod db_iter;
#[path = "db/stats.rs"]
mod db_stats;
mod open_fs;
mod seam;
#[cfg(test)]
mod seam_tests;

pub use db_iter::DbIter;
pub use db_stats::{BackgroundStats, OpStats, RetentionStats, StallCount, StallStats, WorkStats};
use db_stats::{Counters, StallCause, WriteCount};
use open_fs::OpenFs;
use seam::Published;

const CURRENT: &str = "CURRENT";
const CURRENT_TMP: &str = "CURRENT.tmp";
pub(crate) const WAL_DIR: &str = "wal";
/// The lock file, under the store directory (slice 026).
const LOCK_FILE: &str = "LOCK";
/// The lost-files directory: where open moves unreferenced tables it cannot
/// prove dead (slice 026), named after the `<db>/lost/` of LevelDB's and
/// RocksDB's `RepairDB`. Not `lost+found`: on an ext4 mount root that one
/// belongs to `fsck` (`root:root 0700`), and the engine never touches it
/// (review 1, F1).
pub(crate) const LOST_DIR: &str = "lost";
/// The file a copy into `lost/` is written through (slice 032 follow-up):
/// written in full and synced, its entry synced, then renamed into `lost/`,
/// so that `lost/` never holds a partial copy. A leftover one is a crash's:
/// the next read-write open removes it.
const LOST_TMP: &str = "LOST.tmp";
/// The reserve file (slice 032): zeros that a read-write open releases
/// when it runs out of space. Not a store file: recovery never reads,
/// moves or reports it.
const RESERVE_FILE: &str = "RESERVE";
/// The file a read-write open grows `RESERVE` through (slice 032, review
/// round 1, ruling 1): written in full and synced, then renamed over
/// `RESERVE`. A leftover one is a crash's: a read-write open removes it
/// and never renames it into place.
const RESERVE_TMP: &str = "RESERVE.tmp";
/// The largest append of the reserve's zeros, and the buffer it is
/// written from (slice 032).
const RESERVE_CHUNK: u64 = 1 << 20;
/// Slice FMT-D: every file number is below this (FORMAT.md §2). A larger one
/// is `Corruption` in a manifest or a segment header, and a name that holds
/// one is not Gluon's.
pub(crate) const NUMBER_LIMIT: u64 = (1 << 63) - 1;

/// The one check of [`NUMBER_LIMIT`]: the error names the field, `what`.
/// Whether 0 is allowed is the field's own rule.
pub(crate) fn check_number(what: &str, n: u64) -> std::result::Result<(), String> {
    if n < NUMBER_LIMIT {
        Ok(())
    } else {
        Err(format!("{what} {n:#x} is not below {NUMBER_LIMIT:#x}"))
    }
}

/// The number after `n`, once `n` is handed out. The manifest records it as
/// `NextFile`, so it must be below the limit too: the last number handed out
/// is `NUMBER_LIMIT - 2`.
fn number_after(n: u64) -> Result<u64> {
    let after = n.saturating_add(1);
    check_number("no file number left: the next one,", after).map_err(Error::corruption)?;
    Ok(after)
}

/// Bound on the compactions one call runs back to back. Triggered
/// compaction ends on its own (levels are bounded and each step moves data
/// down); this only guards against a hang if that reasoning were wrong.
const MAX_COMPACTIONS_PER_CALL: usize = 1024;

/// Engine options (m0-plan §P5). The struct is `#[non_exhaustive]` (slice
/// 028, API-11): outside this crate, start from `Options::default()` and
/// assign the fields to change.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Options {
    /// Flush the memtable once its approximate size reaches this.
    pub memtable_bytes: usize,
    /// Target size of a WAL segment: at most `u32::MAX` (slice 033; a
    /// larger value is `InvalidArgument` at open).
    pub wal_segment_bytes: u64,
    /// Accepted and validated, but unused since slice 040: table v2 lays
    /// data out in 4 KiB pages ([`Options::inline_value_max`] and the
    /// close rules decide what a page holds).
    pub block_bytes: usize,
    /// Cut compaction outputs at this size.
    pub table_bytes: u64,
    /// Compact L0 into L1 when L0 holds this many tables.
    pub l0_compaction_trigger: usize,
    /// Target size of L1.
    pub level_base_bytes: u64,
    /// Each level below L1 is this many times larger than the one above.
    pub level_multiplier: u64,
    /// Whether [`Db::put`] and [`Db::delete`] sync the WAL.
    pub sync_writes: bool,
    /// Largest encoded batch body ([`WriteBatch::encoded_len`]) a write
    /// accepts; a larger batch is `InvalidArgument`. At most 256 MiB: one
    /// batch must not push a flushed table's index block past its `u32`
    /// length. Default 192 MiB, the default memtables share (slice 028).
    ///
    /// Slice 028: a batch is also refused (`InvalidArgument`) by its memtable
    /// charge, not only by its encoded size: one whose charge (its keys,
    /// values and 80 bytes a version) is above the memtables share plus the
    /// metadata share's unused bytes at the time of the write. A batch
    /// whose charge is above the memtables share alone waits until every
    /// memtable is flushed and goes in alone.
    pub max_batch_bytes: usize,
    /// Capacity of the block cache shared by every table, in bytes
    /// (slice 012). Default 8 MiB; 0 disables the cache.
    pub block_cache_bytes: u64,
    /// Where flushes and compactions run (slice 018). Default
    /// [`Background::Threads`] (slice DEF1; `Inline` before it).
    ///
    /// Under `Threads` a flush or compaction that fails poisons the store:
    /// later writes and `flush` return `Poisoned`, [`Db::background_error`]
    /// and [`Db::close`] the error itself. `Drop` reports nothing, so end
    /// with `close`.
    pub background: Background,
    /// A write that must seal the memtable while this many sealed
    /// memtables await their flush waits (slice 018; RocksDB's
    /// `max_write_buffer_number`). Default 2; at least 1.
    pub max_imms: usize,
    /// Writes wait while L0 holds this many tables (slice 018; RocksDB's
    /// `level0_stop_writes_trigger`). Default 20 (slice DEF1; 12 before
    /// it); at least 1. The effective
    /// value is `max(l0_stop_trigger, l0_compaction_trigger)`.
    pub l0_stop_trigger: usize,
    /// The one memory budget every in-memory structure draws from, in
    /// bytes (slice 028). Default and minimum 256 MiB. Open splits it into
    /// the memtables share (`memtable_bytes × (max_imms + 1)`), the block
    /// cache (`block_cache_bytes`), the background reserve
    /// ([`crate::budget::background_reserve`]) and table metadata (the
    /// rest, at least 16 MiB), and refuses options whose shares do not fit.
    ///
    /// With compression on (the default) the background reserve holds the
    /// encoders' memory. A budget that holds it only without the terms of
    /// the per-table dictionaries opens all the same and writes tables
    /// without them ([`Db::compression_mode`]). The minimum holds the full
    /// reserve at the defaults; a larger cache, larger memtables or more
    /// `compression.threads` need a larger budget.
    pub memory_budget: u64,
    /// The most table files the table cache keeps open (slice 029, a
    /// class 2 derived option). `None`, the default, derives it from the
    /// process's `RLIMIT_NOFILE` soft limit: half of it, at least 64 and at
    /// most 65,536. `Some(n)` overrides it.
    pub max_open_files: Option<usize>,
    /// Slice 030 (F3, ruling 7), slice 033 (WAL v2): when the WAL proves
    /// damage to records that were synced, open fails with `Corruption`
    /// (true, the default) rather than recover what precedes the damage and
    /// keep the original segment in `lost/` (see [`Db::recovery_report`]).
    /// The proof is a later record of the same segment whose `synced_end`
    /// (how far a completed sync had made the segment durable when it was
    /// written) lies past the bad record, or, for a segment whose header is
    /// bad, any record of that segment. A bad record that no later record
    /// proves synced (the last record of the log, or anything after the
    /// last proven sync) reads as a torn tail and ends recovery either way:
    /// a crash may have cut it, and no record says otherwise.
    pub paranoid_checks: bool,
    /// Slice 032 (a full disk): the size of `<dir>/RESERVE`, a file of
    /// zeros that keeps that much of the disk for the next open. `None`,
    /// the default, is `2 × wal_segment_bytes + 2 × memtable_bytes`
    /// (256 MiB at the defaults), computed at open from the options given:
    /// room for the open to rewrite the WAL tail, start a segment and flush
    /// what it replays. `Some(0)` disables it, and a read-write open then
    /// removes an existing `RESERVE`.
    ///
    /// A read-write open creates the file, when it is missing or of
    /// another size, as its last step (zeros, synced, its directory entry
    /// synced). A shorter one is grown through `RESERVE.tmp` (written in
    /// full, synced, renamed over `RESERVE`, the directory synced), so that
    /// its bytes stay held until the larger one is in place; a leftover
    /// `RESERVE.tmp` is removed by every read-write open. If writing the
    /// reserve runs out of space (its fsync included) the open still
    /// succeeds, without it or with the old, shorter one, and reports
    /// [`RecoveryReport::reserve_missing`]. When any earlier step of a
    /// read-write open runs out of space (`StorageFull` from a create, a
    /// write, a hand-over to the OS, a rename or a directory creation after
    /// the store lock) and `RESERVE` exists, the open removes it, syncs the
    /// directory, and runs once more from the start
    /// ([`RecoveryReport::reserve_released`]); a `StorageFull` from an
    /// fsync, a read or a directory creation before the lock is not
    /// retried, and the open fails with [`Error::NoSpace`]. A running store that runs out of space does not
    /// release it: it poisons, and the reserve is for the next open.
    ///
    /// Limit: on a copy-on-write file system (btrfs, ZFS) removing a file
    /// may not free its space at once (snapshots, delayed frees), so the
    /// rerun may still find the disk full. A read-only open
    /// ([`Options::read_only`]) then still serves every acknowledged write.
    pub reserve_bytes: Option<u64>,
    /// Slice 032: open the store for reading only. The open writes nothing
    /// at all: no file or directory is created (not even `LOCK`, which
    /// must exist), renamed, removed or synced, nothing goes to `lost/`.
    /// It replays the WAL tail into memory, as a read-write open does, and
    /// keeps it for the life of the handle; a replay that does not fit the
    /// memtables share plus the metadata share's unused bytes is
    /// `InvalidArgument`. Writes, [`Db::flush`], [`Db::compact`],
    /// [`Db::compact_all`], [`Db::sync_wal`] and
    /// [`Db::run_background_once`] return [`Error::ReadOnly`], and no
    /// background work starts. For a full disk with no reserve left.
    pub read_only: bool,
    /// Slice 036 (DUR-3): roll to a new manifest, a snapshot of the live
    /// version, once the current manifest passes this size while the store
    /// is open. Bounds both the manifest's size on disk and the work an
    /// open does to replay it. Validation and the roll rule are slice 036's.
    pub max_manifest_bytes: u64,
    /// Slice 040 (G3): `C`, the largest value a table v2 key page stores
    /// inline; larger values go to value pages (run pages under
    /// [`ValueLayout::Runs`]) or the large region. A packed value counts
    /// its stored length. `0..=2,048`, default 1,024 (512 before slice
    /// FLIP1). Recorded per table, so any table reads under any setting.
    pub inline_value_max: u32,
    /// Slice 040: `O`, the inline cutoff for versions older than a key's
    /// newest. `0..=inline_value_max`, default 0.
    pub old_version_inline_max: u32,
    /// Slice 040: the tie rule's minimum fill in percent (design 04 §1.4),
    /// `0..=100`, default 75.
    pub tie_min_fill: u8,
    /// Slice 043 (G4, design 04 §2.4): the most of the block cache, in
    /// percent, that key pages with run pages may hold protected from
    /// eviction by other pages. A cap, not a reservation: room they leave
    /// is for any page, and above the cap key pages compete as any other.
    /// Applied per cache shard. `0..=100`, default 50; 0 protects nothing.
    /// Slice 061: 50, not 100, as at 100 key pages with runs that exceed a
    /// small cache starve run pages; scan resistance comes from S3-FIFO and
    /// the `Low` scan priority, not the share (POC I7).
    pub key_page_share: u8,
    /// Slice 025 (design 04 §4.6): the entry cache's share of
    /// `block_cache_bytes`, in percent, rounded down to the byte
    /// (`block_cache_bytes × share / 100`). 0, the default, turns the cache
    /// off. At most 50, and at least 4 MiB of bytes when on; the block
    /// cache keeps the rest, so the total is unchanged.
    pub entry_cache_share: u8,
    /// Slice 025: the largest entry the entry cache keeps,
    /// `align8(32 + key + value)` bytes (design 04 §4.2). Default 1,024.
    /// No bound: an entry larger than the cache's probation ring is simply
    /// not cached. Values over 65,536 bytes are never cached.
    pub entry_cache_max_entry_bytes: u32,
    /// Slice 044a (G5, design 04 §3.2): the reader gap `g`, in pages: a
    /// point read moves up to `g` pages it does not need between two it
    /// needs rather than split the read. A key page that misses the cache
    /// is read with its group's whole run when the run is at most `min(g +
    /// 1, 63)` pages; a run value's missing pages are read in clusters at
    /// gap `g`. The writer's run cap for small values is `R = min(g + 1,
    /// 64)`, so groups of small values are read whole. `0..=63`, default 1
    /// (`R` = 2: the default writes the bytes it wrote before).
    pub read_gap_pages: u8,
    /// Slice 046: the adaptive I/O controller (§3, §4). True (the default):
    /// the gate limits table I/O in flight to the controller's targets and
    /// `g` and the compaction read size follow the device. False: the gate
    /// counts and reports but never waits, and `g` and the compaction read
    /// size stay static (`read_gap_pages`, 64 pages). For A/B runs and
    /// count-exact tests.
    pub adaptive_io: bool,
    /// Slice 050 (decision 5): the most of each block cache shard, in
    /// percent, that paged metadata pages (index and filter pages of
    /// tables held as shells) may hold at the `Meta` priority. `0..=100`,
    /// default 50. Above the share a new metadata page demotes the oldest
    /// to `Normal`.
    pub meta_page_share: u8,
    /// Slice 050 (decision 6), a test and bench knob: caps the metadata
    /// share's limit at `min(the remainder of the budget, value)`; it may
    /// go below the 16 MiB floor, and the bytes it leaves stay
    /// unallocated. `None`, the default, leaves the share as it is.
    #[doc(hidden)]
    pub metadata_limit: Option<u64>,
    /// Slice 049d (design 05 §4.3, §8): the cap on one memtable's range
    /// tombstone list, `MemFrags::bytes()`. The memtable is sealed once
    /// its list reaches it. 0, the default, means derived:
    /// `memtable_bytes / 256`, clamped to 64 KiB..=256 KiB. Otherwise
    /// 4 KiB..=`min(memtable_bytes / 8, 16 MiB)` (049d decision 4); a
    /// value outside is `InvalidArgument` at open.
    pub memtable_range_del_bytes: u64,
    /// Slice 049d (design 05 §4.3, §6.4, §8): the cap on the range
    /// tombstone section of one compaction output; an output is cut once
    /// its pending fragments pass it. Default 256 KiB; 4 KiB..=16 MiB, else
    /// `InvalidArgument` at open.
    pub table_range_del_bytes: u64,
    /// Slice 054: the block cache's page frames come from a wired frame
    /// arena (`gluon_sys::WiredFrames`), sized to the cache's capacity
    /// plus the readers' spare frames and a small headroom, and wired with
    /// `mlock` slab by slab as the cache fills (macOS only; elsewhere the
    /// arena is allocated but not wired). True, the default: wired. False:
    /// no arena; every frame is a boxed frame of its own, as before the
    /// slice (for A/B runs on one binary). An `mlock` failure or an
    /// exhausted arena falls back to a plain boxed frame, counted in
    /// [`Db::frame_stats`]; it never fails a read or the open. The arena
    /// is heap (charged as the cache's pages are: `PAGE_CHARGE` each),
    /// allocated one 1 MiB slab at a time as frames are first handed out.
    pub wire_frames: bool,
    /// Slice 060 (§0, design 06 ruling R15): lean pages, a writer option.
    /// When set, a compaction whose output has nothing below it writes
    /// seq 0 for each kept version no reader can tell from its seq (§2.1),
    /// and the table builder omits the empty `vend` column of a key page
    /// whose value heap is empty, setting its `NO_VEND` flag (§3). When
    /// clear, every table is byte-identical to the tables written before
    /// the slice. Readers need no switch: both are self-describing.
    /// Default `true` (`false` before slice FLIP1).
    pub lean_pages: bool,
    /// IL3 (design 06 §I.6): the value layout of the tables written from
    /// now on: [`ValueLayout::Interleaved`] with `max_back` in `1..=16`,
    /// else `InvalidArgument` at open, or [`ValueLayout::Runs`]. Default
    /// `Interleaved { max_back: 4 }` (`Runs` before slice FLIP1). Changes
    /// bytes on disk; recorded per table
    /// (`ILV_TABLE`), so readers need no setting.
    pub value_layout: ValueLayout,
    /// IL5 (design 06 §I.3.1, §I.6): the most pages a cold point get on an
    /// ILV table reads in its one read through the get map (the key page,
    /// its carried page and the value's own pages); a longer range reads
    /// the key page alone, then the value's pages. `1..=64`, default 8; 1
    /// always reads the key page first. Out of range is `InvalidArgument`
    /// at open. Changes no byte on disk.
    pub interleave_get_pages: u8,
    /// Value compression (design 06 §11.1, §I.6), one field each in
    /// [`CompressionOptions`](crate::compress::CompressionOptions). Default:
    /// simdlz at every level (no codec before slice FLIP1). The decoder
    /// pool (`decoder_contexts`) is created and charged at every open,
    /// whatever the codec, as a fixed term taken from the metadata share's
    /// remainder ([`MemoryUsage::decoder_pool`](crate::budget::MemoryUsage)).
    pub compression: crate::compress::CompressionOptions,
    /// Slice OPS-2: count the reads ([`OpStats::gets`],
    /// [`OpStats::gets_found`] and [`OpStats::iterators`], which are `None`
    /// without it). Off by default: with one reader and every get served
    /// from the cache, counting made a get 1.2% slower (353 to 357 ns).
    /// Everything else in [`Db::stats`] is always counted.
    pub count_reads: bool,
}

/// Slice 054 (test hook, [`Db::frame_stats`]): the store's frame arena.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameStats {
    /// The arena wires its frames: `wire_frames`, on macOS, and no `mlock`
    /// of it has failed.
    pub wired: bool,
    /// Frames the arena holds (its capacity).
    pub arena_frames: u64,
    /// Bytes of the arena wired now (whole slabs).
    pub wired_bytes: u64,
    /// Frames that were plain boxed frames instead, since the open: an
    /// `mlock` failure or an exhausted arena.
    pub fallbacks: u64,
    /// Slice 054 §10 (ruling R1): the arena's slabs allocated now. The
    /// arena holds heap lazily, one slab (at most 1 MiB of frames, with its
    /// side table, ruling R2) at a time, so this grows with the frames
    /// handed out. 0 with no arena.
    pub slabs: u64,
    /// Slice 054 §10 (ruling R1): the arena's frames handed out now (held
    /// by the cache, a spare pool or a reader) and not given back.
    pub frames_out: u64,
    /// Slice 058: single-page reads staged through a packed staging slot
    /// (read into the slot, then copied into the frame) since the open.
    pub staged: u64,
    /// Slice 058: single-page reads that found no free staging slot and
    /// read straight into the frame since the open.
    pub staging_full: u64,
}

/// OPT1 (design 06 §I.6 "`Db::stats`"): what the store's tables hold, per
/// level, and what its reads did since the open ([`Db::stats`]). Slice
/// OPS-2: also its writes, stalls and background work since the open, and
/// what holds old data back now.
///
/// Counts are kept in memory only, so they start at 0 at every open. The
/// parts are read one after the other, not at one instant. Related numbers
/// that have a call of their own: [`Db::memory_usage`] (the memory budget),
/// [`Db::io_stats`] (I/O operations, bytes and waits), [`Db::bad_tables`]
/// (damaged tables) and [`Db::background_error`].
///
/// Red-commit interface (the field names are the test-author's reading of
/// §I.6's list; the slice file names none).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DbStats {
    /// Per level, index = level (L0 first), up to the deepest level that
    /// holds a table; a level with no table is all zeros.
    pub levels: Vec<LevelStats>,
    /// The store's read counters since the open.
    pub reads: ReadStats,
    /// Slice OPS-2: the operations since the open.
    pub ops: OpStats,
    /// Slice OPS-2: the writer stalls since the open, and the one going on.
    pub stalls: StallStats,
    /// Slice OPS-2: flushes, compactions and the log since the open.
    pub background: BackgroundStats,
    /// Slice OPS-2: what holds old data back now.
    pub retention: RetentionStats,
    /// Slice OPS-2: the bytes that are due to move down a level now: all of
    /// L0 once it holds `l0_compaction_trigger` tables, and what each deeper
    /// level holds above its target size. An estimate of the work waiting,
    /// without the tables below that a compaction rewrites with them.
    pub compaction_backlog_bytes: u64,
}

/// OPT1 (§I.6): one level's loaded tables, from what their footers hold
/// (so the same after a reopen). The counts that need the key pages
/// walked (entries by kind, raw fallbacks, packed stored bytes) are in
/// [`crate::verify::TableReport`], per table (maintainer's ruling 1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct LevelStats {
    /// Tables whose footer has `ILV_TABLE`.
    pub ilv_tables: u64,
    /// The other tables (the runs layout).
    pub runs_tables: u64,
    /// `Σ key_pages` of the footers.
    pub key_pages: u64,
    /// `Σ (group_pages − key_pages)`: run pages (runs) and value pages
    /// (ILV) of the group regions.
    pub value_pages: u64,
    /// `Σ ilv_map_pages`.
    pub map_pages: u64,
    /// The map pages' bytes, `map_pages × 4,096`.
    pub map_bytes: u64,
    /// `Σ` raw bytes of the packed values (the footers'
    /// `packed_raw_bytes`).
    pub packed_raw_bytes: u64,
    /// The level's tables not loaded when [`Db::stats`] ran: left out of
    /// every count above (stats loads no table).
    pub tables_not_loaded: u64,
    /// Slice OPS-2: the level's tables, loaded or not.
    pub tables: u64,
    /// Slice OPS-2: the size of their files.
    pub bytes: u64,
}

/// OPT1 (§I.6): the store's read counters since the open, summed over its
/// reader threads (per-thread counters, never a shared atomic on the get
/// path).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReadStats {
    /// Cold point gets on an ILV table (its key page not cached) that read
    /// the key page alone first (record `0x00`, no pair with the key's tag,
    /// or a range past `interleave_get_pages`).
    pub cold_gets_key_page: u64,
    /// Cold gets on an ILV table that read their range in one read by the
    /// map record.
    pub cold_gets_map: u64,
    /// Cold gets on an ILV table that took the fallback (record `0xFF`, or
    /// no map: a shell).
    pub cold_gets_fallback: u64,
    /// Group-region pages the cold gets above read.
    pub get_pages_read: u64,
    /// Pages a cold get read through the map for a tag that collided
    /// (a pair with the key's tag that was not the key's value).
    pub tag_collision_pages: u64,
    /// Carried pages read apart by scans
    /// (`table2::ilv_carried_reads_apart`).
    pub carried_reads_apart: u64,
    /// Covered pages a scan lent under the memo without hashing them again.
    pub memo_reuses: u64,
    /// `fill_ck` loads (a forward scan that found its key page cached).
    pub fill_ck_loads: u64,
    /// The `fill_ck` loads that read nothing.
    pub fill_ck_empty: u64,
    /// Holes filled (one page each).
    pub holes_filled: u64,
}

/// Slice 049d (test hook, [`Db::range_del_stats`]): the range tombstones
/// a store holds now, read without I/O.
#[doc(hidden)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RangeDelStats {
    /// The current super version's `rd_static` (design 05 §5.1): some
    /// table has `rd_fragments > 0` or some sealed memtable has its flag
    /// set.
    pub rd_static: bool,
    /// The mutable memtable's `has_range_dels`.
    pub mem_flag: bool,
    /// `MemFrags::bytes()` of each memtable of the current super version:
    /// the mutable one first, then the sealed ones newest first (0 for a
    /// memtable with no list).
    pub memtables: Vec<u64>,
    /// Every table of the current version with fragments (`rd` set),
    /// level by level, in the version's order.
    pub tables: Vec<TableRangeDels>,
    /// Slice 049e §3: point versions (values and point tombstones) that
    /// compactions dropped because a fragment of `M` with `gc > p`
    /// covered them (§2.1), or because they were in a lower input skipped
    /// whole (§2.4: covered by a `gc` above every one), since open.
    pub gc_versions_dropped: u64,
    /// Slice 049e §3: fragments of `M` whose floor (`gc`) compactions
    /// dropped because nothing lay beneath them (§2.2), since open.
    pub gc_floors_dropped: u64,
    /// Slice 049e §3: lower inputs that compactions skipped without
    /// reading them (§2.4), since open.
    pub inputs_skipped: u64,
}

/// Slice 059b (OPS-1 / DUR-5, `the design notes`
/// §2.2): a table a compaction found corrupt while it read it as an input,
/// and has isolated: kept as it is, reported, and kept out of compaction.
/// In memory only, empty at open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BadTable {
    /// The table's file number (`{number:016x}.gtb`).
    pub number: u64,
    /// The level the table was in when it was found bad.
    pub level: usize,
    /// The text of the `Corruption` its read returned.
    pub error: String,
    /// When it was first found bad, as a stamp of the store's own (no
    /// wall clock in the engine): it does not change while the table stays
    /// bad.
    pub first_seen: u64,
}

/// Slice 049d: one table's range tombstones, for [`RangeDelStats`].
#[doc(hidden)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TableRangeDels {
    pub level: usize,
    pub number: u64,
    /// The manifest's tag 8 fields.
    pub rd_fragments: u32,
    pub rd_min_seq: Seq,
    pub rd_max_seq: Seq,
    pub rd_covered: u64,
    /// The section's stream bytes: the sum of its records' encoded
    /// lengths (design 05 §2.2), what `table_range_del_bytes` caps.
    pub section_bytes: u64,
}

/// Where flushes and compactions run (slice 018).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Background {
    /// On the writer's thread, under the writer mutex: a put may run a
    /// whole flush and compaction. The pre-018 behaviour, kept for
    /// deterministic tests.
    Inline,
    /// On worker threads the `Db` owns, joined by [`Db::close`] or `Drop`.
    /// The default.
    Threads,
    /// No worker threads: sealed memtables and triggered compactions wait
    /// until [`Db::run_background_once`] runs them on the caller's thread.
    /// For deterministic tests under `SimFs`.
    Manual,
}

/// The shape of the current version, for tests and measurement
/// (slice 018).
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LsmShape {
    /// Sealed memtables not yet flushed.
    pub imms: usize,
    /// Tables per level, L0 first. Levels past the last non-empty one may
    /// be absent.
    pub tables: Vec<usize>,
    /// Table file bytes per level, as `tables`: each table's length rounded
    /// up to whole 4 KiB pages.
    pub bytes: Vec<u64>,
    /// Entries (versions) per level, as `tables`: the sum of the tables'
    /// recorded entry counts (slice 022 tests).
    pub entries: Vec<u64>,
}

impl Default for Options {
    fn default() -> Self {
        // Slice FLIP1 (design 06 §I.6): the fields the default flip
        // changed, and the write path's (slice DEF1; `compression.threads`
        // is in `CompressionOptions::default`); every other one is
        // `legacy_runs`'s.
        Options {
            value_layout: ValueLayout::Interleaved { max_back: 4 },
            inline_value_max: 1_024,
            lean_pages: true,
            compression: crate::compress::CompressionOptions::default(),
            background: Background::Threads,
            l0_stop_trigger: 20,
            ..Options::legacy_runs()
        }
    }
}

impl Options {
    /// Slice FLIP1: the defaults before the default flip: the runs layout,
    /// `inline_value_max` 512, `lean_pages` off and no codec; and those
    /// before slice DEF1: `background` `Inline`, `l0_stop_trigger` 12 and
    /// `compression.threads` 2. Tests and fixtures whose numbers or bytes
    /// were taken under those options start from it. Every other field is
    /// the default's.
    #[doc(hidden)]
    pub fn legacy_runs() -> Options {
        Options {
            memtable_bytes: 64 << 20,
            wal_segment_bytes: 64 << 20,
            block_bytes: 4096,
            table_bytes: 64 << 20,
            l0_compaction_trigger: 4,
            level_base_bytes: 256 << 20,
            level_multiplier: 10,
            sync_writes: false,
            max_batch_bytes: DEFAULT_MAX_BATCH_BYTES,
            block_cache_bytes: 8 << 20,
            background: Background::Inline,
            max_imms: 2,
            l0_stop_trigger: 12,
            memory_budget: budget::MIN_MEMORY_BUDGET,
            max_open_files: None,
            paranoid_checks: true,
            reserve_bytes: None,
            read_only: false,
            max_manifest_bytes: 64 << 20,
            inline_value_max: crate::page::BuilderConfig::DEFAULT_INLINE_MAX as u32,
            old_version_inline_max: crate::page::BuilderConfig::DEFAULT_OLD_INLINE_MAX as u32,
            tie_min_fill: crate::page::BuilderConfig::DEFAULT_TIE_MIN_FILL,
            key_page_share: 50,
            entry_cache_share: 0,
            entry_cache_max_entry_bytes: crate::entry_cache::DEFAULT_MAX_ENTRY_BYTES,
            read_gap_pages: crate::pipeline::point::DEFAULT_READ_GAP_PAGES,
            adaptive_io: true,
            meta_page_share: 50,
            metadata_limit: None,
            memtable_range_del_bytes: 0,
            table_range_del_bytes: DEFAULT_TABLE_RANGE_DEL_BYTES,
            wire_frames: true,
            lean_pages: false,
            value_layout: ValueLayout::Runs,
            interleave_get_pages: 8,
            compression: crate::compress::CompressionOptions::off(),
            count_reads: false,
        }
    }
}

/// Slice 049d: the smallest explicit `memtable_range_del_bytes` and
/// `table_range_del_bytes`, 4 KiB.
pub(crate) const MIN_RANGE_DEL_BYTES: u64 = 4 << 10;

/// Slice 049d: the largest `memtable_range_del_bytes` and
/// `table_range_del_bytes`, 16 MiB (decision 4: far below a list's `u32`
/// offsets).
pub(crate) const MAX_RANGE_DEL_BYTES: u64 = 16 << 20;

/// Slice 049d: the default `table_range_del_bytes`, 256 KiB.
pub(crate) const DEFAULT_TABLE_RANGE_DEL_BYTES: u64 = 256 << 10;

/// Slice 049d: the derived `memtable_range_del_bytes` clamp.
const DERIVED_RANGE_DEL_MIN: u64 = 64 << 10;
const DERIVED_RANGE_DEL_MAX: u64 = 256 << 10;

/// Largest `memtable_bytes`. A flush writes the whole memtable as one
/// table, whose index and filter blocks are framed with `u32` lengths
/// (`table.rs`); a 1 GiB target keeps a table far from that 4 GiB limit,
/// leaving room for the one batch a memtable may grow past its target.
pub(crate) const MAX_MEMTABLE_BYTES: usize = 1 << 30;

/// Largest `table_bytes`, for the same reason: a compaction output grows
/// past its target by at most one user key's versions.
pub(crate) const MAX_TABLE_BYTES: u64 = 1 << 30;

/// Largest `max_batch_bytes`, and its default: 256 MiB.
///
/// The WAL alone would allow `u32::MAX`, but a batch also ends up in a
/// flushed table, whose index block has a `u32` length. Every block of a
/// table gets one index entry: `varint(key_len) ‖ key ‖ seq u64 ‖ offset
/// u64 ‖ len u32`, i.e. `key_len + 21` bytes (`+ 23` for the longest
/// keys). With `block_bytes = 0` every entry is its own block, so the
/// index grows by that much per entry. The bound on one flush's index:
///
/// - **The memtable before the last batch.** A write flushes first when
///   the memtable's `approximate_bytes` reaches `memtable_bytes`, so
///   before the last batch it is below `memtable_bytes` ≤ 1 GiB. That
///   estimate charges every entry its key, its value and the memtable's
///   `ENTRY_OVERHEAD` (at least 44 bytes on any target: two boxed slices,
///   a seq, a kind and 16), which is more than an index entry's 23 bytes
///   of overhead. So this part of the index is below 1 GiB.
/// - **The last batch.** It is not checked against `memtable_bytes`, so
///   its index share is bounded by its own encoding. The smallest op is a
///   delete of the empty key, 3 bytes (`op ‖ keyspace ‖ key_len`), whose
///   index entry is 21 bytes: at most [`INDEX_BYTES_PER_BATCH_BYTE`] (7)
///   index bytes per batch byte. A longer key adds the same bytes to both
///   sides, which lowers the ratio.
///
/// So one flush's index is below 1 GiB + 7 × 256 MiB = 2.75 GiB, under
/// the 4 GiB a `u32` length allows (asserted at compile time below).
/// `tests::index_bytes_per_batch_byte_is_at_most_the_claimed_factor`
/// measures the ratio, so a format change that breaks it fails.
pub(crate) const MAX_BATCH_BYTES: usize = 256 << 20;

/// The default `max_batch_bytes`: `min(MAX_BATCH_BYTES, the default
/// memtables share)`, 64 MiB × 3 = 192 MiB (slice 028 ruling). A 64 MiB
/// value still fits.
pub(crate) const DEFAULT_MAX_BATCH_BYTES: usize = 192 << 20;

const _: () = assert!(DEFAULT_MAX_BATCH_BYTES <= MAX_BATCH_BYTES);

/// Index bytes one batch byte can produce in a flushed table, at most. See
/// [`MAX_BATCH_BYTES`].
pub(crate) const INDEX_BYTES_PER_BATCH_BYTE: u64 = 7;

const _: () = assert!(
    MAX_MEMTABLE_BYTES as u64 + INDEX_BYTES_PER_BATCH_BYTE * MAX_BATCH_BYTES as u64
        <= u32::MAX as u64
);

impl Options {
    /// Checks every option against the limits of the code it reaches, so a
    /// bad option is `InvalidArgument` here and never an error on the
    /// write, flush or compaction path, which would poison the store.
    ///
    /// - `block_bytes` at most the table builder's limit (1 GiB);
    /// - `memtable_bytes` and `table_bytes` at most 1 GiB (see
    ///   [`MAX_MEMTABLE_BYTES`]);
    /// - `max_batch_bytes` at most 256 MiB, so that one batch can neither
    ///   fail its WAL append (`u32` body length) nor push a flushed table's
    ///   index block past its `u32` length (see [`MAX_BATCH_BYTES`]);
    /// - `l0_compaction_trigger`, `level_base_bytes` and `level_multiplier`
    ///   at least 1: with 0, every level's target is 0 (or L0 always
    ///   triggers), and every compaction call pushes all data to the
    ///   deepest level.
    /// - `max_imms` and `l0_stop_trigger` at least 1: with 0, a write would
    ///   wait for a stall that can never clear.
    /// - `max_open_files`, if set, at least 4 (slice 029, ruling 8).
    /// - `max_manifest_bytes` at least 64 KiB (slice 036), read-only opens
    ///   included.
    /// - `inline_value_max` at most 2,048, `old_version_inline_max` at most
    ///   it, `tie_min_fill` at most 100 (slice 040, [`BuilderConfig`]).
    /// - `key_page_share` at most 100 (slice 043), `meta_page_share` at
    ///   most 100 (slice 050).
    /// - `read_gap_pages` at most 63 (slice 044a).
    ///
    /// [`BuilderConfig`]: crate::page::BuilderConfig
    /// - `memory_budget` at least 256 MiB, and the shares within it (slice
    ///   028, [`Limits::of`]); returns the shares.
    ///
    /// - `wal_segment_bytes` at most `u32::MAX` (slice 033): a WAL v2
    ///   record header names segment offsets as a u32 (`synced_end`). The
    ///   WAL rolls before a write once the segment is at least that long,
    ///   so every record starts below `u32::MAX`; any smaller value works
    ///   (0 rolls before every write).
    ///
    /// The size comparisons and the level targets saturate, so no value
    /// overflows.
    /// The table v2 writer numbers these options give (slice 040): `S`
    /// keeps its default, and `R` is `min(g + 1, 64)` at the reader gap `g`
    /// (slice 044a), 2 by default.
    pub(crate) fn builder_config(&self) -> crate::page::BuilderConfig {
        crate::page::BuilderConfig {
            inline_max: self.inline_value_max as usize,
            old_inline_max: self.old_version_inline_max as usize,
            tie_min_fill: self.tie_min_fill,
            run_cap_pages: crate::pipeline::point::run_cap_pages(self.read_gap_pages),
            lean_pages: self.lean_pages,
            value_layout: self.value_layout,
            ..crate::page::BuilderConfig::default()
        }
    }

    /// What a flush or compaction builds its tables with (slice 040): the
    /// writer numbers of [`Options::builder_config`] and the default filter
    /// density (11 bits per key since slice 051). `block_bytes` no longer
    /// applies.
    pub(crate) fn table_options(&self) -> Table2Options {
        Table2Options {
            groups: self.builder_config(),
            ..Table2Options::default()
        }
    }

    pub(crate) fn check(&self) -> Result<Limits> {
        let bad = |m: String| Err(Error::InvalidArgument(m));
        if self.block_bytes > table::MAX_BLOCK_BYTES {
            return bad(format!(
                "block_bytes {} above {}",
                self.block_bytes,
                table::MAX_BLOCK_BYTES
            ));
        }
        if self.memtable_bytes > MAX_MEMTABLE_BYTES {
            return bad(format!(
                "memtable_bytes {} above {MAX_MEMTABLE_BYTES}",
                self.memtable_bytes
            ));
        }
        if self.table_bytes > MAX_TABLE_BYTES {
            return bad(format!(
                "table_bytes {} above {MAX_TABLE_BYTES}",
                self.table_bytes
            ));
        }
        if self.max_batch_bytes > MAX_BATCH_BYTES {
            return bad(format!(
                "max_batch_bytes {} above {MAX_BATCH_BYTES}",
                self.max_batch_bytes
            ));
        }
        if self.wal_segment_bytes > u64::from(u32::MAX) {
            return bad(format!(
                "wal_segment_bytes {} above {} (WAL record headers name segment offsets \
                 as a u32)",
                self.wal_segment_bytes,
                u32::MAX
            ));
        }
        if self.l0_compaction_trigger == 0 {
            return bad("l0_compaction_trigger must be at least 1".into());
        }
        if self.level_base_bytes == 0 {
            return bad("level_base_bytes must be at least 1".into());
        }
        if self.level_multiplier == 0 {
            return bad("level_multiplier must be at least 1".into());
        }
        if self.max_imms == 0 {
            return bad("max_imms must be at least 1".into());
        }
        if self.l0_stop_trigger == 0 {
            return bad("l0_stop_trigger must be at least 1".into());
        }
        if let Some(n) = self.max_open_files
            && n < table_cache::MIN_MAX_OPEN_FILES
        {
            return bad(format!(
                "max_open_files {n} below {}",
                table_cache::MIN_MAX_OPEN_FILES
            ));
        }
        if self.max_manifest_bytes < manifest::MIN_MAX_MANIFEST_BYTES {
            return bad(format!(
                "max_manifest_bytes {} below {}",
                self.max_manifest_bytes,
                manifest::MIN_MAX_MANIFEST_BYTES
            ));
        }
        // Slice OPT1 (design 06 §I.6 "Validation at open"): each message
        // names the field and its range; nothing is clamped.
        if self.inline_value_max as usize > crate::page::INLINE_LIMIT {
            return bad(format!(
                "inline_value_max {} outside 0..={}",
                self.inline_value_max,
                crate::page::INLINE_LIMIT
            ));
        }
        if self.old_version_inline_max > self.inline_value_max {
            return bad(format!(
                "old_version_inline_max {} outside 0..={} (0..=inline_value_max)",
                self.old_version_inline_max, self.inline_value_max
            ));
        }
        if self.key_page_share > 100 {
            return bad(format!(
                "key_page_share {} outside 0..=100 (percent)",
                self.key_page_share
            ));
        }
        if let ValueLayout::Interleaved { max_back } = self.value_layout
            && !(1..=crate::page::ILV_BACK_MAX).contains(&max_back)
        {
            return bad(format!(
                "value_layout: max_back {max_back} outside 1..={}",
                crate::page::ILV_BACK_MAX
            ));
        }
        if self.meta_page_share > 100 {
            return bad(format!(
                "meta_page_share {} above 100 (percent)",
                self.meta_page_share
            ));
        }
        if self.entry_cache_share > entry_cache::MAX_SHARE_PERCENT {
            return bad(format!(
                "entry_cache_share {} above {} (percent)",
                self.entry_cache_share,
                entry_cache::MAX_SHARE_PERCENT
            ));
        }
        if self.entry_cache_share > 0 {
            entry_cache::check_share(self.entry_cache_bytes()).map_err(|e| {
                Error::InvalidArgument(format!(
                    "entry_cache_share {}% of block_cache_bytes {}: {e}",
                    self.entry_cache_share, self.block_cache_bytes
                ))
            })?;
        }
        // Slice CE (C9a, design 06 §I.6): the writer fields, whatever the
        // codec.
        self.compression.check_writer()?;
        // Slice CC (C7, design 06 §11.1): the decoder pool's size N.
        if !(1..=crate::compress::MAX_DECODER_CONTEXTS).contains(&self.compression.decoder_contexts)
        {
            return bad(format!(
                "compression.decoder_contexts {} outside 1..={}",
                self.compression.decoder_contexts,
                crate::compress::MAX_DECODER_CONTEXTS
            ));
        }
        if !(1..=64).contains(&self.interleave_get_pages) {
            return bad(format!(
                "interleave_get_pages {} outside 1..=64",
                self.interleave_get_pages
            ));
        }
        if self.read_gap_pages > crate::pipeline::point::MAX_READ_GAP_PAGES {
            return bad(format!(
                "read_gap_pages {} above {}",
                self.read_gap_pages,
                crate::pipeline::point::MAX_READ_GAP_PAGES
            ));
        }
        if self.memtable_range_del_bytes != 0 {
            let hi = (self.memtable_bytes as u64 / 8).min(MAX_RANGE_DEL_BYTES);
            if !(MIN_RANGE_DEL_BYTES..=hi).contains(&self.memtable_range_del_bytes) {
                return bad(format!(
                    "memtable_range_del_bytes {} outside {MIN_RANGE_DEL_BYTES}..={hi} \
                     (0 derives it; at most memtable_bytes / 8 and 16 MiB)",
                    self.memtable_range_del_bytes
                ));
            }
        }
        if !(MIN_RANGE_DEL_BYTES..=MAX_RANGE_DEL_BYTES).contains(&self.table_range_del_bytes) {
            return bad(format!(
                "table_range_del_bytes {} outside {MIN_RANGE_DEL_BYTES}..={MAX_RANGE_DEL_BYTES}",
                self.table_range_del_bytes
            ));
        }
        self.builder_config().validate()?;
        Limits::of(self)
    }

    /// Slice 049d: the effective `memtable_range_del_bytes`: the option,
    /// or when 0 the derived `memtable_bytes / 256` clamped to
    /// 64 KiB..=256 KiB.
    pub(crate) fn memtable_range_del_cap(&self) -> u64 {
        if self.memtable_range_del_bytes != 0 {
            return self.memtable_range_del_bytes;
        }
        (self.memtable_bytes as u64 / 256).clamp(DERIVED_RANGE_DEL_MIN, DERIVED_RANGE_DEL_MAX)
    }

    /// The entry cache's bytes (slice 025, design 04 §4.6):
    /// `block_cache_bytes × entry_cache_share / 100`, rounded down; 0 when
    /// the cache is off.
    pub(crate) fn entry_cache_bytes(&self) -> u64 {
        (u128::from(self.block_cache_bytes) * u128::from(self.entry_cache_share) / 100) as u64
    }

    /// L0 table count at which writes stall: `l0_stop_trigger` raised to
    /// `l0_compaction_trigger` (slice 018 ruling), so that a stall always
    /// has a compaction to wait for.
    pub(crate) fn l0_stop(&self) -> usize {
        self.l0_stop_trigger.max(self.l0_compaction_trigger)
    }
}

// ---------------------------------------------------------------------------
// Versions

/// A table of a version: what the manifest records about it, and its
/// contents as the table cache loads them (slice 029).
pub(crate) use crate::table_cache::TableHandle;

/// The tables of the store, per level: L0 newest first, L1+ sorted by key
/// and non-overlapping.
#[derive(Debug, Clone, Default)]
pub(crate) struct Version {
    pub levels: Vec<Vec<Arc<TableHandle>>>,
    /// Slice 049d (design 05 §5.1): per level, the indexes in `levels` of
    /// its marked tables (a tag 8 record with `rd_fragments > 0`), in the
    /// level's order. Set by [`Version::indexed`] before the version is
    /// shared; empty levels at the end are left out.
    pub rd_tables: Vec<Vec<usize>>,
}

impl Version {
    /// `self` with [`Version::rd_tables`] computed from its levels: every
    /// version is indexed once, as it is built, before it is shared.
    pub(crate) fn indexed(mut self) -> Version {
        let mut rd: Vec<Vec<usize>> = self
            .levels
            .iter()
            .map(|l| {
                l.iter()
                    .enumerate()
                    .filter(|(_, t)| t.meta.rd.is_some_and(|r| r.fragments > 0))
                    .map(|(i, _)| i)
                    .collect()
            })
            .collect();
        while rd.last().is_some_and(Vec::is_empty) {
            rd.pop();
        }
        self.rd_tables = rd;
        self
    }

    /// Whether some table holds fragments.
    pub(crate) fn has_range_dels(&self) -> bool {
        !self.rd_tables.is_empty()
    }

    /// The manifest's view of this version, for a snapshot record.
    fn metas(&self) -> Vec<Vec<TableMeta>> {
        self.levels
            .iter()
            .map(|l| l.iter().map(|t| t.meta.clone()).collect())
            .collect()
    }

    /// Whether no level below `level` holds a table.
    fn is_bottom(&self, level: usize) -> bool {
        self.levels.iter().skip(level + 1).all(Vec::is_empty)
    }
}

/// What a read pins: the memtable, the sealed memtables (newest first) and
/// the version.
#[derive(Debug)]
pub(crate) struct SuperVersion {
    mem: Arc<Memtable>,
    imms: Vec<Arc<Memtable>>,
    version: Arc<Version>,
    /// Slice 049d (design 05 §5.1): some table of `version` has fragments,
    /// or some sealed memtable has its flag set. Computed at install; the
    /// mutable memtable's flag is the only one read per operation.
    rd_static: bool,
}

impl SuperVersion {
    fn new(mem: Arc<Memtable>, imms: Vec<Arc<Memtable>>, version: Arc<Version>) -> SuperVersion {
        let rd_static = version.has_range_dels() || imms.iter().any(|m| m.has_range_dels());
        SuperVersion {
            mem,
            imms,
            version,
            rd_static,
        }
    }

    /// Design 05 §5.1's two checks: whether a read at a sequence loaded
    /// before this call may meet a range tombstone. The flag is loaded
    /// after the read's `S`, so a flag set by a write at or below `S` is
    /// seen.
    #[inline]
    pub(crate) fn may_have_range_dels(&self) -> bool {
        self.rd_static || self.mem.has_range_dels()
    }
}

/// Live snapshots: seq → count.
#[derive(Debug, Default)]
struct Snapshots {
    live: Mutex<BTreeMap<Seq, usize>>,
}

impl Snapshots {
    fn release(&self, seq: Seq) {
        let mut live = lock(&self.live);
        if let Some(n) = live.get_mut(&seq) {
            *n -= 1;
            if *n == 0 {
                live.remove(&seq);
            }
        }
    }
}

/// A consistent read view: every write published before it, none after.
/// Versions it can see are kept by compaction until it is dropped.
pub struct Snapshot {
    seq: Seq,
    list: Arc<Snapshots>,
}

impl fmt::Debug for Snapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Snapshot").field("seq", &self.seq).finish()
    }
}

impl Snapshot {
    /// The seq this snapshot reads at (slice 018 tests).
    #[doc(hidden)]
    pub fn seq(&self) -> Seq {
        self.seq
    }
}

impl Drop for Snapshot {
    fn drop(&mut self) {
        self.list.release(self.seq);
    }
}

/// What [`Db::iter`] reads (slice 048a): a snapshot and bounds on user
/// keys. `#[non_exhaustive]`: start from `IterOptions::default()` and use
/// the builder methods.
#[derive(Debug, Default, Clone, Copy)]
#[non_exhaustive]
pub struct IterOptions<'a> {
    /// Read at this snapshot; `None`: the latest visible seq when `Db::iter` runs.
    pub snapshot: Option<&'a Snapshot>,
    /// Inclusive lower bound on user keys. Copied by `Db::iter`.
    pub lower_bound: Option<&'a [u8]>,
    /// Exclusive upper bound on user keys. Copied by `Db::iter`.
    pub upper_bound: Option<&'a [u8]>,
    /// Slice CD (C10, design 06 §5.2): a key-only scan. The iterator
    /// positions on the same keys and decodes no packed value; `value()`
    /// is not meaningful (a packed value reads as empty).
    pub keys_only: bool,
}

impl<'a> IterOptions<'a> {
    /// Reads at `s`.
    pub fn snapshot(mut self, s: &'a Snapshot) -> Self {
        self.snapshot = Some(s);
        self
    }

    /// Sets the inclusive lower bound.
    pub fn lower_bound(mut self, k: &'a [u8]) -> Self {
        self.lower_bound = Some(k);
        self
    }

    /// Sets the exclusive upper bound.
    pub fn upper_bound(mut self, k: &'a [u8]) -> Self {
        self.upper_bound = Some(k);
        self
    }

    /// Slice CD (C10): a key-only scan (see the `keys_only` field).
    pub fn keys_only(mut self) -> Self {
        self.keys_only = true;
        self
    }
}

/// State only the writer touches, under the writer mutex.
#[derive(Debug)]
struct Writer {
    /// `None` on a read-only store (slice 032).
    wal: Option<WalWriter>,
    /// The last seq assigned (and published).
    last_seq: Seq,
    /// The WAL may hold records that are not yet synced: set before every
    /// append, cleared by a successful sync or rollover (which syncs the
    /// segment it leaves). `close` syncs only when it is set.
    unsynced: bool,
}

impl Writer {
    /// The WAL writer; `ReadOnly` on a read-only store, whose public
    /// calls that write refuse before they get here.
    fn wal(&mut self) -> Result<&mut WalWriter> {
        self.wal.as_mut().ok_or(Error::ReadOnly)
    }
}

/// A copy of a `NoSpace` error (slice 032: kept for [`Db::close`], which
/// returns it after the caller that hit it got the original).
fn no_space_copy(e: &Error) -> Option<Error> {
    matches!(e, Error::NoSpace(_)).then(|| e.copy())
}

/// A sealed memtable waiting for its flush.
#[derive(Debug, Clone)]
struct Sealed {
    mem: Arc<Memtable>,
    /// The WAL segment the switch rolled to: every write in `mem` is in a
    /// segment below it, and every later write in it or above. The flush's
    /// edit records it as the log number.
    log_number: u64,
    /// The writer's last seq when `mem` was sealed: the newest seq in it.
    /// The flush's edit records it as the last seq.
    last_seq: Seq,
}

/// The manifest and the bookkeeping of background work, under the state
/// lock (the manifest/version lock; see the module docs for the lock
/// order).
#[derive(Debug)]
struct BgState {
    /// `None` on a read-only store (slice 032).
    manifest: Option<ManifestWriter>,
    /// Sealed memtables awaiting their flush, oldest first. The current
    /// super version's `imms` holds the same memtables, newest first.
    pending: VecDeque<Sealed>,
    /// Live WAL segments, ascending: the recovered chain, then every
    /// segment this session created. Slice 059: on a read-only store, the
    /// chain its open replayed.
    wal_segments: Vec<u64>,
    /// Slice 059: on a read-only store, where its open's replay of the
    /// tail stopped (`Db::verify` reads it up to there); 0 otherwise.
    wal_tail_end: u64,
    /// Per level, the bounds of the last table compacted out of it (slice
    /// 049c: its end with its kind); `None` for a level never picked.
    compact_pointers: Vec<Option<Bounds>>,
    /// A flush step is running (one at a time, so oldest first).
    flushing: bool,
    /// A compaction step is running (one at a time).
    compacting: bool,
    /// Slice 059b review 1, L2: the running compaction step (`compacting`)
    /// takes its upper inputs from L0, so its install shrinks L0. A writer
    /// at L0's stop trigger waits for it rather than report an isolated
    /// table. Set and cleared with `compacting`.
    compacting_l0: bool,
    /// While a `Db::compact_all` runs: the level its next step compacts.
    /// Any other compaction may start only if its output level is at most
    /// this (`Core::begin_compaction`), so none removes a table from a
    /// level the call has yet to compact.
    manual_floor: Option<usize>,
    /// Memtables sealed so far this session.
    sealed: u64,
    /// Sealed memtables whose flush edit is synced and installed.
    flushed: u64,
    /// The workers must stop (`close` or `Drop`).
    shutdown: bool,
    /// The first error of a worker thread, for [`Db::close`].
    error: Option<Error>,
    /// Slice 049d (decision 3), slice RD-1: the compactions refused at the
    /// range tombstone carry, at most one per pick ([`Refusal::same`]).
    /// While one stands [`Core::next_step`] moves tables down in its place.
    /// Emptied when L0's compaction installs. In memory only.
    refused: Vec<Refusal>,
    /// Slice 059b (§2.2): the tables a compaction found corrupt while it
    /// read them as inputs, by file number: isolated (kept as they are,
    /// reported, kept out of compaction). In memory only, empty at open;
    /// a few bytes a table, at most the version's table count, so not
    /// charged.
    bad: BTreeMap<u64, BadTable>,
    /// Slice FMT-A (ruling 8): the tables a compaction found written by a
    /// newer build, by file number, with what it found. They are not
    /// isolated (nothing is wrong with them, and [`Db::bad_tables`] does
    /// not list them): the compaction was refused. A pick that includes one
    /// is passed over, as one that includes a table of `bad` is, or the
    /// worker would run it again at once. In memory only, as `bad`.
    newer: BTreeMap<u64, Unknown>,
    /// Slice 059b (§2.3): the version whose refused picks were last
    /// counted (`MemoryUsage::corrupt_refusals`): a pick refused again on
    /// the same version is refused, not counted, so a refusal is counted
    /// once per version change.
    bad_counted: Option<std::sync::Weak<Version>>,
}

/// Slice 049d (decision 3): a compaction refused at the carry: what it was,
/// the `oldest` it ran with, and (narrow re-review, M1) what the carry was
/// short of.
#[derive(Debug)]
struct Refusal {
    /// The level of its upper inputs.
    level: usize,
    /// Its one upper table, or `None` for a pick of the whole level (L0's
    /// always, and `Want::Level`). For a table rewritten in place, that
    /// table, and `level` is the one above it.
    table: Option<u64>,
    /// The file numbers of its inputs, upper then lower.
    inputs: Vec<u64>,
    /// The fragments of its inputs.
    fragments: u64,
    /// The newest seq in its inputs: an `oldest` that rises above it
    /// changes nothing for them.
    newest: Seq,
    oldest: Seq,
    /// The carry's whole charge at the step refused (`u64::MAX`: no room
    /// can do).
    need: u64,
    /// The room it had at the refusal (borrowable plus fallback).
    room: u64,
    /// Whether `need` is within the most room this carry can have: the
    /// shortage was others' (`compaction::Refused::transient`).
    transient: bool,
}

impl Refusal {
    /// `job`, not refused yet.
    fn of(job: &CompactionJob) -> Refusal {
        let inputs = || job.pick.upper.iter().chain(&job.pick.lower);
        Refusal {
            level: job.pick.level,
            table: job.table,
            inputs: inputs().map(|t| t.meta.number).collect(),
            fragments: compaction::fragments(&job.pick),
            newest: inputs()
                .map(|t| t.meta.max_seq.max(t.meta.rd.map_or(0, |rd| rd.max_seq)))
                .max()
                .unwrap_or(0),
            oldest: 0,
            need: 0,
            room: 0,
            transient: false,
        }
    }

    /// Whether this is about the pick of `table` (`None`: all) of `level`.
    fn same(&self, level: usize, table: Option<u64>) -> bool {
        self.level == level && self.table == table
    }

    /// Whether `pick` has other inputs than the ones refused.
    fn changed(&self, pick: &Pick) -> bool {
        let now = pick.upper.iter().chain(&pick.lower).map(|t| t.meta.number);
        !now.eq(self.inputs.iter().copied())
    }

    /// Slice RD-1: what the carry of `pick`, the refused pick as it is now,
    /// needs, by its share of the fragments refused. An estimate: the retry
    /// is admitted by its real charge.
    fn need_now(&self, pick: &Pick) -> u64 {
        let n = u128::from(self.need) * u128::from(compaction::fragments(pick));
        u64::try_from(n / u128::from(self.fragments.max(1))).unwrap_or(u64::MAX)
    }
}

impl BgState {
    /// The manifest writer; `ReadOnly` on a read-only store (see
    /// [`Writer::wal`]).
    fn manifest_mut(&mut self) -> Result<&mut ManifestWriter> {
        self.manifest.as_mut().ok_or(Error::ReadOnly)
    }

    /// The first input of `pick` no compaction may read: one isolated as
    /// corrupt (slice 059b), else one a newer build wrote (slice FMT-A).
    fn first_unreadable(&self, pick: &Pick) -> Option<u64> {
        compaction::first_bad(pick, &self.bad).or_else(|| compaction::first_bad(pick, &self.newer))
    }
}

/// One compaction a step runs, picked under the state lock.
#[derive(Debug)]
struct CompactionJob {
    pick: Pick,
    /// Slice RD-1: the pick's one upper table, or `None` for a pick of the
    /// whole level ([`Refusal::table`]).
    table: Option<u64>,
    /// Slice RD-1: this is the compaction that was wanted, not a table
    /// moved down to make room for it ([`Core::next_step`]).
    asked: bool,
    /// No level below the output holds data (see `compaction::Job`). Only
    /// compactions change the levels below L0, and one runs at a time, so
    /// this stays true until the job commits.
    bottom: bool,
    /// Slice 049e §2.2: the tables deeper than the output level that meet
    /// the inputs' extended range, per level, taken from the picked version
    /// under the state lock (handles, never the version: holding it would
    /// hold the inputs). Empty with `bottom`, or when no input has
    /// fragments (a store with no range delete takes today's path).
    deeper: Vec<Vec<Arc<TableHandle>>>,
}

/// Which compaction `Core::begin_compaction` claims.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Want {
    /// What the triggers ask for, if anything.
    Triggered,
    /// Every L0 table and the L1 tables they overlap, if L0 is non-empty
    /// (`Db::compact`).
    L0,
    /// Every table of this level and of the next, if this level is
    /// non-empty (one step of `Db::compact_all`, the only caller, so
    /// `BgState::manual_floor` never declines it).
    Level(usize),
    /// Slice RD-1: this table of this level (at least 1), rewritten in its
    /// own level (`compact_all` too, so never declined either).
    InPlace(usize, u64),
}

/// Why a compaction step ended without its edit, the store not poisoned.
#[derive(Debug)]
enum Stopped {
    /// Slice 049d (decision 3): refused at the range tombstone carry, with
    /// the `oldest` it ran with.
    Carry(compaction::Refused, Seq),
    /// Slice 059b (§2.1): an input read raised `Corruption`, or, slice
    /// FMT-A, `UnsupportedVersion`.
    Corrupt(compaction::CorruptInput),
}

/// Slice 059b (§2.3, §2.4): the error of a pick refused because its inputs
/// include the isolated table `n`: a `Corruption` that says `what`, names
/// the table (`{n:016x}.gtb`, its level and the error it was found with)
/// and says to run `gluon-fsck --repair`. Slice FMT-A: `UnsupportedVersion`
/// naming the table if a newer build wrote it. State lock held.
fn bad_refusal(st: &BgState, dir: &Path, n: u64, what: &str) -> Error {
    if let Some(u) = st.newer.get(&n)
        && !st.bad.contains_key(&n)
    {
        return u.at(table_path(dir, n));
    }
    let (level, why) = st
        .bad
        .get(&n)
        .map_or((0, ""), |b| (b.level, b.error.as_str()));
    Error::Corruption(format!(
        "{what}: its inputs include table {n:016x}.gtb (L{level}), isolated as corrupt ({why}); \
         the store keeps the table as it is and compacts around it where it can: run \
         gluon-fsck --repair"
    ))
}

/// Slice 049e §2.2: the tables of `version` at levels deeper than `pick`'s
/// output that meet the inputs' extended range, per level from the
/// shallowest (each level sorted and disjoint, as in the version). Empty
/// when no input has fragments: then no floor is ever asked about.
fn deeper_tables(version: &Version, pick: &Pick) -> Vec<Vec<Arc<TableHandle>>> {
    let inputs = || pick.upper.iter().chain(&pick.lower);
    if !inputs().any(|t| t.meta.rd.is_some()) {
        return Vec::new();
    }
    let Some(range) = Bounds::union(inputs().map(handle_bounds)) else {
        return Vec::new();
    };
    version
        .levels
        .iter()
        .skip(pick.output_level() + 1)
        .map(|level| {
            level[bounds::level_overlapping(
                level,
                handle_bounds,
                &range.smallest,
                range.query_end(),
            )]
            .to_vec()
        })
        .collect()
}

/// Takes the next number from a file-number counter held by one thread.
pub(crate) fn alloc_number(next_file: &mut u64) -> Result<u64> {
    let n = *next_file;
    *next_file = number_after(n)?;
    Ok(n)
}

/// Takes the next number from the store's shared file-number counter
/// (slice 018: the writer, the flush and the compaction allocate
/// concurrently).
///
/// `Relaxed` is enough: the read-modify-write makes every number unique,
/// and an edit's `next_file` is loaded under the state lock after the
/// allocation of every number the manifest references (this thread's by
/// program order, other edits' through the lock), so it is above all of
/// them.
pub(crate) fn alloc_shared(next_file: &AtomicU64) -> Result<u64> {
    // A compare-exchange loop rather than `fetch_update`, which the current
    // toolchain deprecates and whose replacement is newer than the MSRV.
    let mut n = next_file.load(Ordering::Relaxed);
    loop {
        let after = number_after(n)?;
        match next_file.compare_exchange_weak(n, after, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(n),
            Err(cur) => n = cur,
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn wait<'a, T>(cv: &Condvar, g: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cv.wait(g).unwrap_or_else(PoisonError::into_inner)
}

/// The kind of background step a claim is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepKind {
    Flush,
    Compaction,
}

/// Holds a step's claim (`BgState::flushing` or `compacting`) while the step
/// runs, on whatever thread (slice 018 review, L1). [`ClaimGuard::release`]
/// ends it normally. If the step panics instead, the guard's drop releases
/// the claim, poisons the store and records the panic as its error, and
/// wakes every waiter: a step that died must not leave `flush`, `compact`,
/// a stalled writer or a worker waiting forever for its claim. Whatever the
/// step changed is not trusted after a panic, hence the poison.
///
/// The guard lives in `run_flush`/`run_compaction`, outside the step body,
/// so by the time it drops on unwind every lock the body held (the state
/// lock included) has been released.
#[derive(Debug)]
struct ClaimGuard<'a> {
    core: &'a Core,
    kind: StepKind,
}

impl ClaimGuard<'_> {
    /// The step returned: release the claim; an error poisons, and a
    /// `NoSpace` is kept for [`Db::close`] (slice 032).
    fn release(self, error: Option<&Error>) {
        let this = std::mem::ManuallyDrop::new(self);
        this.core
            .finish_step(this.kind, error, error.and_then(no_space_copy));
    }
}

impl Drop for ClaimGuard<'_> {
    /// Only reached if the step unwound (`release` skips it).
    fn drop(&mut self) {
        let what = match self.kind {
            StepKind::Flush => "flush",
            StepKind::Compaction => "compaction",
        };
        let e = Error::Io(io::Error::other(format!(
            "a background {what} step panicked"
        )));
        self.core.finish_step(self.kind, Some(&e), Some(e.copy()));
    }
}

/// Holds `BgState::manual_floor` set for one `Db::compact_all` call
/// (`Core::compact_all`, step 0). Dropping it, on return or unwind, clears
/// the floor and wakes the worker and every waiter (`Db::compact` waits for
/// it). Never dropped with the state lock held.
#[derive(Debug)]
struct ManualFloor<'a> {
    core: &'a Core,
}

impl ManualFloor<'_> {
    /// Sets the floor to L0. `Core::manual` and the writer mutex held.
    fn set(core: &Core) -> ManualFloor<'_> {
        core.state().manual_floor = Some(0);
        ManualFloor { core }
    }
}

impl Drop for ManualFloor<'_> {
    fn drop(&mut self) {
        self.core.state().manual_floor = None;
        self.core.work.notify_all();
        self.core.progress.notify_all();
    }
}

/// What the `Db` and its worker threads share.
struct Core {
    /// The store's file system: [`Core::gate`] over the one `Db::open`
    /// was given (slice 046).
    fs: Arc<dyn Fs>,
    /// The I/O gate every engine I/O passes through (slice 046): it limits
    /// table I/O in flight and tunes `g` and `P_c`.
    gate: Arc<GatedFs>,
    /// The controller's state, charged to the metadata share while
    /// `adaptive_io` is on (slice 046, ruling 9).
    _control: Option<budget::Charge>,
    /// Slice 058: the page cache's staging slots, charged to the metadata
    /// share while the store is open.
    _staging: Option<budget::Charge>,
    dir: PathBuf,
    opts: Options,
    /// The table v2 writer numbers, from `opts` (slice 040).
    table_opts: Table2Options,
    writer: Mutex<Writer>,
    /// Serialises `Db::compact_all` calls: one at a time owns
    /// `BgState::manual_floor`. Taken before the writer mutex.
    manual: Mutex<()>,
    /// Slice RPR-2: the next file number when the open was done. A table
    /// numbered at or above it was written by this open, under its options
    /// (see `Core::layout_candidates`).
    first_own_table: u64,
    /// The state lock: see [`BgState`] and the module docs.
    state: Mutex<BgState>,
    /// Signals the workers: a memtable was sealed, a flush or compaction
    /// finished (more may be due), or shutdown.
    work: Condvar,
    /// Signals waiters (stalled writers, `flush`, `compact`): a flush or a
    /// compaction installed or finished, or the store was poisoned.
    progress: Condvar,
    /// The current super version. Stored only under the state lock
    /// (`Core::install`); loaded by readers with no lock.
    current: ArcSwap<SuperVersion>,
    /// The newest seq readers may see. Stored (`Release`) only under the
    /// writer mutex, after the memtable inserts of every seq up to it;
    /// loaded with `Acquire`: the only orderings [`Published`] offers.
    visible: Published,
    /// The next file number (`alloc_shared`).
    next_file: AtomicU64,
    /// The store's identity, the origin of every table it writes (slice
    /// 039).
    identity: manifest::Identity,
    /// Set by any failed write, flush or compaction step; never cleared.
    /// Set under the state lock or followed by taking it, then both
    /// condition variables are notified, so no waiter misses it.
    poisoned: AtomicBool,
    /// Slice OPS-2: the error that poisoned the store first
    /// ([`Db::background_error`]). Set before `poisoned`, so whoever sees a
    /// poisoned store finds it here.
    cause: OnceLock<Error>,
    /// Slice OPS-2: the counters of [`Db::stats`] but the readers'.
    counters: Counters,
    /// Set (with `BgState::shutdown`) when the workers must stop, then the
    /// table cache's waiters are woken: a compaction waiting for readers of
    /// its inputs checks it under the cache lock, where the state lock may
    /// not be taken (slice 030, F9).
    stopping: AtomicBool,
    /// Slice 048a (P1): live long-lived read pins, every `DbIter` and
    /// `VersionPin`. While one lives, a compaction does not wait for the
    /// readers of its inputs: it defers their deletion (see "Deleting
    /// tables" in `table_cache`).
    long_pins: AtomicU64,
    /// A compaction waits in `TableCache::wait_unreferenced`: a new pin
    /// then wakes the cache's waiters. Paired with `long_pins` (SeqCst):
    /// either the waiting compaction sees the pin, or the pin sees the
    /// flag and wakes it.
    compaction_waits: AtomicBool,
    /// `Threads`: a long-lived pin dropped while deletions were deferred;
    /// the compaction worker purges.
    purge_due: AtomicBool,
    /// Slice 049d (decision 3): compactions refused at the range
    /// tombstone carry since open (`MemoryUsage::carry_refusals`).
    carry_refusals: AtomicU64,
    /// Slice 059b (§2.3): compaction picks refused since open because
    /// their inputs include an isolated table (`BgState::bad`;
    /// `MemoryUsage::corrupt_refusals`).
    corrupt_refusals: AtomicU64,
    /// Slice 049e §3: point versions compactions dropped as covered at or
    /// below `oldest` (§2.1), and fragments of `M` whose floor they
    /// dropped (§2.2), and lower inputs they skipped (§2.4), since open
    /// (`RangeDelStats`). Counted once the job's edit is durable.
    gc_versions_dropped: AtomicU64,
    gc_floors_dropped: AtomicU64,
    inputs_skipped: AtomicU64,
    /// Compactions' inputs whose deletion a long-lived pin deferred.
    deferred: DeferredTables,
    snapshots: Arc<Snapshots>,
    /// The block cache every table shares (slice 012; slice 040: 4 KiB
    /// table v2 pages); `None` when `block_cache_bytes` is 0.
    cache: Option<SharedPages>,
    /// The table cache (slice 029): loads tables, bounds open files and
    /// metadata.
    tables: Arc<TableCache>,
    /// The entry cache (slice 025, design 04 §4); `None` when
    /// `entry_cache_share` is 0. Created empty once open completes, so
    /// replay never touches it (§4.1).
    entry: Option<EntryCache>,
    /// The memory budget's shares and live counters (slice 028).
    ledger: Arc<Ledger>,
    /// Slice CC (C7, design 06 §5.3): the fixed pool of
    /// `compression.decoder_contexts` decoder contexts; `Db::verify`
    /// decodes every packed value through it.
    decoder_pool: Arc<crate::compress::DecoderPool>,
    /// Slice CE (C9a, design 06 §4.7): how the table writers compress,
    /// fixed at open from the options (the minimum-budget fallback).
    write_mode: crate::compress::WriteMode,
    /// Slice CE (C9c, §4.5): the managed encode workers, shared by flush
    /// and compaction; started with the store under `Background::Threads`
    /// (not on a simulated file system), joined by `Db::stop_workers`.
    encode_pool: Option<Arc<crate::compress::EncodePool>>,
    /// IL4 review round 1 (ruling 6): the open loaded an ILV table or
    /// (slice RPR-2) one with packed values. Every table loads at open and
    /// the options are fixed for the open, so with this `false`,
    /// `value_layout` `Runs` and the codec off, `compact_all` has no table
    /// to convert, and loads none to find one.
    ilv_at_open: bool,
    /// The store lock (slice 026), held until the last owner of the core
    /// (the `Db` or a worker thread) is gone. The last field, so that it is
    /// dropped after the WAL and manifest writers, whose drop may still
    /// hand bytes to the OS.
    _lock: Box<dyn FileLock>,
}

impl fmt::Debug for Core {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Core")
            .field("dir", &self.dir)
            .field("opts", &self.opts)
            .finish_non_exhaustive()
    }
}

/// What the open that returned a [`Db`] found and set aside (slice 030,
/// F3).
#[doc(hidden)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RecoveryReport {
    /// The names in `lost/` of every file the open moved there, tables and
    /// WAL segments, ascending: what [`Db::lost_files`] returns. After a
    /// rerun (`reserve_released`), with what the failed first attempt set
    /// aside (slice 032, review round 1, finding 7).
    pub lost_files: Vec<String>,
    /// The names in `lost/` of the WAL segments whose recovery stopped at a
    /// damaged record that a valid record follows (F3), ascending.
    pub damaged_wal: Vec<String>,
    /// The most the open charged to the memtables share, its memtables and
    /// the raw WAL bytes it held, as seen each time it took hold of raw WAL
    /// bytes (slice 030 review round 2).
    pub memtables_peak: u64,
    /// Slice 032: the open removed `RESERVE` after running out of space,
    /// and reran (see [`Options::reserve_bytes`]).
    pub reserve_released: bool,
    /// Slice 032: the open could not create (or grow) `RESERVE` for lack
    /// of space, so there is none, or only the old, shorter one: the next
    /// open on a full disk has that much, or nothing, to release.
    pub reserve_missing: bool,
    /// Slice 032: a read-only open only (empty otherwise). The store files
    /// a read-write open would delete or move to `lost/`, left in place:
    /// unreferenced tables in the store directory, and `wal/` segments off
    /// the chain or below its floor and stray seals (as `wal/{name}`). Not
    /// listed: temporary files and `build-` files. Ascending.
    pub unreferenced: Vec<String>,
    /// Slice 031 (the 032 lows): the most the open charged to the
    /// background share of the memory budget at once, among them the
    /// buffers `lost/` copies and compares a file through, the `CURRENT`
    /// read-back, a replay's flushes and the `RESERVE` writes: the highest
    /// of its attempts' peaks (each attempt charges a ledger of its own),
    /// the last one's counting step 10.
    pub background_peak: u64,
    /// Slice FMT-A: the features the manifest named that a reader may
    /// ignore and this build does not know (the u32 at 0x20 of its header);
    /// 0 for a store this build wrote.
    pub manifest_ignorable: u32,
}

/// What [`Db::checkpoint`] wrote (slice OPS-4).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CheckpointReport {
    /// The copy's last sequence number: it holds every write up to it, and
    /// none above.
    pub last_seq: Seq,
    /// The tables in the copy.
    pub tables: u64,
    /// The bytes of those tables' files, linked or copied.
    pub bytes: u64,
    /// The tables that are hard links to the store's own files.
    pub files_linked: u64,
    /// The tables that were copied; with `files_linked`, `tables`.
    pub files_copied: u64,
}

/// Holds the version current when it was taken, as a long-lived reader
/// would (slice 030, F9): its tables stay referenced until it drops.
/// Slice 048a: it counts as a long-lived pin (as a `DbIter` does), so
/// compactions defer the deletion of the inputs it holds instead of
/// waiting for it. Its drop does no I/O.
#[doc(hidden)]
pub struct VersionPin {
    sv: Option<Arc<SuperVersion>>,
    core: std::sync::Weak<Core>,
}

impl Drop for VersionPin {
    fn drop(&mut self) {
        // The version first, so its tables' handles are gone by the time
        // the worker is told to purge.
        drop(self.sv.take());
        if let Some(core) = self.core.upgrade() {
            core.unpin_long();
        }
    }
}

impl fmt::Debug for VersionPin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VersionPin").finish_non_exhaustive()
    }
}

/// An open store. `Send + Sync`.
pub struct Db {
    core: Arc<Core>,
    /// The worker threads (`Background::Threads`), joined by `close` or
    /// `Drop`.
    workers: Vec<JoinHandle<()>>,
    /// The files the open moved to `lost/`, by their name there.
    lost_files: Vec<String>,
    /// What the open found and set aside (slice 030).
    report: RecoveryReport,
}

impl fmt::Debug for Db {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Db")
            .field("dir", &self.core.dir)
            .field("opts", &self.core.opts)
            .finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// File names

/// Exactly 16 lowercase hex digits, of a number below [`NUMBER_LIMIT`]. Every
/// parser of a file name goes through it, the log's and repair's too.
fn parse_hex16(s: &str) -> Option<u64> {
    if s.len() != 16 || !s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let n = u64::from_str_radix(s, 16).ok()?;
    check_number("", n).ok().map(|()| n)
}

pub(crate) fn parse_suffixed(name: &str, suffix: &str) -> Option<u64> {
    parse_hex16(name.strip_suffix(suffix)?)
}

pub(crate) fn parse_table_name(name: &str) -> Option<u64> {
    parse_suffixed(name, ".gtb")
}

/// The number of a table being written: `build-{n:016x}.gtb` (slice RPR-1,
/// [`compaction::build_path`]).
fn parse_build_name(name: &str) -> Option<u64> {
    parse_table_name(name.strip_prefix("build-")?)
}

pub(crate) fn parse_manifest_name(name: &str) -> Option<u64> {
    parse_hex16(name.strip_prefix("MANIFEST-")?)
}

pub(crate) fn parse_log_name(name: &str) -> Option<u64> {
    parse_suffixed(name, ".log")
}

fn parse_seal_name(name: &str) -> Option<u64> {
    parse_suffixed(name, ".seal")
}

/// The number in any store file name (`*.gtb`, `build-*.gtb`, `MANIFEST-*`
/// in the store directory; `*.log`, `*.seal` in `wal/`).
fn top_number(name: &str) -> Option<u64> {
    parse_table_name(name)
        .or_else(|| parse_build_name(name))
        .or_else(|| parse_manifest_name(name))
}

fn wal_number(name: &str) -> Option<u64> {
    parse_log_name(name).or_else(|| parse_seal_name(name))
}

/// The table number of a name in `lost/`: `{n:016x}.gtb`, or that with
/// a `.{k}` suffix (decimal digits) that a move added to avoid an existing
/// name.
fn lost_table_number(name: &str) -> Option<u64> {
    if let Some(n) = parse_table_name(name) {
        return Some(n);
    }
    let (stem, k) = name.rsplit_once('.')?;
    if k.is_empty() || !k.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    parse_table_name(stem)
}

/// The largest number of any store file present: tables, also ones being
/// written, and manifests in the store directory (`top`), segments and seals
/// in `wal/`, and tables in `lost/`. Open sets `next_file` above it; slice
/// 059c's repair numbers its files above it too.
pub(crate) fn present_max(
    top: &[String],
    wal_names: &[String],
    lost_names: &[String],
) -> Option<u64> {
    top.iter()
        .filter_map(|n| top_number(n))
        .chain(wal_names.iter().filter_map(|n| wal_number(n)))
        .chain(lost_names.iter().filter_map(|n| lost_table_number(n)))
        .max()
}

/// `name` if `taken` does not hold it, else `name.{k}` for the smallest
/// `k >= 1` it does not hold.
fn free_name(taken: &BTreeSet<String>, name: &str) -> String {
    if !taken.contains(name) {
        return name.to_owned();
    }
    // `taken` is finite, so at most `taken.len()` suffixes are tried.
    let mut k = 0u64;
    loop {
        k = k.saturating_add(1);
        let cand = format!("{name}.{k}");
        if !taken.contains(&cand) {
            return cand;
        }
    }
}

/// What `lost/`'s comparison of two files leaves out (slice 030, F6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mask {
    /// Nothing: the files must be equal.
    None,
    /// The bytes that bind a table v2 to one object (slice 040), which
    /// differ between two builds of the same entries under another file
    /// number or nonce: in every page that carries a trailer the trailer's
    /// `object_id` ([`PAGE_OBJECT_ID`]) and checksum ([`PAGE_CHECKSUM`],
    /// seeded by the object), and in the footer `object_id` and `nonce`
    /// ([`FOOTER_IDENTITY`]); design 03 §1.2 and §1.5. See [`TableMask`]
    /// for which pages those are. A file that is not whole pages is
    /// compared whole.
    Table,
}

/// A table v2 page's trailer `object_id` (`table2.rs`).
const PAGE_OBJECT_ID: std::ops::Range<usize> = 0xFE8..0xFF0;
/// A table v2 page's trailer `page_no` (`table2.rs`).
const PAGE_NO: usize = 0xFF0;
/// A table v2 page's trailer `page_type` (`table2.rs`).
const PAGE_TYPE: usize = 0xFF4;
/// A table v2 page's trailer checksum (`table2.rs`).
const PAGE_CHECKSUM: std::ops::Range<usize> = 0xFF8..0x1000;
/// A table v2 footer's `object_id` and `nonce` (`table2.rs`).
const FOOTER_IDENTITY: std::ops::Range<usize> = 0x10..0x20;
/// A table v2 footer's `store_uuid` and `origin_shard` (`table2.rs`).
const FOOTER_UUID: usize = 0x20;
const FOOTER_SHARD: usize = 0x30;
/// A table v2 page.
const TABLE_PAGE: u64 = crate::table2::PAGE_SIZE as u64;
/// The `page_type`s of the pages that carry a trailer: key pages, index
/// pages, filter pages, large directory pages and the footer. Run pages
/// and large segment pages are value bytes, with no trailer.
const SEALED_TYPES: [u8; 5] = [
    crate::page::PAGE_TYPE_DATA,
    crate::page::index::PAGE_TYPE_INDEX,
    crate::table2::PAGE_TYPE_FILTER,
    crate::page::PAGE_TYPE_LARGE_DIR,
    crate::table2::PAGE_TYPE_FOOTER,
];

fn le64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(*b.get(at..at + 8)?.first_chunk::<8>()?))
}

fn le32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(*b.get(at..at + 4)?.first_chunk::<4>()?))
}

/// What [`Mask::Table`] leaves out of two files of `len` bytes (whole
/// pages), decided page by page (slice 040 review, L2):
///
/// - the footer's `object_id` and `nonce`, only when the last page is a
///   footer (`GLUONTB2` and `page_type` 6, both compared bytes);
/// - a page's trailer `object_id` and checksum, only when the page carries
///   a trailer: its `page_type` (a compared byte) is one of
///   [`SEALED_TYPES`], and in at least one of the two files its trailer
///   verifies (`object_id`, `page_no`, the checksum under the object's
///   seed) under the identity that file's footer names. A run page or a
///   large segment page holds value bytes where a trailer would be; they
///   verify only by a 64-bit checksum collision under a seed drawn after
///   the values were written, so their bytes there are compared, and two
///   tables that differ there are different.
///
/// One verifying copy is enough so that two copies of one table whose
/// identity bytes differ (one of them damaged there) still compare the
/// same; the page's other bytes are compared either way.
struct TableMask {
    /// Each file's footer identity and seed, when its last page is a
    /// footer.
    a: Option<(ObjectIdentity, u64)>,
    b: Option<(ObjectIdentity, u64)>,
    /// The last page's offset.
    footer_at: u64,
    /// `a`'s last page is a footer.
    footer: bool,
}

impl TableMask {
    /// The identity a last page names, when it is a footer (not verified).
    fn identity(page: &[u8]) -> Option<(ObjectIdentity, u64)> {
        if page.get(..8)? != crate::table2::FOOTER_MAGIC.as_slice()
            || *page.get(PAGE_TYPE)? != crate::table2::PAGE_TYPE_FOOTER
        {
            return None;
        }
        let id = ObjectIdentity {
            store_uuid: *page
                .get(FOOTER_UUID..FOOTER_UUID + 16)?
                .first_chunk::<16>()?,
            origin_shard: le32_at(page, FOOTER_SHARD)?,
            object_id: le64_at(page, FOOTER_IDENTITY.start)?,
            nonce: le64_at(page, FOOTER_IDENTITY.start + 8)?,
        };
        Some((id, id.seed()))
    }

    fn new(last_a: &[u8], last_b: &[u8], len: u64) -> TableMask {
        let a = TableMask::identity(last_a);
        TableMask {
            footer: a.is_some(),
            a,
            b: TableMask::identity(last_b),
            footer_at: len - TABLE_PAGE,
        }
    }

    /// Whether `page`, page `no` of a file whose footer names `id`, carries
    /// a trailer that verifies.
    fn sealed(page: &[u8], no: u64, id: Option<&(ObjectIdentity, u64)>) -> bool {
        let Some((id, seed)) = id else {
            return false;
        };
        let (Some(body), Some(sum), Some(obj), Some(page_no)) = (
            page.first_chunk::<{ gluon_simd::page::CHECKSUM_LEN }>(),
            le64_at(page, PAGE_CHECKSUM.start),
            le64_at(page, PAGE_OBJECT_ID.start),
            le32_at(page, PAGE_NO),
        ) else {
            return false;
        };
        obj == id.object_id
            && u64::from(page_no) == no
            && gluon_simd::kernels().xxh3_4088(body, *seed) == sum
    }

    /// Zeroes the left-out bytes of `x` and `y`, the bytes at `off` (a page
    /// boundary) of the two files.
    fn apply(&self, x: &mut [u8], y: &mut [u8], off: u64) {
        let page = TABLE_PAGE as usize;
        let mut at = off;
        for (px, py) in x.chunks_mut(page).zip(y.chunks_mut(page)) {
            let no = at / TABLE_PAGE;
            let typed = px.get(PAGE_TYPE).is_some_and(|t| SEALED_TYPES.contains(t));
            if typed
                && (TableMask::sealed(px, no, self.a.as_ref())
                    || TableMask::sealed(py, no, self.b.as_ref()))
            {
                for p in [&mut *px, &mut *py] {
                    if let Some(b) = p.get_mut(PAGE_OBJECT_ID) {
                        b.fill(0);
                    }
                    if let Some(b) = p.get_mut(PAGE_CHECKSUM) {
                        b.fill(0);
                    }
                }
            }
            if self.footer && at == self.footer_at {
                for p in [&mut *px, &mut *py] {
                    if let Some(b) = p.get_mut(FOOTER_IDENTITY) {
                        b.fill(0);
                    }
                }
            }
            at += TABLE_PAGE;
        }
    }
}

/// Bytes read at a time when `lost/` compares or copies a file.
const LOST_CHUNK: usize = 64 << 10;

/// The buffer `lost/` compares or copies `len` bytes through: at most
/// [`LOST_CHUNK`] bytes, and no more than `len`.
fn lost_chunk(len: u64) -> Result<usize> {
    usize::try_from(len.min(LOST_CHUNK as u64))
        .map_err(|_| Error::corruption("chunk larger than memory"))
}

/// Whether `a` and `b`, both `len` bytes, hold the same bytes, the bytes
/// of `mask` left out (slice 030, F6; slice 040: table v2). A read error of
/// `a` (the file open is about to act on) is returned; one of `b` (a file
/// in `lost/`) only means "not the same". Its two buffers, of at most
/// [`LOST_CHUNK`] bytes each, are charged to the background share of
/// `ledger` while they live (slice 031). Reads are whole chunks from
/// offset 0, so a table's are whole pages (ruling: every engine read of a
/// table file is page-aligned).
fn same_bytes(
    a: &dyn ReadableFile,
    b: &dyn ReadableFile,
    len: u64,
    mask: Mask,
    ledger: &Arc<Ledger>,
) -> Result<bool> {
    if b.len() != len {
        return Ok(false);
    }
    let pages = mask == Mask::Table && len > 0 && len.is_multiple_of(TABLE_PAGE);
    let chunk = lost_chunk(len)?;
    let _charge = budget::Charge::new(ledger, budget::Kind::Background, 2 * chunk as u64);
    let mut x = vec![0u8; chunk];
    let mut y = vec![0u8; chunk];
    // Mask::Table: first the last pages, for each file's footer identity.
    let table = if pages {
        let page = TABLE_PAGE as usize;
        let at = len - TABLE_PAGE;
        a.read_exact_at(at, &mut x[..page])?;
        if b.read_exact_at(at, &mut y[..page]).is_err() {
            return Ok(false);
        }
        Some(TableMask::new(&x[..page], &y[..page], len))
    } else {
        None
    };
    let mut off = 0u64;
    while off < len {
        let n = usize::try_from((len - off).min(LOST_CHUNK as u64))
            .map_err(|_| Error::corruption("chunk larger than memory"))?;
        a.read_exact_at(off, &mut x[..n])?;
        if b.read_exact_at(off, &mut y[..n]).is_err() {
            return Ok(false);
        }
        if let Some(t) = &table {
            t.apply(&mut x[..n], &mut y[..n], off);
        }
        if x[..n] != y[..n] {
            return Ok(false);
        }
        off += n as u64;
    }
    Ok(true)
}

/// Slice 030 (F8): the "stat" of a file open is about to move into
/// `lost/`, after its sync: it opens the file and reads its last bytes (a
/// table's footer) through the new descriptor. An error is returned, and
/// the caller fails the open with the file left where it is. The bytes are
/// not checked: an unreferenced file may be anything.
fn stat_readable(fs: &dyn Fs, path: &Path) -> Result<()> {
    let f = fs.open(path)?;
    let len = f.len();
    // Slice 040: a table v2's last page (its footer), so the read is a
    // whole page at a page offset; a shorter file is read whole.
    let n = len.min(TABLE_PAGE);
    let mut buf = [0u8; TABLE_PAGE as usize];
    let n_us = usize::try_from(n).map_err(|_| Error::corruption("footer larger than memory"))?;
    f.read_exact_at(len - n, &mut buf[..n_us])?;
    Ok(())
}

/// Slice 059c (repair): what [`LostDir::rename_reserved`] did with one file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Moved {
    /// Renamed into `lost/`, and both directories synced.
    Durably,
    /// Renamed into `lost/`, but a directory sync after it failed: a power
    /// loss may bring it back under its old name.
    NotDurably,
    /// The rename failed: the file is where it was.
    Not,
}

/// The lost-files directory `<dir>/lost/` as one open sees it (slice 026):
/// where it moves the unreferenced tables it cannot prove dead and, slice
/// 030, the WAL segments it found damaged (F3). Nothing in it is ever
/// deleted or changed; no file there is overwritten ([`free_name`]). Since
/// slice 030 (F6) open reads its files to find a table it already holds.
pub(crate) struct LostDir<'a> {
    fs: &'a dyn Fs,
    /// The store directory.
    dir: &'a Path,
    /// The open's ledger: the buffers files here are compared and copied
    /// through are charged to its background share (slice 031).
    ledger: &'a Arc<Ledger>,
    /// `dir/lost`.
    path: PathBuf,
    /// The names in it: those open listed (under the store lock), and
    /// those this open added.
    taken: BTreeSet<String>,
    /// Its files and their lengths, read on first need (F6).
    lens: Option<Vec<(String, u64)>>,
    /// This open created it (if missing) and synced its entry.
    ready: bool,
    /// Slice 059c (repair, re-review L-2): a sync of it in
    /// [`LostDir::rename_reserved`] failed. From then on no source directory
    /// is synced (a source synced while a file's new name here is not
    /// durable could leave the file under neither name after a power loss),
    /// nor is it synced again.
    sync_failed: bool,
}

impl<'a> LostDir<'a> {
    pub(crate) fn new(
        fs: &'a dyn Fs,
        dir: &'a Path,
        ledger: &'a Arc<Ledger>,
        present: &[String],
    ) -> LostDir<'a> {
        LostDir {
            fs,
            dir,
            ledger,
            path: dir.join(LOST_DIR),
            taken: present.iter().cloned().collect(),
            lens: None,
            ready: false,
            sync_failed: false,
        }
    }

    /// Creates the directory, then syncs `dir`, so that its entry is
    /// durable before anything goes into it. Once per open.
    fn ready(&mut self) -> Result<()> {
        if !self.ready {
            self.fs.create_dir_all(&self.path)?;
            self.fs.sync_dir(self.dir)?;
            self.ready = true;
        }
        Ok(())
    }

    /// The files in it with their lengths. One that is gone (`NotFound`)
    /// is left out; any other error opening one fails the open (slice 032:
    /// a fault anywhere in an open fails it, slice 030; it was taken for
    /// "no match").
    fn lens(&mut self) -> Result<&mut Vec<(String, u64)>> {
        if self.lens.is_none() {
            let mut lens = Vec::with_capacity(self.taken.len());
            for n in &self.taken {
                match self.fs.open(&self.path.join(n)) {
                    Ok(f) => lens.push((n.clone(), f.len())),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e.into()),
                }
            }
            self.lens = Some(lens);
        }
        Ok(self.lens.get_or_insert_with(Vec::new))
    }

    /// A file in it with the bytes of `src` (`len` bytes), the bytes of
    /// `mask` left out (F6).
    fn find_same(
        &mut self,
        src: &dyn ReadableFile,
        len: u64,
        mask: Mask,
    ) -> Result<Option<String>> {
        let cands: Vec<String> = self
            .lens()?
            .iter()
            .filter(|(_, l)| *l == len)
            .map(|(n, _)| n.clone())
            .collect();
        for name in cands {
            let f = match self.fs.open(&self.path.join(&name)) {
                Ok(f) => f,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e.into()),
            };
            if same_bytes(src, &*f, len, mask, self.ledger)? {
                return Ok(Some(name));
            }
        }
        Ok(None)
    }

    fn added(&mut self, name: String, len: u64) {
        if let Some(lens) = &mut self.lens {
            lens.push((name.clone(), len));
        }
        self.taken.insert(name);
    }

    /// Moves the files `names` of `src` (the store directory for tables,
    /// `wal/` for segments of another store) into it and returns their names
    /// there, ascending. A file whose bytes, all but those `mask` leaves out
    /// (F6: for a table, what binds it to one object, [`Mask::Table`]),
    /// match a file already in `lost/` (or one moved before it here) is not
    /// moved but deleted, once that file's entry is synced: `lost/` holds
    /// each distinct one once.
    ///
    /// The exact sequence (pinned by `tests/store_safety_review1.rs`):
    ///
    /// 1. create `lost/`, then `sync_dir(dir)`, so its entry
    ///    is durable before anything is renamed into it;
    /// 2. per file, [`Fs::sync_file`] (a crashed process may have left bytes
    ///    of it only in the page cache; what open saw is what is kept), then
    ///    a read of its last bytes through a new descriptor (F8: an error
    ///    there fails the open and leaves the file in place), then
    ///    `rename`;
    /// 3. `sync_dir(lost)`, the destination; then the duplicates are
    ///    deleted (F6); then `sync_dir(src)`, the source.
    ///
    /// With nothing to move it does nothing at all.
    ///
    /// Each name in `lost/` is appended to `moved` as soon as its rename
    /// returns (slice 032, review round 2, L4), so that a failure partway
    /// still reports the earlier moves after a rerun.
    fn move_in(
        &mut self,
        src: &Path,
        names: &[String],
        mask: Mask,
        moved: &mut Vec<String>,
    ) -> Result<()> {
        if names.is_empty() {
            return Ok(());
        }
        self.ready()?;
        let mut dups = Vec::new();
        for name in names {
            let from = src.join(name);
            let f = self.fs.open(&from)?;
            let len = f.len();
            if self.find_same(&*f, len, mask)?.is_some() {
                dups.push(from);
                continue;
            }
            drop(f);
            self.fs.sync_file(&from)?;
            stat_readable(self.fs, &from)?;
            let to = free_name(&self.taken, name);
            // Why this order holds where a cross-directory rename is not one
            // atomic, journalled step and each directory's entries become
            // durable only through that directory's own sync: the data is
            // durable before any name moves; the destination directory's entry
            // was made durable above; and the destination is synced before the
            // source. A power loss at any point therefore leaves the file under
            // its old name, its new name, or both (one inode, two names; the
            // next open finds the old name's bytes in `lost/` and deletes it),
            // never under neither, and whatever name survives reaches durable
            // bytes.
            self.fs.rename(&from, &self.path.join(&to))?;
            self.added(to.clone(), len);
            moved.push(to);
        }
        self.fs.sync_dir(&self.path)?;
        for from in &dups {
            self.fs.remove(from)?;
        }
        self.fs.sync_dir(src)?;
        Ok(())
    }

    /// Slice 059c (repair), before its commit point: creates `lost/` and
    /// syncs its entry in the store directory, as [`LostDir::move_in`]'s
    /// step 1, so that nothing after the commit has to (review 1, H1).
    pub(crate) fn prepare(&mut self) -> Result<()> {
        self.ready()
    }

    /// Slice 059c (repair): reserves, for each of `names` in turn, the name
    /// in `lost/` it will be moved to (a free variant of it) and returns
    /// them. Reads nothing: a dry run and a real run reserve the same names.
    pub(crate) fn reserve(&mut self, names: &[String]) -> Vec<String> {
        names
            .iter()
            .map(|n| {
                let to = free_name(&self.taken, n);
                self.taken.insert(to.clone());
                to
            })
            .collect()
    }

    /// Slice 059c (repair), after its commit point: renames each
    /// `src/<from>` to `lost/<to>` (names from [`LostDir::reserve`]), then
    /// syncs `lost/` and `src`, as [`LostDir::move_in`]'s steps 2 and 3,
    /// without the sync and the read of each file (review 1, H1: repair
    /// syncs its inputs before the commit, and has read every byte of them
    /// it could; a damaged input may not read at all). It never fails: it
    /// returns, per file, what happened (see [`Moved`]).
    ///
    /// Re-review L-2: once a sync of `lost/` here has failed
    /// ([`LostDir::sync_failed`]), this and every later call sync nothing,
    /// and report each file renamed as [`Moved::NotDurably`].
    pub(crate) fn rename_reserved(&mut self, src: &Path, moves: &[(String, String)]) -> Vec<Moved> {
        let mut out: Vec<Moved> = moves
            .iter()
            .map(
                |(from, to)| match self.fs.rename(&src.join(from), &self.path.join(to)) {
                    Ok(()) => Moved::Durably,
                    Err(_) => Moved::Not,
                },
            )
            .collect();
        // Lengths are read again on the next comparison.
        self.lens = None;
        if out.contains(&Moved::Durably) {
            // The destination first; the source only once it is synced
            // (a source synced alone could leave a file under neither name
            // after a power loss).
            let lost_synced = !self.sync_failed && self.fs.sync_dir(&self.path).is_ok();
            if !lost_synced {
                self.sync_failed = true;
            }
            let src_synced = lost_synced && self.fs.sync_dir(src).is_ok();
            if !(lost_synced && src_synced) {
                for m in &mut out {
                    if *m == Moved::Durably {
                        *m = Moved::NotDurably;
                    }
                }
            }
        }
        out
    }

    /// Slice 059c (repair, re-review L-2): whether a sync of it in
    /// [`LostDir::rename_reserved`] has failed; the caller then syncs no
    /// source directory either.
    pub(crate) fn sync_failed(&self) -> bool {
        self.sync_failed
    }

    /// Copies the file `src` into it under `name` (a free variant of it)
    /// and returns the name there. If a file there holds exactly the bytes
    /// of `src` (an open that died after its copy), that file is synced and
    /// its name returned instead (F6): `lost/` holds one copy. Slice 030
    /// (F3): the original of a damaged WAL tail, kept before the seal
    /// rewrites it; slice 032 follow-up: a damaged WAL segment, kept before
    /// the new segment is created; slice 059c (repair, review 1 M3): the
    /// old manifests and the WAL segments that lost bytes, kept before
    /// repair's commit.
    ///
    /// The copy (slice 032 follow-up) is written through `<dir>/LOST.tmp`,
    /// so that `lost/` never holds a partial one:
    ///
    /// 1. a leftover `LOST.tmp` (a crash's) is removed;
    /// 2. `LOST.tmp` is created, written a chunk at a time, synced;
    /// 3. `sync_dir(dir)`, so that its entry is durable before it moves (a
    ///    rename of a name that never reached the disk moves nothing);
    /// 4. it is renamed to `lost/<to>`;
    /// 5. `sync_dir(lost)`, the destination.
    ///
    /// A power loss leaves `lost/<to>` whole, or `LOST.tmp` (which the next
    /// open removes), or both names of the one file. On an error the
    /// partial `LOST.tmp` is removed (best effort; ruling 4: not evidence).
    pub(crate) fn copy_in(&mut self, src: &Path, name: &str) -> Result<String> {
        self.ready()?;
        let f = self.fs.open(src)?;
        let len = f.len();
        if let Some(same) = self.find_same(&*f, len, Mask::None)? {
            self.fs.sync_file(&self.path.join(&same))?;
            self.fs.sync_dir(&self.path)?;
            return Ok(same);
        }
        let tmp = self.dir.join(LOST_TMP);
        if self.fs.exists(&tmp) {
            match self.fs.remove(&tmp) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }
        let to = free_name(&self.taken, name);
        let dest = self.path.join(&to);
        let mut out = self.fs.create(&tmp)?;
        let copied = copy_file(&*f, &mut *out, len, self.ledger);
        drop(out);
        let placed = copied
            .and_then(|()| self.fs.sync_dir(self.dir).map_err(Error::from))
            .and_then(|()| self.fs.rename(&tmp, &dest).map_err(Error::from));
        if let Err(e) = placed {
            let _ = self.fs.remove(&tmp);
            return Err(e);
        }
        self.fs.sync_dir(&self.path)?;
        self.added(to.clone(), len);
        Ok(to)
    }
}

/// Copies the first `len` bytes of `from` to `out`, a chunk at a time,
/// each handed to the OS, then syncs `out`. Its buffer, of at most
/// [`LOST_CHUNK`] bytes, is charged to the background share of `ledger`
/// while it lives (slice 031).
fn copy_file(
    from: &dyn ReadableFile,
    out: &mut dyn WritableFile,
    len: u64,
    ledger: &Arc<Ledger>,
) -> Result<()> {
    let chunk = lost_chunk(len)?;
    let _charge = budget::Charge::new(ledger, budget::Kind::Background, chunk as u64);
    let mut buf = vec![0u8; chunk];
    let mut off = 0u64;
    while off < len {
        let n = usize::try_from((len - off).min(LOST_CHUNK as u64))
            .map_err(|_| Error::corruption("chunk larger than memory"))?;
        from.read_exact_at(off, &mut buf[..n])?;
        out.append(&buf[..n])?;
        out.flush()?;
        off += n as u64;
    }
    out.sync()?;
    Ok(())
}

/// `EBADF` on Linux and Apple platforms, which `io::ErrorKind` does not
/// name.
const EBADF: i32 = 9;

/// Whether an error from syncing an ancestor directory above the store
/// directory is ignored (slice 030, F7, review round 1), as PostgreSQL's
/// `fsync_fname_ext` ignores them for a directory: `EACCES` or `EISDIR`
/// opening it (a parent the process may write and search but not read, as
/// mode 0300), and `EBADF` or `EINVAL` syncing it (a file system that does
/// not sync directories). Any other error fails open.
///
/// Ignored for an existing store (one with `CURRENT`), whose directories
/// were made durable when it was created. A new store fails open with the
/// first such error from a directory that may hold a new entry (review
/// rounds 2 and 3): the store directory's parent, or the parent of a
/// directory this open created. That entry may not be durable, and a power
/// loss would take every write the store acknowledged. Other ancestors'
/// errors are ignored for a new store too.
fn ancestor_sync_ignorable(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::PermissionDenied | io::ErrorKind::IsADirectory | io::ErrorKind::InvalidInput
    ) || e.raw_os_error() == Some(EBADF)
}

/// Step 1 of [`Db::open`]: creates `wal_dir` and every missing directory
/// above it, one at a time, top down, appending each one this call created
/// to `created`, and syncs each directory's entry in its parent. Returns
/// the first ignorable sync error (see [`ancestor_sync_ignorable`]) of a
/// directory that may hold a new entry: `dir`'s parent, or the parent of a
/// directory in `created`.
fn make_store_dirs(
    fs: &dyn Fs,
    dir: &Path,
    wal_dir: &Path,
    created: &mut Vec<PathBuf>,
) -> io::Result<Option<(PathBuf, io::Error)>> {
    let mut to_create: Vec<&Path> = wal_dir
        .ancestors()
        // Not a root, nor the empty path above a relative one.
        .filter(|p| p.parent().is_some() && !p.as_os_str().is_empty())
        .collect();
    to_create.reverse();
    for d in to_create {
        match fs.create_dir(d) {
            Ok(()) => created.push(d.to_path_buf()),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    let mut new_entries: BTreeSet<PathBuf> = created.iter().map(|d| parent_dir(d)).collect();
    new_entries.insert(parent_dir(dir));
    let mut ancestor_error = None;
    let mut at = dir.to_path_buf();
    loop {
        let up = parent_dir(&at);
        match fs.sync_dir(&up) {
            Ok(()) => {}
            Err(e) if ancestor_sync_ignorable(&e) => {
                if ancestor_error.is_none() && new_entries.contains(&up) {
                    ancestor_error = Some((up.clone(), e));
                }
            }
            Err(e) => return Err(e),
        }
        if up == at || parent_dir(&up) == up {
            break;
        }
        at = up;
    }
    fs.sync_dir(dir)?;
    fs.sync_dir(wal_dir)?;
    Ok(ancestor_error)
}

/// After a failed open of a new store (review round 4): releases `lock`,
/// then removes what the open created, the lock file if it created `dir`,
/// then the directories in `created`, deepest first. Their entries were
/// never made durable, and a retry must create them again rather than take
/// them for durable ones. A path already gone is fine; any other failure
/// is added to `e`, which is returned with its kind.
fn undo_created(
    fs: &dyn Fs,
    dir: &Path,
    created: &[PathBuf],
    lock: Option<Box<dyn FileLock>>,
    e: io::Error,
) -> io::Error {
    drop(lock);
    let mut failed = Vec::new();
    let lock_file = created
        .iter()
        .any(|d| d == dir)
        .then(|| dir.join(LOCK_FILE));
    let removals = lock_file
        .iter()
        .map(|f| (f, fs.remove(f)))
        .chain(created.iter().rev().map(|d| (d, fs.remove_dir(d))));
    for (path, r) in removals {
        match r {
            Err(r) if r.kind() != io::ErrorKind::NotFound => {
                failed.push(format!("{}: {r}", path.display()));
            }
            _ => {}
        }
    }
    if failed.is_empty() {
        return e;
    }
    io::Error::new(
        e.kind(),
        format!(
            "{e}; removing the directories this open created also failed: {}",
            failed.join("; ")
        ),
    )
}

/// The directory holding `dir`'s entry.
fn parent_dir(dir: &Path) -> PathBuf {
    match dir.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        Some(_) => PathBuf::from("."),
        None => dir.to_path_buf(),
    }
}

/// A file the version references that cannot be opened is corruption; any
/// other failure is passed on.
fn missing_is_corruption(e: Error, what: &Path) -> Error {
    match e {
        Error::Io(io) if io.kind() == io::ErrorKind::NotFound => {
            Error::corruption(format!("missing {}", what.display()))
        }
        e => e,
    }
}

/// Checks the shape of a recovered version: key ranges are ordered within
/// each table, and L1+ tables are sorted and do not overlap.
/// Slice 049a (design 05 §2.4): the newest sequence table `t` holds, of
/// its point entries (`max_seq`) and of its range tombstones
/// (`rd_max_seq`): a tombstone-only table can hold the store's last
/// sequence.
fn table_last_seq(t: &TableMeta) -> Seq {
    let rd = match t.rd {
        Some(_) if planted_page(PageCanary::RdLastSeqPointOnly) => 0,
        Some(r) => r.max_seq,
        None => 0,
    };
    t.max_seq.max(rd)
}

/// The order replaced tables, each with its level, are deleted in (slice
/// RPR-1): the oldest data first, so the deepest level first, as one group,
/// and L0's tables last, each a group, the oldest first. With a directory
/// sync between groups, no power loss keeps an old version of a key and
/// loses a newer one, or the delete that hid it; a repair without the
/// manifest, which reads every table there is, would show the old one.
fn deletion_groups(tables: &[(u8, TableMeta)]) -> Vec<Vec<u64>> {
    let mut order: Vec<(Reverse<u8>, Seq, u64)> = tables
        .iter()
        .map(|(l, t)| {
            let age = if *l == 0 { table_last_seq(t) } else { 0 };
            (Reverse(*l), age, t.number)
        })
        .collect();
    order.sort_unstable();
    order
        .chunk_by(|a, b| a.0 == b.0 && a.0 != Reverse(0))
        .map(|g| g.iter().map(|t| t.2).collect())
        .collect()
}

fn check_version(levels: &[Vec<TableMeta>]) -> Result<()> {
    for (l, tables) in levels.iter().enumerate() {
        for t in tables {
            if !TableBounds::of(t).is_valid() {
                return Err(Error::corruption(format!(
                    "table {} at L{l}: smallest key above largest",
                    t.number
                )));
            }
        }
        if l == 0 {
            continue;
        }
        // Every table is valid here, so an error is a pair that overlaps.
        if let Err(i) = bounds::level_check(tables, bounds::meta_bounds) {
            let (a, b) = (&tables[i], tables.get(i + 1).unwrap_or(&tables[i]));
            return Err(Error::corruption(format!(
                "tables {} and {} overlap at L{l}",
                a.number, b.number
            )));
        }
    }
    Ok(())
}

/// Slice CE (C9b, C9e, design 06 §4.2): how a table writer with codec
/// `codec` encodes in a store opened in `mode`: `None` for codec 0 (the
/// bytes of compression off) or with compression off.
fn job_encode(
    o: &Options,
    mode: crate::compress::WriteMode,
    pool: Option<&Arc<crate::compress::EncodePool>>,
    codec: crate::compress::Codec,
    target: compaction::TargetSize,
) -> Option<compaction::Encode> {
    use crate::compress::{Codec, WriteMode};
    if codec == Codec::None || mode == WriteMode::Off {
        return None;
    }
    Some(compaction::Encode {
        dictionaries: mode == WriteMode::Dictionaries,
        min_value_bytes: o.compression.min_value_bytes as usize,
        target,
        pool: pool.cloned(),
    })
}

/// Slice CE (C9e, §11.1): a flush always uses `compression.codec`; its
/// table is about a memtable.
fn flush_encode(
    o: &Options,
    mode: crate::compress::WriteMode,
    pool: Option<&Arc<crate::compress::EncodePool>>,
) -> Option<compaction::Encode> {
    job_encode(
        o,
        mode,
        pool,
        o.compression.codec_for(false),
        // Slice OPT1 (CE fold 2): a memtable's size counts raw bytes.
        compaction::TargetSize::Raw(o.memtable_bytes as u64),
    )
}

/// Where a flush writes its table: what `write_l0` needs of the store,
/// which open has before the `Core` exists (slice 028: recovery flushes
/// through it too).
struct TableOut<'a> {
    fs: &'a Arc<dyn Fs>,
    dir: &'a Path,
    /// The table v2 writer numbers (slice 040).
    table_opts: Table2Options,
    /// The table cache: its ledger is charged, and the table registered.
    tables: &'a Arc<TableCache>,
    /// The store's identity, each table's origin (slice 039).
    identity: manifest::Identity,
    /// Slice CE (C9e): how a flush encodes its values (`None`: codec 0).
    encode: Option<compaction::Encode>,
}

/// [`build_l0_table`], renamed, its directory entry synced, and registered
/// in the table cache, loaded (slice 029: an L0 table's metadata stays
/// loaded until a compaction removes it).
fn write_l0(out: &TableOut<'_>, imm: &Memtable, n: u64, oldest: Seq) -> Result<Arc<TableHandle>> {
    let meta = build_l0_table(out, imm, n, oldest)?;
    compaction::place_tables(&**out.fs, out.dir, [n])?;
    out.fs.sync_dir(out.dir)?;
    out.tables.register(meta, true)
}

/// Writes `imm` as table `n` (table v2, slice 040) in L0 order, keeping
/// per user key every version above `oldest` and the newest at or below it
/// (see `Core::build_l0`), and syncs it. It has its `build-` name (slice
/// RPR-1): the caller renames it. The table's identity is its number, the
/// store's uuid and shard and its own `Fs::nonce` draw (slice 039). What
/// the builder buffers (the open group, the index entries, the filter)
/// counts against the background share while it runs.
///
/// Slice MEM-2: a value over 64 KiB is not copied until the table is
/// finished. The builder keeps where it is in `imm`, and its hashes, and
/// copies it out at most 1 MiB at a time. The reference holds `imm`'s map
/// itself, so it outlives whatever the caller does with `imm`.
fn build_l0_table(out: &TableOut<'_>, imm: &Memtable, n: u64, oldest: Seq) -> Result<TableMeta> {
    let mut b = Output::create_build(
        out.fs,
        out.dir,
        n,
        &out.identity,
        out.table_opts,
        out.tables.ledger(),
        out.encode.as_ref(),
    )?
    // The filter's hashes come from the memtable at the end (slice 028;
    // slice 040 review, change 2), not from a list kept while writing.
    .without_hashes();
    // Internal order: user keys ascending, each key's versions newest
    // first, as the rule needs.
    let mut rule = DropRule::new(oldest, false);
    let mut prev: Option<Vec<u8>> = None;
    let mut new_key = true;
    let mut it = imm.flush_range();
    while it.advance() {
        let (key, seq, kind) = (it.key(), it.seq(), it.kind());
        if prev.as_deref() != Some(key) {
            rule.next_key();
            new_key = true;
            let p = prev.get_or_insert_with(Vec::new);
            p.clear();
            p.extend_from_slice(key);
        }
        if rule.keep(seq, kind) {
            match it.left_value() {
                Some(v) => {
                    let v = LargeSource::Memtable(MemLarge::new(v, gluon_simd::kernels())?);
                    b.add_large(key, seq, seq, &v, new_key)?;
                }
                None => b.add(key, seq, kind, it.value(), new_key)?,
            }
            new_key = false;
        }
    }
    // Its buffers go before `finish` takes its own.
    drop(it);
    // Slice 049d (design 05 §6.1): the memtable's range tombstones,
    // pruned against `oldest` (no floor dropped: older sources may hold
    // what they cover) and made canonical, as the table's section; a
    // memtable of range deletes only becomes an entry-free table.
    let _rd_charge = match imm.range_dels().filter(|f| !f.is_empty()) {
        Some(list) => Some(flush_range_dels(out, &mut b, &list, oldest)?),
        None => None,
    };
    // Every user key of `imm` keeps a version (the rule keeps the newest
    // at or below `oldest`, and every newer one), so these are the
    // table's keys; the builder checks their count.
    b.finish_with_key_hashes(|f| imm.for_each_key_hash(f))
}

/// Slice 049d (design 05 §6.1, decision 4): gives the builder `b` the
/// section of the memtable list `list`: flat (`MemFrags::to_list`), pruned
/// against `oldest` with no floor dropped, canonical. What the flat copy
/// and the two lists derived from it hold at once is charged to the
/// background share before any is built (`compaction::flush_list_bound`,
/// an upper bound with their fences; re-review: the flush term covers it
/// for a list at the configured cap, `budget::range_del_flush_bytes`); the
/// returned charge holds the final list until the table is written.
/// `TooLarge` cannot happen (the memtable cap is far below `u32`
/// offsets): it is a bug, and fails the flush, which poisons.
fn flush_range_dels(
    out: &TableOut<'_>,
    b: &mut Output,
    list: &crate::range_del::MemFrags,
    oldest: Seq,
) -> Result<budget::Charge> {
    use crate::range_del::{canonical, prune};
    let (mut frags, mut seqs, mut keys) = (0u64, 0u64, 0u64);
    for l in list.leaves() {
        frags += l.len() as u64;
        seqs += l.seq_count();
        keys += l.key_bytes();
    }
    // The flat copy with the pruned list, then the pruned list with the
    // canonical one, each with its fence.
    let mut charge = budget::Charge::new(out.tables.ledger(), budget::Kind::Background, 0);
    charge.set(crate::compaction::flush_list_bound(frags, seqs, keys));
    let flat = list.to_list().map_err(|e| {
        Error::InvalidArgument(format!(
            "flush: the memtable's range tombstones ({frags} fragments, {seqs} sequences, \
             {keys} key bytes) do not fit one list: {e}"
        ))
    })?;
    // The canary prunes every list to its newest sequence.
    let floor = if planted_page(PageCanary::FlushPruneIgnoresSnapshot) {
        list.max_seq()
    } else {
        oldest
    };
    let pruned = prune(&flat, floor, |_, _| false);
    drop(flat);
    let fin = canonical(&pruned);
    drop(pruned);
    charge.set(fin.memory_bytes());
    b.range_dels(Arc::new(fin))?;
    Ok(charge)
}

/// WAL replay at open (slice 028, DUR-7): the records stream in one
/// segment at a time into one memtable, as before slice 028.
///
/// At the end of each segment, and of the tail (review F5), if the
/// memtable puts the ledger past the budget (`Ledger::replay_over`: the
/// memtables share plus the metadata share's unused bytes), the whole
/// memtable is written as an L0 table at once, keeping the newest version
/// of each key (no reader exists yet), and the floor moves to the
/// successor segment (for the tail: the new segment open creates). The
/// check counts the segment being read too (up to `wal_segment_bytes` of
/// raw bytes), so even a log written under the same options can get there
/// at its last segment ends: open then writes at most one extra L0 table,
/// and nothing is lost. Beyond that, a log written with larger memtables,
/// or read from a floor a damaged manifest put back, may. The table is
/// synced under its `build-` name; the open renames all of them, and syncs
/// the directory, right before the manifest snapshot that references them
/// with the new floor (slice RPR-1), and only then are the segments below the
/// floor deleted. A crash before the renames leaves files the next open
/// deletes; one between them and the snapshot, unreferenced tables, which it
/// moves to `lost/` (slice 026).
///
/// The bound is per segment: between two checks the replay holds the
/// memtable plus one segment's records, and the segment's raw bytes while
/// it reads them ([`Held`], charged to the memtables share). After open
/// the memtables may stay over their share, within the budget, until the
/// first flush: the first write seals the replayed memtable (an accepted
/// limit of acceptance 2). The replay seals no memtable, so that write
/// never waits for a flush queue slot.
struct Replay<'a> {
    out: TableOut<'a>,
    cur: Memtable,
    held: Held,
    /// Tables the replay flushed, oldest first.
    flushed: Vec<Arc<TableHandle>>,
    /// The WAL floor: the manifest's, or the successor of the last segment
    /// flushed.
    floor: u64,
    next_file: &'a mut u64,
    /// Slice 032: a read-only open, which cannot flush: a replay past the
    /// budget is refused instead (ruling 3).
    read_only: bool,
    /// Slice 049d (decision 5): `memtable_range_del_bytes` in effect: a
    /// segment end also flushes a memtable whose list reached it.
    rd_cap: u64,
}

/// Raw WAL bytes open holds (the segment the replay is reading, or one it
/// reads whole to check), charged to the memtables share while it holds
/// them (review F5; slice 030 review rounds 1 and 2); released on drop.
/// `peak` keeps the most the memtables share was charged when a charge
/// was taken (the open's [`RecoveryReport::memtables_peak`]).
struct Held {
    ledger: Arc<Ledger>,
    bytes: u64,
    peak: Arc<AtomicU64>,
}

impl Held {
    fn new(ledger: &Arc<Ledger>, peak: &Arc<AtomicU64>) -> Held {
        Held {
            ledger: Arc::clone(ledger),
            bytes: 0,
            peak: Arc::clone(peak),
        }
    }

    fn set(&mut self, bytes: u64) {
        self.ledger.charge_memtable(bytes);
        self.peak
            .fetch_max(self.ledger.memtables(), Ordering::Relaxed);
        self.ledger.release_memtable(self.bytes);
        self.bytes = bytes;
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.ledger.release_memtable(self.bytes);
    }
}

impl Replay<'_> {
    fn event(&mut self, ev: wal::ReplayEvent<'_>) -> Result<()> {
        match ev {
            wal::ReplayEvent::Record(seq, body) => {
                for (i, op) in BatchIter::new(body)?.enumerate() {
                    match op? {
                        BatchOp::Point { kind, key, value } => {
                            self.cur.insert(key, seq + i as u64, kind, value);
                        }
                        // Slice 049d: into the memtable's list, charged as
                        // the writer charges it.
                        BatchOp::Range { start, end } => {
                            self.cur.insert_range(start, end, seq + i as u64)?;
                        }
                    }
                }
            }
            wal::ReplayEvent::SegmentEnd { next, last_seq } => {
                if self.flush_if_over(last_seq)? {
                    self.floor = next;
                }
            }
            wal::ReplayEvent::Held(bytes) => self.held.set(bytes),
        }
        Ok(())
    }

    /// Flushes the memtable, whose records all have seqs up to `last_seq`,
    /// if it puts the ledger past the budget. Returns whether it did; the
    /// caller moves the floor.
    ///
    /// Slice 049d (decision 5): also if its range tombstone list reached
    /// `memtable_range_del_bytes`, as a write would seal it (a read-only
    /// open keeps it: it is not over the budget).
    fn flush_if_over(&mut self, last_seq: Seq) -> Result<bool> {
        if self.cur.is_empty() {
            return Ok(false);
        }
        let over = self.out.tables.ledger().replay_over();
        if !over && (self.read_only || self.cur.range_del_bytes() < self.rd_cap) {
            return Ok(false);
        }
        if self.read_only {
            let ledger = self.out.tables.ledger();
            return Err(Error::InvalidArgument(format!(
                "the WAL replay holds {} B, above the {} B a replay may hold (the memtables \
                 share {} B, memtable_bytes × (max_imms + 1), plus the metadata share's \
                 unused bytes); a read-only open cannot flush it: raise memtable_bytes or \
                 memory_budget, or open the store read-write",
                ledger.memtables(),
                ledger.memtables_headroom(),
                ledger.limits.memtables,
            )));
        }
        let n = alloc_number(self.next_file)?;
        let meta = build_l0_table(&self.out, &self.cur, n, last_seq)?;
        self.flushed.push(self.out.tables.register_build(meta)?);
        // Drops the flushed memtable, releasing its charge.
        self.cur = Memtable::charged(Arc::clone(self.out.tables.ledger()));
        Ok(true)
    }
}

/// The `Corruption` of a damaged WAL tail under `paranoid_checks` (slice
/// 030, F3).
fn tail_damage(tail: Option<u64>) -> Error {
    Error::corruption(format!(
        "WAL segment {}: a damaged record that a later record proves synced \
         (its synced_end lies past it; paranoid_checks; see Options::paranoid_checks)",
        tail.unwrap_or(0)
    ))
}

/// Which open [`Db::recover`] runs (slice 032).
enum Mode<'a> {
    /// Steps 2 to 9, with the ancestor-directory sync error step 1 found,
    /// which fails the open of a new store.
    ReadWrite {
        ancestor_error: Option<&'a (PathBuf, io::Error)>,
    },
    /// Steps 2 to 5, writing nothing.
    ReadOnly,
}

/// Why an attempt of [`Db::recover`] failed.
enum Failed {
    /// The open fails with this error.
    Error(Error),
    /// A new store's directory entry could not be made durable (review
    /// round 2): the open removes the directories it created and fails
    /// with this error.
    Undo(io::Error),
}

impl From<Error> for Failed {
    fn from(e: Error) -> Failed {
        Failed::Error(e)
    }
}

impl From<io::Error> for Failed {
    fn from(e: io::Error) -> Failed {
        Failed::Error(e.into())
    }
}

/// What [`Db::recover`] built, for [`Db::assemble`].
struct Recovered {
    ledger: Arc<Ledger>,
    cache: Option<SharedPages>,
    tables: Arc<TableCache>,
    version: Version,
    mem: Memtable,
    last_seq: Seq,
    next_file: u64,
    /// The store's identity (slice 039).
    identity: manifest::Identity,
    /// `None` for a read-only open.
    wal: Option<WalWriter>,
    /// `None` for a read-only open.
    manifest: Option<ManifestWriter>,
    /// Slice 059: a read-only open's too, the chain it replayed.
    wal_segments: Vec<u64>,
    /// Slice 059: a read-only open's tail end, where its replay stopped
    /// (0 for a read-write open, whose WAL writer knows its synced end).
    wal_tail_end: u64,
    lost_files: Vec<String>,
    damaged_wal: Vec<String>,
    unreferenced: Vec<String>,
    memtables_peak: u64,
    /// The I/O controller's metadata charge, taken before the tables load
    /// (slice 050); `None` when `adaptive_io` is off.
    control: Option<budget::Charge>,
    /// Slice 058: the page cache's staging slots' metadata charge, taken
    /// with the cache, before the tables load; `None` without them.
    staging: Option<budget::Charge>,
    /// IL4 review round 1 (ruling 6): a table the open loaded is an ILV
    /// table (`ILV_TABLE` in its footer) or (slice RPR-2) has packed values.
    ilv_at_open: bool,
    /// Slice FMT-A: see [`RecoveryReport::manifest_ignorable`].
    manifest_ignorable: u32,
}

/// The error of a failed store lock: `Busy` if another holder has it.
fn lock_error(dir: &Path, e: io::Error) -> Error {
    match e.kind() {
        io::ErrorKind::WouldBlock => {
            Error::Busy(format!("{}: the store is open: {e}", dir.display()))
        }
        _ => e.into(),
    }
}

/// Slice 059c (repair): takes the store lock `<dir>/LOCK` as `Db::open`
/// does ([`Fs::lock`], creating the file if missing); a held lock is
/// [`Error::Busy`]. With `existing`, through [`Fs::lock_existing`], which
/// creates nothing: a missing `LOCK` (no `Db` ever opened the directory)
/// gives `Ok(None)`.
pub(crate) fn lock_store(
    fs: &dyn Fs,
    dir: &Path,
    existing: bool,
) -> Result<Option<Box<dyn FileLock>>> {
    let path = dir.join(LOCK_FILE);
    let r = if existing {
        fs.lock_existing(&path)
    } else {
        fs.lock(&path)
    };
    match r {
        Ok(l) => Ok(Some(l)),
        Err(e) if existing && e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(lock_error(dir, e)),
    }
}

/// Slice 032 (review round 1, finding 7): the names in `lost/` that the
/// attempts of one read-write open set aside, kept across a rerun, so that
/// the final [`RecoveryReport`] names what a failed first attempt copied or
/// moved there (a rerun finds the tail it copied already sealed).
#[derive(Debug, Default)]
struct SetAside {
    /// Damaged WAL segments (`damaged_wal`).
    damaged_wal: Vec<String>,
    /// Unreferenced tables (with `damaged_wal`, `lost_files`).
    lost_files: Vec<String>,
}

/// Slice 032 (ruling 4): after a failed attempt of an open, removes the
/// files it created and left behind, `partial` ([`OpenFs::take_partial`]:
/// none once its manifest is installed, that is once `CURRENT` names it;
/// review round 2, L3), newest first, then syncs their directories. Never a
/// file in `lost/`: a copy there is whole (`LostDir::copy_in` writes it
/// through `LOST.tmp`, which is no file in `lost/` and goes here if left),
/// and it may be the only record of a damaged tail the seal has rewritten.
/// It stops at the first error and returns it (a
/// file gone already is no error): the open then fails with the attempt's
/// error and is not rerun (a fault anywhere in an open fails it, slice 030;
/// after a failed `sync_dir`, no more writes in this process). A file left
/// behind is one the next open handles as it handles a crash's leftovers.
fn remove_partial(fs: &dyn Fs, dir: &Path, partial: &[PathBuf]) -> io::Result<()> {
    let lost = dir.join(LOST_DIR);
    let mut dirs = BTreeSet::new();
    for p in partial.iter().rev() {
        if p.starts_with(&lost) {
            continue;
        }
        match fs.remove(p) {
            Ok(()) => {
                dirs.insert(parent_dir(p));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    for d in dirs.iter().rev() {
        fs.sync_dir(d)?;
    }
    Ok(())
}

/// The size of `RESERVE` an open of `opts` keeps (slice 032):
/// `reserve_bytes`, or by default `2 × wal_segment_bytes + 2 ×
/// memtable_bytes`, saturating.
fn reserve_size(opts: &Options) -> u64 {
    opts.reserve_bytes.unwrap_or_else(|| {
        let mem = u64::try_from(opts.memtable_bytes).unwrap_or(u64::MAX);
        opts.wal_segment_bytes
            .saturating_mul(2)
            .saturating_add(mem.saturating_mul(2))
    })
}

/// The length of `<dir>/RESERVE`, or `None` if there is none (slice 032).
/// Read under the store lock before the open writes anything, as every
/// other read of the open is (a read error fails the open with nothing
/// changed).
fn reserve_len(fs: &dyn Fs, dir: &Path) -> Result<Option<u64>> {
    match fs.open(&dir.join(RESERVE_FILE)) {
        Ok(f) => Ok(Some(f.len())),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Step 10 of a read-write open (slice 032): makes `<dir>/RESERVE`, whose
/// length was `have` ([`reserve_len`]; nothing else touches it meanwhile),
/// exactly `want` zero bytes, through `fs` (the open's [`OpenFs`]).
/// Returns whether it is missing (or, grown, still short) for lack of
/// space.
///
/// - `want` 0: an existing file is removed, then `dir` is synced.
/// - A file of exactly `want` bytes is left alone (its bytes are never
///   read).
/// - None there: a new one is written in place ([`write_zeros`]: zeros,
///   appended and handed to the OS at most [`RESERVE_CHUNK`] at a time
///   from one buffer charged to the background share, then synced), then
///   `dir` is synced.
/// - A longer one, or an empty one (a crash's, mid-creation: it holds no
///   space, so there is nothing to keep): removed, then written as a new
///   one (removing a longer one first frees the space the shorter one
///   needs).
/// - A shorter one (review round 1, finding 8 and ruling 1): never removed
///   first. `RESERVE.tmp` is written in full and synced, renamed over
///   `RESERVE`, then `dir` is synced; until the rename the old one's bytes
///   stay held.
///
/// Out of space (review round 1, finding 5: `NoSpace` from the create, an
/// append, a hand-over or the fsync of the file written, or from the
/// rename), the file written is removed, `dir` synced, and `Ok(true)`
/// returned: the open succeeds without the reserve, or with the old,
/// shorter one. A failure of that removal or sync fails the open, as does
/// any other failure (after a best-effort removal of the file written);
/// the store is recovered by then, and the next open finds the reserve
/// missing or short and writes it again.
fn keep_reserve(
    fs: &dyn Fs,
    dir: &Path,
    have: Option<u64>,
    want: u64,
    ledger: &Arc<Ledger>,
) -> Result<bool> {
    let path = dir.join(RESERVE_FILE);
    match have {
        Some(h) if h == want => return Ok(false),
        None if want == 0 => return Ok(false),
        Some(h) if want == 0 || h > want || h == 0 => {
            fs.remove(&path)?;
            if want == 0 {
                fs.sync_dir(dir)?;
                return Ok(false);
            }
        }
        _ => {}
    }
    // Grown through RESERVE.tmp when a shorter one is there, else written
    // in place.
    let grow = have.is_some_and(|h| h > 0 && h < want);
    let written = if grow {
        dir.join(RESERVE_TMP)
    } else {
        path.clone()
    };
    let mut r = write_zeros(fs, &written, want, ledger);
    if grow && r.is_ok() {
        r = fs.rename(&written, &path).map_err(Error::from);
    }
    match r {
        Ok(()) => {
            fs.sync_dir(dir)?;
            Ok(false)
        }
        Err(Error::NoSpace(_)) => {
            match fs.remove(&written) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
            fs.sync_dir(dir)?;
            Ok(true)
        }
        Err(e) => {
            if fs.remove(&written).is_ok() {
                let _ = fs.sync_dir(dir);
            }
            Err(e)
        }
    }
}

/// Slice 032 (review round 1, ruling 1): removes a leftover
/// `<dir>/RESERVE.tmp`, a crash's, never renaming it into place; slice 031
/// (the 032 lows), likewise a leftover `<dir>/LOST.tmp`, a crash's copy on
/// its way into `lost/` (whole there under its new name if the rename
/// reached the disk; else the damaged segment it copied is still in `wal/`,
/// as the seal runs only after the copy's rename and the sync of `lost/`).
/// Then syncs `dir` if it removed either. Run by every read-write open under
/// the store lock, with the reserve on or off, before the open's own writes,
/// so that their space is free for them, and, slice FMT-A, only once every
/// file is known not to be a newer build's. A read-only open leaves
/// them.
fn remove_leftover_tmps(fs: &dyn Fs, dir: &Path) -> Result<()> {
    let mut removed = false;
    for name in [RESERVE_TMP, LOST_TMP] {
        let tmp = dir.join(name);
        if !fs.exists(&tmp) {
            continue;
        }
        match fs.remove(&tmp) {
            Ok(()) => removed = true,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    if removed {
        fs.sync_dir(dir)?;
    }
    Ok(())
}

/// Creates `path` holding `len` zero bytes, synced (see [`keep_reserve`]).
fn write_zeros(fs: &dyn Fs, path: &Path, len: u64, ledger: &Arc<Ledger>) -> Result<()> {
    let chunk = len.min(RESERVE_CHUNK);
    let _charge = budget::Charge::new(ledger, budget::Kind::Background, chunk);
    let zeros = vec![
        0u8;
        usize::try_from(chunk).map_err(|_| Error::InvalidArgument(
            "reserve chunk larger than memory".into()
        ))?
    ];
    let mut f = fs.create(path)?;
    let mut left = len;
    while left > 0 {
        let n = zeros.len().min(usize::try_from(left).unwrap_or(usize::MAX));
        f.append(&zeros[..n])?;
        f.flush()?;
        left -= n as u64;
    }
    f.sync()?;
    Ok(())
}

impl Db {
    /// Opens (or creates) the store in `dir`.
    ///
    /// 1. Creates `dir` and `dir/wal`, and syncs, deepest first, the parent
    ///    of `dir` and of every ancestor of `dir`, so that any directory it
    ///    created is durable (slice 030, F7), then `dir` and `dir/wal`. An
    ///    ancestor whose sync fails with EACCES, EISDIR, EBADF or EINVAL is
    ///    passed over for an existing store; a new store then fails open
    ///    with that error, since it could not be made durable.
    ///
    ///    Then takes the store lock, an exclusive [`Fs::lock`] on
    ///    `<dir>/LOCK` (slice 026, DUR-1), before anything else is read or
    ///    written. A lock another `Db` holds (in this process or another)
    ///    is [`Error::Busy`], and the open has changed nothing. The lock is
    ///    held until the `Db` and its worker threads are gone.
    /// 2. Recovers the manifest. With no `CURRENT`, a directory holding a
    ///    table, or a WAL segment longer than its header (slice 030, F2;
    ///    slice FMT-W: whether or not a record in it verifies), is
    ///    `Corruption` (nothing is deleted); otherwise the store is new: the
    ///    leftovers of a first open that never completed (`MANIFEST-*`,
    ///    `CURRENT.tmp`, `wal/*.log`, `wal/*.seal`) are deleted and the
    ///    directories synced, but for a manifest that could not be read
    ///    (slice FMT-W).
    /// 3. Loads every table of the version through the table cache
    ///    (slice 029), verifying its footer, filter and index: within
    ///    `max_open_files` descriptors and the metadata share, evicting as
    ///    it goes. L0's tables stay loaded.
    /// 4. Recovers the WAL from the manifest's `log_number` and replays it,
    ///    one segment at a time, into a new memtable at the records' seqs
    ///    (slice 028). When, at a segment end, the memtable passes the
    ///    memtables share plus the metadata share's unused bytes
    ///    (`Ledger::replay_over`), it is flushed to an L0 table (synced,
    ///    under its `build-` name) and the floor raised to the next segment;
    ///    the snapshot of step 8 records both.
    ///
    ///    Missing or damaged evidence (slice 030), each `Corruption` before
    ///    anything is written:
    ///    - no WAL segment at all while the manifest's `last_seq` is above 0
    ///      and no table holds it (F2);
    ///    - with [`Options::paranoid_checks`], a WAL segment newer than the
    ///      tail whose header is bad but which holds a record (ruling 7);
    ///      since the slice 032 follow-up, likewise one below the tail and
    ///      off the chain (at or above the floor, or below it); or a tail
    ///      whose reading stops at a damaged record D that a later record of
    ///      the same segment proves synced: its `head_check` and checksum
    ///      verify (under the segment's seeds), its `synced_end` lies past
    ///      D and its seq is at least the one D should have had; links are
    ///      not checked (F3, WAL v2; see `wal::Chain::tail_damaged`).
    ///      Without it,
    ///      recovery stops at the damage and step 6 keeps the damaged
    ///      segments in `lost/` (see [`Db::recovery_report`]).
    /// 5. `last_seq = max(manifest last_seq, WAL max seq)`.
    /// 6. Copies each damaged segment (ruling 7, `paranoid_checks` off)
    ///    into `lost/`, reusing a copy already there (F6), each written
    ///    through `<dir>/LOST.tmp`, synced, its entry synced, renamed into
    ///    `lost/` and `lost/` synced: before step 7, whose new segment would
    ///    put them below the tail. Then seals the WAL tail as recovery read
    ///    it. A damaged tail (F3, `paranoid_checks` off) is first copied
    ///    whole into `lost/` the same way.
    /// 7. Creates WAL segment N continuing the tail.
    /// 8. Renames the replay's tables to their final names and syncs `dir`
    ///    (slice RPR-1). Installs manifest M with a snapshot of the version,
    ///    the recovered `log_number` and `next_file` above every number in use or present,
    ///    tables in `lost/` included (suffixed names too; numbers at or
    ///    above `u64::MAX / 2` excepted), so a table restored from `lost/`
    ///    later never collides with a newer one. M also carries the proof
    ///    of the provably dead tables still present (slice 030, F1; see
    ///    step 9).
    /// 9. Garbage, now that M is durable and current. First the provably
    ///    dead tables are deleted (slice 026 rule (a), DUR-2): the
    ///    unreferenced ones a `RemoveTable` edit of the recovered manifest
    ///    (the one `CURRENT` named, up to its torn tail) names. Slice 030
    ///    (F1) moved this after step 8: before it, the edit that names them
    ///    may be readable but not durable (a process crash between its
    ///    `write(2)` and its sync, or a failed sync), and the durable
    ///    manifest would still reference them. M carries their proof (see
    ///    `ManifestWriter::create_carrying`), so an open that dies before
    ///    the deletes leaves it for the next one. Every other unreferenced
    ///    table is moved to the lost-files directory `<dir>/lost/` (see
    ///    [`Db::lost_files`]), never overwriting a file there, unless a file
    ///    there holds the same table (F6), when it is deleted instead. WAL
    ///    segments off the chain, stray seals, old manifests, `CURRENT.tmp`,
    ///    a leftover `LOST.tmp` and the `build-` files of interrupted flushes
    ///    and compactions (slice RPR-1) are deleted; the damaged segments
    ///    among them only now, after M is current, as their copies are in `lost/`
    ///    since step 6. Then the directories are synced: `lost/` before the
    ///    source. Slice FMT-W: a segment off the chain that is another
    ///    store's (its header names another store's key, and no record in it
    ///    is this store's) is moved to `lost/` as a stray table is, as is
    ///    (slice RPR-1) one with a bad header that is longer than a header
    ///    and holds no record of this store, and one
    ///    that could not be read is left where it is, with every one below
    ///    it.
    ///
    ///    So no WAL segment that holds a record is deleted without a durable
    ///    copy in `lost/`, unless it is garbage the WAL chain decides: below
    ///    the floor with a valid header, or off the chain with a valid
    ///    header of this store (`wal::find_chain_keyed`). The dead tables go
    ///    in the order of [`deletion_groups`], `dir` synced between groups.
    ///
    /// 10. Slice 032: `<dir>/RESERVE` (see [`Options::reserve_bytes`]),
    ///     the last write of the open: created if missing or of another
    ///     size (zeros, at most 1 MiB an append from a buffer charged to
    ///     the background share, synced, then `dir` synced; a shorter one
    ///     is grown through `RESERVE.tmp`, renamed over it), removed if
    ///     `reserve_bytes` is `Some(0)`, else left alone (`keep_reserve`).
    ///     Its length is read right after the lock, before the open writes
    ///     anything; then a leftover `RESERVE.tmp`, and since slice 031 a
    ///     leftover `LOST.tmp`, is removed and `dir` synced. Out of space here, the open succeeds without it
    ///     ([`RecoveryReport::reserve_missing`]).
    ///
    /// Any failure before step 6 writes nothing of the old store but the
    /// replay's tables, and deletes and moves nothing. Nothing in `lost/`
    /// is ever deleted or changed, and a plain `<dir>/lost+found` is never
    /// read or touched.
    ///
    /// Slice 032 (a full disk):
    /// - Every write of steps 2 to 10 goes through `OpenFs`: a file is
    ///   handed to the OS (`flush`) before each `sync`, so that a
    ///   `StorageFull` is out of space when a create, an append or a
    ///   hand-over returns it, and an fsync failure when the sync does.
    /// - A failed attempt removes the files it created and did not rename
    ///   away (the partial `.seal`, the new segment, manifest and
    ///   `CURRENT.tmp`, the replay's tables), then syncs their directories,
    ///   unless its manifest was installed, after which every one of them
    ///   is referenced. Installed means `CURRENT` names it: a rename onto
    ///   `CURRENT` that returns an error is followed by a read of `CURRENT`
    ///   (review round 2, L3; a rename can complete and still fail), and a
    ///   failed read counts as installed. Never a file in `lost/`.
    /// - If the attempt ran out of space and `RESERVE` exists, the open
    ///   removes it, syncs `dir`, and runs steps 2 to 10 once more under
    ///   the same lock ([`RecoveryReport::reserve_released`]). Every other
    ///   failure, a second one included, fails the open; out of space, with
    ///   [`Error::NoSpace`].
    ///
    /// With [`Options::read_only`] the open writes nothing at all: see
    /// [`Options::read_only`].
    pub fn open(fs: Arc<dyn Fs>, dir: &Path, opts: Options) -> Result<Db> {
        let limits = opts.check()?;
        let dir = dir.to_path_buf();
        // Slice 046: every engine I/O, recovery's included, passes through
        // the I/O gate, wrapped once here.
        let gate = Arc::new(GatedFs::new(
            fs,
            ControlConfig {
                adaptive: opts.adaptive_io,
                gap_prior: opts.read_gap_pages,
            },
        ));
        let fs: Arc<dyn Fs> = Arc::clone(&gate) as Arc<dyn Fs>;
        if opts.read_only {
            return Db::open_read_only(fs, gate, dir, opts, limits);
        }
        let wal_dir = dir.join(WAL_DIR);
        // Slice 032: the open writes through `OpenFs`, which records the
        // files it creates (ruling 4: a failed attempt removes them), syncs
        // each file only after handing its bytes over (ruling 2), and
        // records an fsync that reported `StorageFull`.
        let ofs = OpenFs::tracking(Arc::clone(&fs), &dir);
        let wfs: Arc<dyn Fs> = Arc::new(ofs.clone());

        // 1. The directories, durably (slice 001 decision 13b). Slice 030
        //    (F7): the entry of every directory this may have created is
        //    synced in its parent, deepest first, not only `dir`'s. Every
        //    ancestor's parent is synced, not only those of the directories
        //    this open created, and at every open, so that a store whose
        //    first open died before its syncs is covered by the next open in
        //    the same boot; syncing a directory with nothing pending is
        //    cheap. An ancestor's sync may fail where it cannot help (review
        //    round 1): see `ancestor_sync_ignorable`. For a new store, such
        //    an error fails the open in step 2 (review round 2) where an
        //    entry may be new (review round 3): in `dir`'s parent, which
        //    holds the store directory's entry, and in the parent of each
        //    directory this open created. The directories are created one
        //    at a time, top down, to tell which it created
        //    (`Fs::create_dir`); that reads no store state before the lock.
        //    Elsewhere the error is ignored, as for an existing store.
        //    `dir` and `dir/wal` fail on every error.
        //    An open that fails here, or on that check in step 2, removes
        //    the directories it created (review round 4), so that a retry
        //    creates them again and stays strict, rather than taking them
        //    for old ones whose entries are durable.
        //    Residual: an intermediate directory that an earlier open
        //    created and then crashed (rather than returned an error)
        //    before syncing, under a parent whose sync fails, is not seen as
        //    new; a power loss may take it, and the store under it, with
        //    every write acknowledged meanwhile.
        let mut created = Vec::new();
        let ancestor_error = match make_store_dirs(&*wfs, &dir, &wal_dir, &mut created) {
            Ok(a) => a,
            Err(e) => return Err(undo_created(&*fs, &dir, &created, None, e).into()),
        };

        // The store lock, before anything is read (slice 026). Step 1 only
        // creates directories that already exist in an open store, and the
        // lock file lives in `dir`.
        let store_lock = fs
            .lock(&dir.join(LOCK_FILE))
            .map_err(|e| lock_error(&dir, e))?;

        // Steps 2 to 9; slice 032: once more if the disk is full and the
        // reserve can make room.
        let reserve_path = dir.join(RESERVE_FILE);
        let mut reserve_have = reserve_len(&*fs, &dir)?;
        let mut released = false;
        // What each attempt set aside in `lost/`, kept across a rerun.
        let mut aside = SetAside::default();
        // Slice 031: the background share's peak over the failed attempts.
        let mut background_peak = 0;
        let rec = loop {
            // Each attempt charges a ledger of its own, and so does its
            // `CURRENT` read-back.
            let ledger = Arc::new(Ledger::new(limits));
            ofs.restart(&ledger);
            let mode = Mode::ReadWrite {
                ancestor_error: ancestor_error.as_ref(),
            };
            let attempt = Db::recover(&fs, &wfs, &dir, &opts, &ledger, mode, &mut aside);
            background_peak = background_peak.max(ledger.background_peak());
            let failed = match attempt {
                Ok(rec) => break rec,
                Err(f) => f,
            };
            // Ruling 4: the partial files this attempt created go.
            let cleaned = remove_partial(&*fs, &dir, &ofs.take_partial());
            let e = match failed {
                Failed::Undo(e) => {
                    return Err(undo_created(&*fs, &dir, &created, Some(store_lock), e).into());
                }
                Failed::Error(e) => e,
            };
            // Ruling 2: out of space is a `StorageFull` from a create, a
            // write, a hand-over, a rename or a directory creation (review
            // round 1, finding 4; `OpenFs::out_of_space`); one from an
            // fsync is not retried (slice 030: no in-process retry after a
            // failed fsync), nor one from any other call.
            if released
                || cleaned.is_err()
                || !matches!(e, Error::NoSpace(_))
                || !ofs.out_of_space()
                || reserve_have.is_none()
            {
                return Err(e);
            }
            fs.remove(&reserve_path)?;
            fs.sync_dir(&dir)?;
            reserve_have = None;
            released = true;
        };

        // 10. The reserve, the open's last write (slice 032).
        let reserve_missing =
            keep_reserve(&*wfs, &dir, reserve_have, reserve_size(&opts), &rec.ledger)?;
        ofs.finish();
        let report = RecoveryReport {
            lost_files: rec.lost_files.clone(),
            damaged_wal: rec.damaged_wal.clone(),
            unreferenced: Vec::new(),
            memtables_peak: rec.memtables_peak,
            reserve_released: released,
            reserve_missing,
            background_peak: background_peak.max(rec.ledger.background_peak()),
            manifest_ignorable: rec.manifest_ignorable,
        };
        Db::assemble(fs, gate, dir, opts, rec, store_lock, report)
    }

    /// Slice 032: a read-only open (see [`Options::read_only`]). It writes
    /// nothing at all: it creates no directory and no lock file, syncs
    /// nothing, and leaves every unreferenced file where it is. Every call
    /// goes through [`OpenFs`] in deny mode, so a path that tried to write
    /// would fail instead.
    ///
    /// 1. `dir` must exist (`InvalidArgument` otherwise), and so must
    ///    `<dir>/LOCK`, which is locked as a read-write open locks it but
    ///    never created ([`Fs::lock_existing`]); a missing one is
    ///    `InvalidArgument` naming it, a held one `Busy`.
    /// 2. to 5. As a read-write open: the manifest, the tables, the WAL and
    ///    its replay, with the same refusals (F1, F2, F3). With no
    ///    `CURRENT`, a table or a WAL record is `Corruption`, as there, and
    ///    otherwise there is no store: `InvalidArgument`, never "create".
    ///    The replay cannot flush: one that would (it passes the memtables
    ///    share plus the metadata share's unused bytes) is
    ///    `InvalidArgument` naming `memtable_bytes`.
    ///
    /// Steps 6 to 9 are not run. The files a read-write open would delete
    /// or move to `lost/` are listed in [`RecoveryReport::unreferenced`].
    fn open_read_only(
        fs: Arc<dyn Fs>,
        gate: Arc<GatedFs>,
        dir: PathBuf,
        opts: Options,
        limits: Limits,
    ) -> Result<Db> {
        let rfs: Arc<dyn Fs> = Arc::new(OpenFs::deny(fs, &dir));
        match rfs.list(&dir) {
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Err(Error::InvalidArgument(format!(
                    "{}: no store there; a read-only open never creates one",
                    dir.display()
                )));
            }
            Err(e) => return Err(e.into()),
        }
        let lock_path = dir.join(LOCK_FILE);
        let store_lock = rfs.lock_existing(&lock_path).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                Error::InvalidArgument(format!(
                    "{}: LOCK is missing, and a read-only open does not create it ({e}); \
                     open the store read-write once to create it",
                    lock_path.display()
                ))
            } else {
                lock_error(&dir, e)
            }
        })?;
        let mut aside = SetAside::default();
        let ledger = Arc::new(Ledger::new(limits));
        let rec = match Db::recover(&rfs, &rfs, &dir, &opts, &ledger, Mode::ReadOnly, &mut aside) {
            Ok(rec) => rec,
            Err(Failed::Error(e)) => return Err(e),
            // Only a read-write open creates directories.
            Err(Failed::Undo(e)) => return Err(e.into()),
        };
        let report = RecoveryReport {
            lost_files: Vec::new(),
            damaged_wal: Vec::new(),
            unreferenced: rec.unreferenced.clone(),
            memtables_peak: rec.memtables_peak,
            reserve_released: false,
            reserve_missing: false,
            background_peak: rec.ledger.background_peak(),
            manifest_ignorable: rec.manifest_ignorable,
        };
        Db::assemble(rfs, gate, dir, opts, rec, store_lock, report)
    }

    /// Steps 2 to 9 of [`Db::open`] (2 to 5 for a read-only open), under
    /// the store lock: one attempt, charging `ledger`, a new one. Reads go
    /// through `fs`, writes through `wfs`.
    fn recover(
        fs: &Arc<dyn Fs>,
        wfs: &Arc<dyn Fs>,
        dir: &Path,
        opts: &Options,
        ledger: &Arc<Ledger>,
        mode: Mode<'_>,
        aside: &mut SetAside,
    ) -> std::result::Result<Recovered, Failed> {
        let read_only = matches!(mode, Mode::ReadOnly);
        let ledger = Arc::clone(ledger);
        // Slice 046: the controller's state is charged to metadata while
        // `adaptive_io` is on (ruling 9). Slice 050: charged before any
        // table loads, so F1 and F3 count it and an idle store is never
        // over its share after open.
        let control = opts
            .adaptive_io
            .then(|| budget::Charge::new(&ledger, budget::Kind::Metadata, CONTROL_CHARGE as u64));
        // The most open charges the memtables share at once (`Held`).
        let peak = Arc::new(AtomicU64::new(0));
        let dir = dir.to_path_buf();
        let wal_dir = dir.join(WAL_DIR);

        let top = fs.list(&dir)?;
        let wal_names = match fs.list(&wal_dir) {
            Ok(names) => names,
            // Slice 032: a read-only open creates no `wal/`; without one
            // there is no store, which the checks below report.
            Err(e) if read_only && e.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e.into()),
        };
        let lost_dir = dir.join(LOST_DIR);
        let lost_names = match fs.list(&lost_dir) {
            Ok(names) => names,
            Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e.into()),
        };
        // The largest number of any store file present, tables in lost/
        // included (ruling on reading 9 (ii)) unless their number is huge.
        let present_max = present_max(&top, &wal_names, &lost_names);

        // 2. The manifest, or a new store (reading 7).
        let mut manifest_ignorable = 0;
        let mut unread_manifests: BTreeSet<String> = BTreeSet::new();
        let (state, dead) = if top.iter().any(|n| n == CURRENT) {
            let m = manifest::recover_all(fs, &dir)?;
            manifest_ignorable = m.ignorable;
            (m.state, m.dead)
        } else {
            if let Some(t) = top.iter().find(|n| parse_table_name(n).is_some()) {
                return Err(Error::corruption(format!(
                    "{}: no CURRENT, but table {t} exists",
                    dir.display()
                ))
                .into());
            }
            // Slice 030 (F2, ruling 1): a record in the WAL was written
            // after a `CURRENT` existed, so its absence is damage, not a new
            // store. A first open that never completed leaves at most a
            // segment header.
            //    Each segment read counts against the memtables share, as
            //    the replay's do (`Held`).
            let mut held = Held::new(&ledger, &peak);
            //    Slice FMT-W (ruling 2): without a manifest the store's key is
            //    not known, so the length decides: a segment longer than its
            //    header held a record. The first append comes after step 8,
            //    whose `ManifestWriter::create` returns once `CURRENT` and
            //    its entry are durable.
            for name in &wal_names {
                if let Some(n) = parse_log_name(name)
                    && wal::outgrew_its_header(fs, &dir, n, &mut |b| held.set(b))?
                {
                    return Err(Error::corruption(format!(
                        "{}: no CURRENT, but WAL segment {name} is longer than its header",
                        dir.display()
                    ))
                    .into());
                }
            }
            // Slice FMT-A: nor is a newer build's manifest garbage, nor
            // one that cannot be read, which stays (slice FMT-W).
            for name in top.iter().filter(|n| parse_manifest_name(n).is_some()) {
                if !manifest::refuse_newer_file(fs, &dir.join(name))? {
                    unread_manifests.insert(name.clone());
                }
            }
            let ancestor_error = match mode {
                // Slice 032: a read-only open never creates a store.
                Mode::ReadOnly => {
                    return Err(Error::InvalidArgument(format!(
                        "{}: no store there (no CURRENT); a read-only open never creates one",
                        dir.display()
                    ))
                    .into());
                }
                Mode::ReadWrite { ancestor_error } => ancestor_error,
            };
            // Review round 2: the store directory, or a directory this open
            // created, has an entry no sync made durable, so a power loss
            // could take the store and every write it acked. Checked after
            // the damage checks above (review round 3, L1): a store that
            // lost its `CURRENT` is `Corruption`, whatever its ancestors.
            if let Some((up, e)) = ancestor_error {
                // Creating (and syncing) the directories beforehand helps
                // only when the failed sync is not of the store directory's
                // parent, which is synced for a new store whoever made it.
                // The directories this open made are removed (review round
                // 4): a retry must not take them for durable ones.
                let parent = parent_dir(&dir);
                let fix = if *up == parent {
                    format!("make {} readable", up.display())
                } else {
                    format!(
                        "make {} readable, or create and sync the directories down to {} \
                         yourself",
                        up.display(),
                        parent.display()
                    )
                };
                return Err(Failed::Undo(io::Error::new(
                    e.kind(),
                    format!(
                        "{}: a new store's directory entries must be made durable, but \
                         syncing {} failed: {e}; {fix}",
                        dir.display(),
                        up.display()
                    ),
                )));
            }
            // A first open that never completed acknowledged nothing.
            remove_leftover_tmps(&**fs, &dir)?;
            let mut removed_top = false;
            for name in &top {
                if unread_manifests.contains(name) {
                    continue;
                }
                if parse_manifest_name(name).is_some() || name == CURRENT_TMP {
                    wfs.remove(&dir.join(name))?;
                    removed_top = true;
                }
            }
            let mut removed_wal = false;
            for name in &wal_names {
                if wal_number(name).is_some() {
                    wfs.remove(&wal_dir.join(name))?;
                    removed_wal = true;
                }
            }
            if removed_top {
                wfs.sync_dir(&dir)?;
            }
            if removed_wal {
                wfs.sync_dir(&wal_dir)?;
            }
            // Slice 039: a new store's identity, two `Fs::nonce` draws,
            // written once by the manifest of step 8 and never replaced.
            let state = VersionState {
                identity: manifest::Identity::generate(&**wfs),
                ..VersionState::default()
            };
            (state, BTreeMap::new())
        };
        // Slice 039: the identity of an existing store is what its manifest
        // records (recovery refused one without); every manifest this
        // store writes copies it.
        let identity = state.identity;
        // Slice FMT-W: the key every read and write of the log below takes.
        let key = StoreKey::of(&identity.store_uuid);
        check_version(&state.levels)?;

        // 3. Every table of the version, through one table cache sharing
        //    one block cache (slice 040: of 4 KiB pages). Loading reads
        //    the footer, filter and index pages only, so the block cache
        //    starts empty.
        //    Slice 025: the entry cache's share is carved out of it.
        //    Slice 054: with `wire_frames`, the pages' frames come from a
        //    frame arena sized to the cache, wired slab by slab as it fills
        //    (macOS; elsewhere allocated, not wired). Without, every frame
        //    is boxed, as before the slice.
        let cache: Option<SharedPages> = (opts.block_cache_bytes > 0).then(|| {
            let pages = Pages::for_pages_with_shares(
                opts.block_cache_bytes - opts.entry_cache_bytes(),
                opts.key_page_share,
                opts.meta_page_share,
            );
            Arc::new(if opts.wire_frames {
                pages.with_frame_arena(true)
            } else {
                pages
            })
        });
        // Slice 058: the page cache's staging slots (beside its frame
        // arena) are a fixed structure of the store, charged to metadata
        // as the controller's state is, before any table loads.
        let staging = cache
            .as_ref()
            .and_then(|c| c.frame_arena())
            .and_then(|a| a.staging())
            .map(|_| budget::Charge::new(&ledger, budget::Kind::Metadata, STAGING_CHARGE));
        let tables = TableCache::new(
            Arc::clone(fs),
            dir.clone(),
            cache.clone(),
            Arc::clone(&ledger),
            table_cache::max_open_files(opts.max_open_files),
        );
        tables.set_pin_reserve(table_cache::pin_reserve(
            opts.memtable_bytes,
            opts.max_imms,
            opts.l0_stop_trigger,
            opts.table_bytes,
        ));
        tables.set_read_gap(opts.read_gap_pages);
        tables.set_ilv_get_pages(opts.interleave_get_pages);
        let mut version = Version::default();
        for (l, metas) in state.levels.iter().enumerate() {
            if l >= MAX_LEVELS && !metas.is_empty() {
                return Err(Error::corruption(format!(
                    "table at L{l}, below the deepest level L{}",
                    MAX_LEVELS - 1
                ))
                .into());
            }
            let level: Vec<_> = metas
                .iter()
                .map(|m| tables.handle(m.clone(), l == 0))
                .collect();
            version.levels.push(level);
        }
        // Slice 050 (F1): every handle exists before the first load, so
        // each load knows how many tables are still to load (as shells at
        // worst) and leaves them room.
        let mut ilv_at_open = false;
        for h in version.levels.iter().flatten() {
            let path = table_path(&dir, h.meta.number);
            let t = h.table().map_err(|e| missing_is_corruption(e, &path))?;
            let f = t.table().footer();
            ilv_at_open |= f.ilv_map_pages > 0 || f.codec.codec_mask != 0;
        }

        // 4. The WAL chain from the floor (headers only), and next_file:
        //    above every number recorded, referenced or present (slice 004
        //    ruling on decision 5), before the replay, which may flush.
        let floor = state.log_number;
        //    A segment with a bad header is read whole to look for records
        //    (ruling 7); its bytes count as the replay's do (`Held`).
        let mut chain = {
            let mut held = Held::new(&ledger, &peak);
            wal::find_chain_keyed(fs, &dir, floor, key, &mut |b| held.set(b))?
        };
        if chain.tail().is_none() && floor > 0 {
            return Err(Error::corruption(format!("WAL floor segment {floor} is missing")).into());
        }
        // Slice 032 follow-up (ruling 7 below the tail): a segment below the
        // tail and off the chain (at or above the floor, or below it) whose
        // header is bad but which holds a record was damaged after its
        // header was synced, as one newer than the tail is (ruling 7): it is
        // evidence, never garbage. An open that installed its manifest, and
        // so its new segment above a damaged one, then died before setting
        // the damaged one aside leaves it here. A read-only open without
        // `paranoid_checks` leaves every such file in place, so it skips the
        // reads.
        let below_damaged: Vec<u64> = match chain.tail() {
            Some(tail) if opts.paranoid_checks || !read_only => {
                let mut held = Held::new(&ledger, &peak);
                let mut v = Vec::new();
                for s in wal_names.iter().filter_map(|n| parse_log_name(n)) {
                    if s >= tail || chain.chain.contains(&s) {
                        continue;
                    }
                    let path = wal::segment_path(&dir, s);
                    if !wal::header_valid_keyed(fs, &dir, s, key)?
                        && wal::holds_record_keyed(fs, &path, s, key, &mut |b| held.set(b))?
                    {
                        v.push(s);
                    }
                }
                v.sort_unstable();
                v
            }
            _ => Vec::new(),
        };
        // Slice FMT-A: the whole log is judged before the open writes
        // anything, a replay that flushes included. `find_chain` read every
        // header from the floor up and every segment with a bad one; here,
        // the segments off the chain (below the floor too, ruling 7), then,
        // when the replay could flush before it reaches the tail, the
        // chain's own records. A one-segment chain is judged by the replay,
        // which writes nothing before it has read it all.
        let mut tail_is_damaged = false;
        // Slice FMT-W: of the segments off the chain, those of another
        // store, and those that could not be read: step 9 moves the first to
        // `lost/`, and leaves the second.
        let mut others: BTreeSet<u64> = BTreeSet::new();
        let mut unread: BTreeSet<u64> = BTreeSet::new();
        // Slice RPR-1: and those with a bad header that are longer than it
        // and hold no record of ours, which step 9 moves too: a torn create
        // leaves at most a header, so something else wrote those bytes.
        let mut bad_headers: BTreeSet<u64> = BTreeSet::new();
        {
            // Their bytes count against the memtables share, as the
            // replay's do (`Held`).
            let mut held = Held::new(&ledger, &peak);
            for s in wal_names.iter().filter_map(|n| parse_log_name(n)) {
                if chain.chain.contains(&s) {
                    continue;
                }
                // Slice FMT-D: also where `below_damaged` skips the reads.
                let header = wal::header_valid_keyed(fs, &dir, s, key);
                if let Err(e @ Error::Corruption(_)) = header {
                    return Err(e.into());
                }
                let path = wal::segment_path(&dir, s);
                match wal::is_another_stores(fs, &path, s, key, &mut |b| held.set(b)) {
                    Ok(true) => {
                        others.insert(s);
                    }
                    Ok(false)
                        if matches!(header, Ok(false))
                            && !chain.damaged.contains(&s)
                            && !below_damaged.contains(&s) =>
                    {
                        match fs.open(&path) {
                            Ok(f) if f.len() > wal::HEADER_LEN as u64 => bad_headers.insert(s),
                            Ok(_) => false,
                            Err(_) => unread.insert(s),
                        };
                    }
                    // A WAL version 1 segment was read.
                    Ok(false) | Err(Error::InvalidArgument(_)) => {}
                    Err(e @ Error::UnsupportedVersion { .. }) => return Err(e.into()),
                    Err(_) => {
                        unread.insert(s);
                    }
                }
            }
            if chain.chain.len() > 1 {
                chain.refuse_newer(|b| held.set(b))?;
                tail_is_damaged = chain.tail_damaged(|b| held.set(b))?;
            }
        }
        // Slice 030 (F3, ruling 7): damage the WAL proves, refused before
        // the replay writes anything. A damaged tail of a one-segment chain
        // is found by the replay itself, before its first write.
        if opts.paranoid_checks {
            if let Some(n) = chain.damaged.first() {
                return Err(Error::corruption(format!(
                    "WAL segment {n} has a bad header but holds records (paranoid_checks)"
                ))
                .into());
            }
            if let Some(n) = below_damaged.first() {
                return Err(Error::corruption(format!(
                    "WAL segment {n}, off the chain below the tail, has a bad header but holds \
                     records (paranoid_checks)"
                ))
                .into());
            }
            if tail_is_damaged {
                return Err(tail_damage(chain.tail()).into());
            }
        }
        // Slice 030 (F2): no WAL at all, while the manifest says writes
        // were made that no table holds.
        if chain.tail().is_none()
            && state.last_seq > 0
            && !state
                .levels
                .iter()
                .flatten()
                .any(|t| table_last_seq(t) >= state.last_seq)
        {
            let other = if others.is_empty() {
                ""
            } else {
                " (wal/ holds another store's log)"
            };
            return Err(Error::corruption(format!(
                "no WAL segment holds the log from floor {floor}, but the manifest's last seq \
                 is {} and no table holds it{other}",
                state.last_seq
            ))
            .into());
        }
        let referenced = state
            .levels
            .iter()
            .flatten()
            .map(|t| t.number)
            .chain(chain.chain.iter().copied())
            .chain(chain.garbage.iter().copied())
            .chain(present_max)
            .max();
        let mut next_file = state.next_file.max(1);
        if let Some(n) = referenced {
            let above = n
                .checked_add(1)
                .ok_or_else(|| Error::corruption("file number counter overflow"))?;
            next_file = next_file.max(above);
        }

        //    The replay streams, one segment at a time, into one memtable,
        //    flushed whole when past the budget (see `Replay`); a read-only
        //    open refuses instead (slice 032, ruling 3).
        let one_segment = chain.chain.len() <= 1;
        if !read_only && !one_segment {
            remove_leftover_tmps(&**fs, &dir)?;
        }
        let mut replay = Replay {
            out: TableOut {
                fs: wfs,
                dir: &dir,
                table_opts: opts.table_options(),
                tables: &tables,
                identity,
                // Slice CE (C9e): a recovery flush is a flush, encoded on
                // the opening thread.
                encode: flush_encode(opts, budget::write_mode(opts), None),
            },
            cur: Memtable::charged(Arc::clone(&ledger)),
            held: Held::new(&ledger, &peak),
            flushed: Vec::new(),
            floor,
            next_file: &mut next_file,
            read_only,
            rd_cap: opts.memtable_range_del_cap(),
        };
        let end = chain.replay(|ev| replay.event(ev))?;
        if end.damaged && opts.paranoid_checks {
            return Err(tail_damage(chain.tail()).into());
        }
        if !read_only && one_segment {
            remove_leftover_tmps(&**fs, &dir)?;
        }

        // 5. The seq counter. A WAL tail continues from the manifest's
        //    last_seq at least (a flush records LastSeq(s) only after the
        //    segment starting at s + 1 exists), so the new segment below
        //    can continue it.
        if end.tail.is_some() && end.max_seq < state.last_seq {
            return Err(Error::corruption(format!(
                "WAL ends at seq {}, below the manifest's last seq {}",
                end.max_seq, state.last_seq
            ))
            .into());
        }
        let last_seq = state.last_seq.max(end.max_seq);
        if let Some(t) = state
            .levels
            .iter()
            .flatten()
            .find(|t| table_last_seq(t) > last_seq)
        {
            return Err(Error::corruption(format!(
                "table {} holds seq {}, above the last seq {last_seq}",
                t.number,
                table_last_seq(t)
            ))
            .into());
        }

        //    The budget at the tail's end too (review F5): a tail flushed
        //    here moves the floor to segment N of step 7, so that the
        //    snapshot of step 8 drops the whole old log.
        let tail_flushed = replay.flush_if_over(last_seq)?;
        let Replay {
            cur: mem,
            held,
            flushed,
            mut floor,
            ..
        } = replay;
        drop(held);
        let built: Vec<u64> = flushed.iter().map(|h| h.meta.number).collect();
        if !flushed.is_empty() {
            if version.levels.is_empty() {
                version.levels.push(Vec::new());
            }
            for h in flushed {
                version.levels[0].insert(0, h);
            }
        }

        let live_tables: BTreeSet<u64> = version
            .levels
            .iter()
            .flatten()
            .map(|t| t.meta.number)
            .collect();

        if read_only {
            // Slice 032: what a read-write open would delete or move to
            // `lost/`, left in place and listed.
            let mut unreferenced: Vec<String> = top
                .iter()
                .filter(|n| parse_table_name(n).is_some_and(|t| !live_tables.contains(&t)))
                .cloned()
                .collect();
            unreferenced.extend(
                wal_names
                    .iter()
                    .filter(|n| match parse_log_name(n) {
                        Some(s) => s < floor || !chain.chain.contains(&s),
                        None => parse_seal_name(n).is_some(),
                    })
                    .map(|n| format!("{WAL_DIR}/{n}")),
            );
            unreferenced.sort();
            return Ok(Recovered {
                control,
                staging,
                ilv_at_open,
                manifest_ignorable,
                ledger,
                cache,
                tables,
                version,
                mem,
                last_seq,
                next_file,
                identity,
                wal: None,
                manifest: None,
                wal_segments: chain.chain.clone(),
                wal_tail_end: end.tail.map_or(0, |(_, e)| e),
                lost_files: Vec::new(),
                damaged_wal: Vec::new(),
                unreferenced,
                memtables_peak: peak.load(Ordering::Relaxed),
            });
        }

        //    Slice FMT-D: the numbers of the segment and manifest below are
        //    taken before the seal, so that an open that finds none left
        //    has not changed the log.
        let n = alloc_number(&mut next_file)?;
        let m = alloc_number(&mut next_file)?;

        // 6. Seal the tail exactly as recovery read it (decision 16). A
        //    damaged tail (F3, `paranoid_checks` off) is kept whole in
        //    lost/ first: the seal replaces it with the records before the
        //    damage, and the bytes after it are evidence.
        let mut lost = LostDir::new(&**wfs, &dir, &ledger, &lost_names);
        //    Slice 032 follow-up: the damaged segments (ruling 7, newer than
        //    the tail or below it; `paranoid_checks` off) are copied into
        //    lost/ here, each copy synced and its entry synced, before step 7
        //    creates the new segment: once that segment exists, the next open
        //    takes them for segments below its tail. A copy already there
        //    (an earlier open's) is reused. The originals leave wal/ only in
        //    step 9, after the manifest commit. Each name is recorded as soon
        //    as its copy is in place (review round 2, L4).
        let mut damaged_segs: Vec<u64> = chain
            .damaged
            .iter()
            .copied()
            .chain(below_damaged.iter().copied())
            .collect();
        damaged_segs.sort_unstable();
        damaged_segs.dedup();
        for &s in &damaged_segs {
            let name = format!("{s:016x}.log");
            aside
                .damaged_wal
                .push(lost.copy_in(&wal::segment_path(&dir, s), &name)?);
        }
        let (prev, prev_end) = match end.tail {
            Some(tail) => {
                if end.damaged {
                    let log = wal::segment_path(&dir, tail.0);
                    let name = format!("{:016x}.log", tail.0);
                    aside.damaged_wal.push(lost.copy_in(&log, &name)?);
                }
                // The seal reads the tail whole: charged as the replay's
                // segment is (`Held`).
                let mut held = Held::new(&ledger, &peak);
                let end = wal::seal_recovered_keyed(wfs, &dir, tail, key, &mut |b| held.set(b))?;
                (tail.0, end)
            }
            None => (0, 0),
        };

        // 7. A new segment continuing the tail.
        let wal = WalWriter::create_keyed(wfs, &dir, n, key, prev, prev_end, last_seq + 1)?
            .charged(Arc::clone(&ledger));
        if tail_flushed {
            floor = n;
        }

        // 8. A new manifest. The replayed data is still only in the WAL, so
        //    log_number stays the recovered floor, raised only past the
        //    segments the replay flushed to the tables in this snapshot.
        //
        //    Rule (b) of slice 026, a table this open rebuilt, never
        //    applies: the only tables open builds are the replay's flushes
        //    (slice 028), which are in the version. A flush of an earlier
        //    open that died before its manifest is unreferenced and goes to
        //    lost/ in step 9.
        //
        //    The provably dead tables still present (rule (a)): M carries
        //    their proof (F1), and step 9 deletes them.
        let carry: Vec<(u8, TableMeta)> = top
            .iter()
            .filter_map(|name| parse_table_name(name))
            .filter(|t| !live_tables.contains(t))
            .filter_map(|t| dead.get(&t).cloned())
            .collect();
        let snapshot = VersionState {
            levels: version.metas(),
            log_number: floor,
            next_file,
            last_seq,
            // Slice 039: the store's identity, copied unchanged.
            identity,
        };
        //    Slice RPR-1: the replay's tables get their names only now.
        if !built.is_empty() {
            compaction::place_tables(&**wfs, &dir, built)?;
            wfs.sync_dir(&dir)?;
            tables.placed();
        }
        let manifest = ManifestWriter::create_carrying(wfs, &dir, m, &snapshot, &carry)?;

        // 9. Garbage, now that the new manifest is installed. First the
        //    provably dead tables (F1: only now, with a durable manifest
        //    that no longer references them); every other unreferenced
        //    table, below next_file or not, is kept in lost/ (decision Q5).
        //    WAL segments below the floor were flushed by the replay
        //    (slice 028). `RESERVE` (slice 032) is no store file: it is
        //    neither removed nor moved here.
        //    Slice RPR-1: the oldest data first, `dir` synced between groups
        //    (the last one's sync is below).
        let mut removed_top = false;
        for group in deletion_groups(&carry) {
            if removed_top {
                wfs.sync_dir(&dir)?;
            }
            for t in group {
                wfs.remove(&table_path(&dir, t))?;
                removed_top = true;
            }
        }
        let mut wal_segments: Vec<u64> = chain
            .chain
            .iter()
            .copied()
            .filter(|&s| s >= floor)
            .collect();
        wal_segments.push(n);
        let mut strays = Vec::new();
        for name in fs.list(&dir)? {
            if let Some(t) = parse_table_name(&name) {
                if !live_tables.contains(&t) {
                    strays.push(name);
                }
                continue;
            }
            let dead = match parse_manifest_name(&name) {
                Some(x) => x != m && !unread_manifests.contains(&name),
                // A leftover `LOST.tmp` is a crash's: step 6 removed or
                // renamed any it made.
                // Slice RPR-1: a flush's or a compaction's that never got
                // its name: no manifest can list it.
                None => {
                    name == CURRENT_TMP || name == LOST_TMP || parse_build_name(&name).is_some()
                }
            };
            if dead {
                wfs.remove(&dir.join(&name))?;
                removed_top = true;
            }
        }
        // Syncs `dir` last when it has strays, which also makes the
        // removals above durable. Each stray moved is recorded at once
        // (review round 2, L4).
        lost.move_in(&dir, &strays, Mask::Table, &mut aside.lost_files)?;
        if removed_top && strays.is_empty() {
            wfs.sync_dir(&dir)?;
        }
        //    Slice FMT-W (ruling 10): another store's segments, in the same
        //    order: `lost/` synced before `wal/`. The damaged ones hold
        //    records of this store, so they are not among them.
        //    Slice RPR-1: with them, the long ones with a bad header.
        let other_logs: Vec<String> = others
            .union(&bad_headers)
            .map(|s| format!("{s:016x}.log"))
            .collect();
        lost.move_in(&wal_dir, &other_logs, Mask::None, &mut aside.lost_files)?;
        drop(lost);
        //    The damaged segments' originals (copied into lost/ in step 6)
        //    are removed below with the other segments off the chain.
        //    Slice 059c (repair, re-review 5 §19 M1): in descending number
        //    order, the first failure stopping them, so that the segments
        //    left are always the lowest. A repair's new floor segment links
        //    to the old chain's tail, which may stop at a damaged record
        //    further down: removed lowest first, a crash could leave the
        //    upper part of that chain linked to the live one, which a
        //    manifest-lost repair would replay past the damage.
        let mut dead_wal: Vec<(u64, String)> = Vec::new();
        for name in fs.list(&wal_dir)? {
            if let Some(s) = parse_log_name(&name) {
                if s < next_file && !wal_segments.contains(&s) {
                    dead_wal.push((s, name));
                }
            } else if let Some(s) = parse_seal_name(&name) {
                dead_wal.push((s, name));
            }
        }
        //    Re-review 6 (§21 finding 1): each removal is made durable
        //    before the next one is issued, so that a power loss that
        //    reorders wal/'s directory operations (G3) still leaves the
        //    lowest ones.
        //    Slice FMT-W: a segment that could not be read stays, and so do
        //    those below it, as for a removal that failed.
        dead_wal.sort_unstable_by(|a, b| b.cmp(a));
        for (s, name) in &dead_wal {
            if unread.contains(s) {
                break;
            }
            wfs.remove(&wal_dir.join(name))?;
            wfs.sync_dir(&wal_dir)?;
        }
        // Slice 032 (review round 1, finding 7): with what an earlier,
        // failed attempt of this open set aside.
        let mut damaged_wal = aside.damaged_wal.clone();
        damaged_wal.sort();
        damaged_wal.dedup();
        let mut lost_files = aside.lost_files.clone();
        lost_files.extend(damaged_wal.iter().cloned());
        lost_files.sort();
        lost_files.dedup();
        Ok(Recovered {
            control,
            staging,
            ilv_at_open,
            manifest_ignorable,
            ledger,
            cache,
            tables,
            version,
            mem,
            last_seq,
            next_file,
            identity,
            wal: Some(wal),
            manifest: Some(manifest),
            wal_segments,
            wal_tail_end: 0,
            lost_files,
            damaged_wal,
            unreferenced: Vec::new(),
            memtables_peak: peak.load(Ordering::Relaxed),
        })
    }

    /// The `Db` over what an open recovered: no I/O, but for the worker
    /// threads of `Background::Threads`, which a read-only store never
    /// starts.
    #[allow(clippy::too_many_arguments)]
    fn assemble(
        fs: Arc<dyn Fs>,
        gate: Arc<GatedFs>,
        dir: PathBuf,
        opts: Options,
        rec: Recovered,
        store_lock: Box<dyn FileLock>,
        report: RecoveryReport,
    ) -> Result<Db> {
        let Recovered {
            control,
            staging,
            ledger,
            cache,
            tables,
            version,
            mem,
            last_seq,
            next_file,
            identity,
            wal,
            manifest,
            wal_segments,
            wal_tail_end,
            lost_files,
            ilv_at_open,
            ..
        } = rec;
        let table_opts = opts.table_options();
        // Slice 025: the entry cache starts empty once recovery is done
        // (design 04 §4.1); `Options::check` accepted its share.
        let entry = if opts.entry_cache_share > 0 {
            Some(EntryCache::new(
                opts.entry_cache_bytes(),
                opts.entry_cache_max_entry_bytes,
            )?)
        } else {
            None
        };
        let sv = SuperVersion::new(Arc::new(mem), Vec::new(), Arc::new(version.indexed()));
        let threads = opts.background == Background::Threads && !opts.read_only;
        // Slice 046: the tables read the gate's live `g`; the controller's
        // charge (`recover` took it) lives as long as the store.
        gate.attach_gap(tables.read_gap_cell());
        // Slice CC (C7, design 06 §5.3): the decoder pool, N contexts made
        // at every open whatever the writer options, charged as a fixed
        // term (`budget::decoder_pool_bytes`) taken from the metadata
        // share.
        let decoder_pool = Arc::new(crate::compress::DecoderPool::new(usize::from(
            opts.compression.decoder_contexts,
        ))?);
        // Slice CD (C8, C10): every packed read decodes through it.
        tables.set_decoder_pool(Arc::clone(&decoder_pool));
        // Slice CE (C9a, C9c): the write mode, and the encode workers,
        // started with the flush and compaction workers when some table
        // writer may encode (slice FLIP1's ruling).
        let write_mode = budget::write_mode(&opts);
        let encodes = write_mode != crate::compress::WriteMode::Off;
        let encode_pool = if threads && encodes && !fs.simulated() {
            Some(Arc::new(crate::compress::EncodePool::start(usize::from(
                opts.compression.threads,
            ))?))
        } else {
            None
        };
        let counters = Counters::new(fs.io_clock());
        let core = Arc::new(Core {
            fs,
            gate,
            _control: control,
            _staging: staging,
            dir,
            opts,
            table_opts,
            writer: Mutex::new(Writer {
                wal,
                last_seq,
                unsynced: false,
            }),
            manual: Mutex::new(()),
            first_own_table: next_file,
            state: Mutex::new(BgState {
                manifest,
                pending: VecDeque::new(),
                wal_segments,
                wal_tail_end,
                compact_pointers: Vec::new(),
                flushing: false,
                compacting: false,
                compacting_l0: false,
                manual_floor: None,
                sealed: 0,
                flushed: 0,
                shutdown: false,
                error: None,
                refused: Vec::new(),
                bad: BTreeMap::new(),
                newer: BTreeMap::new(),
                bad_counted: None,
            }),
            work: Condvar::new(),
            progress: Condvar::new(),
            current: ArcSwap::from_pointee(sv),
            visible: Published::new(last_seq),
            next_file: AtomicU64::new(next_file),
            identity,
            poisoned: AtomicBool::new(false),
            cause: OnceLock::new(),
            counters,
            stopping: AtomicBool::new(false),
            long_pins: AtomicU64::new(0),
            compaction_waits: AtomicBool::new(false),
            purge_due: AtomicBool::new(false),
            carry_refusals: AtomicU64::new(0),
            corrupt_refusals: AtomicU64::new(0),
            gc_versions_dropped: AtomicU64::new(0),
            gc_floors_dropped: AtomicU64::new(0),
            inputs_skipped: AtomicU64::new(0),
            deferred: DeferredTables::default(),
            snapshots: Arc::new(Snapshots::default()),
            cache,
            tables,
            entry,
            ledger,
            decoder_pool,
            write_mode,
            encode_pool,
            ilv_at_open,
            _lock: store_lock,
        });
        let mut db = Db {
            core,
            workers: Vec::new(),
            lost_files,
            report,
        };
        if threads {
            // On a failed spawn `db` drops, which joins any worker started.
            db.spawn("gluon-flush", flush_worker)?;
            db.spawn("gluon-compact", compaction_worker)?;
        }
        Ok(db)
    }

    /// Starts a worker thread the `Db` owns. A panic in it poisons the
    /// store, so that no waiter is left waiting for a step that died.
    ///
    /// With the cfg `gluon_canary`, the worker takes the canary planted on
    /// the thread that opens the store (slice 059b, ruling 1).
    fn spawn(&mut self, name: &str, f: fn(&Core)) -> Result<()> {
        let core = Arc::clone(&self.core);
        #[cfg(gluon_canary)]
        let planted = crate::page::canary::planted();
        let h = thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                #[cfg(gluon_canary)]
                crate::page::canary::plant(planted);
                if catch_unwind(AssertUnwindSafe(|| f(&core))).is_err() {
                    core.poison(&Error::Io(io::Error::other("a background thread panicked")));
                }
            })?;
        self.workers.push(h);
        Ok(())
    }

    /// Signals shutdown and joins the workers. A worker finishes the step
    /// it is running and starts no other; pending work stays in the WAL and
    /// is recovered by the next open.
    fn stop_workers(&mut self) {
        // Slice 046: waiters wake and everything is admitted from now on,
        // so no step the workers finish waits on a permit.
        self.core.gate.close();
        if self.workers.is_empty() {
            // Slice CE (C9c): the encode workers start only with the
            // others, but are joined whatever happened.
            if let Some(p) = self.core.encode_pool.as_ref() {
                p.shutdown();
            }
            return;
        }
        self.core.state().shutdown = true;
        self.core.stopping.store(true, Ordering::Release);
        self.core.work.notify_all();
        self.core.progress.notify_all();
        // A compaction waiting for readers of its inputs (slice 030, F9).
        self.core.tables.wake_waiters();
        for h in self.workers.drain(..) {
            // A panic was caught in the thread and poisoned the store.
            let _ = h.join();
        }
        // Slice CE (C9c): the encode workers, once no job can queue work.
        if let Some(p) = self.core.encode_pool.as_ref() {
            p.shutdown();
        }
    }

    // -----------------------------------------------------------------------
    // Writes

    /// Commits `batch` atomically and returns the seq of its last op. `Ok`
    /// means durable iff `sync`.
    ///
    /// An empty batch, a batch over `Options::max_batch_bytes`, a batch
    /// whose memtable charge is above the memtables share plus the metadata
    /// share's unused bytes, a key or value over its limit, or a seq above
    /// `MAX_SEQ` is `InvalidArgument` and changes nothing.
    ///
    /// In `Threads` and `Manual` modes the write first waits while L0 holds
    /// the effective `l0_stop_trigger` tables, and, if it must seal the
    /// memtable, while `max_imms` sealed memtables await their flush. In
    /// `Manual` mode only another thread's [`Db::run_background_once`] can
    /// end such a wait. Slice 059b: if L0's compaction is refused because
    /// its inputs include a table isolated as corrupt ([`Db::bad_tables`]),
    /// nothing will free L0, and the write returns `Corruption` naming the
    /// table and `gluon-fsck --repair` instead of waiting (once no L0
    /// compaction that could free L0 runs). Review 1: in `Inline` mode too,
    /// which otherwise never waits on L0, so L0 stays at most at the stop
    /// trigger behind an isolated table.
    ///
    /// The memtables share (slice 028): a write whose memtable charge
    /// would take the live memtable bytes (active and sealed memtables,
    /// each counted until dropped) past `memtable_bytes × (max_imms + 1)`
    /// seals the memtable. `Inline` then flushes at once; `Threads` waits
    /// until the flushes bring the bytes back within the share. `Manual`
    /// does not wait on bytes, only on the sealed count above. A batch
    /// larger than the share goes in once no memtable bytes are live.
    pub fn write(&self, batch: &WriteBatch, sync: bool) -> Result<Seq> {
        self.core.writable()?;
        self.core.write(batch, sync)
    }

    /// Sets `key` to `value`, syncing iff `Options::sync_writes`.
    pub fn put(&self, key: &[u8], value: &[u8]) -> Result<Seq> {
        let mut b = WriteBatch::new();
        b.put(key, value);
        self.write(&b, self.core.opts.sync_writes)
    }

    /// Deletes `key`, syncing iff `Options::sync_writes`.
    pub fn delete(&self, key: &[u8]) -> Result<Seq> {
        let mut b = WriteBatch::new();
        b.delete(key);
        self.write(&b, self.core.opts.sync_writes)
    }

    /// Slice 049d (design 05 §1.5): deletes every key in `[start, end)`;
    /// `None` is no upper bound. One batch of one op 3, syncing iff
    /// `Options::sync_writes`; returns its sequence. `InvalidArgument` as
    /// [`WriteBatch::validate`](crate::WriteBatch) says: `end = Some(e)`
    /// with `start >= e` (`Some(b"")` included), or a bound longer than
    /// 1,024 bytes. Nothing is written then, and the store is not
    /// poisoned.
    ///
    /// **How many a store holds (slice RD-1).** There is no limit on the
    /// total: when a compaction cannot take in the range deletes of its
    /// inputs at once, the engine first moves tables further down, one at a
    /// time, and writes wait for that as for any compaction. What must fit
    /// the memory of one compaction is the range deletes of L0, or of one
    /// deeper table. With the default options and short bounds, deletes that
    /// do not overlap fit (500,000 measured with a [`Snapshot`] held). With
    /// a small `memory_budget` or `metadata_limit`, very long bounds, or
    /// many deletes that overlap while a snapshot is held, they may not: in
    /// `Threads` and `Manual` modes every write then returns `OverBudget`
    /// once L0 is at `l0_stop_trigger`, nothing is lost, and reads go on.
    /// Drop old snapshots, or open the store with a larger budget.
    pub fn delete_range(&self, start: &[u8], end: Option<&[u8]>) -> Result<Seq> {
        let mut b = WriteBatch::new();
        b.delete_range(start, end);
        self.write(&b, self.core.opts.sync_writes)
    }

    /// Makes every write so far durable.
    ///
    /// On a poisoned store (slice 030, F5) this still syncs the WAL if no
    /// WAL write or sync failed (a background step poisoned the store),
    /// then returns `Poisoned`; after a WAL failure it returns `Poisoned`
    /// at once.
    pub fn sync_wal(&self) -> Result<()> {
        self.core.writable()?;
        let mut w = self.core.writer();
        if self.core.is_poisoned() {
            let wal = w.wal()?;
            if !wal.is_poisoned() {
                wal.sync()?;
                w.unsynced = false;
            }
            return Err(Error::Poisoned);
        }
        let r = w.wal().and_then(WalWriter::sync);
        self.core.guard(r)?;
        w.unsynced = false;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Flush and compaction

    /// Flushes the memtable and every sealed memtable to L0 tables, oldest
    /// first. On `Ok` every write before the call is in a synced table
    /// whose manifest edit is synced, so durable.
    ///
    /// In `Inline` and `Manual` modes this runs on the caller's thread, and
    /// then runs the compactions the triggers ask for. In `Threads` mode the
    /// flush worker does the flushes, and this does not wait for the
    /// compactions that follow.
    pub fn flush(&self) -> Result<()> {
        self.core.writable()?;
        self.core.flush()
    }

    /// Runs compaction now: L0 into L1 if L0 holds a table, then whatever
    /// the triggers ask for, until none does. Synchronous in every mode.
    pub fn compact(&self) -> Result<()> {
        self.core.writable()?;
        self.core.compact()
    }

    /// Full manual compaction (slice 023; RocksDB's
    /// `CompactRange(nullptr, nullptr)`): flushes every memtable, then moves
    /// every table into one level D. Synchronous in every mode.
    ///
    /// D is the shallowest level, at or below the deepest non-empty one (L1
    /// if only L0 holds tables), whose target size
    /// (`level_base_bytes × level_multiplier^(D-1)`) holds the merged data,
    /// and at most the deepest level. So the result is one level that is
    /// not over its target, and the triggers leave it alone. D is decided
    /// as the steps go: once the data is merged into a level that is over
    /// its target, the next step moves it one level down.
    ///
    /// For each level L from 0 to D − 1 it runs one ordinary compaction of
    /// every table of L and every table of L+1 into L+1, skipping an empty
    /// L (so data may pass through levels: L0 into L1, then L1 into L2).
    /// Tombstones are dropped only by the last step that has nothing
    /// below its output, and versions a live snapshot can read are kept.
    /// On a store already in one level that is within its target, with an
    /// empty memtable, it writes nothing; one over its target moves down.
    ///
    /// **Changed options (slice RPR-2).** Every table the call leaves has the
    /// `value_layout` and the codec of the options (`bottommost_codec`, else
    /// `codec`): if a table of the one level has another layout, or packed
    /// values with the codec off, or none with it on, the whole level is
    /// moved one level down, which rewrites it. A table whose values
    /// compression does not help stays raw and looks like one written with
    /// the codec off. So with the codec on, the first call after an open
    /// rewrites a store that holds such a table, but only while its level is
    /// no deeper than its size needs (the target of the level above does not
    /// hold it): one level down, where later calls and opens leave it. A
    /// store already deeper than its size needs is therefore not compressed
    /// when the codec is turned on, and one in the deepest level is not
    /// rewritten for any reason: to convert it, write a key first.
    ///
    /// In `Inline` and `Manual` modes no write runs meanwhile (the writer
    /// mutex is held, as in [`Db::compact`]). In `Threads` mode writes and
    /// flushes go on, and each step claims the compaction slot, so no
    /// other compaction runs beside a step. Between two steps another
    /// compaction may start only if it writes no deeper than the level the
    /// next step compacts: none may take a table from a level the call has
    /// yet to reach, or that level could be empty when the call gets there,
    /// its step skipped, and the level below it never rewritten by a full
    /// merge. So no background compaction starts between the call's
    /// memtable switch and its first step, and later ones move only data
    /// flushed after the call started (L0 into L1 once the first step is
    /// done, and so on). [`Db::compact`] waits for the call to end;
    /// [`Db::run_background_once`] skips what it holds back; calls to
    /// `compact_all` run one at a time. The consequences, as in RocksDB:
    ///
    /// - L0 tables flushed after the call started may remain in L0 (or be
    ///   moved by the first step if they exist when it begins), or be moved
    ///   by background compactions into the levels the steps have passed.
    /// - Writes during the call can push D over its target afterwards, in
    ///   which case the worker moves tables on.
    /// - A writer stalled on L0's stop trigger before the first step waits
    ///   for that step.
    ///
    /// A failed step poisons the store, as any compaction does, except
    /// (slice 059b) a step that read a corrupt input table: that table is
    /// isolated ([`Db::bad_tables`]), the step's outputs are removed, and
    /// the call returns `Corruption` naming the table, the store not
    /// poisoned. A step whose inputs include an isolated table is refused
    /// with the same error.
    ///
    /// Slice RD-1: a step whose range deletes do not fit the memory of one
    /// compaction is done in parts, a table at a time, which may leave the
    /// data one level deeper than its size asks for; calling it again does
    /// not add to that. If a call already ran while a [`Snapshot`] was held,
    /// the store may be in one level, which the next call leaves as it is:
    /// to remove what the snapshot kept, drop it, write a key and call again.
    ///
    /// `OverBudget`: two tables, or L0's, hold range deletes that no
    /// compaction has the memory to merge. It takes deletes of the same keys
    /// repeated many times over many other range deletes while a snapshot is
    /// held, a small `memory_budget` or `metadata_limit`, or very long
    /// bounds. The call then ends with the data in more than one level.
    /// Nothing is lost, the store is not poisoned, and calling again changes
    /// nothing by itself. To get out, drop old snapshots, then call again: a
    /// compaction then keeps one delete of each range. With no snapshot held,
    /// open the store with a larger `memory_budget` (it helps up to a point:
    /// the other options limit what one compaction may use).
    pub fn compact_all(&self) -> Result<()> {
        self.core.writable()?;
        self.core.compact_all()
    }

    /// Runs one pending flush or compaction step on the caller's thread:
    /// the oldest sealed memtable's flush if there is one, else a triggered
    /// compaction. Returns whether there was one; a compaction that a
    /// running [`Db::compact_all`] holds back counts as none. A failed step
    /// poisons the store and returns its error; on a poisoned store this is
    /// `Poisoned`. For `Background::Manual`; harmless in the other modes.
    ///
    /// Slice 059b: a compaction that read a corrupt input, or whose pick
    /// is refused because its inputs include an isolated table, returns
    /// `Corruption` naming the table, without poisoning. Slice RD-1: a
    /// compaction refused for its range tombstones is not a step: the call
    /// goes on to one that makes room for it, and returns `OverBudget` if
    /// there is none.
    pub fn run_background_once(&self) -> Result<bool> {
        self.core.writable()?;
        // Slice 046: the step's I/O is background.
        with_class(IoClass::Background, || self.core.run_background_once())
    }

    /// Stops and joins the background workers, then syncs the WAL if it
    /// holds records not yet synced (slice 026, DUR-4), and closes the
    /// store, releasing its lock. On `Ok` every acknowledged write is
    /// durable, `sync_writes` or not.
    ///
    /// Returns the first error: that of a failed worker step if there was
    /// one, else `Poisoned` if the store is poisoned, else the WAL sync's
    /// error. Pending work is not run: its writes are in the WAL.
    ///
    /// The WAL is synced even on a poisoned store, unless a WAL write or
    /// sync failed (slice 030, F5): a background step that failed leaves
    /// the WAL healthy, and its acknowledged writes are made durable before
    /// the original error is returned.
    ///
    /// `Drop` without `close` stops and joins the workers too, but does
    /// **not** sync the WAL: writes acknowledged without a sync may then be
    /// lost to a power loss (a process crash keeps them).
    pub fn close(mut self) -> Result<()> {
        self.stop_workers();
        // Slice 048a: deletions deferred by long-lived pins that are gone
        // (a `VersionPin` may outlive the store). A failure poisons.
        if let Err(e) = self.core.guard(self.core.purge(true)) {
            self.core.record(e);
        }
        let err = self.core.state().error.take();
        let mut w = self.core.writer();
        let healthy = w.wal.as_ref().is_some_and(|wal| !wal.is_poisoned());
        let synced = if w.unsynced && healthy {
            let r = w.wal().and_then(WalWriter::sync);
            if r.is_ok() {
                w.unsynced = false;
            }
            r
        } else {
            Ok(())
        };
        if let Some(e) = err {
            return Err(e);
        }
        self.core.check()?;
        self.core.guard(synced)?;
        Ok(())
    }

    /// The files the open that returned this `Db` moved to the lost-files
    /// directory `<dir>/lost/` (slice 026, DUR-2): their file names there,
    /// ascending. A name is the file's own (`{n:016x}.gtb`, or for a WAL
    /// segment found damaged, slice 030, `{n:016x}.log`) unless `lost/`
    /// already held a file of that name, in which case it is the name with
    /// `.{k}` added, the smallest free `k >= 1`. An unreferenced table that
    /// `lost/` already holds (equal but for what binds a table v2 to one
    /// object: each page's `object_id` and checksum, the footer's
    /// `object_id` and nonce) is deleted instead and not listed (slice 030,
    /// F6; slice 040). Empty if it
    /// moved none.
    #[doc(hidden)]
    pub fn lost_files(&self) -> Vec<String> {
        self.lost_files.clone()
    }

    /// What the open that returned this `Db` found and set aside (slice
    /// 030, F3).
    #[doc(hidden)]
    pub fn recovery_report(&self) -> RecoveryReport {
        self.report.clone()
    }

    /// Pins the current version, as a long-lived reader would, until the
    /// returned guard drops; it does not borrow the `Db` (slice 030, F9: a
    /// test seam for compaction's wait on readers).
    #[doc(hidden)]
    pub fn pin_version(&self) -> VersionPin {
        self.core.pin_long();
        VersionPin {
            sv: Some(self.core.current()),
            core: Arc::downgrade(&self.core),
        }
    }

    /// Slice 059 (OPS-1): checks every byte of the store's live files
    /// without changing one, and reports what it finds
    /// (`the design notes` §2.1; the checks are in
    /// [`crate::verify`]).
    ///
    /// It pins the current version as a long-lived reader does (its tables
    /// stay until it returns; compactions defer their deletion), and takes
    /// the live WAL chain and the synced end of its last segment under the
    /// writer mutex and the state lock (in the lock order), held only for
    /// that copy. Reads, writes, flushes and compactions go on meanwhile.
    /// Every read goes through the store's `Fs` as background I/O and
    /// bypasses the block cache.
    ///
    /// A problem is reported, never returned: `verify` never poisons the
    /// store, writes, deletes or moves a file. `Err` only on a store an
    /// earlier failure poisoned (`Poisoned`).
    pub fn verify(&self) -> Result<crate::verify::VerifyReport> {
        let core = &self.core;
        core.check()?;
        let pin = self.pin_version();
        let Some(sv) = pin.sv.as_ref() else {
            return Err(Error::corruption("verify: no pinned version"));
        };
        let levels: Vec<Vec<TableMeta>> = sv
            .version
            .levels
            .iter()
            .map(|l| l.iter().map(|t| t.meta.clone()).collect())
            .collect();
        // The lock order: the writer mutex, then the state lock. Neither
        // poisons the store on a poisoned mutex here.
        let (wal_segments, wal_tail_end) = {
            let w = lock(&core.writer);
            let st = lock(&core.state);
            let end = match &w.wal {
                Some(wal) => wal.synced_end(),
                None => st.wal_tail_end,
            };
            (st.wal_segments.clone(), end)
        };
        let wal_live = |n: u64| lock(&core.state).wal_segments.contains(&n);
        let tables_now = || {
            core.current()
                .version
                .levels
                .iter()
                .flatten()
                .map(|t| t.meta.number)
                .collect()
        };
        let report = crate::verify::run(crate::verify::Inputs {
            fs: &core.fs,
            dir: &core.dir,
            ledger: &core.ledger,
            pool: &core.decoder_pool,
            min_value_bytes: core.opts.compression.min_value_bytes as usize,
            levels,
            wal_segments,
            wal_key: StoreKey::of(&core.identity.store_uuid),
            wal_tail_end,
            wal_live: &wal_live,
            tables_now: &tables_now,
            table_number: parse_table_name,
            log_number: parse_log_name,
            seal_number: parse_seal_name,
        });
        drop(pin);
        // Slice 059b (§2.5): the tables the store has isolated, by file
        // name (verify itself isolates nothing).
        report.map(|mut r| {
            r.bad = lock(&core.state)
                .bad
                .keys()
                .map(|n| format!("{n:016x}.gtb"))
                .collect();
            r
        })
    }

    /// Slice OPS-4: writes a consistent copy of the store to the new
    /// directory `dir`, while the store is read and written.
    ///
    /// The copy is a store of its own: open it with [`Db::open`], also
    /// read-only. It holds every write acknowledged before the call, and all
    /// writes up to [`CheckpointReport::last_seq`]; a write made during the
    /// call is in it whole or not at all.
    ///
    /// `dir` must not exist, its parent must, and it must not be inside the
    /// store's own directory, else `InvalidArgument` and nothing is written.
    /// Paths are compared as they are written: a `dir` inside the store
    /// through a symlink is not detected, and does no harm.
    ///
    /// **Only a call that returned `Ok` made a checkpoint**, and it then
    /// survives a power loss. After an error, what the call created is
    /// removed. After a crash during the call, `dir` is absent, empty,
    /// refused by `Db::open`, or complete; delete it and call again. An
    /// empty directory opens as a new, empty store, and so may the unfinished
    /// copy of a store that has no table.
    ///
    /// The call first flushes, as [`Db::flush`] does; a failure there poisons
    /// the store as it does there. Nothing after the flush poisons the store
    /// or makes a writer wait. Tables that compactions replace meanwhile are
    /// deleted once the call returns.
    ///
    /// **Linked files.** The tables, which hold nearly all the data, are hard
    /// links to the store's own files where the file system allows it, and
    /// copies elsewhere, for example on another file system
    /// ([`CheckpointReport::files_linked`]). A linked table takes no space
    /// until the store drops it, and either store can be changed or deleted
    /// without harm to the other. But both names are the same bytes on disk,
    /// so a checkpoint on the same disk protects against mistakes, not
    /// against a failing disk.
    ///
    /// **Damage.** A table already found damaged ([`Db::bad_tables`]) makes
    /// the call fail with `Corruption` naming it, before `dir` is created.
    /// The call does not check the tables' contents: damage nobody has read
    /// yet is linked or copied too. Run [`Db::verify`] on the copy.
    ///
    /// **Restoring.** The copy has the store's own identity (UUID). Restore a
    /// checkpoint as a whole, never by mixing its files with the store's: log
    /// segments of the two in one directory are not told apart.
    pub fn checkpoint(&self, dir: &Path) -> Result<CheckpointReport> {
        self.core.writable()?;
        self.core.checkpoint(dir)
    }

    /// The shape of the current version.
    #[doc(hidden)]
    pub fn shape(&self) -> LsmShape {
        let sv = self.core.current.load();
        LsmShape {
            imms: sv.imms.len(),
            tables: sv.version.levels.iter().map(Vec::len).collect(),
            bytes: sv
                .version
                .levels
                .iter()
                .map(|l| compaction::level_bytes(l))
                .collect(),
            entries: sv
                .version
                .levels
                .iter()
                .map(|l| l.iter().map(|t| t.meta.entries).sum())
                .collect(),
        }
    }

    // -----------------------------------------------------------------------
    // Reads

    /// See `Core::pin`.
    fn pin(&self) -> (Guard<Arc<SuperVersion>>, Seq) {
        self.core.pin()
    }

    /// The block cache's total charge in bytes (slice 012): what the memory
    /// budget will charge for it. 0 when `block_cache_bytes` is 0.
    pub fn cache_usage(&self) -> u64 {
        self.core.cache.as_ref().map_or(0, |c| c.usage())
    }

    /// The number of blocks the block cache holds (slice 021 review): with
    /// `cache_usage`, what an entry costs. 0 when `block_cache_bytes` is 0.
    /// Read-only; takes each cache shard's read lock in turn.
    pub fn cache_entries(&self) -> u64 {
        self.core.cache.as_ref().map_or(0, |c| c.entries())
    }

    /// The block cache itself, for diagnostics (the page-cache policy
    /// replay records its accesses with `trace_start`). `None` when
    /// `block_cache_bytes` is 0.
    #[doc(hidden)]
    pub fn page_cache(&self) -> Option<&crate::cache::Pages> {
        self.core.cache.as_deref()
    }

    /// Slice 043: the charge of the protected pages the block cache holds
    /// (key pages with runs, within `key_page_share`). A diagnostic: takes
    /// each cache shard's read lock in turn.
    pub fn cache_protected_usage(&self) -> u64 {
        self.core.cache.as_ref().map_or(0, |c| c.protected_usage())
    }

    /// Slice 043: the block cache's pages of table `number` (its file
    /// number): `(entries, protected charge)`. A deleted table has none
    /// once its deletion returns. A diagnostic: walks every cache slot.
    pub fn cache_usage_of_table(&self, number: u64) -> (u64, u64) {
        self.core
            .cache
            .as_ref()
            .map_or((0, 0), |c| c.file_usage(number))
    }

    /// Live memory per share of the memory budget, and each share's limit
    /// (slice 028). Reads atomics only; takes no lock but the block
    /// cache's (none: its usage is an atomic per shard).
    ///
    /// - memtables: every memtable's charge, from its first insert until
    ///   it is dropped (a flushed one a reader still holds included);
    /// - block cache: [`Db::cache_usage`];
    /// - background: the buffers of the table builders running now (slice
    ///   040: all a table v2 builder buffers: its open group, the large
    ///   region, the filter hashes and the index entries), and `lost/`'s
    ///   compare buffers at open;
    /// - metadata: every open table's metadata (slice 040: what `Table2`
    ///   keeps resident, its footer keys and a fixed handle overhead),
    ///   until the table is dropped (a removed one a reader still holds
    ///   included). The table cache
    ///   keeps it within its share by evicting loaded tables (slice 029);
    ///   `over` is set only while the tables it cannot evict (L0's, and
    ///   those a read or compaction holds) pass the share.
    pub fn memory_usage(&self) -> MemoryUsage {
        let l = &self.core.ledger;
        let (memtables, background, metadata) = l.live();
        let share = |limit, live| Share { limit, live };
        MemoryUsage {
            budget: l.limits.budget,
            memtables: share(l.limits.memtables, memtables),
            // Slice 025 (ruling 13): the entry cache is part of the cache
            // pool, its whole share allocated at open.
            block_cache: share(
                l.limits.block_cache,
                self.cache_usage()
                    + self
                        .core
                        .entry
                        .as_ref()
                        .map_or(0, EntryCache::allocated_bytes),
            ),
            background: share(l.limits.background, background),
            // Slice CC (C7, m5): the pool's fixed term, whole from the
            // open (limit and live).
            decoder_pool: {
                let pool = self.core.decoder_pool.memory_bytes();
                share(pool, pool)
            },
            metadata: share(l.limits.metadata, metadata),
            over: metadata > l.limits.metadata,
            metadata_wanted: self
                .core
                .current()
                .version
                .levels
                .iter()
                .flatten()
                .filter_map(|t| t.wanted())
                .fold(0, u64::saturating_add),
            // Slice 049d (decision 3): the implementer counts the carry's
            // refusals.
            carry_refusals: self.core.carry_refusals.load(Ordering::Relaxed),
            corrupt_refusals: self.core.corrupt_refusals.load(Ordering::Relaxed),
        }
    }

    /// Slice 059b (§2.5): the tables the store has isolated (found corrupt
    /// while a compaction read them as inputs), by file number. Empty at
    /// open.
    pub fn bad_tables(&self) -> Vec<BadTable> {
        self.core.state().bad.values().cloned().collect()
    }

    /// Slice 050 (tests): every table the table cache holds loaded now,
    /// with its form, its metadata charge, the Full charge it would take
    /// (`wanted`), and whether it is pinned. Takes the cache lock.
    #[doc(hidden)]
    pub fn table_charges(&self) -> Vec<crate::table_cache::TableCharge> {
        let sv = self.core.current();
        sv.version
            .levels
            .iter()
            .flatten()
            .filter_map(|t| t.charge_info())
            .collect()
    }

    /// Slice 049d (test hook, read-only): what the store holds of range
    /// tombstones now (see [`RangeDelStats`]).
    #[doc(hidden)]
    pub fn range_del_stats(&self) -> RangeDelStats {
        let sv = self.core.current();
        let memtables = std::iter::once(&sv.mem)
            .chain(&sv.imms)
            .map(|m| m.range_del_bytes())
            .collect();
        let mut tables = Vec::new();
        for (level, l) in sv.version.levels.iter().enumerate() {
            for t in l {
                let Some(rd) = t.meta.rd else {
                    continue;
                };
                // The section's stream bytes, from the list (loaded if it
                // is not: a test hook).
                let section_bytes = t
                    .range_dels()
                    .ok()
                    .flatten()
                    .map_or(0, |l| compaction::section_bytes(&l));
                tables.push(TableRangeDels {
                    level,
                    number: t.meta.number,
                    rd_fragments: rd.fragments,
                    rd_min_seq: rd.min_seq,
                    rd_max_seq: rd.max_seq,
                    rd_covered: rd.covered,
                    section_bytes,
                });
            }
        }
        RangeDelStats {
            rd_static: sv.rd_static,
            mem_flag: sv.mem.has_range_dels(),
            memtables,
            tables,
            gc_versions_dropped: self.core.gc_versions_dropped.load(Ordering::Relaxed),
            gc_floors_dropped: self.core.gc_floors_dropped.load(Ordering::Relaxed),
            // Slice 049e §2.4 (phase 3).
            inputs_skipped: self.core.inputs_skipped.load(Ordering::Relaxed),
        }
    }

    /// Slice 049d (test hook, read-only): per table number, how many times
    /// the table cache loaded the table (`LoadedTable::load`, either form)
    /// since the store opened. A promotion is not a load. Tables never
    /// loaded are absent.
    #[doc(hidden)]
    pub fn table_load_counts(&self) -> std::collections::BTreeMap<u64, u64> {
        self.core.tables.load_counts()
    }

    /// Slice 049d (test hook): empties the table cache of every loaded
    /// table that is neither pinned (L0's, and those F4 pinned) nor held
    /// by a reader or a compaction, as eviction would, with no I/O; the
    /// next read of such a table loads it again (and counts in
    /// [`Db::table_load_counts`]). Returns how many tables it unloaded.
    /// Slice CD fix round: the readers' codec scratch not in use is let go
    /// with them.
    #[doc(hidden)]
    pub fn empty_table_cache(&self) -> u64 {
        let sv = self.core.current();
        let mut n = 0;
        for t in sv.version.levels.iter().flatten() {
            n += u64::from(self.core.tables.unload(t));
        }
        // Slice CD fix round: the readers' codec scratch not in use goes
        // with the tables.
        self.core.tables.release_scratch();
        n
    }

    /// Slice 050 (tests): per block cache shard, `(Meta charge, the shard's
    /// Meta cap: meta_page_share percent of its capacity)`. Empty with the
    /// cache off. A diagnostic: takes each shard's read lock in turn.
    #[doc(hidden)]
    pub fn cache_meta_usage(&self) -> Vec<(u64, u64)> {
        self.core.cache.as_ref().map_or_else(Vec::new, |c| {
            c.meta_usage().into_iter().zip(c.meta_caps()).collect()
        })
    }

    /// Slice 050 (test hook, F3): demotes table `number`, if it is loaded
    /// Full and not pinned, to a shell built from it with no I/O. Returns
    /// whether it did.
    #[doc(hidden)]
    pub fn demote_table(&self, number: u64) -> Result<bool> {
        let sv = self.core.current();
        Ok(sv
            .version
            .levels
            .iter()
            .flatten()
            .find(|t| t.meta.number == number)
            .is_some_and(|t| t.demote()))
    }

    /// Slice 050 (test hook, F2): promotes table `number`, if it is loaded
    /// as a shell and its Full charge fits the metadata share's free room
    /// with `limit / 16` left over and no other promotion is in flight,
    /// on this thread (charge, read, verify, swap). Never evicts. Returns
    /// whether it did.
    #[doc(hidden)]
    pub fn promote_table(&self, number: u64) -> Result<bool> {
        let sv = self.core.current();
        Ok(sv
            .version
            .levels
            .iter()
            .flatten()
            .find(|t| t.meta.number == number)
            .is_some_and(|t| t.promote()))
    }

    /// The table cache's counters: open files and evictions (slice 029),
    /// and how the tables' metadata is held (slice 050): tables Full and
    /// as shells now, region reads, shell loads, promotions, demotions,
    /// shell evictions, and the index and filter pages shells read and
    /// found cached. See [`TableCacheStats`](crate::table_cache::TableCacheStats).
    pub fn table_cache_stats(&self) -> crate::table_cache::TableCacheStats {
        self.core.tables.stats()
    }

    /// Gets every table the current version names through the table cache
    /// (slice 029): a table not open is opened, a pinned one is used as it
    /// is. Returns how many tables the version names. A table that can be
    /// neither opened nor found pinned is an error. For tests.
    #[doc(hidden)]
    pub fn check_table_cache(&self) -> Result<u64> {
        let sv = self.core.current();
        let mut n = 0u64;
        for t in sv.version.levels.iter().flatten() {
            t.table()?;
            n += 1;
        }
        Ok(n)
    }

    /// The entry cache's counters and charge (slice 025); `None` when the
    /// cache is off.
    #[doc(hidden)]
    pub fn entry_cache_stats(&self) -> Option<entry_cache::Stats> {
        self.core.entry.as_ref().map(EntryCache::stats)
    }

    /// The entry the entry cache holds for `key`, `PENDING` or `LIVE`,
    /// without counting a hit (slice 025 tests); `None` when there is none
    /// or the cache is off.
    #[doc(hidden)]
    pub fn entry_cache_peek(&self, key: &[u8]) -> Option<entry_cache::EntryView> {
        self.core.entry.as_ref()?.peek(key_hash(key), key)
    }

    /// Installs (`Some`) or removes (`None`) the entry cache's test hook
    /// (slice 025, design 04 §4.8). With the cache off it is never called.
    #[doc(hidden)]
    pub fn set_entry_cache_hook(&self, hook: Option<entry_cache::Hook>) {
        if let Some(ec) = &self.core.entry {
            ec.set_hook(hook);
        }
    }

    /// The newest visible value of `key`.
    pub fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        let r = match &self.core.entry {
            None => {
                let (sv, seq) = self.pin();
                get_one(&sv, seq, key, None, self.core.cache.as_deref()).map(|(v, _)| v)
            }
            Some(ec) => self.core.get_cached(ec, key),
        };
        // Slice 046 §15: one user op for the `g` climb.
        self.core.gate.op_done(1);
        if self.core.opts.count_reads {
            self.core.count_get(&r);
        }
        r
    }

    /// [`Db::get`] for every key, as one batch.
    pub fn multi_get(&self, keys: &[&[u8]]) -> Result<Vec<Option<Vec<u8>>>> {
        let (sv, seq) = self.pin();
        let r = lookup(&sv, seq, keys, self.core.cache.as_deref());
        self.core.gate.op_done(keys.len() as u64);
        if self.core.opts.count_reads {
            self.core.count_multi_get(&r);
        }
        r
    }

    /// A snapshot at the current visible seq.
    ///
    /// While it is held, the store keeps every version it can read and
    /// every range delete written after it, so these pile up on disk and
    /// compactions have more to carry (see [`Db::delete_range`]). Drop it
    /// when it is no longer needed; later compactions then remove what only
    /// it kept. If [`Db::compact_all`] already ran while it was held, write a
    /// key before calling it again.
    //
    // Reading `visible` and registering the seq happen together under the
    // snapshot list's lock (ruling 3). That makes them atomic with respect
    // to a compaction's read of the list and of `visible`, which happen
    // together under the same lock (`Core::compaction_oldest`, where the
    // argument is given in full):
    //
    // - If this critical section comes first, the compaction sees the
    //   snapshot and keeps every version it needs.
    // - If the compaction's comes first, the lock orders its `visible` load
    //   before this one, so `seq >= visible_c >= oldest`. The compaction
    //   keeps, per key, every version above `oldest` and the newest at or
    //   below it, which covers the newest at or below `seq`. Every later
    //   compaction sees the snapshot.
    //
    // Reading `visible` before taking the lock would break this: a
    // compaction with no snapshot live could run between the read and the
    // registration and drop a version visible at the stale seq.
    pub fn snapshot(&self) -> Snapshot {
        let snapshots = &self.core.snapshots;
        let seq = {
            let mut live = lock(&snapshots.live);
            let seq = self.core.visible.load();
            seam::seam(seam::Point::SnapshotLoaded);
            *live.entry(seq).or_insert(0) += 1;
            seq
        };
        Snapshot {
            seq,
            list: Arc::clone(snapshots),
        }
    }

    /// [`Db::get`] at `snap`.
    //
    // The version is loaded with no lock (ruling 4). Any version loaded
    // after the snapshot was taken holds every write `<= snap.seq`, in a
    // memtable or a table: the `Acquire` load in `snapshot()` synchronised
    // with the `visible` store, which followed those inserts and the
    // install of their memtable. Compaction keeps what the registered
    // snapshot needs (see `Db::snapshot`). The same holds for `scan_at`.
    //
    // Slice 025: with the entry cache on, an entry usable at the snapshot's
    // seq serves it (design 04 §4.3); a snapshot read never fills (§4.5).
    pub fn get_at(&self, snap: &Snapshot, key: &[u8]) -> Result<Option<Vec<u8>>> {
        let r = self.get_at_snapshot(snap, key);
        if self.core.opts.count_reads {
            self.core.count_get(&r);
        }
        r
    }

    #[inline]
    fn get_at_snapshot(&self, snap: &Snapshot, key: &[u8]) -> Result<Option<Vec<u8>>> {
        // Slice 046 §15: one user op (counted as it starts; it has several
        // returns).
        self.core.gate.op_done(1);
        let pages = self.core.cache.as_deref();
        let Some(ec) = &self.core.entry else {
            let sv = self.pin().0;
            return get_one(&sv, snap.seq, key, None, pages).map(|(v, _)| v);
        };
        let hash = key_hash(key);
        if let Some(hit) = ec.get(hash, key, snap.seq) {
            return Ok(hit);
        }
        let sv = self.pin().0;
        let (ans, vseq) = get_one(&sv, snap.seq, key, Some(hash), pages)?;
        drop(sv);
        if planted(Canary::FillFromSnapshot) {
            // The canary: a fill that takes the latest seq for its own.
            let latest = self.core.visible.load();
            self.core.fill(ec, hash, key, ans.as_deref(), latest, vseq);
        }
        Ok(ans)
    }

    /// Live pairs with `start <= key < end` (no upper bound if `end` is
    /// `None`), in key order, at most `limit` of them. `start >= end` gives
    /// none.
    pub fn scan(
        &self,
        start: &[u8],
        end: Option<&[u8]>,
        limit: usize,
    ) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let (sv, seq) = self.pin();
        let r = scan_sv(&sv, seq, self.core.cache.as_deref(), start, end, limit);
        self.core.gate.op_done(1);
        self.core.count_iterator(r.is_ok());
        r
    }

    /// [`Db::scan`] at `snap`.
    pub fn scan_at(
        &self,
        snap: &Snapshot,
        start: &[u8],
        end: Option<&[u8]>,
        limit: usize,
    ) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let sv = self.pin().0;
        let r = scan_sv(&sv, snap.seq, self.core.cache.as_deref(), start, end, limit);
        self.core.gate.op_done(1);
        self.core.count_iterator(r.is_ok());
        r
    }

    /// A forward iterator over live pairs, unpositioned (slice 048a; see
    /// [`DbIter`]). It reads at `opts.snapshot`, or else at the latest
    /// visible seq now, and nothing written after changes what it returns.
    /// It may live across any writes, flushes and compactions, on any
    /// thread, its own included: compactions defer the deletion of the
    /// tables it holds, and flushes move the memtables it holds out of the
    /// memtables share. `OverBudget`, at once and holding nothing, when the
    /// flushed memtables readers hold are at or above the memtables share
    /// (iterators already live keep working); `InvalidArgument` when
    /// `lower_bound >= upper_bound`, both set.
    pub fn iter(&self, opts: IterOptions<'_>) -> Result<DbIter<'_>> {
        let r = DbIter::new(&self.core, opts);
        self.core.count_iterator(r.is_ok());
        r
    }

    /// OPT1 (design 06 §I.6): per level, what the loaded tables' footers
    /// hold; per store, the read counters since the open ([`DbStats`]).
    ///
    /// No I/O (maintainer's ruling 1): the per-level counts come from the
    /// footers of the tables loaded now (in memory; the same after a
    /// reopen under other options), and a table not loaded is counted in
    /// `tables_not_loaded` only, never loaded here. The counts that need
    /// the key pages walked are [`crate::verify::TableReport`]'s
    /// ([`Db::verify`]). The read counters are per reader thread, summed
    /// here ([`ReadStats`]).
    ///
    /// Slice OPS-2: it never waits for a writer, a flush or a compaction, so
    /// it answers while the store is stalled.
    pub fn stats(&self) -> DbStats {
        use crate::table2::ReadCounter as C;
        let sv = self.core.current.load();
        let mut levels = Vec::with_capacity(sv.version.levels.len());
        for tables in &sv.version.levels {
            let mut s = LevelStats {
                tables: tables.len() as u64,
                bytes: compaction::level_bytes(tables),
                ..LevelStats::default()
            };
            for t in tables {
                let Some(lt) = t.loaded() else {
                    s.tables_not_loaded += 1;
                    continue;
                };
                let f = lt.table().footer();
                if f.ilv_map_pages > 0 {
                    s.ilv_tables += 1;
                } else {
                    s.runs_tables += 1;
                }
                s.key_pages += u64::from(f.key_pages);
                s.value_pages += u64::from(f.group_pages.saturating_sub(f.key_pages));
                s.map_pages += u64::from(f.ilv_map_pages);
                s.map_bytes += u64::from(f.ilv_map_pages) * crate::page::PAGE_SIZE as u64;
                s.packed_raw_bytes += f.codec.packed_raw_bytes;
            }
            levels.push(s);
        }
        while levels.last().is_some_and(|l| *l == LevelStats::default()) {
            levels.pop();
        }
        let r = self.core.tables.read_stats().totals();
        let at = |c: C| r[c as usize];
        let opts = &self.core.opts;
        let mut ops = self.core.counters.ops();
        if opts.count_reads {
            ops.gets = Some(at(C::GetFound).saturating_add(at(C::GetMissed)));
            ops.gets_found = Some(at(C::GetFound));
            ops.iterators = Some(at(C::Iterators));
        }
        let (stalls, background) = self.core.counters.stalls_and_background();
        DbStats {
            ops,
            stalls,
            background,
            retention: self.core.retention(),
            compaction_backlog_bytes: compaction::backlog(
                &sv.version,
                opts.l0_compaction_trigger,
                opts.level_base_bytes,
                opts.level_multiplier,
            ),
            levels,
            reads: ReadStats {
                cold_gets_key_page: at(C::ColdKeyPage),
                cold_gets_map: at(C::ColdMap),
                cold_gets_fallback: at(C::ColdFallback),
                get_pages_read: at(C::GetPages),
                tag_collision_pages: at(C::TagCollision),
                carried_reads_apart: at(C::CarriedApart),
                memo_reuses: at(C::MemoReuses),
                fill_ck_loads: at(C::FillCk),
                fill_ck_empty: at(C::FillCkEmpty),
                holes_filled: at(C::HolesFilled),
            },
        }
    }

    /// Slice OPS-2: the error that poisoned the store: the first failure of
    /// a flush or a compaction, or of a write or sync in the foreground.
    /// `None` while the store is healthy. It stays until the store is
    /// closed, and every [`Error::Poisoned`] since is a consequence of it.
    ///
    /// The error is a copy with the original's variant, text and
    /// `io::ErrorKind`, so a full disk is still [`Error::NoSpace`]. A damaged
    /// table that a compaction set aside poisons nothing and is not here:
    /// see [`Db::bad_tables`].
    pub fn background_error(&self) -> Option<Error> {
        self.core.cause.get().map(Error::copy)
    }

    /// Slice 054 (test hook, read-only): the frame arena's state and the
    /// fallbacks to boxed frames since the open (see [`FrameStats`]).
    #[doc(hidden)]
    pub fn frame_stats(&self) -> FrameStats {
        let Some(a) = self.core.cache.as_ref().and_then(|c| c.frame_arena()) else {
            return FrameStats::default();
        };
        let (wired, arena_frames, wired_bytes, fallbacks) = a.stats();
        let (slabs, frames_out) = a.slab_stats();
        let (staged, staging_full) = a.staging_stats();
        FrameStats {
            wired,
            arena_frames,
            wired_bytes,
            fallbacks,
            slabs,
            frames_out,
            staged,
            staging_full,
        }
    }

    /// Slice 058 (test hook): the page cache's packed staging slots, shared
    /// by every reader of the store; `None` with no page cache. Tests hold
    /// slots through it (`StagingSlots::claim`) and count the free ones.
    #[doc(hidden)]
    pub fn staging_slots(&self) -> Option<&gluon_sys::StagingSlots> {
        self.core
            .cache
            .as_ref()
            .and_then(|c| c.frame_arena())
            .and_then(|a| a.staging())
    }

    /// Slice CD (C8, C10): the store's decoder pool counters: checkouts,
    /// rebinds, waits and decodes ([`crate::compress::PoolStats`]) since
    /// the store opened.
    pub fn decoder_pool_stats(&self) -> crate::compress::PoolStats {
        self.core.decoder_pool.stats()
    }

    /// Slice CE (C9a, design 06 §4.7): the store's compression write mode,
    /// fixed at open from the options alone (the minimum-budget fallback).
    pub fn compression_mode(&self) -> crate::compress::WriteMode {
        self.core.write_mode
    }

    /// Slice 046 (§6): the I/O gate's and the controller's stats.
    pub fn io_stats(&self) -> crate::fs::gate::IoStats {
        self.core.gate.stats()
    }

    /// Slice 046 (§6): the controller's last 64 rounds, oldest first.
    #[doc(hidden)]
    pub fn io_trace(&self) -> Vec<crate::fs::gate::IoRound> {
        self.core.gate.trace()
    }

    /// Slice 046 (§8.4, `testing::force_limits`): overrides the gate's `T`
    /// and `B` (`Some((t, b))`) until cleared (`None`).
    #[doc(hidden)]
    pub fn force_io_limits(&self, limits: Option<(u32, u32)>) {
        self.core.gate.force_limits(limits);
    }

    /// Slice 046 (test hook, §8.4 and §8.5): stores `g` into the live gap
    /// every table reads, and stops the controller from changing it, until
    /// cleared (`None`). The writer's `R` must not follow it (ruling 2).
    #[doc(hidden)]
    pub fn force_io_gap(&self, gap: Option<u8>) {
        self.core.gate.force_gap(gap);
    }
}

impl Drop for Db {
    fn drop(&mut self) {
        self.stop_workers();
    }
}

// ---------------------------------------------------------------------------
// Workers

/// The flush worker: flushes sealed memtables, oldest first, until told to
/// stop or the store is poisoned. Waits on `work` when there is none.
fn flush_worker(core: &Core) {
    with_class(IoClass::Background, || flush_loop(core));
}

fn flush_loop(core: &Core) {
    let mut st = core.state();
    loop {
        if st.shutdown || core.is_poisoned() {
            return;
        }
        // Checked and waited for under one hold of the lock, and every
        // change that makes work signals `work` after changing the state
        // under it: no wakeup is lost.
        match core.begin_flush(&mut st) {
            Some(job) => {
                drop(st);
                if let Err(e) = core.run_flush(job) {
                    core.record(e);
                }
                st = core.state();
            }
            None => st = wait(&core.work, st),
        }
    }
}

/// The compaction worker: runs triggered compactions until none fires, then
/// waits on `work` (a flush or a compaction finishing signals it).
fn compaction_worker(core: &Core) {
    with_class(IoClass::Background, || compaction_loop(core));
}

fn compaction_loop(core: &Core) {
    let mut st = core.state();
    loop {
        if st.shutdown || core.is_poisoned() {
            return;
        }
        // Slice 048a: a long-lived pin dropped while deletions were
        // deferred (`Core::unpin_long`). A failure poisons.
        if core.purge_due.swap(false, Ordering::AcqRel) {
            drop(st);
            if let Err(e) = core.guard(core.purge(false)) {
                core.record(e);
            }
            st = core.state();
            continue;
        }
        match core.begin_compaction(&mut st, Want::Triggered) {
            Some(Ok(job)) => {
                drop(st);
                // Slice 049d (decision 3): a refusal is not an error; the
                // pick waits for a new version or a higher `oldest`.
                // Slice 059b: nor is a job that found a corrupt input
                // (`Ok(Some(_))`): the table is isolated.
                if let Err(e) = core.run_compaction(job) {
                    core.record(e);
                }
                st = core.state();
            }
            // The `RefusalBusyLoops` canary: a pick refused for an isolated
            // table is retried at once.
            Some(Err(_)) if planted_page(PageCanary::RefusalBusyLoops) => {
                drop(st);
                thread::yield_now();
                st = core.state();
            }
            // Slice 059b (§2.3): a pick refused for an isolated table waits
            // for the next change, as one with nothing to do: every change
            // that could alter the pick (a flush, a compaction) signals
            // `work`.
            Some(Err(_)) | None => st = wait(&core.work, st),
        }
    }
}

/// Slice 046: raises the gate's stall flag while a writer waits on
/// background work (background ops then rank as foreground), and lowers it
/// when dropped, on unwind too.
struct Stall<'a>(&'a GatedFs);

impl<'a> Stall<'a> {
    fn raise(gate: &'a GatedFs) -> Stall<'a> {
        gate.set_stalled(true);
        Stall(gate)
    }
}

impl Drop for Stall<'_> {
    fn drop(&mut self) {
        self.0.set_stalled(false);
    }
}

impl Core {
    /// The table writer's numbers: `R` from `Options::read_gap_pages`,
    /// never from the online `g` (slice 046, ruling 2: table bytes do not
    /// depend on timing). The `RFollowsGap` canary plants the bug.
    fn table_opts(&self) -> Table2Options {
        #[cfg(gluon_canary)]
        if crate::fs::control::canary::planted()
            == Some(crate::fs::control::canary::Canary::RFollowsGap)
        {
            let mut t = self.table_opts;
            t.groups.run_cap_pages = crate::pipeline::point::run_cap_pages(self.gate.gap());
            return t;
        }
        self.table_opts
    }

    // -----------------------------------------------------------------------
    // Locks and poison

    /// The writer state. A panic while it was held may have left it half
    /// updated, so the store is poisoned then.
    fn writer(&self) -> MutexGuard<'_, Writer> {
        match self.writer.lock() {
            Ok(w) => w,
            Err(e) => {
                let w = e.into_inner();
                self.poison(&Error::Io(io::Error::other("a write panicked")));
                w
            }
        }
    }

    /// The state lock.
    fn state(&self) -> MutexGuard<'_, BgState> {
        lock(&self.state)
    }

    fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    fn check(&self) -> Result<()> {
        if self.is_poisoned() {
            Err(Error::Poisoned)
        } else {
            Ok(())
        }
    }

    /// Poisons the store and wakes every waiter. The flag is set under the
    /// state lock, so a waiter that checked it under the lock is waiting by
    /// the time the notification comes. Never called with the state lock
    /// held. Slice OPS-2: `cause` is kept if it is the first.
    fn poison(&self, cause: &Error) {
        self.keep_cause(cause);
        let st = self.state();
        self.poisoned.store(true, Ordering::Release);
        drop(st);
        self.work.notify_all();
        self.progress.notify_all();
        self.ledger.wake();
        // A compaction waiting for readers of its inputs (slice 030, F9).
        self.tables.wake_waiters();
    }

    /// Slice OPS-2: keeps the first cause for [`Db::background_error`].
    /// Called before `poisoned` is set. `Poisoned` is never a cause: it says
    /// that there was one before.
    fn keep_cause(&self, e: &Error) {
        if !matches!(e, Error::Poisoned) {
            self.cause.get_or_init(|| e.copy());
        }
    }

    /// Keeps the cause of a failed manifest call, which poisons the manifest,
    /// before the caller lets go of the state lock (slice RPR-1): the other
    /// step can then meet the poisoned manifest, poison the store, and show
    /// `Poisoned`.
    fn caused<T>(&self, r: Result<T>) -> Result<T> {
        r.inspect_err(|e| self.keep_cause(e))
    }

    /// Slice OPS-2 (`Options::count_reads`): one point get's result, as one
    /// count in the reader thread's shard. Out of line: the default is off.
    #[inline(never)]
    fn count_get(&self, r: &Result<Option<Vec<u8>>>) {
        use crate::table2::ReadCounter as C;
        if let Ok(v) = r {
            let c = if v.is_some() {
                C::GetFound
            } else {
                C::GetMissed
            };
            self.tables.read_stats().add(c, 1);
        }
    }

    /// [`Core::count_get`] for every key of a `multi_get`.
    #[inline(never)]
    fn count_multi_get(&self, r: &Result<Vec<Option<Vec<u8>>>>) {
        use crate::table2::ReadCounter as C;
        if let Ok(v) = r {
            let found = v.iter().filter(|v| v.is_some()).count();
            let s = self.tables.read_stats();
            s.add(C::GetFound, found as u64);
            s.add(C::GetMissed, (v.len() - found) as u64);
        }
    }

    /// Slice OPS-2 (`Options::count_reads`): an iterator or a scan.
    fn count_iterator(&self, ok: bool) {
        if self.opts.count_reads && ok {
            let s = self.tables.read_stats();
            s.add(crate::table2::ReadCounter::Iterators, 1);
        }
    }

    /// Slice OPS-2: [`DbStats::retention`]. `visible` is read under the
    /// snapshot list's lock, so it is at or above every snapshot there.
    fn retention(&self) -> RetentionStats {
        let (snapshots, oldest, visible) = {
            let live = lock(&self.snapshots.live);
            (
                live.values().map(|&n| n as u64).sum(),
                live.keys().next().copied(),
                self.visible.load(),
            )
        };
        RetentionStats {
            snapshots,
            oldest_snapshot: oldest,
            oldest_snapshot_behind: oldest.map_or(0, |s| visible.saturating_sub(s)),
            obsolete_table_bytes: self.deferred.bytes(),
        }
    }

    /// Poisons the store on any error. Callers check their arguments
    /// before the first fallible step, so an error here comes from I/O or
    /// from state that may now be half changed (a rolled WAL, a sealed
    /// memtable), and nothing may build on it.
    fn guard<T>(&self, r: Result<T>) -> Result<T> {
        if let Err(e) = &r {
            self.poison(e);
            // Slice 032: `close` reports a full disk as `NoSpace`.
            if let Some(c) = no_space_copy(e) {
                self.record(c);
            }
        }
        r
    }

    /// Slice 032: `ReadOnly` on a read-only store, for every call that
    /// would write.
    fn writable(&self) -> Result<()> {
        if self.opts.read_only {
            Err(Error::ReadOnly)
        } else {
            Ok(())
        }
    }

    /// Keeps the first error of a worker step for [`Db::close`].
    fn record(&self, e: Error) {
        let mut st = self.state();
        if st.error.is_none() {
            st.error = Some(e);
        }
    }

    // -----------------------------------------------------------------------
    // Versions

    /// The current super version and the visible seq, for one read. Takes
    /// no lock. The guard must not outlive the read.
    ///
    /// Order: the version first, then the seq (ruling 1; RocksDB's order in
    /// `GetImpl`). Why a read pinned so is linearizable:
    ///
    /// - **It sees every write acknowledged before it began.** Such a write
    ///   inserted into the memtable of a version that was `store`d before
    ///   the inserts (`Core::install`), then stored `visible` with
    ///   `Release`, all before the acknowledgement. The `load` here comes
    ///   after the acknowledgement, so by coherence it returns that version
    ///   or a later one; every later one holds the write too, in its
    ///   memtable, a sealed memtable or a table (each install moves data in
    ///   one step and never drops it). The `Acquire` load of `visible` comes
    ///   after too, so it returns that write's seq or a larger one, and
    ///   synchronises with the `Release` store, so the memtable inserts are
    ///   visible to the read.
    /// - **What it sees is a consistent prefix.** If a memtable switch falls
    ///   between the two loads, the seq may run ahead of the pinned version.
    ///   The read then sees exactly the pinned version's writes: every write
    ///   in a later memtable has a larger seq than every write in the pinned
    ///   ones, so this is the store as of a commit point while the pinned
    ///   version was current. A write still in flight in the pinned memtable
    ///   has a seq above `visible` and is filtered out.
    /// - **Compaction kept what it needs.** A compaction loads `visible_c`
    ///   and computes `oldest <= visible_c` (`Core::compaction_oldest`),
    ///   then installs its version. The version load here acquires that
    ///   install, so the seq loaded next is at least `visible_c >= oldest`
    ///   (coherence: `visible` only grows). Compaction keeps, per key, every
    ///   version above `oldest` and the newest at or below it, so the newest
    ///   version at or below the read's seq is in the pinned tables, which
    ///   are immutable. A read that pinned the version before the install
    ///   reads the inputs, which stay open while it holds them.
    /// - **A reader never goes back.** Its next pin loads a version and a
    ///   seq no older than these (coherence), and the same argument covers
    ///   any compaction in between.
    ///
    /// The reverse order (seq, then version) is wrong: a compaction between
    /// the two loads may drop the version visible at that seq, because a
    /// per-read seq is not registered as a snapshot.
    ///
    /// A `Guard` rather than `load_full`: while a per-thread slot is free it
    /// pins the version without touching the shared reference count, which
    /// all readers would otherwise contend on. A writer that replaces the
    /// version meanwhile pays the guard's reference for it and never waits.
    fn pin(&self) -> (Guard<Arc<SuperVersion>>, Seq) {
        let sv = self.current.load();
        seam::seam(seam::Point::PinLoads);
        (sv, self.visible.load())
    }

    /// `Db::get` with the entry cache on (slice 025, design 04 §4.3-§4.5):
    /// load `S` (the pin), probe; on a miss, the full `get` at `S`, then
    /// the fill of what it found.
    ///
    /// The fill needs the answer at `S` itself, and a pin gives that unless
    /// a memtable switch fell between its two loads (see [`Core::pin`]):
    /// then the read sees the store as of an earlier commit point, and a
    /// write to the key in the new memtable, at or below `S`, would be
    /// missing from an entry that claims `as_of = S`. Such a switch
    /// installed its memtable before `visible` reached `S`, so a version
    /// loaded after `S` names it: the fill is skipped unless the memtable
    /// loaded again after the read is the pinned one.
    fn get_cached(&self, ec: &EntryCache, key: &[u8]) -> Result<Option<Vec<u8>>> {
        let hash = key_hash(key);
        let pages = self.cache.as_deref();
        #[cfg(gluon_canary)]
        if planted(Canary::ProbeBeforeLoad) {
            // The canary: the probe's copy is checked against an `S`
            // loaded after it.
            let probed = ec.probe_unchecked(hash, key);
            ec.hook(Point::CanaryProbed);
            let (sv, seq) = self.pin();
            if let Some((as_of, vseq, ans)) = probed
                && (seq >= as_of || (vseq <= seq && seq < as_of))
            {
                return Ok(ans);
            }
            return get_one(&sv, seq, key, Some(hash), pages).map(|(v, _)| v);
        }
        #[cfg(not(gluon_canary))]
        let (sv, seq) = self.pin();
        // Canary builds: `Core::pin`'s two loads with the `CanaryPinned`
        // hook between them, so a test can switch the memtable there.
        #[cfg(gluon_canary)]
        let (sv, seq) = {
            let sv = self.current.load();
            if entry_cache::canary::stops_at_pin() {
                ec.hook(Point::CanaryPinned);
            }
            seam::seam(seam::Point::PinLoads);
            let seq = self.visible.load();
            if entry_cache::canary::stops_at_pin() {
                ec.hook(Point::CanarySeqLoaded);
            }
            (sv, seq)
        };
        // Slice 060 (§4.2.3): `S` is loaded, the probe is next.
        ec.hook(Point::GetSeqLoaded);
        if let Some(hit) = ec.get(hash, key, seq) {
            return Ok(hit);
        }
        let (ans, vseq) = get_one(&sv, seq, key, Some(hash), pages)?;
        let whole = Arc::ptr_eq(&sv.mem, &self.current.load().mem);
        drop(sv);
        if whole {
            self.fill(ec, hash, key, ans.as_deref(), seq, vseq);
        }
        Ok(ans)
    }

    /// The reader's fill (design 04 §4.4) of `answer`, the store's answer
    /// for `key` at `as_of`, whose version is `vseq` (0 if none): unless it
    /// cannot be cached (a value over 65,536 bytes, ruling 5, or over the
    /// cache's entry limit), the `FillResolved` hook, then
    /// [`EntryCache::fill`]. No lock of the store is held.
    ///
    /// "No version found" is filled with `vseq = as_of`, not §4.3's 0
    /// (review finding L1): the entry then serves only readers at
    /// `S >= as_of`. A reader that loaded an older `S` may pin a version
    /// that still holds a value a later bottom compaction dropped, with
    /// its tombstone, from the newest version; such a reader falls through
    /// to its own version.
    ///
    /// Slice 060 (§2.2 row 2): a version found at seq 0 (zeroed at the
    /// bottom) is filled the same way, with `vseq = as_of`. Its original
    /// seq is gone, and `vseq = 0` would serve a reader that loaded an
    /// `S` below it: one that loaded `S`, stalled, and probes only after
    /// the version was written, compacted and zeroed.
    fn fill(
        &self,
        ec: &EntryCache,
        hash: u64,
        key: &[u8],
        answer: Option<&[u8]>,
        as_of: Seq,
        vseq: Seq,
    ) {
        let vlen = answer.map_or(0, <[u8]>::len);
        if vlen > crate::page::RUN_VALUE_MAX || !ec.admits(key.len(), vlen) {
            return;
        }
        // `Seq0FillsZero` (canary) keeps a zeroed value's `vseq` at 0.
        let vseq = if vseq == 0 && (answer.is_none() || !planted(Canary::Seq0FillsZero)) {
            as_of
        } else {
            vseq
        };
        ec.hook(Point::FillResolved);
        ec.fill(hash, key, answer, as_of, vseq);
    }

    /// The current super version. Its memtable is stable under the writer
    /// mutex (only the writer switches it); its sealed list and version are
    /// stable under the state lock.
    fn current(&self) -> Arc<SuperVersion> {
        self.current.load_full()
    }

    /// L0's table count in the current version.
    fn l0_tables(&self) -> usize {
        self.current
            .load()
            .version
            .levels
            .first()
            .map_or(0, Vec::len)
    }

    /// Replaces the current super version. State lock held (the `_st`
    /// borrow is the proof): installs are serialised, so `f` sees the last
    /// version installed and nothing else replaces it meanwhile.
    ///
    /// The new version is published (`store`, which releases) before this
    /// returns. A memtable switch installs under the writer mutex too, so
    /// before any write goes into the new memtable (ruling 2): a write
    /// never lands in a memtable that readers cannot reach. Flush and
    /// compaction installs keep the memtable as it is.
    fn install(&self, _st: &mut BgState, f: impl FnOnce(&SuperVersion) -> SuperVersion) {
        let next = f(&self.current());
        self.current.store(Arc::new(next));
    }

    // -----------------------------------------------------------------------
    // Writes

    fn write(&self, batch: &WriteBatch, sync: bool) -> Result<Seq> {
        if batch.encoded_len() > self.opts.max_batch_bytes {
            return Err(Error::InvalidArgument(format!(
                "batch of {} bytes above max_batch_bytes {}",
                batch.encoded_len(),
                self.opts.max_batch_bytes
            )));
        }
        // What the memtable will charge the batch (slice 028), decoded in a
        // pass that holds nothing: the ops are decoded again to insert.
        // Slice 033: refused for its charge before the limits of
        // `batch.validate` (keys, values, ops), so that a batch over the
        // shares is reported as such whatever its op count.
        //
        // Slice 049d (design 05 §4.1): a range op is charged its two bounds
        // as a key and a value, here, and its list growth once the list is
        // built (below, before the WAL append).
        let mut charge = 0u64;
        let mut ranges = 0u32;
        let mut count = WriteCount::default();
        for op in BatchIter::new(batch.body())? {
            let (klen, vlen) = match op? {
                BatchOp::Point { kind, key, value } => {
                    if kind == Kind::Value {
                        count.puts += 1;
                        (key.len(), value.len())
                    } else {
                        count.deletes += 1;
                        (key.len(), 0)
                    }
                }
                BatchOp::Range { start, end } => {
                    ranges += 1;
                    count.range_deletes += 1;
                    (start.len(), end.map_or(0, <[u8]>::len))
                }
            };
            count.user_bytes += (klen + vlen) as u64;
            charge = charge.saturating_add(memtable::entry_charge(klen, vlen) as u64);
        }
        // A batch may borrow the metadata share's unused bytes, as a
        // replay does, but no more (review round 2, L3): the memtables
        // alone would then pass the budget.
        let most = self.ledger.memtables_headroom();
        if charge > most {
            return Err(Error::InvalidArgument(format!(
                "a batch whose memtable charge is {charge} B, above {most} B: the memtables \
                 share {} B plus the metadata share's unused bytes",
                self.ledger.limits.memtables
            )));
        }
        // The WAL v2 limits (slice 033): keys of at most 1 KiB, values of at
        // most 64 MiB, at most 2^20 ops; `InvalidArgument`, nothing written.
        batch.validate()?;
        if batch.is_empty() {
            return Err(Error::InvalidArgument("empty write batch".into()));
        }
        // Decision 2: a batch whose own list growth, on an empty list,
        // passes `memtable_range_del_bytes` could never be written under
        // the cap: refused, nothing written. One range op never can (the
        // cap is at least 4 KiB, one fragment far less), so only batches of
        // two or more are measured.
        let rd_cap = self.opts.memtable_range_del_cap();
        if ranges >= 2 {
            let alone = range_list(None, batch, 1)?;
            if alone.bytes() > rd_cap {
                return Err(Error::InvalidArgument(format!(
                    "a batch of {ranges} range deletes whose tombstone list alone takes {} B, \
                     above memtable_range_del_bytes {rd_cap} B: split it",
                    alone.bytes()
                )));
            }
        }

        let mut w = self.writer();
        self.check()?;
        let first = w.last_seq + 1;
        let last = first
            .checked_add(u64::from(batch.len()) - 1)
            .filter(|&l| l <= MAX_SEQ)
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "a batch of {} ops at seq {first} would pass MAX_SEQ",
                    batch.len()
                ))
            })?;

        // Make room first, so that a failed flush or seal leaves the write
        // unapplied. Room is a memtable below `memtable_bytes` and, slice
        // 028, room for the batch's charge in the memtables share, whose
        // live bytes count every memtable until it is dropped.
        let inline = self.opts.background == Background::Inline;
        if inline {
            // Slice 059b review 1, M1: `Inline` compacts on the writer's
            // thread, so there is nothing to wait for; it refuses the write
            // behind an isolated table as `wait_for_l0` does, so L0 stays
            // bounded.
            self.refuse_at_l0_stop()?;
        } else {
            self.wait_for_l0()?;
        }
        // Slice 049d (decision 2): the batch's range ops, inserted into a
        // copy of the memtable's list (path copying, §3.2), under the
        // writer mutex before the WAL append: a list that cannot be built
        // is refused with nothing written. Its growth joins the batch's
        // charge (review 1, L1): the room check below sees it, and a batch
        // whose growth does not fit beside the current memtable seals it
        // first, as a point batch over the share would. Swapped in after
        // the append, before the publish.
        let mut grown = if ranges > 0 {
            Some(RangeGrowth::measure(&self.current().mem, batch, first)?)
        } else {
            None
        };
        let growth = |g: &Option<RangeGrowth>| g.as_ref().map_or(0, |g| g.growth);
        // Slice 049d (design 05 §4.3): a memtable whose range tombstone list
        // reached `memtable_range_del_bytes` is full as well.
        let full = {
            let mem = &self.current().mem;
            mem.approximate_bytes() >= self.opts.memtable_bytes || mem.range_del_bytes() >= rd_cap
        };
        if full
            || self
                .ledger
                .memtables_over(charge.saturating_add(growth(&grown)))
        {
            if inline {
                // The pre-018 path: flush and compact before the write,
                // with the writer mutex held. Slice 046: background I/O,
                // promoted, as the writer waits on it.
                let _stall = Stall::raise(&self.gate);
                let _timer = self.counters.stall(StallCause::InlineWork);
                with_class(IoClass::Background, || {
                    self.seal(&mut w, false)?;
                    let target = self.state().sealed;
                    self.flush_until(target, true)?;
                    self.compact_sync(false)
                })?;
            } else {
                // Sealing hands the memtable to a flush, which is what
                // frees memtable bytes.
                self.seal(&mut w, true)?;
            }
            // Review 1, L1: the batch lands in the memtable the seal
            // installed; its list growth is measured there.
            if let Some(g) = &grown
                && !Arc::ptr_eq(&g.mem, &self.current().mem)
            {
                grown = Some(RangeGrowth::measure(&self.current().mem, batch, first)?);
            }
        }
        // The batch's whole charge: its entries (the range ops' bounds
        // among them) and its list growth on the memtable it lands in.
        let admit = charge.saturating_add(growth(&grown));
        if grown.is_some() {
            let most = self.ledger.memtables_headroom();
            if admit > most {
                return Err(Error::InvalidArgument(format!(
                    "a batch whose memtable charge with its range tombstone list growth is \
                     {admit} B, above {most} B: the memtables share {} B plus the metadata \
                     share's unused bytes",
                    self.ledger.limits.memtables
                )));
            }
        }
        // Threads waits until the batch fits the share, for the flushes it
        // sealed for. Inline flushed every sealed memtable above, and a
        // flushed memtable leaves the share when its flush installs (slice
        // 048a, `Memtable::retire`), even if a reader holds it: nothing is
        // left to wait for. Manual keeps its stall semantics: it stalls on
        // sealed memtables (`seal` above waits for a slot) and L0, never on
        // bytes, since only another thread's `run_background_once` could
        // free them; its live bytes stay within `max_imms + 1` memtables,
        // each sealed once full or once the share was over.
        if self.opts.background == Background::Threads {
            self.wait_for_memtables(admit)?;
        }
        // The growth charged to the memtable it lands in, with the range
        // ops' bounds (their entry charge); the point ops are charged as
        // they are inserted.
        let new_list = grown.map(|g| {
            g.mem.charge_range_dels(g.growth.saturating_add(g.keys));
            (g.mem, Arc::new(g.list))
        });
        if w.wal()?.len() >= self.opts.wal_segment_bytes {
            let r = alloc_shared(&self.next_file);
            let r = self.guard(r)?;
            let rolled = w.wal().and_then(|wal| wal.rollover(r, first));
            self.guard(rolled)?;
            w.unsynced = false;
            self.state().wal_segments.push(r);
        }
        // Set before the append: whatever happens to it, the segment may now
        // hold bytes no sync covered.
        w.unsynced = true;
        let appended = w.wal().and_then(|wal| {
            let before = wal.len();
            wal.append(first, batch.body())?;
            Ok(wal.len() - before)
        });
        self.counters.logged(self.guard(appended)?);
        if sync {
            let synced = w.wal().and_then(WalWriter::sync);
            self.guard(synced)?;
            w.unsynced = false;
        }

        // Publish (ruling 1, see `Core::pin`): (1) take the memtable from
        // the current version: only a switch replaces it, and switches run
        // under the writer mutex, so it is the last one installed and
        // already reachable by readers (background installs keep it);
        // (2) insert; (3) store `visible` with `Release`, so a reader whose
        // `Acquire` load returns `last` also sees these inserts. A reader
        // that loads an older `visible` filters these seqs out, so the batch
        // appears all at once.
        //
        // Slice 025 (design 04 §4.4): with the entry cache on, every key's
        // stamp is stored, then every key's entry killed, before `last` is
        // published.
        let kill_late = planted(Canary::PublishBeforeKill);
        if let Some(ec) = &self.entry {
            self.stamp_and_kill(ec, batch, last, !kill_late);
        }
        // Slice 049d (design 05 §4.1, §4.2): the range epoch (the batch's
        // largest range sequence), then the list, both before the publish.
        let epoch_late = planted_page(PageCanary::EpochAfterPublish);
        let epoch = new_list.as_ref().map(|_| first + last_range_index(batch));
        if let (Some(ec), Some(r)) = (&self.entry, epoch)
            && !epoch_late
        {
            ec.store_range_epoch(r);
        }
        if let Some((mem, list)) = new_list {
            mem.swap_range_dels(list);
        }
        let mem = Arc::clone(&self.current().mem);
        // The same bytes decoded without error above; a failure here would
        // leave the WAL ahead of the memtable, so it poisons the store.
        let decoded = BatchIter::new(batch.body());
        let decoded = self.guard(decoded)?;
        for (i, op) in decoded.enumerate() {
            match self.guard(op)? {
                BatchOp::Point { kind, key, value } => {
                    mem.insert(key, first + i as u64, kind, value);
                }
                // In the list swapped in above.
                BatchOp::Range { .. } => {}
            }
        }
        w.last_seq = last;
        // Before the publish: whoever sees the write sees it counted.
        self.counters.wrote(count);
        self.visible.publish(last);
        if epoch_late && let (Some(ec), Some(r)) = (&self.entry, epoch) {
            // The canary: the epoch stored after the publish.
            #[cfg(gluon_canary)]
            ec.hook(Point::CanaryPublished);
            ec.store_range_epoch(r);
        }
        if kill_late && let Some(ec) = &self.entry {
            // The canary: the kill after the publish.
            #[cfg(gluon_canary)]
            ec.hook(Point::CanaryPublished);
            kill_batch(ec, batch);
            ec.hook(Point::WriteKilled);
        }
        Ok(last)
    }

    /// The writer's steps 1 and 2 of design 04 §4.4 for a batch that will
    /// publish `last`: the stamp of every key (one store per op, ruling
    /// 10), the `WriteStamped` hook, then, with `kill`, the kill of every
    /// key and the `WriteKilled` hook. Writer mutex held; allocates nothing.
    fn stamp_and_kill(&self, ec: &EntryCache, batch: &WriteBatch, last: Seq, kill: bool) {
        // The batch decoded without error above (`write`).
        if !(planted(Canary::SkipStampWhenEmpty) && ec.is_empty())
            && let Ok(ops) = BatchIter::new(batch.body())
        {
            for op in ops.flatten() {
                if let BatchOp::Point { key, .. } = op {
                    ec.stamp(key_hash(key), last);
                }
            }
        }
        ec.hook(Point::WriteStamped);
        if kill {
            kill_batch(ec, batch);
            ec.hook(Point::WriteKilled);
        }
    }

    /// Waits while L0 holds the effective stop trigger's tables (RocksDB's
    /// `level0_stop_writes_trigger`). Writer mutex held, so later writers
    /// queue behind this one. A compaction install signals `progress`
    /// under the state lock, which this checks under, so no wakeup is lost.
    fn wait_for_l0(&self) -> Result<()> {
        let stop = self.opts.l0_stop();
        if self.l0_tables() < stop {
            return Ok(());
        }
        let _stall = Stall::raise(&self.gate);
        // Slice OPS-2: counted once it waits; a write refused below is not.
        let mut timer = None;
        let mut st = self.state();
        while self.l0_tables() >= stop {
            self.check()?;
            if let Some(e) = self.l0_stuck(&mut st) {
                return Err(e);
            }
            // Slice 059b (§2.4): nor behind an L0 pick refused because its
            // inputs include an isolated table. Only a compaction of L0
            // frees L0, and every one includes that table, so none will:
            // the write is refused, naming the table. The job that isolates
            // a table signals `progress` once it is in the bad set, so a
            // writer waiting here sees it. Review 1, L2: not while an L0
            // compaction claimed before (one whose inputs excluded the
            // table) runs: its install shrinks L0 and signals `progress`,
            // and the write waits for it, the stall still raised.
            if let Some(e) = self.l0_bad_refusal(&st) {
                return Err(e);
            }
            timer.get_or_insert_with(|| self.counters.stall(StallCause::L0Stop));
            st = wait(&self.progress, st);
        }
        drop(st);
        self.check()
    }

    /// Slice 049d (decision 3): writes never hang behind a refused pick:
    /// once nothing can free L0, this is the error a write waiting for L0
    /// returns. Slice RD-1: until then it waits, as the steps that make room
    /// for L0's compaction are compactions like any other. State lock held.
    ///
    /// Narrow re-review, M1: the step found here may be a refused pick whose
    /// room is back. Its refusal is dropped under the state lock, so the
    /// worker cannot decide otherwise: it runs a step (or, in `Manual` mode,
    /// `run_background_once` does), whose end signals `progress`.
    ///
    /// While a `compact_all` runs the write waits: the refusals recorded are
    /// what that call works by, and it signals `progress` when it ends.
    fn l0_stuck(&self, st: &mut BgState) -> Option<Error> {
        if st.refused.is_empty() || st.compacting || st.manual_floor.is_some() {
            return None;
        }
        let version = Arc::clone(&self.current().version);
        let l0 = compaction::pick_l0(&version).filter(|p| st.first_unreadable(p).is_none())?;
        let Some((pick, table)) = self.next_step(st, &version, l0, None, true) else {
            let l0 = st.refused.iter().find(|r| r.same(0, None));
            return Some(self.l0_refused(l0.is_some_and(|r| r.transient)));
        };
        st.refused.retain(|r| !r.same(pick.level, table));
        self.work.notify_all();
        None
    }

    /// Slice 059b review 1, M1: the `Inline` writer's stop trigger. With L0
    /// at `l0_stop()` and an L0 pick that includes an isolated table, the
    /// write is refused with the §2.4 `Corruption` before its append, as
    /// `wait_for_l0` refuses it in the other modes; otherwise it goes on
    /// (L0 at the trigger for another reason is left to the inline
    /// compaction, as before). Writer mutex held, so no inline compaction
    /// runs meanwhile. With L0 below the trigger, one atomic load.
    fn refuse_at_l0_stop(&self) -> Result<()> {
        if self.l0_tables() < self.opts.l0_stop() {
            return Ok(());
        }
        let st = self.state();
        match self.l0_bad_refusal(&st) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Slice 059b (§2.4): the error for a write at L0's stop trigger when
    /// the L0 pick of the current version includes an isolated table and
    /// no L0 compaction is running (review 1, L2); `None` otherwise. State
    /// lock held.
    fn l0_bad_refusal(&self, st: &BgState) -> Option<Error> {
        if (st.bad.is_empty() && st.newer.is_empty()) || st.compacting_l0 {
            return None;
        }
        let version = Arc::clone(&self.current().version);
        let n = compaction::pick_l0(&version).and_then(|p| st.first_unreadable(&p))?;
        let what = format!(
            "L0 holds {} tables, at its stop trigger, and its compaction was refused",
            version.levels.first().map_or(0, Vec::len)
        );
        Some(bad_refusal(st, &self.dir, n, &what))
    }

    /// Waits while `bytes` more would take the memtables over their share
    /// (slice 028). Writer mutex held, so later writers queue behind this
    /// one. What frees the bytes is a flush: its install retires the
    /// memtable it wrote (slice 048a), which moves the memtable's charge
    /// out of the share even if a reader still holds it, and wakes this.
    /// A memtable that drops unretired (the store's own) wakes it too.
    fn wait_for_memtables(&self, bytes: u64) -> Result<()> {
        if !self.ledger.memtables_over(bytes) {
            return Ok(());
        }
        let _stall = Stall::raise(&self.gate);
        let _timer = self.counters.stall(StallCause::MemtableBytes);
        self.ledger
            .wait_for_memtables(bytes, || self.is_poisoned())?;
        self.check()
    }

    /// Waits while `max_imms` sealed memtables await their flush (RocksDB's
    /// `max_write_buffer_number`). Writer mutex held: only the writer adds
    /// sealed memtables, so once below the limit it stays below until this
    /// writer seals.
    fn wait_for_room(&self) -> Result<()> {
        let full = |c: &Core| c.current.load().imms.len() >= c.opts.max_imms;
        if !full(self) {
            return Ok(());
        }
        let _stall = Stall::raise(&self.gate);
        let mut timer = None;
        let mut st = self.state();
        while full(self) {
            self.check()?;
            timer.get_or_insert_with(|| self.counters.stall(StallCause::SealedMemtables));
            st = wait(&self.progress, st);
        }
        drop(st);
        self.check()
    }

    /// The memtable switch. Writer mutex held. Does nothing if the
    /// memtable is empty. With `room`, first waits for a free sealed slot.
    ///
    /// 1. Roll the WAL to R; this syncs the old segment, so every write in
    ///    the memtable is durable once R exists.
    /// 2. Under the state lock: record R, install a super version with a
    ///    new memtable and the old one sealed, and queue the old one for its
    ///    flush with log number R and the last seq it holds.
    /// 3. Signal the flush worker.
    fn seal(&self, w: &mut Writer, room: bool) -> Result<()> {
        let mem = Arc::clone(&self.current().mem);
        if mem.is_empty() {
            return Ok(());
        }
        if room {
            self.wait_for_room()?;
        }
        let r = alloc_shared(&self.next_file);
        let r = self.guard(r)?;
        let next = w.last_seq + 1;
        let rolled = w.wal().and_then(|wal| wal.rollover(r, next));
        self.guard(rolled)?;
        // The rollover synced the segment it left, and the new one holds
        // only its synced header.
        w.unsynced = false;

        let mut st = self.state();
        st.wal_segments.push(r);
        self.install(&mut st, |cur| {
            SuperVersion::new(
                Arc::new(Memtable::charged(Arc::clone(&self.ledger))),
                std::iter::once(Arc::clone(&mem))
                    .chain(cur.imms.iter().cloned())
                    .collect(),
                Arc::clone(&cur.version),
            )
        });
        st.pending.push_back(Sealed {
            mem,
            log_number: r,
            last_seq: w.last_seq,
        });
        st.sealed += 1;
        drop(st);
        self.work.notify_all();
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Flush

    fn flush(&self) -> Result<()> {
        let mut w = self.writer();
        self.check()?;
        if self.opts.background == Background::Threads {
            self.seal(&mut w, true)?;
            let target = self.state().sealed;
            drop(w);
            return self.flush_until(target, false);
        }
        self.seal(&mut w, false)?;
        let target = self.state().sealed;
        self.flush_until(target, true)?;
        self.compact_sync(false)
    }

    /// Returns once the first `target` sealed memtables are flushed. With
    /// `run_here` it runs the flush steps itself (`Inline`, `Manual`),
    /// waiting only for a step another thread is running; otherwise the
    /// flush worker runs them.
    fn flush_until(&self, target: u64, run_here: bool) -> Result<()> {
        let mut st = self.state();
        loop {
            self.check()?;
            if st.flushed >= target {
                return Ok(());
            }
            if run_here && let Some(job) = self.begin_flush(&mut st) {
                drop(st);
                self.run_flush(job)?;
                st = self.state();
                continue;
            }
            st = wait(&self.progress, st);
        }
    }

    /// Claims the oldest sealed memtable's flush, if no flush is running.
    /// State lock held.
    fn begin_flush(&self, st: &mut BgState) -> Option<Sealed> {
        if st.flushing || self.is_poisoned() {
            return None;
        }
        let job = st.pending.front()?.clone();
        st.flushing = true;
        Some(job)
    }

    /// Runs a claimed flush, then releases the claim; an error or a panic
    /// poisons (see [`ClaimGuard`]).
    fn run_flush(&self, job: Sealed) -> Result<()> {
        let guard = ClaimGuard {
            core: self,
            kind: StepKind::Flush,
        };
        let r = self.flush_body(&job);
        guard.release(r.as_ref().err());
        r
    }

    /// The flush protocol, for the oldest sealed memtable.
    ///
    /// 1. Build the table under its `build-` name, sync it, rename it (slice
    ///    RPR-1), sync the directory, open it. No lock.
    /// 2. Under the state lock: append and sync the manifest edit (the
    ///    table, the memtable's log number R and last seq, `next_file`),
    ///    then install the table in L0 (newest first: the memtables are
    ///    flushed in seal order) with the memtable removed.
    /// 3. With the edit durable, delete the WAL segments below R and sync
    ///    the WAL directory. No lock; the flush claim keeps the next flush
    ///    from starting meanwhile.
    /// 4. Slice 048a: the purge of deferred compaction inputs.
    ///
    /// Slice 048a (P2): the install retires the memtable if a reader still
    /// holds it ([`Memtable::retire`]): its charge leaves the memtables
    /// share, so writers never wait on a reader that holds it.
    fn flush_body(&self, job: &Sealed) -> Result<()> {
        let started = self.counters.now();
        let handle = self.build_l0(&job.mem)?;
        let old: Vec<u64> = {
            let mut st = self.state();
            let mut edit = VersionEdit::new();
            edit.add_table(0, handle.meta.clone())
                .log_number(job.log_number)
                .last_seq(job.last_seq)
                .next_file(self.next_file.load(Ordering::Relaxed));
            self.caused(st.manifest_mut()?.append(&edit))?;
            self.install(&mut st, |cur| {
                let mut version = (*cur.version).clone();
                if version.levels.is_empty() {
                    version.levels.push(Vec::new());
                }
                version.levels[0].insert(0, Arc::clone(&handle));
                SuperVersion::new(
                    Arc::clone(&cur.mem),
                    cur.imms
                        .iter()
                        .filter(|m| !Arc::ptr_eq(m, &job.mem))
                        .cloned()
                        .collect(),
                    Arc::new(version.indexed()),
                )
            });
            // Slice OPS-2: the edit is durable and the table in use.
            self.counters.flushed(handle.meta.size, started);
            let front = st.pending.pop_front();
            debug_assert!(
                front
                    .as_ref()
                    .is_some_and(|s| Arc::ptr_eq(&s.mem, &job.mem))
            );
            drop(front);
            // Slice 048a (P2): the installed version no longer holds the
            // memtable; readers that still do hold it as reader-held bytes,
            // and writers no longer wait for it. Only if a reader holds it:
            // with `job` (this flush's) its only reference, no reader can
            // take one any more (every super version that held it is gone),
            // and it is freed as this flush returns, its `Drop` releasing
            // the memtables share as before the slice. Retiring it anyway
            // would show its bytes as reader-held until then, after the
            // flush has been reported done (decision).
            if Arc::strong_count(&job.mem) > 1 {
                job.mem.retire(Some(&self.tables));
            }
            st.flushed += 1;
            let r = job.log_number;
            let old = st.wal_segments.iter().copied().filter(|&s| s < r).collect();
            st.wal_segments.retain(|&s| s >= r);
            self.caused(self.roll_manifest_if_due(&mut st))?;
            old
        };
        // A sealed slot is free and L0 grew: wake stalled writers and the
        // compaction worker now, not after the deletions.
        self.progress.notify_all();
        self.work.notify_all();

        if !old.is_empty() {
            for s in &old {
                self.fs.remove(&wal::segment_path(&self.dir, *s))?;
            }
            self.fs.sync_dir(&self.dir.join(WAL_DIR))?;
        }
        // Slice 048a: deletions deferred by long-lived pins now gone.
        self.purge(false)
    }

    /// Writes `imm` as a new table, syncs it and the directory, and opens
    /// it. Versions shadowed for every reader are dropped (slice 022), by
    /// compaction's rule with no tombstone exception: per user key, every
    /// version above `oldest` and the newest at or below it are kept, a
    /// tombstone included, since older data may sit below L0.
    //
    // Why dropping is safe: ruling 3, as for compaction (see
    // `Core::compaction_oldest`, which computes `oldest` here too). It is
    // computed once, before the merge, with the snapshot list's lock as
    // the leaf of the lock order: a flush in `Inline` mode, or from
    // `Db::flush` in `Manual` mode, holds the writer mutex here; a flush
    // from the `Threads` worker or `run_background_once` holds no engine
    // lock; and none holds the state lock while it builds. Let
    // `visible_c` be the `visible` loaded with it, so
    // `oldest <= visible_c`. Who can read this table's versions:
    //
    // - A snapshot registered before that critical section is in the list,
    //   so `oldest <= its seq`. One registered after loads `visible` after
    //   it (`Db::snapshot` reads and registers under the same lock), and
    //   `visible` only grows, so its seq is `>= visible_c >= oldest`. Both
    //   hold whether the snapshot is taken or released concurrently with
    //   the flush, in any mode: a release only raises the true oldest.
    // - A read with no snapshot pins a super version, then loads `visible`
    //   (`Core::pin`). If it pinned the install of this table, which comes
    //   after the `visible_c` load, its seq is `>= visible_c` (coherence).
    //   If it pinned an earlier super version, it reads the sealed
    //   memtable itself, which the flush does not change; its `Arc` keeps
    //   it alive after the install.
    //
    // So every reader of the table reads at a seq `>= oldest`, and the
    // newest version of a key at or below such a seq is either above
    // `oldest` (kept) or the newest at or below `oldest` (kept). A dropped
    // version is older than a kept one of the same key in this memtable,
    // which is newer than everything below it in the LSM (sealed
    // memtables flush oldest first), so no reader's answer changes; a kept
    // tombstone still hides what lies below. Writes published after the
    // `visible_c` load have seqs above `oldest` and are kept whatever they
    // are. The flush's edit still records the sealed memtable's own
    // `last_seq` and `log_number` (`Core::flush_body`), even when a
    // version that carried them is dropped, so recovery and WAL deletion
    // are unchanged.
    fn build_l0(&self, imm: &Memtable) -> Result<Arc<TableHandle>> {
        let oldest = self.compaction_oldest();
        let n = alloc_shared(&self.next_file)?;
        let out = TableOut {
            fs: &self.fs,
            dir: &self.dir,
            table_opts: self.table_opts(),
            tables: &self.tables,
            identity: self.identity,
            encode: flush_encode(&self.opts, self.write_mode, self.encode_pool.as_ref()),
        };
        write_l0(&out, imm, n, oldest)
    }

    /// Releases a step's claim, poisons on failure (keeping `error` for
    /// [`Db::close`] if it is the first), and wakes the workers and every
    /// waiter. Never called with the state lock held. Slice OPS-2: `failed`
    /// is the step's own error, kept for [`Db::background_error`].
    fn finish_step(&self, kind: StepKind, failed: Option<&Error>, error: Option<Error>) {
        if let Some(e) = failed {
            self.keep_cause(e);
        }
        let failed = failed.is_some();
        let mut st = self.state();
        match kind {
            StepKind::Flush => st.flushing = false,
            StepKind::Compaction => {
                st.compacting = false;
                st.compacting_l0 = false;
            }
        }
        if failed {
            self.poisoned.store(true, Ordering::Release);
        }
        if let Some(e) = error
            && st.error.is_none()
        {
            st.error = Some(e);
        }
        drop(st);
        self.work.notify_all();
        self.progress.notify_all();
        if failed {
            self.ledger.wake();
            self.tables.wake_waiters();
        }
    }

    // -----------------------------------------------------------------------
    // Compaction

    fn compact(&self) -> Result<()> {
        // Inline and Manual keep the pre-018 behaviour: no write runs
        // meanwhile.
        let _w = (self.opts.background != Background::Threads).then(|| self.writer());
        self.check()?;
        self.compact_sync(true)
    }

    /// The full compaction (see [`Db::compact_all`]).
    ///
    /// 0. Take `Core::manual` (one call at a time), then the writer mutex,
    ///    then set the floor (`BgState::manual_floor`) to L0: from here no
    ///    other compaction starts that takes a table from a level the steps
    ///    have yet to reach. The floor is set only with the writer mutex
    ///    held: a writer stalled on L0 holds it while it waits for a
    ///    compaction, and a floor set before would hold that compaction
    ///    back while this call waits for the writer.
    /// 1. Flush every memtable, as `flush` does, but without running the
    ///    triggered compactions that `flush` runs in `Inline` and `Manual`
    ///    modes: the steps below compact everything anyway, and a no-op
    ///    call must write nothing.
    /// 2. Once no compaction runs, D starts as the deepest non-empty level
    ///    (L1 if only L0 holds tables); none means an empty store: done.
    /// 3. For L = 0, 1, ..., raise the floor to L, claim the compaction
    ///    slot (waiting for a running step), pick every table of L and of
    ///    L+1 from the version current then, and run it through
    ///    `compaction_body`: the same durability ordering, `oldest` and
    ///    `bottom` as every compaction. An empty L is skipped. With the
    ///    floor, an L the steps reach is empty only if it was empty when
    ///    the steps began and so was every level above it: the first
    ///    non-empty level's step writes its outputs into the next level
    ///    (never none: `bottom` is false while D lies below), and nothing
    ///    else removes a table at or below the floor. So the step into D
    ///    runs, with `bottom`, over every table of D, unless no level above
    ///    D held a table (the no-op case).
    /// 4. When L reaches D, D is extended by one, and step 3 runs for L = D,
    ///    if D is not the deepest level and either the bytes of D and below
    ///    exceed `level_target(D)` or a level below D holds a table (which
    ///    the floor rules out while the call runs; kept as a guard).
    ///    Otherwise done.
    ///
    /// Slice RD-1: a step refused at the range tombstone carry is done in
    /// parts ([`Core::next_step`]), the loop staying at L: L0's step after
    /// moving L1's tables down, a deeper one a table of L at a time, until
    /// what is left fits or L is empty. The floor is L − 1 meanwhile, so
    /// that no other compaction adds to L. Parts leave alone the tables of
    /// L+1 that they do not overlap, so before the call ends the tables of
    /// D that it did not write are rewritten in place, one at a time
    /// ([`Core::unwritten`]).
    ///
    /// **A part that does not fit beside a single table of L+1 stays where
    /// it is**, and the call returns its refusal once the other parts of L
    /// are done. Were the lower table moved out of its way, the two would
    /// meet again one level down, and so on to the deepest level. Hence:
    /// - *Per call*, the deepest level rises to what the size asks for (step
    ///   4), and at most one level past the larger of that and D as it was.
    ///   Every step writes into a level at most D, but one: L0's step moves
    ///   tables of L1 to L2, below D if D is L1. The other rise is the one
    ///   `layout_differs` asks for: at most one, as it leaves no table of an
    ///   earlier open, and never beside the first, after which D holds only
    ///   tables of this call.
    /// - *Across calls*, parts take D from L1 to L2 and never further.
    /// - *It ends*: the steps of a level move tables of L (of L1 for L0's)
    ///   down, to which nothing is added, or cut them between tables of the
    ///   next level; what is refused is not tried again while nothing
    ///   changed ([`Core::next_step`]); and L only rises, to D at most.
    ///
    /// D is decided from the merged bytes in step 4, not from the bytes of
    /// the inputs before the call: those count every shadowed version and
    /// droppable tombstone, and would move a store whose merged data fits a
    /// level one level too deep. The steps run are the ones an up-front
    /// choice of the same D would run. A store already in one level within
    /// its target runs no step and writes nothing.
    ///
    /// Lock order: `Core::manual`, then as `flush` and `compact`: the
    /// writer mutex (held throughout in `Inline` and `Manual` modes, only
    /// for the seal in `Threads`), then the state lock, never across a
    /// merge. The floor is cleared on every exit, an unwind included, and
    /// in `Inline` and `Manual` modes before the writer mutex is released.
    fn compact_all(&self) -> Result<()> {
        let threads = self.opts.background == Background::Threads;
        let _one = lock(&self.manual);
        let mut w = self.writer();
        self.check()?;
        let floor = ManualFloor::set(self);
        self.seal(&mut w, threads)?;
        let target = self.state().sealed;
        let _w = if threads {
            drop(w);
            None
        } else {
            Some(w)
        };
        // Declared after `_w`, so dropped (the floor cleared) before it.
        let _floor = floor;
        self.flush_until(target, !threads)?;

        let mut first = true;
        let mut deepest: Option<usize> = None;
        let mut level = 0usize;
        // The last refusal of this level's step, while it is done in parts.
        let mut parts: Option<Error> = None;
        // Whether a step was, so that D may hold tables no step rewrote.
        let mut parted = false;
        // Tables of D still to rewrite in place.
        let mut in_place: Vec<u64> = Vec::new();
        // The first number of a table this call writes.
        let mut first_new = 0;
        // The larger of the first D and the level the size asked for.
        let mut asks = 0;
        loop {
            seam::seam(seam::Point::CompactAllStep);
            let mut st = self.state();
            let floor = level.saturating_sub(usize::from(parts.is_some()));
            if st.manual_floor != Some(floor) {
                st.manual_floor = Some(floor);
                // The worker may have declined a pick the new floor allows.
                self.work.notify_all();
            }
            while st.compacting {
                self.check()?;
                st = wait(&self.progress, st);
            }
            self.check()?;
            // An explicit call tries again what was refused before, by the
            // step just waited for too.
            if std::mem::take(&mut first) {
                st.refused.clear();
            }
            let d = match deepest {
                Some(d) => d,
                None => {
                    let version = Arc::clone(&self.current().version);
                    let Some(last) = version.levels.iter().rposition(|l| !l.is_empty()) else {
                        return Ok(());
                    };
                    first_new = self.next_file.load(Ordering::Relaxed);
                    asks = last.max(1);
                    *deepest.insert(asks)
                }
            };
            debug_assert!(
                self.current().version.levels.len() <= asks + 2,
                "compact_all went more than one level below L{asks}"
            );
            if level >= d {
                if !self.must_move_down(d) {
                    if std::mem::take(&mut parted) {
                        in_place = self.unwritten(d, first_new);
                    }
                    if let Some(n) = in_place.pop() {
                        let job = self.begin_compaction(&mut st, Want::InPlace(d, n));
                        drop(st);
                        if let Some(job) = job
                            && let Some(e) = self.run_compaction(job?)?
                        {
                            return Err(e);
                        }
                        continue;
                    }
                    // IL4 review round 1 (ruling 6): the tables are
                    // loaded and checked with the state lock released; a
                    // load's error is returned. The lock is taken again
                    // at the loop's top (waiting for any running step).
                    let tables = self.layout_candidates(d);
                    let deeper = self.fits_above(d);
                    drop(st);
                    if !self.layout_differs(&tables, deeper)? {
                        return Ok(());
                    }
                    deepest = Some(d + 1);
                    continue;
                }
                if self.over_target(d) {
                    asks = d + 1;
                }
                deepest = Some(d + 1);
            }
            match self.begin_compaction(&mut st, Want::Level(level)) {
                Some(Ok(job)) => {
                    let asked = job.asked;
                    drop(st);
                    match self.run_compaction(job)? {
                        None if asked => {}
                        // A part is done: the same level again.
                        None => continue,
                        Some(e @ Error::OverBudget(_)) => {
                            parts = Some(e);
                            parted = true;
                            continue;
                        }
                        Some(e) => return Err(e),
                    }
                }
                // Slice 059b: the step's inputs include an isolated table.
                Some(Err(e)) => {
                    drop(st);
                    return Err(e);
                }
                None => {
                    let v = Arc::clone(&self.current().version);
                    drop(st);
                    self.check()?;
                    if let Some(e) = parts.take()
                        && v.levels.get(level).is_some_and(|l| !l.is_empty())
                    {
                        // Nothing can move: the refusal stands.
                        return Err(e);
                    }
                }
            }
            parts = None;
            level += 1;
        }
    }

    /// Whether `compact_all`, having merged everything into level `d`, must
    /// move it one level down: `d` is not the deepest level, and either the
    /// bytes of `d` and the levels below exceed `d`'s target, or a level
    /// below `d` holds a table. State lock held, no compaction running.
    fn must_move_down(&self, d: usize) -> bool {
        if d + 1 >= MAX_LEVELS {
            return false;
        }
        let version = Arc::clone(&self.current().version);
        let below = version.levels.iter().skip(d + 1).any(|l| !l.is_empty());
        below || self.over_target(d)
    }

    /// Whether the bytes of level `d` and the levels below exceed `d`'s
    /// target.
    fn over_target(&self, d: usize) -> bool {
        let version = Arc::clone(&self.current().version);
        let bytes = version.levels.iter().skip(d).fold(0u64, |acc, l| {
            acc.saturating_add(compaction::level_bytes(l))
        });
        bytes > compaction::level_target(self.opts.level_base_bytes, self.opts.level_multiplier, d)
    }

    /// Slice RD-1: the tables of level `d`, the deepest that holds any, that
    /// were written before `first_new`. Rewriting one in place drops what no
    /// reader needs any more: old versions, point and range tombstones.
    /// State lock held.
    fn unwritten(&self, d: usize, first_new: u64) -> Vec<u64> {
        let version = Arc::clone(&self.current().version);
        version.levels.get(d).map_or_else(Vec::new, |l| {
            let numbers = l.iter().map(|t| t.meta.number);
            numbers.filter(|&n| n < first_new).collect()
        })
    }

    /// IL4 (design 06 §I.2.7): the tables `compact_all` checks for one of
    /// level `d` (into which it merged everything) that has entries and
    /// another value layout or codec than the options
    /// ([`Core::layout_differs`]): then the level is moved one level down,
    /// which rewrites every table of it under the current options, so
    /// `compact_all` converts every table. An entry-free table has neither
    /// and is not counted.
    ///
    /// IL4 review round 1 (ruling 6): taken under the state lock with no
    /// load ([`Core::layout_differs`] loads them with the lock released).
    /// None when `d` is the deepest level, and none when no table can
    /// differ (`Core::ilv_at_open`).
    ///
    /// Slice RPR-2: tables this open wrote are left out, so that a table
    /// that stays raw because compression does not help is rewritten once
    /// per open, not by every call. They have the options' layout, and the
    /// bottommost codec: what is written into the deepest non-empty level
    /// is written with nothing below it. The one exception, a table written
    /// above a deeper level that has emptied since, keeps `codec` until the
    /// next open where `bottommost_codec` differs.
    fn layout_candidates(&self, d: usize) -> Vec<Arc<TableHandle>> {
        let runs = self.opts.value_layout == crate::page::ValueLayout::Runs;
        let raw = self.opts.compression.codec_for(true) == crate::compress::Codec::None;
        if d + 1 >= MAX_LEVELS || (runs && raw && !self.ilv_at_open) {
            return Vec::new();
        }
        let version = Arc::clone(&self.current().version);
        version.levels.get(d).map_or_else(Vec::new, |l| {
            l.iter()
                .filter(|h| h.meta.entries > 0 && h.meta.number < self.first_own_table)
                .map(Arc::clone)
                .collect()
        })
    }

    /// Whether level `d` (into which `compact_all` merged everything) is
    /// deeper than its size needs: the target of the level above holds it.
    /// State lock held.
    fn fits_above(&self, d: usize) -> bool {
        let version = Arc::clone(&self.current().version);
        let bytes = version
            .levels
            .get(d)
            .map_or(0, |l| compaction::level_bytes(l));
        let (base, multiplier) = (self.opts.level_base_bytes, self.opts.level_multiplier);
        d >= 2 && bytes <= compaction::level_target(base, multiplier, d - 1)
    }

    /// Whether one of `tables` has entries and another value layout than
    /// `value_layout`, or (slice RPR-2) packed values with the bottommost
    /// codec off or none with it on, each loaded if it is not. A table that
    /// fails to load returns its error (ruling 6): it is not skipped.
    ///
    /// A table with no packed value while the codec is on may be one that
    /// compression did not help. It counts only if the level is not `deeper`
    /// than its size needs ([`Core::fits_above`]): else a store that holds
    /// such tables would go one level down in every open.
    fn layout_differs(&self, tables: &[Arc<TableHandle>], deeper: bool) -> Result<bool> {
        let ilv = self.opts.value_layout != crate::page::ValueLayout::Runs;
        let packed = self.opts.compression.codec_for(true) != crate::compress::Codec::None;
        for h in tables {
            let t = h.table()?;
            let f = t.table().footer();
            if f.entries == 0 {
                continue;
            }
            let codec = match (f.codec.codec_mask != 0, packed) {
                (true, false) => true,
                (false, true) => !deeper,
                _ => false,
            };
            if (f.ilv_map_pages > 0) != ilv || codec {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Runs compaction steps on the caller's thread until no trigger fires,
    /// the first one L0 into L1 if `l0_first` and L0 holds a table. Waits
    /// for a step another thread is running rather than run beside it, and
    /// for a running `compact_all` to end (`BgState::manual_floor`): its
    /// floor would decline these picks. Only `Db::compact` in `Threads`
    /// mode can find one running: every other caller holds the writer
    /// mutex, which `compact_all` holds while its floor is set in `Inline`
    /// and `Manual` modes.
    fn compact_sync(&self, l0_first: bool) -> Result<()> {
        let mut st = self.state();
        let mut l0 = l0_first;
        let mut first = l0_first;
        // The refusal of L0's pick, while tables are moved out of its way.
        let mut why = None;
        let mut steps = 0;
        // The steps of `Db::compact`'s L0 pick are not counted: they end by
        // themselves (see `Core::next_step`).
        while l0 || steps < MAX_COMPACTIONS_PER_CALL {
            while st.compacting || st.manual_floor.is_some() {
                self.check()?;
                st = wait(&self.progress, st);
            }
            self.check()?;
            // An explicit call tries again what was refused before, by the
            // step just waited for too.
            if std::mem::take(&mut first) {
                st.refused.clear();
            }
            steps += usize::from(!l0);
            let want = if l0 { Want::L0 } else { Want::Triggered };
            match self.begin_compaction(&mut st, want) {
                Some(Ok(job)) => {
                    let asked = job.asked;
                    drop(st);
                    match self.run_compaction(job)? {
                        None => l0 &= !asked,
                        // Slice 049d (decision 3), slice RD-1: refused at
                        // the carry; the next step makes room, if one can.
                        Some(e @ Error::OverBudget(_)) => {
                            if asked {
                                why = Some(e);
                            }
                        }
                        // Slice 059b: the job isolated a corrupt input.
                        // `Db::compact`'s L0 pick returns the error; a
                        // triggered one (after a flush, or a write's room
                        // in `Inline`) ends the steps.
                        Some(e) => return if l0 { Err(e) } else { Ok(()) },
                    }
                    st = self.state();
                }
                // Slice 059b: refused for an isolated table, as above.
                Some(Err(e)) => return if l0 { Err(e) } else { Ok(()) },
                None if l0 => {
                    self.check()?;
                    l0 = false;
                    // The refusal stands, unless another thread's step
                    // emptied L0.
                    if let Some(e) = why.take()
                        && self.l0_tables() > 0
                    {
                        return Err(e);
                    }
                }
                // Nothing to do, or a refusal nothing can lift now.
                None => return Ok(()),
            }
        }
        Ok(())
    }

    /// Claims a compaction, if none is running and one is due (see
    /// [`Want`]). State lock held.
    ///
    /// While a `compact_all` runs, a pick other than its own step is
    /// declined if its output level is deeper than `BgState::manual_floor`,
    /// the level the call compacts next: its upper inputs would come from
    /// that level or a deeper one, and could empty a level before the call
    /// reaches it. The call would then skip that level's step, and the
    /// level below would not get the full merge (`bottom`, every table)
    /// the call promises. A pick whose output is at most the floor takes
    /// its upper inputs from levels the steps have passed, which hold only
    /// data flushed after the call started, and removes a table of the
    /// floor's level only to add its outputs there; while the floor is
    /// above D, `bottom` is false for it, so those outputs are never none.
    ///
    /// Slice 059b (§2.3): a pick whose inputs include an isolated table
    /// (`BgState::bad`) is refused: `Some(Err(Corruption))`, naming the
    /// table and `gluon-fsck --repair`, and the store is not poisoned. A
    /// triggered pick passes over such a candidate to the next one
    /// (`compaction::pick_triggered`), so other picks still run, and is
    /// refused only when none is left. A refusal is counted
    /// (`MemoryUsage::corrupt_refusals`) once per version
    /// ([`Core::count_refusal`]): the pick is made again only when the
    /// version changes, and the caller (the worker) waits for that.
    fn begin_compaction(&self, st: &mut BgState, want: Want) -> Option<Result<CompactionJob>> {
        if st.compacting || self.is_poisoned() {
            return None;
        }
        let version = Arc::clone(&self.current().version);
        let mut refused: Option<u64> = None;
        let pick = {
            let state = &*st;
            let mut skip = |p: &Pick| match state.first_unreadable(p) {
                Some(n) => {
                    refused.get_or_insert(n);
                    true
                }
                None => false,
            };
            match want {
                Want::L0 => compaction::pick_l0(&version).filter(|p| !skip(p)),
                Want::Level(level) => compaction::pick_level(&version, level).filter(|p| !skip(p)),
                Want::InPlace(level, n) => version
                    .levels
                    .get(level)
                    .and_then(|l| l.iter().find(|t| t.meta.number == n))
                    .map(|t| compaction::pick_in_place(level, t))
                    .filter(|p| !skip(p)),
                Want::Triggered => compaction::pick_triggered(
                    &version,
                    self.opts.l0_compaction_trigger,
                    self.opts.level_base_bytes,
                    self.opts.level_multiplier,
                    &st.compact_pointers,
                    &mut skip,
                ),
            }
        };
        if let Some(n) = refused {
            if st.bad.contains_key(&n) {
                self.count_refusal(st, &version);
            }
            if pick.is_none() {
                return Some(Err(bad_refusal(st, &self.dir, n, "compaction refused")));
            }
        }
        let pick = pick?;
        let table = match want {
            Want::InPlace(_, n) => Some(n),
            Want::Level(_) => None,
            Want::Triggered | Want::L0 if pick.level == 0 => None,
            Want::Triggered | Want::L0 => pick.upper.first().map(|t| t.meta.number),
        };
        let wanted = (pick.level, table);
        // Slice 049d (decision 3), slice RD-1: a pick refused at the carry
        // is not retried while its refusal stands; tables below it move
        // down, or are cut, instead.
        let (pick, table) = if pick.in_place() {
            (pick, table)
        } else {
            let sink = !matches!(want, Want::Level(_));
            self.next_step(st, &version, pick, table, sink)?
        };
        let asked = (pick.level, table) == wanted;
        // One below the level its upper inputs come from; a table rewritten
        // in place counts as an upper input of its own level.
        let below = pick.output_level() + usize::from(pick.in_place());
        if !matches!(want, Want::Level(_) | Want::InPlace(..))
            && st.manual_floor.is_some_and(|f| below > f)
        {
            return None;
        }
        let bottom = version.is_bottom(pick.output_level());
        let deeper = if bottom {
            Vec::new()
        } else {
            deeper_tables(&version, &pick)
        };
        st.compacting = true;
        st.compacting_l0 = pick.level == 0 && !pick.in_place();
        Some(Ok(CompactionJob {
            pick,
            table,
            asked,
            bottom,
            deeper,
        }))
    }

    /// Slice 059b (§2.3, ruling 6): counts a pick refused for an isolated
    /// table on `version`, unless one was counted on it already: a refusal
    /// repeats only once the version changes (the count stays bounded
    /// while nothing changes). The `RefusalBusyLoops` canary counts each.
    /// State lock held.
    fn count_refusal(&self, st: &mut BgState, version: &Arc<Version>) {
        let same = st
            .bad_counted
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .is_some_and(|v| Arc::ptr_eq(&v, version));
        if !same || planted_page(PageCanary::RefusalBusyLoops) {
            self.corrupt_refusals.fetch_add(1, Ordering::Relaxed);
            st.bad_counted = Some(Arc::downgrade(version));
        }
    }

    /// Slice 059b (§2.1, §2.2): puts the input a job found corrupt in the
    /// bad set, if it is not there (its `first_seen` stays), and returns
    /// the job's error: a `Corruption` naming the table and
    /// `gluon-fsck --repair`. `first_seen` is the store's visible sequence
    /// when the table was found bad: a stamp of the store's own, no wall
    /// clock. Takes the state lock.
    ///
    /// Slice FMT-A (ruling 8): a table a newer build wrote is not isolated:
    /// it goes to `BgState::newer`, which only keeps it out of later picks,
    /// and the job's error is `UnsupportedVersion` naming it.
    fn isolate(&self, c: compaction::CorruptInput) -> Error {
        let compaction::CorruptInput {
            number,
            level,
            error,
        } = c;
        if let Error::UnsupportedVersion {
            what,
            found,
            supported,
            ..
        } = error
        {
            let u = Unknown {
                what,
                found,
                supported,
            };
            if self.state().newer.insert(number, u).is_none() {
                self.counters.found_newer();
            }
            return u.at(table_path(&self.dir, number));
        }
        let why = match &error {
            Error::Corruption(m) => m.clone(),
            e => e.to_string(),
        };
        let first_seen = self.visible.load();
        self.state().bad.entry(number).or_insert_with(|| BadTable {
            number,
            level,
            error: error.to_string(),
            first_seen,
        });
        Error::Corruption(format!(
            "compaction read a corrupt input, table {number:016x}.gtb (L{level}): {why}; the \
             table is isolated (kept as it is and out of compaction; the store is not \
             poisoned): run gluon-fsck --repair"
        ))
    }

    /// Slice RD-1: the compaction to run for `pick`, the pick of `table`
    /// (`None`: of the whole level), with its own `table`. `pick` itself if
    /// no refusal of it is recorded or a retry can do better; else the
    /// first step that makes room for it. `None`: the refusal stands. State
    /// lock held. The steps:
    /// - One table that overlaps several of the next level is first rewritten
    ///   in its own level, cut so that each part overlaps fewer
    ///   ([`compaction::split_in_place`]). Without it the tables below would
    ///   have to make way, and a wide table with few range deletes would
    ///   push a whole level down, one more on every call.
    /// - Else one of [`compaction::relief_picks`], or, if that is refused
    ///   too, what makes room for that one, a level further down. Without
    ///   `sink` (a step of `compact_all`) no table makes way for a single
    ///   one: the refusal of that one stands (see [`Core::compact_all`]).
    ///
    /// A refused pick is run again when
    /// - its inputs hold few enough fragments now to fit, by estimate, or
    /// - the room it lacked is back ([`Core::room_is_back`]), or
    /// - nothing can move, and its inputs changed or a snapshot that held
    ///   its fragments dropped (`compaction_oldest()` rose, counted only up
    ///   to its newest seq: writes raise it too).
    ///
    /// **This ends, and each step makes progress**, in every mode, with and
    /// without a snapshot (one decides whether a step drops fragments, not
    /// whether it moves them):
    /// - Tables end only at keys the store holds (of an entry or a range
    ///   delete, or just past an entry), and these cut each level's data into
    ///   finitely many pieces. A move takes pieces out of a level `k` and
    ///   adds them only to `k + 1`, so the levels' piece counts, compared
    ///   from L1 down, fall. A cut leaves them as they are (or drops some)
    ///   and leaves a level with more tables, of at least one piece each, so
    ///   only finitely many cuts come between two moves. Only compactions of
    ///   L0 add to L1, and that is what the steps are for.
    /// - A step that is refused is recorded, and with nothing moved, freed
    ///   or released it is not run again: between two installs each table
    ///   is tried at most once.
    ///
    /// So L0's compaction runs in the end with no fragment in L1 to take,
    /// or the refusal stands and is reported.
    ///
    /// **With `sink` a store does not sink by itself** as it would in a
    /// `compact_all`. That call merges whole levels, so it would take a
    /// table that made way, and the one it made way for, one level further
    /// each time, with nothing written. Here a table moves only to make room
    /// for the compaction a trigger or `Db::compact` asked for, and stays
    /// where it lands: once that compaction has run, nothing asks for the
    /// two again. Only new range deletes, in an L0 that does not fit again,
    /// or a level grown over its target, can.
    fn next_step(
        &self,
        st: &BgState,
        version: &Version,
        pick: Pick,
        table: Option<u64>,
        sink: bool,
    ) -> Option<(Pick, Option<u64>)> {
        self.step_for(st, version, pick, table, sink, &OnceCell::new())
    }

    /// [`Core::next_step`]; `room` keeps [`Core::carry_room_evicting`] for
    /// the call. The level rises with each call within, except the first
    /// for a whole level's pick, so the depth is at most `MAX_LEVELS`.
    fn step_for(
        &self,
        st: &BgState,
        version: &Version,
        pick: Pick,
        table: Option<u64>,
        sink: bool,
        room: &OnceCell<u64>,
    ) -> Option<(Pick, Option<u64>)> {
        let Some(r) = st.refused.iter().find(|r| r.same(pick.level, table)) else {
            return Some((pick, table));
        };
        let fewer = compaction::fragments(&pick) < r.fragments;
        if (fewer && r.need_now(&pick) <= r.room.max(self.carry_room()))
            || self.room_is_back(r, room)
        {
            return Some((pick, table));
        }
        if table.is_some() {
            // Each part gets about half the room, by its share of the
            // fragments refused.
            let have = *room.get_or_init(|| self.carry_room_evicting(u64::MAX));
            let part = u128::from(r.fragments) * u128::from(r.room.max(have) / 2)
                / u128::from(r.need.max(1));
            let part = u64::try_from(part).unwrap_or(u64::MAX);
            if let Some(cut) = compaction::split_in_place(&pick, part) {
                let refused = |s: &Refusal| s.same(cut.level, table) && !self.room_is_back(s, room);
                if !st.refused.iter().any(refused) {
                    return Some((cut, table));
                }
            }
        }
        let relief = (sink || table.is_none())
            .then(|| compaction::relief_picks(version, &pick, table.is_none()));
        for p in relief.into_iter().flatten() {
            let n = p.upper.first().map(|t| t.meta.number);
            // Never an isolated table (slice 059b).
            if st.first_unreadable(&p).is_none()
                && let Some(step) = self.step_for(st, version, p, n, sink, room)
            {
                return Some(step);
            }
        }
        let released = r.oldest.min(r.newest) < self.compaction_oldest().min(r.newest);
        (released || r.changed(&pick)).then_some((pick, table))
    }

    /// Narrow re-review, M1: whether the room a carry has now reaches what
    /// the refused one needed. State lock held.
    ///
    /// The room is read from the ledger's atomic counters
    /// (`compaction::carry_room`): no lock, no list rebuilt. A retry also
    /// needs the room to have grown past what the refusal had: if the room
    /// the counters show was enough at the refusal (an estimate a race can
    /// skew), the same pick is not retried until something frees more, so
    /// a refusal never repeats on an unchanged ledger.
    ///
    /// The counters do not tell idle table-cache residents (which the
    /// carry's borrow evicts) from held ones. Slice 049e §5.6, limit 2:
    /// when the counters alone show too little room, the residents nobody
    /// holds are counted as room too (`TableCache::idle_bytes`): a resident
    /// a reader held at the refusal, never
    /// demoted, counts once the reader drops it. Residents that were
    /// demoted or evicted while held are counted by the ledger (their
    /// pending bytes leave the share when the reader drops them), as is
    /// anything a flush, the memtables or the block cache release.
    fn room_is_back(&self, r: &Refusal, room: &OnceCell<u64>) -> bool {
        let want = r.need.max(r.room.saturating_add(1));
        self.carry_room() >= want
            // A refusal past the most room its carry can have (not
            // transient) holds whatever is idle: no walk.
            || (r.transient
                && *room.get_or_init(|| self.carry_room_evicting(u64::MAX)) >= want)
    }

    /// Slice 049e §5.6, limit 2: [`Core::carry_room`] with the table-cache
    /// residents nobody holds counted as room (the carry's borrow evicts
    /// them), counted up to `want`.
    fn carry_room_evicting(&self, want: u64) -> u64 {
        compaction::carry_room_with(
            &self.ledger,
            self.compaction_term(),
            compaction::flush_rd_part(self.opts.memtable_range_del_cap(), DERIVED_RANGE_DEL_MAX),
            self.tables.idle_bytes(want),
        )
    }

    /// One compaction's reserve term in the store's write mode (slice CE:
    /// the no-dictionary term in `WriteMode::NoDictionary`): the job's
    /// `builder_reserve`, and the term a refused carry's room is re-checked
    /// with (review finding 2: the same term, or a transient refusal could
    /// hold forever).
    fn compaction_term(&self) -> u64 {
        budget::reserve_terms_in(&self.opts, self.write_mode).1
    }

    /// Narrow re-review, M1: the room a carry would have now
    /// (`compaction::carry_room`, with the job's terms; lock-free).
    fn carry_room(&self) -> u64 {
        compaction::carry_room(
            &self.ledger,
            self.compaction_term(),
            compaction::flush_rd_part(self.opts.memtable_range_del_cap(), DERIVED_RANGE_DEL_MAX),
        )
    }

    /// The error a refused carry gives a writer stalled on L0 (decision 3:
    /// writes never hang behind it).
    /// Re-review, M-A: the cause is named as it is now: with a snapshot
    /// live, the snapshot keeps sequences the carry could prune; with
    /// none, the fragments themselves are too many: the carry admits the
    /// inputs' merged set whole before GC drops any (slice 049e, option B).
    /// Narrow re-review, M1: a `transient` refusal (the carry needs no more
    /// than the most room a carry can have) is named as a shortage of
    /// room others hold, which the write after it frees retries. Slice
    /// RD-1: what the pick's own L0 tables hold is not others' room, and a
    /// held snapshot is named in either case.
    fn l0_refused(&self, transient: bool) -> Error {
        let snapshots = lock(&self.snapshots.live).len();
        let cause = if transient {
            let held = self.snapshots_held();
            format!(
                "do not fit the room the background share and the metadata share's unused bytes \
                 have now, though they fit the most a carry can have: a transient shortage (others \
                 hold the room: table-cache residents that readers hold, the memtables' borrow, a \
                 flush); the compaction is retried on a later write once the room is back{held}"
            )
        } else if snapshots > 0 {
            format!(
                "do not fit the background share and the metadata share's unused bytes while \
                 {snapshots} snapshot(s) hold them (release old snapshots), and no table below \
                 L0 can move down to make room"
            )
        } else {
            "do not fit the background share and the metadata share's unused bytes, with no \
             snapshot held: the pick's inputs hold more range tombstone fragments than one \
             compaction can merge, GC drops them only in a compaction that admits them \
             whole, and no table below L0 can move down to make room"
                .to_string()
        };
        Error::OverBudget(format!(
            "L0 holds {} tables, at its stop trigger, and its compaction was refused: the \
             range tombstones it carries {cause}",
            self.l0_tables()
        ))
    }

    /// Slice RD-1: names the live snapshots at the end of a refusal's text;
    /// empty with none.
    fn snapshots_held(&self) -> String {
        match lock(&self.snapshots.live).len() {
            0 => String::new(),
            n => format!(
                "; {n} snapshot(s) are held and keep range tombstones (release old snapshots)"
            ),
        }
    }

    /// Runs a claimed compaction, then releases the claim; an error or a
    /// panic poisons (see [`ClaimGuard`]).
    ///
    /// Slice 049d (decision 3): `Ok(Some(e))` is a refusal at the carry
    /// (`e` is `OverBudget`): the job ended before any output, the store
    /// is not poisoned, the refusal is recorded (`BgState::refused`) and
    /// counted (`MemoryUsage::carry_refusals`).
    ///
    /// Slice 059b (§2.1): `Ok(Some(e))` too when the job read a corrupt
    /// input it could name: the job removed its outputs, the table is put
    /// in the bad set ([`Core::isolate`]) and `e` is a `Corruption` naming
    /// it; the store is not poisoned. Every other error poisons, as before.
    /// Slice FMT-A: an input a newer build wrote ends the job the same way,
    /// with `UnsupportedVersion`, and is not isolated.
    fn run_compaction(&self, job: CompactionJob) -> Result<Option<Error>> {
        let guard = ClaimGuard {
            core: self,
            kind: StepKind::Compaction,
        };
        let mut record = Refusal::of(&job);
        let l0 = job.pick.level == 0 && !job.pick.in_place();
        match self.compaction_body(job) {
            Ok(None) => {
                let mut st = self.state();
                if l0 {
                    st.refused.clear();
                } else {
                    let gone = |t: u64| record.inputs.contains(&t);
                    st.refused.retain(|r| {
                        !r.same(record.level, record.table) && !r.table.is_some_and(gone)
                    });
                }
                drop(st);
                guard.release(None);
                Ok(None)
            }
            Ok(Some(Stopped::Corrupt(c))) => {
                // The `IsolatePoisons` canary: the behaviour before the
                // slice, a failed step that poisons.
                if planted_page(PageCanary::IsolatePoisons) {
                    guard.release(Some(&c.error));
                    return Err(c.error);
                }
                // Isolated before the claim's release signals `progress`:
                // a writer stalled on L0 then sees the table bad.
                let e = self.isolate(c);
                guard.release(None);
                Ok(Some(e))
            }
            Ok(Some(Stopped::Carry(refused, oldest))) => {
                record.oldest = oldest;
                record.need = refused.need;
                record.room = refused.room;
                record.transient = refused.transient();
                let mut st = self.state();
                st.refused.retain(|r| !r.same(record.level, record.table));
                st.refused.push(record);
                drop(st);
                self.carry_refusals.fetch_add(1, Ordering::Relaxed);
                guard.release(None);
                let held = self.snapshots_held();
                Ok(Some(Error::OverBudget(refused.why + &held)))
            }
            Err(e) => {
                guard.release(Some(&e));
                Err(e)
            }
        }
    }

    /// The oldest seq any reader can still read at, for the drop rule of a
    /// compaction or (slice 022) a flush: the oldest live snapshot, or
    /// `visible` if there is none.
    //
    // F2 ruling 3 with background compaction. The compaction no longer
    // holds the writer mutex, so `visible` moves while it runs; what keeps
    // the argument is that the list and `visible` are read together under
    // the snapshot list's lock, and `snapshot()` reads `visible` and
    // registers under the same lock. Let `visible_c` be the value loaded
    // here, so `oldest <= visible_c`.
    //
    // - A snapshot whose critical section comes first is in the list, so
    //   `oldest <= its seq`.
    // - One whose critical section comes after loads `visible` after this
    //   load (the lock orders the two), and `visible` only grows (stored
    //   under the writer mutex with increasing values), so by coherence its
    //   seq is `>= visible_c >= oldest`.
    // - A read with no snapshot pins the version after loading it, then
    //   `visible`: if it pinned the compaction's install, which comes after
    //   this load, its seq is `>= visible_c` too (see `Core::pin`); if it
    //   pinned an older version, it reads the inputs, which are untouched.
    //
    // So every reader of the outputs reads at a seq `>= oldest`. The merge
    // keeps, per key, every version above `oldest` and the newest at or
    // below it, which is the newest at or below any such seq. Writes that
    // publish after this load have larger seqs and are kept whatever they
    // are; they are in memtables anyway, not in the inputs.
    fn compaction_oldest(&self) -> Seq {
        let live = lock(&self.snapshots.live);
        let visible = self.visible.load();
        live.keys().next().map_or(visible, |&s| s.min(visible))
    }

    /// One compaction.
    ///
    /// 1. Merge and write the outputs under their `build-` names, each
    ///    synced, then rename them all (slice RPR-1), sync the directory and
    ///    open them. No lock: writes, flushes and readers go on.
    /// 2. Under the state lock: one manifest edit that removes the inputs
    ///    and adds the outputs, synced, then the install. The inputs are
    ///    still in the version: only compactions remove tables, and one
    ///    runs at a time; flushes only add L0 tables, which are newer than
    ///    every input.
    /// 3. With the edit durable, wait until no reader holds an input (slice
    ///    029: a reader of an older version may still have to reopen its
    ///    file; see `TableCache::wait_unreferenced`), then delete the inputs,
    ///    the oldest data first ([`Core::delete_tables`]). No lock; the
    ///    compaction claim keeps the next one from starting. A poisoned store or a shutdown ends the
    ///    wait and leaves the inputs to the next open (slice 030, F9).
    ///    Slice 048a: while a long-lived pin lives (one live when the wait
    ///    starts, or taken during it), the inputs are deferred instead, and
    ///    the step returns; the purge deletes them, in the same order, once
    ///    no handle of theirs is alive.
    /// 4. Slice 048a: the purge of earlier deferred inputs.
    ///
    /// Slice 049d: `Ok(Some(Stopped::Carry(refused, oldest)))` is decision
    /// 3's refusal at the carry, before step 1 wrote anything.
    ///
    /// Slice 059b: `Ok(Some(Stopped::Corrupt(_)))` is a corrupt input read
    /// in step 1: its outputs removed, nothing else done.
    fn compaction_body(&self, job: CompactionJob) -> Result<Option<Stopped>> {
        let CompactionJob {
            pick,
            bottom,
            deeper,
            ..
        } = job;
        let started = self.counters.now();
        let out_level = pick.output_level();
        let out_level_u8 = u8::try_from(out_level)
            .ok()
            .filter(|&l| usize::from(l) < MAX_LEVELS)
            .ok_or_else(|| Error::corruption(format!("compaction into L{out_level}")))?;
        let level_u8 = out_level_u8 - 1;
        let cjob = Job {
            fs: &self.fs,
            dir: &self.dir,
            table_opts: self.table_opts(),
            identity: self.identity,
            table_bytes: self.opts.table_bytes,
            oldest: self.compaction_oldest(),
            bottom,
            // Slice 060 (§2.1, Z0).
            lean: self.opts.lean_pages,
            tables: &self.tables,
            // Slice 046: `P_c`, read once as the job starts.
            read_pages: u64::from(self.gate.compaction_read_pages()),
            table_range_del_bytes: self.opts.table_range_del_bytes,
            builder_reserve: self.compaction_term(),
            // M-B conflict ruling (d): the flush term's range tombstone part.
            flush_rd_part: compaction::flush_rd_part(
                self.opts.memtable_range_del_cap(),
                DERIVED_RANGE_DEL_MAX,
            ),
            deeper: &deeper,
            // Slice CE (C9b, §11.1 "Bottommost"): `bottommost_codec` for a
            // compaction with nothing below its output, else `codec`.
            encode: job_encode(
                &self.opts,
                self.write_mode,
                self.encode_pool.as_ref(),
                self.opts.compression.codec_for(bottom),
                // Slice OPT1 (CE fold 2): a compaction cuts on stored bytes.
                compaction::TargetSize::Stored(self.opts.table_bytes),
            ),
        };

        // Outputs synced, then named, then their directory entries.
        let (outputs, gc) = match compaction::run(&cjob, &pick, &self.next_file)? {
            compaction::Ran::Outputs(o, gc) => (o, gc),
            compaction::Ran::Refused(refused) => {
                return Ok(Some(Stopped::Carry(refused, cjob.oldest)));
            }
            compaction::Ran::Corrupt(c) => return Ok(Some(Stopped::Corrupt(c))),
        };
        // Slice 049e: the deeper tables served the floor drop only.
        drop(deeper);
        if !outputs.is_empty() {
            compaction::place_tables(&*self.fs, &self.dir, outputs.iter().map(|m| m.number))?;
            self.fs.sync_dir(&self.dir)?;
        }
        // Each output is registered in the table cache, loaded: verified
        // as `Table2::open` verifies it (footer, filter and index pages).
        let mut handles = Vec::with_capacity(outputs.len());
        for m in outputs {
            handles.push(self.tables.register(m, false)?);
        }

        // One edit removes the inputs and adds the outputs. Slice 049e
        // §2.4: the lower inputs `run` skipped (never loaded or read) are
        // inputs like the others: removed here, then deleted after the
        // synced edit or deferred (048a).
        let mut edit = VersionEdit::new();
        for t in &pick.upper {
            edit.remove_table(level_u8, t.meta.number);
        }
        for t in &pick.lower {
            edit.remove_table(out_level_u8, t.meta.number);
        }
        for h in &handles {
            edit.add_table(out_level_u8, h.meta.clone());
        }
        let gone: Vec<u64> = pick
            .upper
            .iter()
            .chain(&pick.lower)
            .map(|t| t.meta.number)
            .collect();
        let sizes: Vec<u64> = pick
            .upper
            .iter()
            .chain(&pick.lower)
            .map(|t| t.meta.size)
            .collect();
        let input_bytes = sizes.iter().fold(0, |a: u64, &n| a.saturating_add(n));
        let output_bytes = compaction::level_bytes(&handles);
        // Slice 036: until their removal is durable, every manifest roll
        // carries the inputs' proof.
        let awaiting: Vec<(u8, TableMeta)> = pick
            .upper
            .iter()
            .map(|t| (level_u8, t.meta.clone()))
            .chain(pick.lower.iter().map(|t| (out_level_u8, t.meta.clone())))
            .collect();
        let groups = deletion_groups(&awaiting);
        let pointer = (pick.level > 0)
            .then(|| {
                pick.upper
                    .last()
                    .map(|t| TableBounds::of(&t.meta).to_bounds())
            })
            .flatten();
        let pick_level = pick.level;
        // What the deletion waits for, or a deferral keeps: the inputs'
        // handles. This step held them through the pick: let go first (the
        // version still holds them until the install).
        let inputs: Vec<std::sync::Weak<TableHandle>> = pick
            .upper
            .iter()
            .chain(&pick.lower)
            .map(Arc::downgrade)
            .collect();
        drop(pick);
        let compacted = |cur: &SuperVersion| {
            let mut version = (*cur.version).clone();
            while version.levels.len() <= out_level {
                version.levels.push(Vec::new());
            }
            for l in [pick_level, out_level] {
                version.levels[l].retain(|t| !gone.contains(&t.meta.number));
            }
            let lower = &mut version.levels[out_level];
            lower.extend(handles.iter().cloned());
            lower.sort_by(|a, b| a.meta.smallest.cmp(&b.meta.smallest));
            while version.levels.last().is_some_and(Vec::is_empty) {
                version.levels.pop();
            }
            SuperVersion::new(
                Arc::clone(&cur.mem),
                cur.imms.clone(),
                Arc::new(version.indexed()),
            )
        };
        // The `DeferBeforeEditSynced` canary (slice 048a): with a long-lived
        // pin live, the install and the deferral (one entry per input) come
        // before the edit is synced, and a purge runs there.
        let early = planted_page(PageCanary::DeferBeforeEditSynced) && self.long_pins_live();
        if early {
            self.install(&mut self.state(), compacted);
            for ((n, size), w) in gone.iter().zip(&sizes).zip(&inputs) {
                self.deferred.push(vec![vec![*n]], *size, vec![w.clone()]);
            }
            self.purge(false)?;
        }
        {
            let mut st = self.state();
            edit.next_file(self.next_file.load(Ordering::Relaxed));
            let manifest = st.manifest_mut()?;
            self.caused(manifest.append(&edit))?;
            manifest.awaiting_deletion(awaiting);
            // Slice 049e §3: counted once the edit that drops them is durable.
            self.gc_versions_dropped
                .fetch_add(gc.versions, Ordering::Relaxed);
            self.gc_floors_dropped
                .fetch_add(gc.floors, Ordering::Relaxed);
            self.inputs_skipped.fetch_add(gc.skipped, Ordering::Relaxed);
            if !early {
                self.install(&mut st, compacted);
            }
            self.counters.compacted(
                out_level,
                input_bytes.saturating_sub(gc.skipped_bytes),
                output_bytes,
                started,
            );
            if let Some(last) = pointer {
                if st.compact_pointers.len() <= pick_level {
                    st.compact_pointers.resize(pick_level + 1, None);
                }
                st.compact_pointers[pick_level] = Some(last);
            }
            self.caused(self.roll_manifest_if_due(&mut st))?;
        }
        // L0 may have shrunk: wake writers stalled on it now.
        self.progress.notify_all();
        if early {
            return Ok(None);
        }

        // Only now, with the edit durable and no reader holding them, the
        // inputs go (slice 029). Slice 048a: while a long-lived pin lives,
        // they are deferred instead (see "Deleting tables" in
        // `table_cache`): at once if one is live now, or as soon as one is
        // taken while this waits.
        let unreferenced = !self.long_pins_live() && {
            self.compaction_waits.store(true, Ordering::SeqCst);
            // Slice 030 (F9): the wait ends on poison and on shutdown too.
            // The inputs then stay on disk; the next open deletes them,
            // since the synced edit names them (rule (a)).
            let r = self.tables.wait_unreferenced(&inputs, || {
                self.is_poisoned() || self.stopping.load(Ordering::Acquire) || self.long_pins_live()
            });
            self.compaction_waits.store(false, Ordering::SeqCst);
            r
        };
        if !unreferenced {
            // Test hook (review R1): a pin dropped here, between this
            // step's loads of the pin count.
            if let Some(ec) = &self.entry {
                ec.hook(Point::CompactionPinsChecked);
            }
            if self.is_poisoned() {
                return Err(Error::Poisoned);
            }
            // Shutting down: the inputs stay on disk, and the next open
            // deletes them (rule (a)).
            if self.stopping.load(Ordering::Acquire) {
                return Ok(None);
            }
            // Deferred whether or not a pin is still live (review R1): the
            // pin that stopped the wait may already be gone, and deferring
            // is always safe; the purge deletes them once no handle lives,
            // here at once if none does.
            self.deferred.push(groups, input_bytes, inputs);
            return self.purge(false).map(|()| None);
        }
        // Slice 043: the inputs' cached pages go with them, their charges
        // released. The synced edit dropped the inputs and no reader holds
        // one, so no later read can want or insert their pages; without
        // this, their protected key pages would keep their protection
        // until other key pages displaced them, and at a share of 100 they
        // can fill the cache, so that every run page is bypassed.
        self.delete_tables(&groups)?;
        // Slice 048a: deletions deferred by long-lived pins now gone.
        self.purge(false).map(|()| None)
    }

    /// Deletes the tables of `groups` ([`deletion_groups`]), which a synced
    /// manifest edit dropped and no reader holds: their cached pages erased
    /// (slice 043), each group's files removed, then the directory synced
    /// before the next group; then the manifest is told, so later rolls no
    /// longer carry their proof (slice 036). An error is returned at once;
    /// the caller's step poisons the store, and the next open deletes what is
    /// left (rule (a)).
    ///
    /// Accepted (slice RPR-1): inputs an iterator's pin deferred go after
    /// those of later compactions, so out of order. A crash in between, a
    /// lost manifest and a repair can then bring an old value back.
    fn delete_tables(&self, groups: &[Vec<u64>]) -> Result<()> {
        let gone = groups.concat();
        if let Some(c) = &self.cache {
            c.erase_files(&gone);
        }
        for group in groups {
            for n in group {
                self.fs.remove(&table_path(&self.dir, *n))?;
            }
            self.fs.sync_dir(&self.dir)?;
        }
        if let Some(m) = self.state().manifest.as_mut() {
            m.tables_deleted(&gone);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Long-lived read pins (slice 048a, P1)

    /// Whether a long-lived pin is live.
    fn long_pins_live(&self) -> bool {
        self.long_pins.load(Ordering::SeqCst) > 0
    }

    /// Registers a long-lived pin. A compaction waiting for the readers of
    /// its inputs is woken, so it stops waiting and defers them. Takes no
    /// lock unless one waits.
    fn pin_long(&self) {
        self.long_pins.fetch_add(1, Ordering::SeqCst);
        if self.compaction_waits.load(Ordering::SeqCst) {
            self.tables.wake_waiters();
        }
    }

    /// Ends a long-lived pin, after its holder let go of its version. No
    /// I/O (Decision 4): if deletions are deferred, the compaction worker
    /// is told to purge (`Threads`); `Inline` and `Manual` purge at their
    /// next background step, flush, compaction or `close`.
    fn unpin_long(&self) {
        self.long_pins.fetch_sub(1, Ordering::SeqCst);
        if self.opts.background == Background::Threads && !self.deferred.is_empty() {
            // Set and signalled under the state lock, which the worker
            // checks it under: no wakeup is lost.
            let st = self.state();
            self.purge_due.store(true, Ordering::Release);
            drop(st);
            self.work.notify_all();
        }
    }

    /// The purge (see "Deleting tables" in `table_cache`): deletes every
    /// deferred compaction's inputs none of whose handles is alive, in the
    /// order of [`Core::delete_tables`]. Nothing on a poisoned store, nor,
    /// unless `closing` (`Db::close`, after the workers stopped), on a
    /// stopping one: the tables stay for the next open. An error is
    /// returned for the caller to poison the store. No lock held.
    fn purge(&self, closing: bool) -> Result<()> {
        if self.deferred.is_empty()
            || self.is_poisoned()
            || (!closing && self.stopping.load(Ordering::Acquire))
        {
            return Ok(());
        }
        let gone = self
            .deferred
            .take_unreferenced(planted_page(PageCanary::PurgeIgnoresWeak));
        if gone.is_empty() {
            return Ok(());
        }
        self.delete_tables(&gone)
    }

    /// Slice 036 (DUR-3): rolls the manifest if the edit just appended left
    /// it due ([`ManifestWriter::roll_due`]): a snapshot of the version just
    /// installed (the one the acknowledged edits build), in a manifest
    /// numbered from `next_file`, which the snapshot records as used. Called
    /// right after each append and its install, with the state lock still
    /// held, so no edit lands between the snapshot and the switch. A
    /// failure poisons the writer, and the step's error poisons the store.
    fn roll_manifest_if_due(&self, st: &mut BgState) -> Result<()> {
        if !st.manifest_mut()?.roll_due(self.opts.max_manifest_bytes) {
            return Ok(());
        }
        let number = alloc_shared(&self.next_file)?;
        let next_file = self.next_file.load(Ordering::Relaxed);
        let levels = self.current.load().version.metas();
        st.manifest_mut()?
            .roll(&self.fs, &self.dir, number, next_file, levels)
    }

    // -----------------------------------------------------------------------
    // Background steps

    fn run_background_once(&self) -> Result<bool> {
        self.check()?;
        // Slice 048a: deletions deferred by long-lived pins now gone. A
        // failure poisons, as a step's does.
        let purged = self.purge(false);
        self.guard(purged)?;
        let job = self.begin_flush(&mut self.state());
        if let Some(job) = job {
            self.run_flush(job)?;
            return Ok(true);
        }
        let mut why = None;
        loop {
            let job = self.begin_compaction(&mut self.state(), Want::Triggered);
            match job {
                Some(Ok(job)) => {
                    let asked = job.asked;
                    match self.run_compaction(job)? {
                        None => return Ok(true),
                        // Slice RD-1: refused at the carry: this call runs
                        // the step that makes room, if one can.
                        Some(e @ Error::OverBudget(_)) => {
                            if asked {
                                why = Some(e);
                            }
                        }
                        Some(e) => return Err(e),
                    }
                }
                // Slice 059b (ruling 8): refused for an isolated table.
                Some(Err(e)) => return Err(e),
                None => return why.map_or(Ok(false), Err),
            }
        }
    }
}

/// A user scan of `sv` at `snapshot` (slice 040): every source of `sv`,
/// newest first (the memtable, the sealed memtables, each L0 table, then
/// one source per deeper level, whose tables are loaded as the source
/// reaches them, slice 029), merged. The tables read through the block
/// cache `pages` and fill it (slice 012 ruling, as RocksDB's
/// `ReadOptions::fill_cache` defaults to true for iterators): a hit
/// verifies nothing, a miss reads ahead, verifies and inserts the group it
/// reaches. With no cache they read their files directly. Either way the
/// read-ahead is adaptive and sized from `limit` (slice 041, ruling R1:
/// the groups `limit` entries span, then doubling up to 64 pages, every
/// read bounded by what the limit still asks for), so a scan reads about
/// what it uses.
fn scan_sv(
    sv: &SuperVersion,
    snapshot: Seq,
    pages: Option<&Pages>,
    start: &[u8],
    end: Option<&[u8]>,
    limit: usize,
) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let mut set = ReadSet::scan(pages, limit);
    let mut levels = sv.version.levels.iter();
    if let Some(l0) = levels.next() {
        for t in l0 {
            set.table(t)?;
        }
    }
    for l in levels.filter(|l| !l.is_empty()) {
        set.level(l);
    }
    let sources = set.sources(std::iter::once(&sv.mem).chain(&sv.imms));
    // Slice 049d (design 05 §5.1, §5.4): the span cursor, only when a
    // range tombstone may exist.
    let mut span = span_cursor(sv, snapshot, false)?;
    iter::scan_spanned(sources, snapshot, start, end, limit, span.as_mut())
}

/// Slice 049d (design 05 §5.4, §5.7): the span cursor of a scan of `sv` at
/// `snapshot`, or `None` when no range tombstone can be met (§5.1: the
/// version and the sealed memtables hold none, and the memtable's flag is
/// clear; the flag is loaded after `snapshot` was). Sources newest first:
/// the memtable lists, then each L0 table's list (L0 tables are read by
/// the scan anyway), then each level with marked tables (lazily, §5.7).
///
/// `owned`: the cursor outlives the call (`DbIter`), so it owns each
/// memtable list's `Arc`; otherwise (a bounded scan) it holds them under
/// `ArcSwapOption` guards and writes no shared count (speed proof, P4).
pub(crate) fn span_cursor(
    sv: &SuperVersion,
    snapshot: Seq,
    owned: bool,
) -> Result<Option<SpanCursor>> {
    if !sv.may_have_range_dels() {
        return Ok(None);
    }
    let mut span = SpanCursor::new(snapshot);
    for mem in std::iter::once(&sv.mem).chain(&sv.imms) {
        if owned {
            if let Some(f) = mem.range_dels() {
                span.mem(MemHeld::Owned(f));
            }
        } else {
            span.mem(MemHeld::Guard(mem.range_dels_guard()));
        }
    }
    let mut levels = sv.version.levels.iter().enumerate();
    if let Some((_, l0)) = levels.next() {
        for t in l0.iter().filter(|t| t.meta.rd.is_some()) {
            if let Some(list) = t.range_dels()? {
                span.table(list);
            }
        }
    }
    for (i, _) in levels {
        span.level(&sv.version, i);
    }
    Ok((!span.is_empty()).then_some(span))
}

/// The most a point read's scratch keeps between reads (slice 040).
const SCRATCH_KEEP: usize = 128 << 10;

thread_local! {
    /// A point read's value scratch (slice 040): `Table2::get_value`
    /// writes the value here, and the read returns a copy of exactly its
    /// length, so a cached hit allocates one buffer, the returned value,
    /// whatever the value's span. Kept per thread, up to [`SCRATCH_KEEP`]
    /// bytes, and not charged to the budget (a per-thread constant, like
    /// a stack).
    static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Runs `f` with the thread's point-read scratch, or a fresh buffer if the
/// scratch is in use.
#[inline]
fn with_scratch<R>(f: impl FnOnce(&mut Vec<u8>) -> R) -> R {
    SCRATCH.with(|s| match s.try_borrow_mut() {
        Ok(mut s) => {
            let r = f(&mut s);
            if s.capacity() > SCRATCH_KEEP {
                *s = Vec::new();
            }
            r
        }
        Err(_) => f(&mut Vec::new()),
    })
}

/// Slice OPT1 (speed item 4): the value a found table version reads as,
/// moved out of `value`, the buffer the table read it (or decoded it)
/// into, which is left empty for the next key: `None` for a tombstone.
#[inline]
fn into_result(kind: ValueKind, value: &mut Vec<u8>) -> Option<Vec<u8>> {
    let v = std::mem::take(value);
    (kind != ValueKind::Tombstone).then_some(v)
}

/// The value a found table version reads as, taken from the scratch `buf`
/// it was read into: `None` for a tombstone; a large value, read into a
/// buffer of its own, is moved out; any other is copied out at its length.
#[inline]
fn found(kind: ValueKind, buf: &mut Vec<u8>) -> Option<Vec<u8>> {
    match kind {
        ValueKind::Tombstone => None,
        ValueKind::Large => Some(std::mem::take(buf)),
        // Slice CD fix round (finding 2): a packed value was decoded into
        // the scratch (exactly the value, never the stored bytes), so it
        // is copied out as a raw one is and the scratch is kept.
        ValueKind::Inline | ValueKind::Run | ValueKind::PackedValue | ValueKind::PackedRun => {
            Some(buf.as_slice().to_vec())
        }
    }
}

/// The newest visible value of `key` at `snapshot`: the single-key path of
/// `Db::get` and `Db::get_at` (slice 020). It walks the memtable, the
/// sealed memtables, L0 newest first, then the one table per deeper level
/// whose bounds hold `key` (a binary search over the level's table
/// bounds), and stops at the first version found. Each table is probed in
/// the G3 steps (slice 040, `LoadedTable::get`): filter, fence, then
/// `get_value_gap` through the block cache `pages`. A cached read
/// allocates nothing but the returned value; a read that misses the cache
/// adds, per page it admits, the page's `Arc` and its cache entry; a large
/// value is read from the file, never cached.
///
/// Slice 025: also returns the seq of the version found (a tombstone's
/// included), 0 if none, which an entry cache fill records; `hash` is
/// `key_hash(key)` if the caller has it.
///
/// Slice 044a: P0 first (the filter blocks of the first [`P0_TABLES`]
/// candidate tables, design 04 §3.1), and one copy: the table writes the
/// value straight into the returned `Vec`, reserved to its length.
///
/// Slice 049d (design 05 §5.1-§5.3): when §5.1's checks say a range
/// tombstone may exist, [`get_one_rd`] answers instead.
fn get_one(
    sv: &SuperVersion,
    snapshot: Seq,
    key: &[u8],
    hash: Option<u64>,
    pages: Option<&Pages>,
) -> Result<(Option<Vec<u8>>, Seq)> {
    if sv.may_have_range_dels() {
        return get_one_rd(sv, snapshot, key, hash, pages);
    }
    for mem in std::iter::once(&sv.mem).chain(&sv.imms) {
        if let Some((seq, kind, value)) = mem.get(key, snapshot) {
            return Ok((visible(kind, value), seq));
        }
    }
    let hash = hash.unwrap_or_else(|| key_hash(key));
    let mut cache = CacheRef::new(pages);
    let mut tables = candidates(sv, key);
    let mut first: [Option<&Arc<TableHandle>>; P0_TABLES] = [None; P0_TABLES];
    if crate::pipeline::point::prefetch_on() {
        for (slot, t) in first.iter_mut().zip(tables.by_ref()) {
            t.prefetch_filter(hash);
            *slot = Some(t);
        }
    }
    let mut value = Vec::new();
    for t in first.into_iter().flatten().chain(tables) {
        if let Some((kind, seq)) = t.get(key, hash, snapshot, &mut cache, &mut value)? {
            return Ok((
                match kind {
                    ValueKind::Tombstone => None,
                    _ => Some(value),
                },
                seq,
            ));
        }
    }
    Ok((None, 0))
}

/// Design 05 §5.2's decision for one source, from its covering sequence
/// `c` at the snapshot (0 if none) and the version it found, if any:
/// `Some((answer, vseq))` ends the get (§4.2's `vseq` table), `None` goes
/// on to the next source.
#[inline]
fn decide<T>(c: Seq, point: Option<(T, Seq)>) -> Option<(Option<T>, Seq)> {
    match point {
        // The canary: the source's own cover is not compared.
        Some((v, p)) if planted_page(PageCanary::NoEarlyStopCompare) => Some((Some(v), p)),
        Some((_, p)) if c > p => Some((None, c)),
        Some((v, p)) => Some((Some(v), p)),
        None if c > 0 => Some((None, c)),
        None => None,
    }
}

/// [`get_one`] when a range tombstone may exist (design 05 §5.2): per
/// source, newest first, the covering sequence `c` at the snapshot is
/// computed before the point lookup (a filter that rejects the key must
/// not skip the source's tombstones), then [`decide`]. A tombstone above
/// every older version (`c > 0` with no version here) stops the get: no
/// older source is read. Candidate tables are chosen by their extended
/// bounds (the manifest's), so a table whose fragments run past its last
/// entry is visited.
fn get_one_rd(
    sv: &SuperVersion,
    snapshot: Seq,
    key: &[u8],
    hash: Option<u64>,
    pages: Option<&Pages>,
) -> Result<(Option<Vec<u8>>, Seq)> {
    for mem in std::iter::once(&sv.mem).chain(&sv.imms) {
        // No shared count is written (speed proof, P4): the list is read
        // under a guard held only for the lookup.
        let c = mem.range_cover(key, snapshot);
        let point = mem
            .get(key, snapshot)
            .map(|(seq, kind, value)| ((kind, value), seq));
        if let Some((ans, vseq)) = decide(c, point) {
            return Ok((ans.and_then(|(kind, value)| visible(kind, value)), vseq));
        }
    }
    let hash = hash.unwrap_or_else(|| key_hash(key));
    let mut cache = CacheRef::new(pages);
    let mut value = Vec::new();
    for t in candidates(sv, key) {
        let r = t.with(|lt| {
            let c = lt
                .table()
                .range_dels()
                .map_or(0, |l| l.cover(key, snapshot));
            let point = lt.get(key, hash, snapshot, &mut cache, &mut value)?;
            // The canary: a source whose filter rejects the key (so its
            // lookup finds nothing) loses its tombstones.
            let c = if point.is_none() && planted_page(PageCanary::CoverAfterFilter) {
                0
            } else {
                c
            };
            Ok(decide(c, point))
        })?;
        if let Some((ans, vseq)) = r {
            let v = match ans {
                Some(ValueKind::Tombstone) | None => None,
                Some(_) => Some(std::mem::take(&mut value)),
            };
            return Ok((v, vseq));
        }
    }
    Ok((None, 0))
}

/// The candidate tables P0 prefetches the filters of before the first
/// probe (slice 044a): the rest are probed without it.
const P0_TABLES: usize = 16;

/// The tables that may hold `key`, newest first: the L0 tables whose bounds
/// hold it, then the one table per deeper level whose bounds do.
fn candidates<'a>(
    sv: &'a SuperVersion,
    key: &'a [u8],
) -> impl Iterator<Item = &'a Arc<TableHandle>> {
    let mut levels = sv.version.levels.iter();
    let l0 = levels.next().map_or(&[][..], Vec::as_slice);
    l0.iter()
        .filter(move |t| in_range(t, key))
        .chain(levels.filter_map(move |level| level_table(level, key)))
}

/// Slice 049d (design 05 §3.2): `cur` (or an empty list) with every range
/// op of `batch` inserted, op `i` at `first + i`. The writer's copy, built
/// before the WAL append; an error writes nothing.
fn range_list(
    cur: Option<&crate::range_del::MemFrags>,
    batch: &WriteBatch,
    first: Seq,
) -> Result<crate::range_del::MemFrags> {
    let empty = crate::range_del::MemFrags::new();
    let mut list: Option<crate::range_del::MemFrags> = None;
    for (i, op) in BatchIter::new(batch.body())?.enumerate() {
        if let BatchOp::Range { start, end } = op? {
            let from = list.as_ref().or(cur).unwrap_or(&empty);
            list = Some(from.insert(start, end, first + i as u64)?);
        }
    }
    Ok(list.unwrap_or(empty))
}

/// Review 1, L1: a range batch's list on the memtable it would land in,
/// built before the WAL append (decision 2), with what it adds to the
/// memtables share.
struct RangeGrowth {
    mem: Arc<Memtable>,
    list: crate::range_del::MemFrags,
    /// `bytes()` growth of the list.
    growth: u64,
    /// The range ops' entry charge (their two bounds as key and value).
    keys: u64,
}

impl RangeGrowth {
    fn measure(mem: &Arc<Memtable>, batch: &WriteBatch, first: Seq) -> Result<RangeGrowth> {
        let cur = mem.range_dels();
        let before = cur.as_ref().map_or(0, |f| f.bytes());
        let list = range_list(cur.as_deref(), batch, first)?;
        let growth = list.bytes().saturating_sub(before);
        let mut keys = 0u64;
        for op in BatchIter::new(batch.body())?.flatten() {
            if let BatchOp::Range { start, end } = op {
                keys = keys
                    .saturating_add(
                        memtable::entry_charge(start.len(), end.map_or(0, <[u8]>::len)) as u64,
                    );
            }
        }
        Ok(RangeGrowth {
            mem: Arc::clone(mem),
            list,
            growth,
            keys,
        })
    }
}

/// The index in `batch` of its last range op (0 if none).
fn last_range_index(batch: &WriteBatch) -> u64 {
    let mut last = 0;
    if let Ok(ops) = BatchIter::new(batch.body()) {
        for (i, op) in ops.enumerate() {
            if let Ok(BatchOp::Range { .. }) = op {
                last = i as u64;
            }
        }
    }
    last
}

/// Kills the entry of every key `batch` writes (design 04 §4.4 step 2).
fn kill_batch(ec: &EntryCache, batch: &WriteBatch) {
    if let Ok(ops) = BatchIter::new(batch.body()) {
        for op in ops.flatten() {
            if let BatchOp::Point { key, .. } = op {
                ec.kill(key_hash(key), key);
            }
        }
    }
}

/// The value a found version reads as: `None` for a tombstone.
#[inline]
fn visible(kind: Kind, value: Vec<u8>) -> Option<Vec<u8>> {
    (kind == Kind::Value).then_some(value)
}

/// The only table of a sorted, non-overlapping level that can hold `key`:
/// the first that does not end before `key`, if it starts at or before it
/// (`bounds::level_find`; slice 049c).
#[inline]
fn level_table<'a>(level: &'a [Arc<TableHandle>], key: &[u8]) -> Option<&'a Arc<TableHandle>> {
    bounds::level_find(level, handle_bounds, key).map(|ti| &level[ti])
}

/// Point lookups of `keys` at `snapshot`, as one batch (`Db::multi_get`):
/// the sources are resolved newest first, each for the keys still
/// unresolved. A tombstone resolves its key to `None`.
///
/// Scratch is O(1) allocations per call (slice 020, requirement 3): besides
/// the result, four buffers sized by `keys.len()` (`pending`, `hashes`,
/// `resolved`, `by_table`), allocated once and reused with `clear()` for
/// every table and level, so none grows, and the thread's value scratch.
/// Slice 040: each table resolves its candidate keys in key order through
/// `LoadedTable::get` (filter, fence, `get_value`) and a [`BatchCache`],
/// which holds the call's last pages: the keys of one page read it once
/// (guardrail G3), with the cache on or off. Candidates go through
/// `by_table`, sorted by table then key, for L0 as for deeper levels.
fn lookup(
    sv: &SuperVersion,
    snapshot: Seq,
    keys: &[&[u8]],
    pages: Option<&Pages>,
) -> Result<Vec<Option<Vec<u8>>>> {
    let n = keys.len();
    let mut out: Vec<Option<Vec<u8>>> = vec![None; n];
    let mut pending: Vec<usize> = (0..n).collect();

    // Slice 049d (design 05 §5.3): with a range tombstone possible, each
    // source's covering sequence per key, before its lookup (`decide`).
    let rd = sv.may_have_range_dels();
    for mem in std::iter::once(&sv.mem).chain(&sv.imms) {
        if pending.is_empty() {
            return Ok(out);
        }
        // A guard, held for this memtable's pass only: no shared count is
        // written (speed proof, P4).
        let frags = rd.then(|| mem.range_dels_guard());
        let frags = frags.as_ref().and_then(|g| g.as_deref());
        pending.retain(|&i| {
            let c = frags.map_or(0, |f| f.cover(keys[i], snapshot));
            let point = mem
                .get(keys[i], snapshot)
                .map(|(seq, kind, value)| ((kind, value), seq));
            match decide(c, point) {
                Some((ans, _)) => {
                    out[i] = ans.and_then(|(kind, value)| visible(kind, value));
                    false
                }
                None => true,
            }
        });
    }
    if pending.is_empty() {
        return Ok(out);
    }

    let hashes: Vec<u64> = keys.iter().map(|k| key_hash(k)).collect();
    let mut resolved = vec![false; n];
    let mut by_table: Vec<(usize, usize)> = Vec::with_capacity(pending.len());
    'probe: {
        let mut batch = Batch {
            keys,
            hashes: &hashes,
            snapshot,
            cache: BatchCache::new(pages),
            out: &mut out,
            resolved: &mut resolved,
            rd,
        };
        // Table, then key: each table's keys in key order.
        let by_key = |a: &(usize, usize), b: &(usize, usize)| {
            a.0.cmp(&b.0).then_with(|| keys[a.1].cmp(keys[b.1]))
        };

        let mut levels = sv.version.levels.iter();
        if let Some(l0) = levels.next() {
            for t in l0 {
                if pending.is_empty() {
                    break 'probe;
                }
                by_table.clear();
                by_table.extend(
                    pending
                        .iter()
                        .filter(|&&i| in_range(t, keys[i]))
                        .map(|&i| (0, i)),
                );
                by_table.sort_unstable_by(by_key);
                batch.probe_table(t, by_table.iter().map(|&(_, i)| i))?;
                pending.retain(|&i| !batch.resolved[i]);
            }
        }
        for level in levels {
            if pending.is_empty() {
                break;
            }
            // Fence search over table bounds: each key's only candidate table.
            by_table.clear();
            by_table.extend(pending.iter().filter_map(|&i| {
                bounds::level_find(level, handle_bounds, keys[i]).map(|ti| (ti, i))
            }));
            by_table.sort_unstable_by(by_key);
            for group in by_table.chunk_by(|a, b| a.0 == b.0) {
                let t = &level[group[0].0];
                batch.probe_table(t, group.iter().map(|&(_, i)| i))?;
            }
            pending.retain(|&i| !batch.resolved[i]);
        }
    }
    Ok(out)
}

fn in_range(t: &TableHandle, key: &[u8]) -> bool {
    TableBounds::of(&t.meta).contains(key)
}

/// The state of one `multi_get` batch that `probe_table` works on: the
/// keys and their hashes, the results and the block cache view. Slice
/// OPT1 (CD review speed item 4): each key's value is read (a packed one
/// decoded) straight into its result, never into a scratch then copied.
struct Batch<'a> {
    keys: &'a [&'a [u8]],
    hashes: &'a [u64],
    snapshot: Seq,
    cache: BatchCache<'a>,
    out: &'a mut [Option<Vec<u8>>],
    resolved: &'a mut [bool],
    /// Slice 049d: a range tombstone may exist (design 05 §5.1): each
    /// table's covering sequence is taken per key (§5.3).
    rd: bool,
}

impl Batch<'_> {
    /// Looks up the keys `cand` (indexes into `keys`) in one table, loaded
    /// once for all of them: per key the filter, the fence, then
    /// `get_value` through the cache (slice 040). A key found (a value or a
    /// tombstone) is marked in `resolved`, and its value written to `out`.
    fn probe_table(
        &mut self,
        t: &Arc<TableHandle>,
        cand: impl Iterator<Item = usize>,
    ) -> Result<()> {
        t.with(|table| self.probe_loaded(table, cand))
    }

    /// [`Batch::probe_table`] on the loaded table.
    fn probe_loaded(
        &mut self,
        table: &LoadedTable,
        cand: impl Iterator<Item = usize>,
    ) -> Result<()> {
        if let Some(frags) = table.table().range_dels().filter(|_| self.rd) {
            return self.probe_loaded_rd(table, frags, cand);
        }
        let mut value = Vec::new();
        for i in cand {
            if let Some((kind, _)) = table.get(
                self.keys[i],
                self.hashes[i],
                self.snapshot,
                &mut self.cache,
                &mut value,
            )? {
                self.out[i] = into_result(kind, &mut value);
                self.resolved[i] = true;
            }
        }
        Ok(())
    }

    /// [`Batch::probe_loaded`] on a table with fragments `frags` (design 05
    /// §5.3): per key, its covering sequence before its lookup, then
    /// [`decide`].
    fn probe_loaded_rd(
        &mut self,
        table: &LoadedTable,
        frags: &crate::range_del::FragList,
        cand: impl Iterator<Item = usize>,
    ) -> Result<()> {
        let mut value = Vec::new();
        for i in cand {
            let c = frags.cover(self.keys[i], self.snapshot);
            let point = table.get(
                self.keys[i],
                self.hashes[i],
                self.snapshot,
                &mut self.cache,
                &mut value,
            )?;
            let c = if point.is_none() && planted_page(PageCanary::CoverAfterFilter) {
                0
            } else {
                c
            };
            match decide(c, point) {
                Some((Some(kind), _)) => {
                    self.out[i] = into_result(kind, &mut value);
                    self.resolved[i] = true;
                }
                Some((None, _)) => {
                    self.out[i] = None;
                    self.resolved[i] = true;
                }
                None => {}
            }
        }
        Ok(())
    }
}

/// Implementer tests for choices the slice left open (see the slice
/// report); the protocols themselves are covered by `tests/engine.rs` and
/// `tests/crash.rs`.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::{SimFs, SimOp};

    const DIR: &str = "/db";

    fn small() -> Options {
        Options {
            memtable_bytes: 2048,
            wal_segment_bytes: 4096,
            block_bytes: 256,
            table_bytes: 2048,
            l0_compaction_trigger: 8,
            level_base_bytes: 1 << 20,
            level_multiplier: 4,
            sync_writes: false,
            ..Options::legacy_runs()
        }
    }

    fn open(fs: &SimFs, opts: Options) -> Result<Db> {
        Db::open(Arc::new(fs.clone()), Path::new(DIR), opts)
    }

    fn put_file(fs: &SimFs, p: &Path, bytes: &[u8]) {
        let mut f = fs.create(p).unwrap();
        f.append(bytes).unwrap();
        f.sync().unwrap();
        fs.sync_dir(p.parent().unwrap()).unwrap();
    }

    fn names(fs: &SimFs, d: &Path) -> Vec<String> {
        fs.list(d).unwrap()
    }

    /// `compact_all`'s extension rule: a table below D moves D down even
    /// when D and below fit D's target (the `below` term; reachable only if
    /// a background compaction runs in the instant between two steps, so
    /// it is checked here on a fixed version), and the bytes term alone
    /// stops at the deepest non-empty level and at `MAX_LEVELS - 1`.
    #[test]
    fn compact_all_moves_down_while_a_level_below_holds_a_table() {
        let fs = SimFs::new();
        let spread = Options {
            level_base_bytes: 2048,
            level_multiplier: 2,
            ..small()
        };
        let db = open(&fs, spread).unwrap();
        for i in 0..400u32 {
            let v = format!("value-{i:04}-{}", "x".repeat(40));
            db.put(format!("k{i:04}").as_bytes(), v.as_bytes()).unwrap();
        }
        db.flush().unwrap();
        db.compact().unwrap();
        db.close().unwrap();

        // Every target huge: only the `below` term can ask for a move.
        let huge = Options {
            level_base_bytes: 1 << 40,
            ..small()
        };
        let db = open(&fs, huge).unwrap();
        let shape = db.shape();
        let levels: Vec<usize> = (1..shape.tables.len())
            .filter(|&l| shape.tables[l] > 0)
            .collect();
        assert!(levels.len() >= 2, "fixture: {shape:?}");
        let (top, last) = (levels[0], levels[levels.len() - 1]);
        assert!(
            db.core.must_move_down(top),
            "a table below L{top}: {shape:?}"
        );
        assert!(
            !db.core.must_move_down(last),
            "nothing below L{last}: {shape:?}"
        );
        assert!(!db.core.must_move_down(MAX_LEVELS - 1));
        db.close().unwrap();
    }

    /// Slice CE review finding 2: in no-dictionary mode the room a carry
    /// refusal is re-checked against (`carry_room`, `carry_room_evicting`)
    /// uses the compaction term the job uses (`reserve_terms_in` of the
    /// store's write mode), not the full term: a refusal the job named
    /// transient must lift once that room is back.
    #[test]
    fn carry_room_uses_the_job_term_of_the_write_mode() {
        use crate::compress::{Codec, WriteMode};
        let mut o = Options {
            block_cache_bytes: 300 << 20,
            background: Background::Manual,
            ..Options::legacy_runs()
        };
        o.compression.codec = Codec::Simdlz;
        let need = |o: &Options, bg: u64| {
            (o.memtable_bytes as u64) * (o.max_imms as u64 + 1)
                + o.block_cache_bytes
                + bg
                + budget::decoder_pool_bytes(o)
                + budget::MIN_METADATA_BYTES
        };
        o.memory_budget = need(&o, budget::background_reserve(&o)) - 1;
        let fs = SimFs::new();
        let db = open(&fs, o.clone()).unwrap();
        assert_eq!(db.compression_mode(), WriteMode::NoDictionary, "fixture");
        let job = budget::reserve_terms_in(&o, WriteMode::NoDictionary).1;
        assert!(
            job < budget::reserve_terms(&o).1,
            "fixture: the no-dictionary term is the smaller"
        );
        let rd = compaction::flush_rd_part(o.memtable_range_del_cap(), DERIVED_RANGE_DEL_MAX);
        let core = &db.core;
        assert_eq!(
            core.carry_room(),
            compaction::carry_room(&core.ledger, job, rd),
            "carry_room: the job's term"
        );
        let want = 1 << 40;
        assert_eq!(
            core.carry_room_evicting(want),
            compaction::carry_room_with(&core.ledger, job, rd, core.tables.idle_bytes(want)),
            "carry_room_evicting: the job's term"
        );
        db.close().unwrap();
    }

    /// Open step 9 and the amendment: stray seals, an unreferenced table,
    /// `CURRENT.tmp` and old manifests are deleted, and every number the
    /// open allocates is above every file that was present (`next_file`).
    #[test]
    fn open_deletes_strays_and_allocates_above_present_files() {
        let fs = SimFs::new();
        let db = open(&fs, small()).unwrap();
        db.put(b"k", b"v").unwrap();
        db.flush().unwrap();
        db.put(b"m", b"w").unwrap();
        db.sync_wal().unwrap();
        drop(db);
        let dir = Path::new(DIR);
        put_file(&fs, &dir.join("wal").join(format!("{:016x}.seal", 3)), b"x");
        put_file(&fs, &table_path(dir, 0x100), b"not a table");
        put_file(&fs, &dir.join(CURRENT_TMP), b"junk");
        put_file(&fs, &dir.join("unrelated"), b"left alone");

        let db = open(&fs, small()).unwrap();
        assert_eq!(db.get(b"k").unwrap(), Some(b"v".to_vec()));
        assert_eq!(db.get(b"m").unwrap(), Some(b"w".to_vec()));
        let top = names(&fs, dir);
        assert!(!top.iter().any(|n| n == CURRENT_TMP), "{top:?}");
        assert!(!top.contains(&format!("{:016x}.gtb", 0x100)), "{top:?}");
        assert!(top.iter().any(|n| n == "unrelated"), "{top:?}");
        let manifests: Vec<u64> = top.iter().filter_map(|n| parse_manifest_name(n)).collect();
        assert_eq!(manifests.len(), 1, "{top:?}");
        assert!(
            manifests[0] > 0x100,
            "manifest {:x} reuses a number",
            manifests[0]
        );
        let wal = names(&fs, &dir.join(WAL_DIR));
        assert!(wal.iter().all(|n| n.ends_with(".log")), "{wal:?}");
        let newest = wal.iter().filter_map(|n| parse_log_name(n)).max().unwrap();
        assert!(newest > 0x100, "segment {newest:x} reuses a number");
    }

    /// A manifest whose WAL floor segment is gone cannot be recovered: the
    /// writes after the last flush are lost. Open fails and deletes
    /// nothing.
    #[test]
    fn missing_wal_floor_segment_is_corruption() {
        let fs = SimFs::new();
        let db = open(&fs, small()).unwrap();
        db.put(b"k", b"v").unwrap();
        db.flush().unwrap();
        drop(db);
        let wal_dir = Path::new(DIR).join(WAL_DIR);
        for n in names(&fs, &wal_dir) {
            fs.remove(&wal_dir.join(n)).unwrap();
        }
        fs.sync_dir(&wal_dir).unwrap();
        let before = names(&fs, Path::new(DIR));
        let r = open(&fs, small());
        assert!(matches!(r, Err(Error::Corruption(_))), "{:?}", r.err());
        assert_eq!(names(&fs, Path::new(DIR)), before);
    }

    /// Slice 032 follow-up (ruling 7 below the tail): a WAL segment below
    /// the manifest's floor whose header is bad but which holds a record is
    /// damaged, not garbage. With `paranoid_checks` a read-write and a
    /// read-only open refuse it with `Corruption` and change nothing;
    /// without, the open copies it into `lost/` byte for byte, reports it in
    /// `damaged_wal` and `lost_files`, and removes it from `wal/`. The same
    /// segment with its valid header is garbage, deleted with nothing kept.
    #[test]
    fn a_damaged_segment_below_the_floor_is_kept_not_deleted() {
        let dir = Path::new(DIR);
        let wal_dir = dir.join(WAL_DIR);
        let base = SimFs::new();
        let db = open(&base, small()).unwrap();
        db.put(b"k", b"v").unwrap();
        db.sync_wal().unwrap();
        let src = names(&base, &wal_dir)
            .iter()
            .filter_map(|n| parse_log_name(n))
            .max()
            .unwrap();
        let good = base.read_all(&wal::segment_path(dir, src)).unwrap();
        db.flush().unwrap();
        db.put(b"m", b"w").unwrap();
        db.close().unwrap();
        let shared: Arc<dyn Fs> = Arc::new(base.clone());
        let floor = manifest::recover(&shared, dir).unwrap().log_number;
        assert!(src < floor, "fixture: segment {src} below floor {floor}");
        assert!(
            !base.exists(&wal::segment_path(dir, src)),
            "fixture: the flush deleted segment {src}"
        );
        let mut bad = good.clone();
        bad[0x10] ^= 1;
        let with = |bytes: &[u8]| {
            let fs = base.fork();
            put_file(&fs, &wal::segment_path(dir, src), bytes);
            fs
        };
        let tree = |fs: &SimFs| {
            let mut v = Vec::new();
            for d in [dir.to_path_buf(), wal_dir.clone(), dir.join(LOST_DIR)] {
                for n in fs.list(&d).unwrap_or_default() {
                    let b = fs.read_all(&d.join(&n)).unwrap_or_default();
                    v.push((d.join(n), b));
                }
            }
            v.sort();
            v
        };

        // Paranoid: refused, read-write and read-only, with nothing changed.
        let fs = with(&bad);
        let before = tree(&fs);
        let r = open(&fs, small());
        assert!(matches!(r, Err(Error::Corruption(_))), "{:?}", r.err());
        let r = open(
            &fs,
            Options {
                read_only: true,
                ..small()
            },
        );
        assert!(matches!(r, Err(Error::Corruption(_))), "{:?}", r.err());
        assert!(tree(&fs) == before, "a refused open changed the store");

        // Not paranoid: kept in lost/, reported, gone from wal/.
        let fs = with(&bad);
        let lax = Options {
            paranoid_checks: false,
            ..small()
        };
        let db = open(&fs, lax).unwrap();
        assert_eq!(db.get(b"k").unwrap(), Some(b"v".to_vec()));
        assert_eq!(db.get(b"m").unwrap(), Some(b"w".to_vec()));
        let lost = dir.join(LOST_DIR);
        let kept: Vec<String> = names(&fs, &lost)
            .into_iter()
            .filter(|n| fs.read_all(&lost.join(n)).unwrap() == bad)
            .collect();
        assert_eq!(kept.len(), 1, "lost/ = {:?}", names(&fs, &lost));
        let rep = db.recovery_report();
        assert_eq!(rep.damaged_wal, kept, "{rep:?}");
        assert!(rep.lost_files.contains(&kept[0]), "{rep:?}");
        assert!(!fs.exists(&wal::segment_path(dir, src)));
        assert!(!fs.exists(&dir.join(LOST_TMP)));
        db.close().unwrap();
        let db = open(&fs, small()).unwrap();
        assert!(db.lost_files().is_empty(), "nothing set aside twice");
        drop(db);

        // A valid header below the floor: garbage.
        let fs = with(&good);
        let db = open(&fs, small()).unwrap();
        assert!(db.recovery_report().damaged_wal.is_empty());
        assert!(!fs.exists(&wal::segment_path(dir, src)));
        assert!(fs.list(&lost).unwrap_or_default().is_empty());
    }

    /// Seq bounds (amendment): a write whose last op would pass `MAX_SEQ`
    /// is `InvalidArgument` and does not poison; one that ends exactly at
    /// `MAX_SEQ` is accepted.
    #[test]
    fn writes_past_max_seq_are_invalid_and_do_not_poison() {
        let fs = SimFs::new();
        let dir = Path::new(DIR);
        fs.create_dir_all(&dir.join(WAL_DIR)).unwrap();
        let state = VersionState {
            levels: Vec::new(),
            log_number: 0,
            next_file: 2,
            last_seq: MAX_SEQ - 2,
            identity: manifest::Identity::default(),
        };
        drop(
            ManifestWriter::create(&(Arc::new(fs.clone()) as Arc<dyn Fs>), dir, 1, &state).unwrap(),
        );
        // Slice 030 (F2): a manifest with `last_seq > 0` needs a WAL segment
        // that covers the floor (or a table holding `last_seq`); an empty
        // one continues the log at `last_seq + 1`.
        drop(
            WalWriter::create(
                &(Arc::new(fs.clone()) as Arc<dyn Fs>),
                dir,
                2,
                0,
                0,
                MAX_SEQ - 1,
            )
            .unwrap(),
        );

        let db = open(&fs, small()).unwrap();
        let mut three = WriteBatch::new();
        three.put(b"a", b"1").put(b"b", b"2").put(b"c", b"3");
        let r = db.write(&three, true);
        assert!(matches!(r, Err(Error::InvalidArgument(_))), "{r:?}");
        let mut two = WriteBatch::new();
        two.put(b"a", b"1").put(b"b", b"2");
        assert_eq!(db.write(&two, true).unwrap(), MAX_SEQ);
        let r = db.put(b"c", b"3");
        assert!(matches!(r, Err(Error::InvalidArgument(_))), "{r:?}");
        db.flush().unwrap();
        assert_eq!(db.get(b"b").unwrap(), Some(b"2".to_vec()));
        drop(db);
        let db = open(&fs, small()).unwrap();
        assert_eq!(db.get(b"a").unwrap(), Some(b"1".to_vec()));
        assert!(matches!(db.put(b"c", b"3"), Err(Error::InvalidArgument(_))));
    }

    /// The shared file-number counter (slice 018) hands out each number
    /// once, and past the last one, `NUMBER_LIMIT - 2` (slice FMT-D), reports
    /// an error instead of wrapping to reuse numbers.
    #[test]
    fn shared_file_numbers_are_unique_and_never_wrap() {
        let next = AtomicU64::new(7);
        assert_eq!(alloc_shared(&next).unwrap(), 7);
        assert_eq!(alloc_shared(&next).unwrap(), 8);
        assert_eq!(next.load(Ordering::Relaxed), 9);
        let next = AtomicU64::new(NUMBER_LIMIT - 2);
        assert_eq!(alloc_shared(&next).unwrap(), NUMBER_LIMIT - 2);
        assert!(matches!(alloc_shared(&next), Err(Error::Corruption(_))));
        assert_eq!(next.load(Ordering::Relaxed), NUMBER_LIMIT - 1);

        let next = Arc::new(AtomicU64::new(1));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let next = Arc::clone(&next);
                std::thread::spawn(move || {
                    (0..1000)
                        .map(|_| alloc_shared(&next).unwrap())
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut all: Vec<u64> = handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect();
        all.sort_unstable();
        assert_eq!(all, (1..=4000).collect::<Vec<u64>>());
    }

    /// An empty batch is `InvalidArgument` and does not poison.
    #[test]
    fn empty_batch_is_invalid_argument() {
        let fs = SimFs::new();
        let db = open(&fs, small()).unwrap();
        let r = db.write(&WriteBatch::new(), true);
        assert!(matches!(r, Err(Error::InvalidArgument(_))), "{r:?}");
        assert_eq!(db.put(b"k", b"v").unwrap(), 1);
    }

    /// Options that would make triggered compaction loop are rejected.
    #[test]
    fn degenerate_options_are_invalid_arguments() {
        let fs = SimFs::new();
        for opts in [
            Options {
                l0_compaction_trigger: 0,
                ..small()
            },
            Options {
                level_multiplier: 0,
                ..small()
            },
        ] {
            let r = open(&fs, opts);
            assert!(matches!(r, Err(Error::InvalidArgument(_))), "{:?}", r.err());
        }
    }

    /// Slice 029, ruling 8: `max_open_files` below 4 is `InvalidArgument`
    /// at open, writes nothing, and 4 opens.
    #[test]
    fn max_open_files_below_four_is_invalid_argument() {
        let fs = SimFs::new();
        for n in 0..4 {
            let r = open(
                &fs,
                Options {
                    max_open_files: Some(n),
                    ..small()
                },
            );
            assert!(
                matches!(r, Err(Error::InvalidArgument(_))),
                "max_open_files {n}: {:?}",
                r.err()
            );
            assert!(
                fs.list(Path::new(DIR)).unwrap_or_default().is_empty(),
                "max_open_files {n} wrote files"
            );
        }
        let db = open(
            &fs,
            Options {
                max_open_files: Some(4),
                ..small()
            },
        )
        .unwrap();
        assert_eq!(db.table_cache_stats().max_open_files, 4);
    }

    /// The payload length of table `number`'s index block, from its footer
    /// (`table.rs`: `index_len` at 0x28 of the last 64 bytes).
    /// The bound `MAX_BATCH_BYTES` relies on, measured: one batch flushed
    /// alone gives at most `INDEX_BYTES_PER_BATCH_BYTE` index bytes per
    /// encoded batch byte, and no more index bytes than the memtable's
    /// `approximate_bytes`.
    ///
    /// Slice 040: the table is v2, and what it keeps resident (filter and
    /// index pages, index level 0, the fence: `Table2::resident_bytes`)
    /// stands for v1's index. Its index has one entry per group, not per
    /// entry, so the v1 worst case (one entry per block, above 6x) no
    /// longer exists and the factor is loose: the tightness check is gone.
    /// A batch of 4096 ops amortizes the page rounding of the resident
    /// pages (a batch of a few hundred bytes still takes whole pages).
    #[test]
    fn index_bytes_per_batch_byte_is_at_most_the_claimed_factor() {
        const OPS: usize = 4096;
        type Shape = (&'static str, fn(&mut WriteBatch, usize));
        let shapes: [Shape; 7] = [
            ("delete of the empty key", |b, _| {
                b.delete(b"");
            }),
            ("put of the empty key and value", |b, _| {
                b.put(b"", b"");
            }),
            ("delete of distinct 1-byte keys", |b, i| {
                b.delete(&[i as u8]);
            }),
            ("delete of 127-byte keys", |b, i| {
                b.delete(&[i as u8; 127]);
            }),
            ("delete of 128-byte keys", |b, i| {
                b.delete(&[i as u8; 128]);
            }),
            // Slice 033: keys are at most 1 KiB (API-12), so the largest
            // key shape is a 1 KiB key (was 16 KiB).
            ("put of 1 KiB keys", |b, i| {
                b.put(&vec![i as u8; 1 << 10], b"");
            }),
            ("put of 1-byte keys and values", |b, i| {
                b.put(&[i as u8], &[0]);
            }),
        ];
        let mut worst = 0f64;
        for (name, add) in shapes {
            let fs = SimFs::new();
            let opts = Options {
                memtable_bytes: 1 << 30,
                block_bytes: 0,
                // Slice 028: room for three 1 GiB memtables.
                memory_budget: 1 << 40,
                ..small()
            };
            let db = open(&fs, opts).unwrap();
            // Since slice 022 a flush drops versions shadowed for every
            // reader; a snapshot taken before the batch keeps all `OPS`, the
            // worst case the bound must cover.
            let snap = db.snapshot();
            let mut batch = WriteBatch::new();
            for i in 0..OPS {
                add(&mut batch, i);
            }
            db.write(&batch, false).unwrap();
            let mem_bytes = db.pin().0.mem.approximate_bytes() as u64;
            db.flush().unwrap();
            drop(snap);
            let sv = db.pin().0;
            assert_eq!(sv.version.levels[0].len(), 1, "{name}");
            let t = &sv.version.levels[0][0];
            assert_eq!(t.meta.entries, OPS as u64, "{name}");
            let index = t.table().unwrap().table().resident_bytes();
            let batch_bytes = batch.encoded_len() as u64;
            assert!(
                index <= INDEX_BYTES_PER_BATCH_BYTE * batch_bytes,
                "{name}: index {index} B for a {batch_bytes} B batch, above \
                 {INDEX_BYTES_PER_BATCH_BYTE}x"
            );
            assert!(
                index <= mem_bytes,
                "{name}: index {index} B above the memtable's estimate {mem_bytes} B"
            );
            worst = worst.max(index as f64 / batch_bytes as f64);
        }
        eprintln!("worst measured ratio {worst}");
    }

    /// Slice 040, ruling 2: two builds of the same entries under another
    /// file number and nonce differ only in the bytes `Mask::Table` leaves
    /// out (each page's object id and checksum, the footer's object id and
    /// nonce), so `lost/` finds them equal; a changed entry, or the
    /// unmasked compare, does not. Tables of several pages, one value large.
    #[test]
    fn lost_compare_masks_exactly_the_v2_identity_bytes() {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        let dir = Path::new("/m");
        fs.create_dir_all(dir).unwrap();
        let ledger = Arc::new(Ledger::new(Limits::of(&Options::legacy_runs()).unwrap()));
        let id = manifest::Identity {
            store_uuid: [7; 16],
            origin_shard: 1,
            writer_epoch: 0,
        };
        let write = |n: u64, odd: &[u8]| {
            let mut b =
                Output::create(&fs, dir, n, &id, Table2Options::default(), &ledger, None).unwrap();
            for i in 0..3000u32 {
                let k = format!("key{i:06}").into_bytes();
                let v: Vec<u8> = if i == 1500 {
                    odd.to_vec()
                } else {
                    format!("value{i}").into_bytes()
                };
                b.add(&k, u64::from(i) + 1, Kind::Value, &v, true).unwrap();
            }
            b.finish().unwrap()
        };
        let big = vec![0xAB; 70_000];
        let (a, b) = (write(10, &big), write(11, &big));
        let mut other = big.clone();
        other[100] ^= 1;
        let c = write(12, &other);
        assert_ne!(a.nonce, b.nonce, "fixture: one nonce per table");
        assert_eq!((b.size, c.size), (a.size, a.size), "fixture: same layout");
        assert!(a.size >= 4 * TABLE_PAGE, "fixture: {} bytes", a.size);
        let open = |n| fs.open(&table_path(dir, n)).unwrap();
        let (fa, fb, fc) = (open(10), open(11), open(12));
        assert!(same_bytes(&*fa, &*fb, a.size, Mask::Table, &ledger).unwrap());
        assert!(!same_bytes(&*fa, &*fb, a.size, Mask::None, &ledger).unwrap());
        assert!(!same_bytes(&*fa, &*fc, a.size, Mask::Table, &ledger).unwrap());
        // The masked bytes are exactly the identity: a byte flipped just
        // outside them in every page (here the page's byte before the
        // object id) is a difference.
        let mut bytes = fs.read_all(&table_path(dir, 11)).unwrap();
        bytes[PAGE_OBJECT_ID.start - 1] ^= 1;
        let mut w = fs.create(&table_path(dir, 13)).unwrap();
        w.append(&bytes).unwrap();
        w.sync().unwrap();
        drop(w);
        let fd = open(13);
        assert!(!same_bytes(&*fa, &*fd, a.size, Mask::Table, &ledger).unwrap());
        assert_eq!(ledger.live().1, 0, "the compare buffers are released");
    }

    /// Slice 040 review (L2): run pages and large segment pages carry no
    /// trailer; their bytes at `0xFE8..0x1000` are value bytes. A byte
    /// flipped there is a difference (masking it could delete distinct
    /// unreferenced data), while the same table under another identity
    /// still compares the same.
    #[test]
    fn lost_compare_does_not_mask_value_pages_trailer_bytes() {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        let dir = Path::new("/m");
        fs.create_dir_all(dir).unwrap();
        let ledger = Arc::new(Ledger::new(Limits::of(&Options::legacy_runs()).unwrap()));
        let id = manifest::Identity {
            store_uuid: [7; 16],
            origin_shard: 1,
            writer_epoch: 0,
        };
        // Pseudo-random value bytes, so no page is all one byte.
        let bytes = |seed: u32, n: usize| -> Vec<u8> {
            let mut x = u64::from(seed).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x as u8
                })
                .collect()
        };
        let write = |n: u64| {
            let mut b =
                Output::create(&fs, dir, n, &id, Table2Options::default(), &ledger, None).unwrap();
            for i in 0..200u32 {
                let k = format!("key{i:06}").into_bytes();
                // Run values, and one large value.
                let len = if i == 100 { 70_000 } else { 5_000 };
                b.add(&k, u64::from(i) + 1, Kind::Value, &bytes(i, len), true)
                    .unwrap();
            }
            b.finish().unwrap()
        };
        let (a, b) = (write(10), write(11));
        assert_eq!(a.size, b.size, "fixture: same layout");
        let raw = fs.read_all(&table_path(dir, 11)).unwrap();
        let page = TABLE_PAGE as usize;
        let footer = &raw[raw.len() - page..];
        let le32 = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let le16 = |b: &[u8], at: usize| u16::from_le_bytes(b[at..at + 2].try_into().unwrap());
        // A run page: the page after the first key page with a run
        // (`run_pages` at 0x16 of a key page).
        let (group_pages, large_first, large_pages) =
            (le32(footer, 0x38), le32(footer, 0x3C), le32(footer, 0x40));
        let mut kp = 0usize;
        let run_page = loop {
            assert!((kp as u32) < group_pages, "fixture: a key page with a run");
            let run = usize::from(le16(&raw[kp * page..], 0x16));
            if run > 0 {
                break kp + 1;
            }
            kp += 1;
        };
        // A large segment page: the large region's last (its directory
        // pages come first).
        assert!(large_pages >= 2, "fixture: a large value");
        let segment_page = (large_first + large_pages - 1) as usize;
        let open = |n| fs.open(&table_path(dir, n)).unwrap();
        let fa = open(10);
        assert!(
            same_bytes(&*fa, &*open(11), a.size, Mask::Table, &ledger).unwrap(),
            "the same table under another identity"
        );
        let mut wrong = Vec::new();
        for (what, p) in [("run page", run_page), ("large segment page", segment_page)] {
            for off in 0xFE8..0x1000 {
                let mut flipped = raw.clone();
                flipped[p * page + off] ^= 0x5A;
                let n = 13 + (p * page + off) as u64;
                let mut w = fs.create(&table_path(dir, n)).unwrap();
                w.append(&flipped).unwrap();
                w.sync().unwrap();
                drop(w);
                if same_bytes(&*fa, &*open(n), a.size, Mask::Table, &ledger).unwrap() {
                    wrong.push(format!("{what} {p}, byte {off:#x}: compared the same"));
                }
                fs.remove(&table_path(dir, n)).unwrap();
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// The entries of every table, in order, as (key, seq, kind).
    fn entries(db: &Db) -> Vec<Vec<(Vec<u8>, Seq, Kind)>> {
        let sv = db.pin().0;
        sv.version
            .levels
            .iter()
            .flatten()
            .map(|t| {
                let t = t.table().unwrap();
                let mut it = t.table().iter();
                let mut out = Vec::new();
                while let Some(e) = it.next().unwrap() {
                    out.push((e.key.to_vec(), e.seq, table_cache::kind_of(e.kind)));
                }
                out
            })
            .collect()
    }

    /// The drop rules do drop: with no snapshot, compaction into the bottom
    /// level keeps one version per key and no tombstone; with a snapshot,
    /// the version it sees survives, and so does a tombstone over it.
    #[test]
    fn compaction_drops_shadowed_versions_and_bottom_tombstones() {
        let fs = SimFs::new();
        let db = open(&fs, small()).unwrap();
        db.put(b"a", b"1").unwrap(); // 1
        db.put(b"a", b"2").unwrap(); // 2
        db.put(b"b", b"1").unwrap(); // 3
        db.flush().unwrap();
        db.delete(b"b").unwrap(); // 4
        db.put(b"c", b"1").unwrap(); // 5
        db.flush().unwrap();
        db.compact().unwrap();
        let all: Vec<_> = entries(&db).concat();
        assert_eq!(
            all,
            vec![
                (b"a".to_vec(), 2, Kind::Value),
                (b"c".to_vec(), 5, Kind::Value)
            ]
        );

        let snap = db.snapshot(); // sees a@2, c@5
        db.put(b"a", b"3").unwrap(); // 6
        db.delete(b"c").unwrap(); // 7
        db.flush().unwrap();
        db.compact().unwrap();
        let all: Vec<_> = entries(&db).concat();
        assert_eq!(
            all,
            vec![
                (b"a".to_vec(), 6, Kind::Value),
                (b"a".to_vec(), 2, Kind::Value),
                (b"c".to_vec(), 7, Kind::Tombstone),
                (b"c".to_vec(), 5, Kind::Value),
            ]
        );
        assert_eq!(db.get_at(&snap, b"c").unwrap(), Some(b"1".to_vec()));
        drop(snap);
        db.compact().unwrap(); // L0 is empty: nothing is due, nothing changes
        // L0 spans the L1 table's keys, so the L1 table is an input.
        db.put(b"\x00", b"1").unwrap(); // 8
        db.put(b"z", b"1").unwrap(); // 9
        db.flush().unwrap();
        db.compact().unwrap();
        let all: Vec<_> = entries(&db).concat();
        assert_eq!(
            all,
            vec![
                (b"\x00".to_vec(), 8, Kind::Value),
                (b"a".to_vec(), 6, Kind::Value),
                (b"z".to_vec(), 9, Kind::Value)
            ]
        );
    }

    /// Slice 028: a flush builds its filter from the memtable's key hashes
    /// at the end (`write_l0`, `Memtable::for_each_key_hash`) instead of a
    /// list kept while writing. The table's bytes must be exactly those of
    /// a builder that keeps the list: same entries, same filter. Several
    /// versions per key, tombstones, and a drop rule that drops some.
    /// Slice 040: the builder is `Table2Builder`, under the identity the
    /// flush gave its table, and the manifest record is the footer's.
    #[test]
    fn a_flush_writes_the_bytes_of_a_builder_that_keeps_its_hashes() {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        let ledger = Arc::new(Ledger::new(Limits::of(&Options::legacy_runs()).unwrap()));
        let mem = Memtable::charged(Arc::clone(&ledger));
        let mut seq = 0;
        for round in 0..5u64 {
            for i in 0..3000u64 {
                if (i + round) % 3 != 0 {
                    continue;
                }
                seq += 1;
                let k = format!("key{:06}", i * 7919 % 3001).into_bytes();
                if (i + round) % 11 == 0 {
                    mem.insert(&k, seq, Kind::Tombstone, b"");
                } else {
                    mem.insert(&k, seq, Kind::Value, format!("v{seq}").as_bytes());
                }
            }
        }
        let opts = Options::legacy_runs().table_options();
        let tables = TableCache::new(
            Arc::clone(&fs),
            PathBuf::from("/a"),
            None,
            Arc::clone(&ledger),
            64,
        );
        for oldest in [0, seq / 2, seq] {
            let (a, b) = (Path::new("/a"), Path::new("/b"));
            fs.create_dir_all(a).unwrap();
            fs.create_dir_all(b).unwrap();
            let out = TableOut {
                fs: &fs,
                dir: a,
                table_opts: opts,
                tables: &tables,
                identity: manifest::Identity {
                    store_uuid: [0x39; 16],
                    origin_shard: 3,
                    writer_epoch: 0,
                },
                encode: None,
            };
            let n = 7 + oldest;
            let handle = write_l0(&out, &mem, n, oldest).unwrap();
            let id = table_cache::identity(&handle.meta);
            let sink = crate::table2::FileSink::create(&fs, &table_path(b, n)).unwrap();
            let mut builder = crate::table2::Table2Builder::new(sink, opts, id).unwrap();
            let mut rule = DropRule::new(oldest, false);
            let mut prev: Option<Vec<u8>> = None;
            for (key, seq, kind, value) in mem.iter() {
                if prev.as_deref() != Some(key.as_slice()) {
                    rule.next_key();
                }
                if rule.keep(seq, kind) {
                    builder.add(&key, seq, kind, &value).unwrap();
                }
                prev = Some(key);
            }
            let (_, meta) = builder.finish().unwrap();
            // Slice 039: the table's origin is the store's; its nonce is
            // its own `Fs::nonce` draw (checked in `tests/g3b_roll.rs`).
            let f = meta.footer;
            assert_eq!(
                TableMeta {
                    number: n,
                    size: u64::from(meta.pages) * 4096,
                    smallest: f.smallest,
                    largest: f.largest,
                    min_seq: f.min_seq,
                    max_seq: f.max_seq,
                    entries: f.entries,
                    nonce: handle.meta.nonce,
                    store_uuid: out.identity.store_uuid,
                    origin_shard: out.identity.origin_shard,
                    rd: None,
                },
                handle.meta,
                "oldest {oldest}"
            );
            assert_eq!(
                fs.read_all(&table_path(a, n)).unwrap(),
                fs.read_all(&table_path(b, n)).unwrap(),
                "oldest {oldest}: the flushed table's bytes"
            );
            // Charged while it lives, released when it goes.
            let charged = ledger.live().2;
            assert_eq!(charged, handle.table().unwrap().metadata_bytes() as u64);
            drop(handle);
            assert_eq!(ledger.live(), (mem.approximate_bytes() as u64, 0, 0));
        }
    }

    /// Slice 028: the memtables share's live bytes count a memtable from
    /// its first insert until it is dropped, and a writer waiting for room
    /// wakes when one is dropped.
    #[test]
    fn a_memtable_counts_until_dropped_and_its_drop_wakes_a_waiter() {
        let o = Options {
            memtable_bytes: 1 << 20,
            ..Options::legacy_runs()
        };
        let ledger = Arc::new(Ledger::new(Limits::of(&o).unwrap()));
        let share = ledger.limits.memtables;
        let m = Memtable::charged(Arc::clone(&ledger));
        m.insert(b"k", 1, Kind::Value, &vec![0u8; (share / 2) as usize]);
        let live = ledger.memtables();
        assert_eq!(live, m.approximate_bytes() as u64);
        assert!(!ledger.memtables_over(share - live));
        assert!(ledger.memtables_over(share - live + 1));
        let waiter = {
            let ledger = Arc::clone(&ledger);
            thread::spawn(move || ledger.wait_for_memtables(share, || false))
        };
        thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            !waiter.is_finished(),
            "the waiter must wait while the memtable lives"
        );
        drop(m);
        waiter.join().unwrap().unwrap();
        assert_eq!(ledger.memtables(), 0);
        // With no memtable bytes live, even a write over the whole share
        // goes in (alone).
        assert!(!ledger.memtables_over(share * 2));
    }

    /// Review round 2, L2: while the replay holds a segment's raw bytes,
    /// they count in the memtables share (`Held`), so that the segment-end
    /// check sees them; they are released once the segment is let go, and
    /// whatever is held is released if the replay is dropped.
    #[test]
    fn replay_charges_the_segment_it_holds_to_the_memtables() {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        let dir = Path::new("/db");
        let o = Options {
            wal_segment_bytes: 4 << 10,
            background: Background::Manual,
            ..Options::legacy_runs()
        };
        // A store whose UUID is 0, and so its WAL key (slice FMT-W): the
        // key `find_chain` reads a log with when it is given none.
        fs.create_dir_all(&dir.join(WAL_DIR)).unwrap();
        let state = VersionState {
            next_file: 2,
            ..VersionState::default()
        };
        drop(ManifestWriter::create(&fs, dir, 1, &state).unwrap());
        {
            let db = Db::open(Arc::clone(&fs), dir, o.clone()).unwrap();
            for i in 0..400u32 {
                db.put(format!("key{i:05}").as_bytes(), &[1u8; 40]).unwrap();
            }
            db.close().unwrap();
        }
        let ledger = Arc::new(Ledger::new(Limits::of(&o).unwrap()));
        let floor = manifest::recover(&fs, dir).unwrap().log_number;
        let mut chain = wal::find_chain(&fs, dir, floor).unwrap();
        assert!(chain.chain.len() >= 3, "fixture: {:?}", chain.chain);
        let mut next_file = 1 << 20;
        let tables = TableCache::new(
            Arc::clone(&fs),
            dir.to_path_buf(),
            None,
            Arc::clone(&ledger),
            64,
        );
        let mut replay = Replay {
            out: TableOut {
                fs: &fs,
                dir,
                table_opts: Table2Options::default(),
                tables: &tables,
                identity: manifest::Identity::default(),
                encode: None,
            },
            cur: Memtable::charged(Arc::clone(&ledger)),
            held: Held::new(&ledger, &Arc::new(AtomicU64::new(0))),
            flushed: Vec::new(),
            floor,
            next_file: &mut next_file,
            read_only: false,
            rd_cap: Options::legacy_runs().memtable_range_del_cap(),
        };
        let mut held = 0u64;
        let mut while_held = 0;
        chain
            .replay(|ev| {
                if let wal::ReplayEvent::Held(b) = &ev {
                    held = *b;
                }
                replay.event(ev)?;
                let want = replay.cur.approximate_bytes() as u64 + held;
                assert_eq!(ledger.memtables(), want, "held {held} B");
                if held > 0 {
                    while_held += 1;
                }
                Ok(())
            })
            .unwrap();
        assert!(
            while_held > 400,
            "fixture: {while_held} events with a segment held"
        );
        assert_eq!(held, 0);
        assert_eq!(ledger.memtables(), replay.cur.approximate_bytes() as u64);
        // A replay dropped while it holds a segment releases it too.
        replay.event(wal::ReplayEvent::Held(4096)).unwrap();
        drop(replay);
        assert_eq!(ledger.memtables(), 0);
    }

    /// Review round 2, L3: a write borrows only the metadata share's
    /// unused bytes. With metadata 1 MiB short of its share, a batch whose
    /// charge is above the memtables share plus that 1 MiB (but well below
    /// the share plus the whole metadata share) is refused before the WAL;
    /// a small batch still goes in.
    #[test]
    fn a_batch_borrows_only_the_unused_metadata_share() {
        let sim = SimFs::new();
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        let dir = Path::new("/db");
        let db = Db::open(Arc::clone(&fs), dir, Options::legacy_runs()).unwrap();
        let ledger = Arc::clone(&db.core.ledger);
        let (memtables, metadata) = (ledger.limits.memtables, ledger.limits.metadata);
        let live = ledger.live().2;
        let fill =
            budget::Charge::new(&ledger, budget::Kind::Metadata, metadata - live - (1 << 20));
        // Slice 033 (maintainer ruling): a batch holds at most 2^20 ops
        // (`wal::MAX_OPS`), so the deletes are of the shortest key, at most
        // 1 KiB, that keeps their count within it; the body stays under
        // `max_batch_bytes`, and the write still reaches the budget check.
        let target = memtables + (2 << 20);
        let key_len = (0..=crate::key::MAX_KEY_LEN)
            .find(|&l| target / memtable::entry_charge(l, 0) as u64 <= u64::from(wal::MAX_OPS))
            .expect("fixture: a key length that keeps the ops within the limit");
        let per = memtable::entry_charge(key_len, 0) as u64;
        let n = target / per;
        assert!(
            n * per < memtables + metadata / 2,
            "fixture: within the old limit"
        );
        let key = vec![0u8; key_len];
        let mut b = WriteBatch::new();
        for _ in 0..n {
            b.delete(&key);
        }
        assert!(
            b.encoded_len() <= Options::legacy_runs().max_batch_bytes,
            "fixture: a body of {} B within max_batch_bytes",
            b.encoded_len()
        );
        let wal_bytes = || -> u64 {
            let wal = dir.join(WAL_DIR);
            fs.list(&wal)
                .unwrap()
                .iter()
                .map(|f| fs.read_all(&wal.join(f)).unwrap().len() as u64)
                .sum()
        };
        let before = wal_bytes();
        match db.write(&b, false) {
            Err(Error::InvalidArgument(msg)) => assert!(msg.contains("unused"), "{msg}"),
            other => panic!("a batch past the unused metadata was not refused: {other:?}"),
        }
        assert_eq!(wal_bytes(), before);
        drop(b);
        db.put(b"k", b"v").unwrap();
        assert_eq!(db.get(b"k").unwrap(), Some(b"v".to_vec()));
        drop(fill);
    }

    /// Slice 031 (the 032 lows, added by the implementer): the `CURRENT`
    /// read-back after a failed rename onto `CURRENT` reads at most the new
    /// manifest's name and a newline, charged to the background share of
    /// the attempt's ledger, and releases it; a `CURRENT` that names
    /// another manifest leaves the attempt uncommitted, so its files go.
    #[test]
    fn current_read_back_is_bounded_and_charged() {
        let sim = SimFs::new();
        let dir = Path::new(DIR);
        sim.create_dir_all(dir).unwrap();
        // An old CURRENT, longer than the read-back reads.
        let old = format!("MANIFEST-{:016x}\n{}", 1, "x".repeat(4096));
        put_file(&sim, &dir.join(CURRENT), old.as_bytes());
        let ofs = OpenFs::tracking(Arc::new(sim.clone()), dir);
        let ledger = Arc::new(Ledger::new(Limits::of(&Options::legacy_runs()).unwrap()));
        ofs.restart(&ledger);
        let manifest = format!("MANIFEST-{:016x}", 2);
        drop(ofs.create(&dir.join(&manifest)).unwrap());
        drop(ofs.create(&dir.join(CURRENT_TMP)).unwrap());
        sim.fail_next(
            SimOp::Rename,
            |p| p.ends_with(CURRENT),
            io::ErrorKind::Other,
            1,
        );
        assert!(
            ofs.rename(&dir.join(CURRENT_TMP), &dir.join(CURRENT))
                .is_err()
        );
        assert_eq!(ledger.background_peak(), manifest.len() as u64 + 1);
        assert_eq!(ledger.live().1, 0, "released");
        assert_eq!(ofs.take_partial().len(), 2, "not committed");
    }

    /// Slice 059c (repair, review 1 H1): after repair's commit,
    /// `rename_reserved` never fails; it reports per file a rename that
    /// failed (the file stays) and one whose directory sync failed.
    #[test]
    fn rename_reserved_reports_each_file() {
        let sim = SimFs::new();
        let dir = Path::new(DIR);
        sim.create_dir_all(dir).unwrap();
        for n in ["a", "b", "c"] {
            put_file(&sim, &dir.join(n), n.as_bytes());
        }
        sim.sync_dir(dir).unwrap();
        let ledger = Arc::new(Ledger::new(Limits::of(&Options::legacy_runs()).unwrap()));
        let mut lost = LostDir::new(&sim, dir, &ledger, &["a".to_string()]);
        lost.prepare().unwrap();
        let names = vec!["a".to_string(), "b".to_string()];
        let to = lost.reserve(&names);
        assert_eq!(to, ["a.1", "b"], "a free variant of a taken name");
        let pairs: Vec<(String, String)> = names.into_iter().zip(to).collect();
        sim.fail_next(SimOp::Rename, |p| p.ends_with("b"), io::ErrorKind::Other, 1);
        assert_eq!(
            lost.rename_reserved(dir, &pairs),
            [Moved::Durably, Moved::Not]
        );
        assert!(sim.exists(&dir.join(LOST_DIR).join("a.1")));
        assert!(
            sim.exists(&dir.join("b")),
            "a failed rename leaves the file"
        );

        let to = lost.reserve(&["c".to_string()]);
        sim.fail_next(
            SimOp::SyncDir,
            |p| p.ends_with(LOST_DIR),
            io::ErrorKind::Other,
            1,
        );
        assert_eq!(
            lost.rename_reserved(dir, &[("c".to_string(), to[0].clone())]),
            [Moved::NotDurably]
        );
        assert!(sim.exists(&dir.join(LOST_DIR).join("c")));
    }

    /// Slice OPS-2: a table a newer build wrote is counted once, however
    /// often a compaction finds it, and a damaged one is not counted there.
    #[test]
    fn a_newer_table_is_counted_once() {
        let db = open(&SimFs::new(), small()).unwrap();
        let find = |number, error| {
            db.core.isolate(compaction::CorruptInput {
                number,
                level: 1,
                error,
            })
        };
        let newer = || {
            Unknown {
                what: "table version",
                found: 9,
                supported: 2,
            }
            .error()
        };
        find(7, newer());
        find(7, newer());
        assert_eq!(db.stats().background.newer_tables, 1);
        find(8, newer());
        find(9, Error::corruption("damaged"));
        assert_eq!(db.stats().background.newer_tables, 2);
        assert_eq!(db.bad_tables().len(), 1);
    }
}
